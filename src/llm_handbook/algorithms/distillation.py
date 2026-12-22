"""Stage 5 (Post-Training): Knowledge Distillation for LLMs.

Implements both logit-level and sequence-level knowledge distillation:
1. Forward KL (Hinton et al., 2015):  D_KL(p_T^(tau) || p_S^(tau))  [mode-covering]
2. Reverse KL (MiniLLM, Gu et al., 2024): D_KL(p_S^(tau) || p_T^(tau)) [mode-seeking]
3. Generalized Jensen-Shannon Divergence (JSD):
       JSD_beta(p_T || p_S) = beta * KL(p_T || M) + (1 - beta) * KL(p_S || M),
       M = beta * p_T + (1 - beta) * p_S
4. Sequence-Level KD (SeqKD; Kim & Rush, 2016):
       Generate teacher rollouts y_hat ~ pi_T(. | x) and train student via SFT on (x, y_hat).

Combined Logit Distillation Objective:
    L_KD = alpha * L_CE(y, z_S) + (1 - alpha) * tau^2 * D_div(p_T^(tau), p_S^(tau))
where tau^2 restores gradient magnitude scaling after dividing logits by temperature tau.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from llm_handbook.algorithms.pretrain import build_adamw, cosine_lr_with_warmup
from llm_handbook.data import SFTDataset, make_sft_collate_fn
from llm_handbook.device import DeviceConfig
from llm_handbook.model import GPTModel
from llm_handbook.tokenizer import ChatTokenizer


DivergenceMode = Literal["forward_kl", "reverse_kl", "jsd"]


@dataclass
class DistillationConfig:
    batch_size: int = 8
    max_steps: int = 60
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 8
    temperature: float = 2.0
    alpha: float = 0.5  # weight on hard-target CE; (1 - alpha) on soft distillation divergence
    divergence: DivergenceMode = "forward_kl"
    jsd_beta: float = 0.5
    grad_clip: float = 1.0
    log_every: int = 10


def distillation_divergence(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 2.0,
    mode: DivergenceMode = "forward_kl",
    jsd_beta: float = 0.5,
) -> torch.Tensor:
    """Compute token-level masked divergence between temperature-scaled teacher and student logits.

    Args:
        student_logits: (B, T, V)
        teacher_logits: (B, T, V)
        mask:           (B, T) binary float mask (1.0 for active tokens, 0.0 for masked/pad)
        temperature:    softmax temperature tau > 0
        mode:           'forward_kl' | 'reverse_kl' | 'jsd'
    Returns:
        Scalar mean divergence multiplied by tau^2.
    """
    s_scaled = student_logits.float() / temperature
    t_scaled = teacher_logits.float() / temperature

    log_p_s = F.log_softmax(s_scaled, dim=-1)
    log_p_t = F.log_softmax(t_scaled, dim=-1)
    p_s = log_p_s.exp()
    p_t = log_p_t.exp()

    if mode == "forward_kl":
        # sum_v p_T(v) * (log p_T(v) - log p_S(v))
        kl_per_tok = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
    elif mode == "reverse_kl":
        # sum_v p_S(v) * (log p_S(v) - log p_T(v))
        kl_per_tok = (p_s * (log_p_s - log_p_t)).sum(dim=-1)
    elif mode == "jsd":
        m = (jsd_beta * p_t + (1.0 - jsd_beta) * p_s).clamp(min=1e-12)
        log_m = m.log()
        kl_t_m = (p_t * (log_p_t - log_m)).sum(dim=-1)
        kl_s_m = (p_s * (log_p_s - log_m)).sum(dim=-1)
        kl_per_tok = jsd_beta * kl_t_m + (1.0 - jsd_beta) * kl_s_m
    else:
        raise ValueError(f"Unknown divergence mode: {mode!r}")

    masked_mean = (kl_per_tok * mask).sum() / mask.sum().clamp(min=1.0)
    return (temperature ** 2) * masked_mean


def train_logit_distillation(
    teacher_model: GPTModel,
    student_model: GPTModel,
    train_dataset: Dataset,
    pad_token_id: int,
    device_cfg: DeviceConfig,
    cfg: DistillationConfig,
    verbose: bool = True,
) -> list[dict[str, float]]:
    """Distill a frozen teacher LM into a smaller student LM using logit-level KL/JSD."""
    teacher_model.to(device_cfg.device)
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)

    student_model.to(device_cfg.device)
    student_model.train()

    # Support both SFTDataset (dict of lists) and PackedPretrainDataset (dict of tensors)
    first_item = train_dataset[0]
    collate_fn = make_sft_collate_fn(pad_token_id) if isinstance(first_item["input_ids"], list) else None

    loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=device_cfg.pin_memory,
        num_workers=0,
    )

    optimizer = build_adamw(student_model, lr=cfg.lr, weight_decay=0.01)
    history: list[dict[str, float]] = []
    data_iter = iter(loader)

    for step in range(1, cfg.max_steps + 1):
        lr = cosine_lr_with_warmup(step - 1, cfg.max_steps, cfg.warmup_steps, cfg.lr, cfg.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        input_ids = batch["input_ids"].to(device_cfg.device)
        labels = batch["labels"].to(device_cfg.device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device_cfg.device)

        with torch.no_grad():
            t_out = teacher_model(input_ids, attention_mask=attention_mask)
            t_logits = t_out["logits"][:, :-1, :]

        optimizer.zero_grad(set_to_none=True)
        with device_cfg.autocast():
            s_out = student_model(input_ids, labels=labels, attention_mask=attention_mask)
            ce_loss = s_out["loss"]
            s_logits = s_out["logits"][:, :-1, :]

            shift_labels = labels[:, 1:]
            active_mask = (shift_labels != -100).float()
            kd_loss = distillation_divergence(
                s_logits,
                t_logits,
                mask=active_mask,
                temperature=cfg.temperature,
                mode=cfg.divergence,
                jsd_beta=cfg.jsd_beta,
            )
            total_loss = cfg.alpha * ce_loss + (1.0 - cfg.alpha) * kd_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(student_model.parameters(), cfg.grad_clip)
        optimizer.step()

        rec = {
            "step": float(step),
            "loss": float(total_loss.item()),
            "ce_loss": float(ce_loss.item()),
            "kd_loss": float(kd_loss.item()),
        }
        history.append(rec)
        if verbose and (step == 1 or step % cfg.log_every == 0 or step == cfg.max_steps):
            print(
                f"[Distill:{cfg.divergence}] step {step:4d}/{cfg.max_steps} | "
                f"total={total_loss.item():.4f} | ce={ce_loss.item():.4f} | kd={kd_loss.item():.4f}"
            )
    return history


@torch.no_grad()
def generate_seqkd_dataset(
    teacher_model: GPTModel,
    prompts: list[str],
    tokenizer: ChatTokenizer,
    device_cfg: DeviceConfig,
    max_new_tokens: int = 32,
    temperature: float = 0.7,
    max_seq_len: int = 192,
) -> SFTDataset:
    """Sequence-Level Knowledge Distillation (SeqKD): generate synthetic targets from teacher."""
    teacher_model.to(device_cfg.device)
    teacher_model.eval()
    rows: list[dict[str, str]] = []
    max_prompt_len = max(16, teacher_model.config.max_seq_len - max_new_tokens - 1)

    for instruction in prompts:
        prompt_text = tokenizer.format_prompt(instruction)
        p_ids = tokenizer.encode(prompt_text, add_eos=False)[:max_prompt_len]
        p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device_cfg.device)
        gen = teacher_model.generate(
            p_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=True,
        )
        completion = tokenizer.decode(gen[0, len(p_ids) :])
        if completion.strip():
            rows.append({"instruction": instruction, "input": "", "output": completion.strip()})

    return SFTDataset(rows, tokenizer, max_seq_len=max_seq_len)
