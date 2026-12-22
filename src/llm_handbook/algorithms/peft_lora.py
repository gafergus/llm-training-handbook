"""Stage 4 (Post-Training): Parameter-Efficient Fine-Tuning (LoRA) & Direct Preference Optimization (DPO).

Part A - LoRA (Hu et al., 2021):
    For a frozen linear layer W_0 in R^{d_out x d_in}, LoRA parameterizes the weight update as:
        h = W_0 x + (alpha / r) * B (A x),   A in R^{r x d_in}, B in R^{d_out x r}
    With A ~ Kaiming-Uniform and B = 0, Delta W = BA = 0 at initialization.
    After training, adapters can be folded losslessly into W_0: W_merged = W_0 + (alpha / r) B A.

Part B - DPO (Rafailov et al., 2023):
    Eliminates the separate Reward Model and online PPO loop by substituting the closed-form
    optimal RLHF policy into the Bradley-Terry preference model:
        L_DPO(theta; ref) = - E_{(x, y_w, y_l)} [
            log sigmoid( beta * (log(pi_theta(y_w|x)/pi_ref(y_w|x))
                               - log(pi_theta(y_l|x)/pi_ref(y_l|x))) )
        ]
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from llm_handbook.algorithms.pretrain import build_adamw
from llm_handbook.data import make_preference_collate_fn
from llm_handbook.device import DeviceConfig
from llm_handbook.model import GPTModel


class LoRALinear(nn.Module):
    """Drop-in replacement for nn.Linear with trainable low-rank adapters A and B."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base_layer
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        self.lora_A = nn.Parameter(torch.empty((rank, in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((out_features, rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged:
            return out
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return out + self.scaling * delta

    @torch.no_grad()
    def merge_weights(self) -> None:
        """Fold (alpha / r) * B @ A into the base weight matrix for zero-overhead inference."""
        if not self.merged:
            self.base.weight.add_(self.scaling * (self.lora_B @ self.lora_A))
            self.merged = True

    @torch.no_grad()
    def unmerge_weights(self) -> None:
        if self.merged:
            self.base.weight.sub_(self.scaling * (self.lora_B @ self.lora_A))
            self.merged = False


def inject_lora(
    model: nn.Module,
    target_names: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
) -> list[str]:
    """Freeze base model parameters and wrap matching nn.Linear modules with LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)

    replaced: list[str] = []
    for module_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in target_names:
                setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
                full_name = f"{module_name}.{child_name}" if module_name else child_name
                replaced.append(full_name)
    return replaced


def merge_lora_weights(model: nn.Module) -> int:
    """Merge all LoRALinear adapters in-place into their underlying nn.Linear weights."""
    count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge_weights()
            count += 1
    return count


def masked_sequence_logprob_sum(
    model: GPTModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum token log-probabilities strictly over supervised response tokens (labels != -100)."""
    token_logprobs = model.sequence_logprobs(input_ids, attention_mask=attention_mask)  # (B, T-1)
    shift_labels = labels[:, 1:]
    response_mask = (shift_labels != -100).float()
    return (token_logprobs * response_mask).sum(dim=-1)  # (B,)


@dataclass
class DPOConfig:
    batch_size: int = 8
    max_steps: int = 40
    lr: float = 5e-5
    beta: float = 0.1
    label_smoothing: float = 0.0
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    log_every: int = 10


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, float, float]:
    """Compute DPO loss, implicit reward accuracy, and mean implicit reward margin."""
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    logits = chosen_rewards - rejected_rewards

    if label_smoothing > 0.0:
        loss = (
            -(1.0 - label_smoothing) * F.logsigmoid(logits)
            - label_smoothing * F.logsigmoid(-logits)
        ).mean()
    else:
        loss = -F.logsigmoid(logits).mean()

    acc = float((chosen_rewards > rejected_rewards).float().mean().item())
    margin = float((chosen_rewards - rejected_rewards).mean().item())
    return loss, acc, margin


def train_dpo(
    policy_model: GPTModel,
    train_dataset: Dataset,
    pad_token_id: int,
    device_cfg: DeviceConfig,
    cfg: DPOConfig,
    ref_model: GPTModel | None = None,
    verbose: bool = True,
) -> list[dict[str, float]]:
    """Train a policy (full weights or LoRA-wrapped) with Direct Preference Optimization."""
    if ref_model is None:
        ref_model = copy.deepcopy(policy_model)
    ref_model.to(device_cfg.device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    policy_model.to(device_cfg.device)
    policy_model.train()

    collate_fn = make_preference_collate_fn(pad_token_id)
    loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=device_cfg.pin_memory,
        num_workers=0,
    )
    optimizer = build_adamw(policy_model, lr=cfg.lr, weight_decay=cfg.weight_decay)

    history: list[dict[str, float]] = []
    data_iter = iter(loader)

    for step in range(1, cfg.max_steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        c_ids = batch["chosen_ids"].to(device_cfg.device)
        c_mask = batch["chosen_mask"].to(device_cfg.device)
        c_lbl = batch["chosen_labels"].to(device_cfg.device)
        r_ids = batch["rejected_ids"].to(device_cfg.device)
        r_mask = batch["rejected_mask"].to(device_cfg.device)
        r_lbl = batch["rejected_labels"].to(device_cfg.device)

        with torch.no_grad():
            ref_c = masked_sequence_logprob_sum(ref_model, c_ids, c_lbl, c_mask)
            ref_r = masked_sequence_logprob_sum(ref_model, r_ids, r_lbl, r_mask)

        optimizer.zero_grad(set_to_none=True)
        with device_cfg.autocast():
            pol_c = masked_sequence_logprob_sum(policy_model, c_ids, c_lbl, c_mask)
            pol_r = masked_sequence_logprob_sum(policy_model, r_ids, r_lbl, r_mask)
            loss, acc, margin = dpo_loss(
                pol_c,
                pol_r,
                ref_c,
                ref_r,
                beta=cfg.beta,
                label_smoothing=cfg.label_smoothing,
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in policy_model.parameters() if p.requires_grad], cfg.grad_clip
        )
        optimizer.step()

        rec = {"step": float(step), "loss": float(loss.item()), "acc": acc, "margin": margin}
        history.append(rec)
        if verbose and (step == 1 or step % cfg.log_every == 0 or step == cfg.max_steps):
            print(
                f"[DPO] step {step:4d}/{cfg.max_steps} | "
                f"loss={loss.item():.4f} | implicit_acc={acc:.2%} | margin={margin:+.3f}"
            )
    return history
