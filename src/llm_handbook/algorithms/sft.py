"""Stage 2: Supervised Fine-Tuning (SFT) with Assistant-Only Loss Masking.

Minimizes the conditional negative log-likelihood strictly over assistant response tokens:
    L_SFT(theta) = - E_{(x, y) ~ D_SFT} [ (1 / |y|) * sum_{t=1}^{|y|} log pi_theta(y_t | x, y_{<t}) ]

Prompt tokens are masked with `ignore_index = -100` so the model adapts its conditional
generation behavior without overfitting to user prompt distributions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from llm_handbook.algorithms.pretrain import build_adamw, cosine_lr_with_warmup, evaluate_causal_lm
from llm_handbook.data import make_sft_collate_fn
from llm_handbook.device import DeviceConfig


@dataclass
class SFTConfig:
    batch_size: int = 8
    grad_accum_steps: int = 1
    max_steps: int = 60
    lr: float = 1e-4
    min_lr: float = 1e-5
    warmup_steps: int = 10
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_every: int = 20
    log_every: int = 10


def train_sft(
    model: nn.Module,
    train_dataset: Dataset,
    val_dataset: Dataset,
    pad_token_id: int,
    device_cfg: DeviceConfig,
    cfg: SFTConfig,
    verbose: bool = True,
) -> dict[str, list[dict[str, float]]]:
    """Run Supervised Fine-Tuning with assistant-only loss masking."""
    model.to(device_cfg.device)
    model.train()

    collate_fn = make_sft_collate_fn(pad_token_id)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=device_cfg.pin_memory,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=device_cfg.pin_memory,
        num_workers=0,
    )

    optimizer = build_adamw(model, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device_cfg.use_grad_scaler)

    history: dict[str, list[dict[str, float]]] = {"train": [], "val": []}
    data_iter = iter(train_loader)

    for step in range(1, cfg.max_steps + 1):
        lr = cosine_lr_with_warmup(step - 1, cfg.max_steps, cfg.warmup_steps, cfg.lr, cfg.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(cfg.grad_accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            input_ids = batch["input_ids"].to(device_cfg.device)
            labels = batch["labels"].to(device_cfg.device)
            attention_mask = batch["attention_mask"].to(device_cfg.device)

            with device_cfg.autocast():
                out = model(input_ids, labels=labels, attention_mask=attention_mask)
                loss = out["loss"] / cfg.grad_accum_steps

            if device_cfg.use_grad_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.item())

        if device_cfg.use_grad_scaler:
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
            scaler.step(optimizer)
            scaler.update()
        else:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
            optimizer.step()

        history["train"].append(
            {"step": float(step), "loss": step_loss, "lr": lr, "grad_norm": grad_norm}
        )

        if verbose and (step == 1 or step % cfg.log_every == 0 or step == cfg.max_steps):
            print(
                f"[SFT] step {step:4d}/{cfg.max_steps} | "
                f"loss={step_loss:.4f} | ppl={math.exp(min(step_loss, 20.0)):.2f} | "
                f"lr={lr:.2e}"
            )

        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            metrics = evaluate_causal_lm(model, val_loader, device_cfg)
            metrics["step"] = float(step)
            history["val"].append(metrics)
            if verbose:
                print(
                    f"  -> [SFT Eval] step {step:4d} | val_loss={metrics['val_loss']:.4f} | "
                    f"val_ppl={metrics['val_ppl']:.2f}"
                )

    return history
