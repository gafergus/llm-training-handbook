"""Stage 1: Causal Language Model Pre-training.

Implements autoregressive next-token maximum likelihood estimation (MLE):
    L(theta) = - (1 / T) * sum_{t=1}^{T} log P_theta(x_t | x_{<t})

with:
- Decoupled AdamW (weight decay applied only to 2D+ weight matrices, never norms/biases)
- Linear warmup + cosine learning-rate decay
- Gradient accumulation and global L2 gradient norm clipping
- Mixed-precision training safe for CUDA, Apple Silicon (MPS), and CPU
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from llm_handbook.device import DeviceConfig, inference_mode_eval


@dataclass
class PretrainConfig:
    batch_size: int = 8
    grad_accum_steps: int = 1
    max_steps: int = 100
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 15
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    eval_every: int = 25
    log_every: int = 10


def build_adamw(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
) -> torch.optim.AdamW:
    """Create AdamW applying weight decay only to 2D+ parameters (not norms/biases)."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen: set[int] = set()
    for _, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


def cosine_lr_with_warmup(step: int, max_steps: int, warmup_steps: int, lr: float, min_lr: float) -> float:
    """Linear warmup followed by cosine annealing to `min_lr`."""
    if warmup_steps > 0 and step < warmup_steps:
        return lr * float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (lr - min_lr) * cosine


def evaluate_causal_lm(
    model: nn.Module,
    val_loader: DataLoader,
    device_cfg: DeviceConfig,
    max_batches: int = 20,
) -> dict[str, float]:
    """Compute average cross-entropy loss and perplexity over validation batches."""
    total_loss = 0.0
    n_batches = 0
    with inference_mode_eval(model):
        for idx, batch in enumerate(val_loader):
            if idx >= max_batches:
                break
            input_ids = batch["input_ids"].to(device_cfg.device)
            labels = batch["labels"].to(device_cfg.device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device_cfg.device)
            with device_cfg.autocast():
                out = model(input_ids, labels=labels, attention_mask=attention_mask)
            total_loss += float(out["loss"].item())
            n_batches += 1

    mean_loss = total_loss / max(1, n_batches)
    ppl = math.exp(min(mean_loss, 20.0))
    return {"val_loss": mean_loss, "val_ppl": ppl}


def train_pretrain(
    model: nn.Module,
    train_dataset: Dataset,
    val_dataset: Dataset,
    device_cfg: DeviceConfig,
    cfg: PretrainConfig,
    verbose: bool = True,
) -> dict[str, list[dict[str, float]]]:
    """Run autoregressive causal LM pre-training."""
    model.to(device_cfg.device)
    model.train()

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=device_cfg.pin_memory,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=device_cfg.pin_memory,
        num_workers=0,
    )

    optimizer = build_adamw(model, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=cfg.betas)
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

            with device_cfg.autocast():
                out = model(input_ids, labels=labels)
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

        record = {"step": float(step), "loss": step_loss, "lr": lr, "grad_norm": grad_norm}
        history["train"].append(record)

        if verbose and (step == 1 or step % cfg.log_every == 0 or step == cfg.max_steps):
            print(
                f"[Pretrain] step {step:4d}/{cfg.max_steps} | "
                f"loss={step_loss:.4f} | ppl={math.exp(min(step_loss, 20.0)):.2f} | "
                f"lr={lr:.2e} | grad_norm={grad_norm:.3f}"
            )

        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            metrics = evaluate_causal_lm(model, val_loader, device_cfg)
            metrics["step"] = float(step)
            history["val"].append(metrics)
            if verbose:
                print(
                    f"  -> [Eval] step {step:4d} | val_loss={metrics['val_loss']:.4f} | "
                    f"val_ppl={metrics['val_ppl']:.2f}"
                )

    return history
