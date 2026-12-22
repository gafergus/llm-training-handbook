#!/usr/bin/env python3
"""Stage 2: Runnable Supervised Fine-Tuning (SFT) Script.

Loads a pre-trained checkpoint (or initializes a fresh model), pulls instruction-following
data from Hugging Face (`yahma/alpaca-cleaned`), applies assistant-only loss masking,
fine-tunes the policy, and saves the SFT checkpoint for RLHF and Post-training stages.

Example:
    python scripts/02_sft.py --init-from checkpoints/01_pretrained.pt --max-steps 60
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from llm_handbook.algorithms.sft import SFTConfig, train_sft
from llm_handbook.data import load_sft_datasets
from llm_handbook.device import get_device_config, seed_everything
from llm_handbook.model import GPTModel, ModelConfig
from llm_handbook.tokenizer import ChatTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2: Supervised Fine-Tuning (SFT).")
    p.add_argument("--init-from", type=Path, default=Path("checkpoints/01_pretrained.pt"))
    p.add_argument("--preset", type=str, default="tiny", choices=["micro", "tiny", "small", "medium"])
    p.add_argument("--dataset", type=str, default="yahma/alpaca-cleaned")
    p.add_argument("--max-samples", type=int, default=300)
    p.add_argument("--max-seq-len", type=int, default=192)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-path", type=Path, default=Path("checkpoints/02_sft.pt"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device_cfg = get_device_config(args.device, args.dtype)
    print(f"=== Stage 2: Supervised Fine-Tuning (SFT) ===\n{device_cfg.summary()}")

    tokenizer = ChatTokenizer()
    if args.init_from.exists():
        model, _ = GPTModel.load_checkpoint(args.init_from, map_location="cpu")
        max_seq_len = min(args.max_seq_len, model.config.max_seq_len)
        print(f"Loaded pre-trained checkpoint: {args.init_from} ({model.num_parameters():,} params)")
    else:
        max_seq_len = args.max_seq_len
        model_cfg = ModelConfig.preset(args.preset, vocab_size=tokenizer.vocab_size, max_seq_len=max_seq_len)
        model = GPTModel(model_cfg)
        print(f"No checkpoint found at {args.init_from}; initialized fresh {args.preset} model.")

    train_ds, val_ds, source = load_sft_datasets(
        tokenizer,
        dataset_name=args.dataset,
        max_seq_len=max_seq_len,
        max_samples=args.max_samples,
    )
    print(f"Data source: {source} | train_examples={len(train_ds)} | val_examples={len(val_ds)}")

    cfg = SFTConfig(
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        lr=args.lr,
        min_lr=args.lr * 0.1,
        warmup_steps=max(2, args.max_steps // 6),
        eval_every=max(10, args.max_steps // 3),
        log_every=max(1, args.max_steps // 6),
    )
    train_sft(model, train_ds, val_ds, tokenizer.pad_token_id, device_cfg, cfg)

    saved = model.save_checkpoint(args.save_path, extra={"stage": "sft", "source": source})
    print(f"Saved SFT checkpoint -> {saved}")

    prompt = tokenizer.format_prompt("Explain the purpose of supervised fine-tuning in one sentence.")
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device_cfg.device)
    gen = model.generate(ids, max_new_tokens=40, temperature=0.7, eos_token_id=tokenizer.eos_token_id)
    print(f"\nSample SFT response:\n{tokenizer.decode(gen[0])}\n")


if __name__ == "__main__":
    main()
