#!/usr/bin/env python3
"""Stage 1: Runnable Pre-training Script (Causal Language Modeling).

Pulls real text data from Hugging Face (`roneneldan/TinyStories` by default),
packs it into fixed-length token blocks, trains a modern decoder-only Transformer
(RMSNorm + RoPE + GQA + SwiGLU) from scratch, evaluates perplexity, and saves a
checkpoint for downstream SFT and RLHF stages.

Example:
    python scripts/01_pretrain.py --preset tiny --max-samples 500 --max-steps 80
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from llm_handbook.algorithms.pretrain import PretrainConfig, train_pretrain
from llm_handbook.data import load_pretrain_datasets
from llm_handbook.device import get_device_config, seed_everything
from llm_handbook.model import GPTModel, ModelConfig
from llm_handbook.tokenizer import ChatTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1: Pre-train a decoder-only Transformer from scratch.")
    p.add_argument("--preset", type=str, default="tiny", choices=["micro", "tiny", "small", "medium"])
    p.add_argument("--dataset", type=str, default="roneneldan/TinyStories")
    p.add_argument("--dataset-config", type=str, default=None)
    p.add_argument("--max-samples", type=int, default=400, help="Number of documents to pull from HF.")
    p.add_argument("--seq-len", type=int, default=192)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", type=str, default="auto", help="auto | mps | cuda | cpu")
    p.add_argument("--dtype", type=str, default="auto", help="auto | fp32 | bf16 | fp16")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-path", type=Path, default=Path("checkpoints/01_pretrained.pt"))
    p.add_argument("--offline", action="store_true", help="Skip HF network download and use synthetic corpus.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device_cfg = get_device_config(args.device, args.dtype)
    print(f"=== Stage 1: Causal LM Pre-training ===\n{device_cfg.summary()}")

    tokenizer = ChatTokenizer()
    print(f"Tokenizer: {tokenizer.backend} (vocab_size={tokenizer.vocab_size})")

    train_ds, val_ds, source = load_pretrain_datasets(
        tokenizer,
        dataset_name=args.dataset,
        dataset_config=args.dataset_config,
        seq_len=args.seq_len,
        max_samples=args.max_samples,
        offline_fallback=True if args.offline else True,
    )
    print(f"Data source: {source} | train_blocks={len(train_ds)} | val_blocks={len(val_ds)}")

    model_cfg = ModelConfig.preset(args.preset, vocab_size=tokenizer.vocab_size, max_seq_len=args.seq_len)
    model = GPTModel(model_cfg)
    print(f"Model preset={args.preset} | params={model.num_parameters():,}")

    cfg = PretrainConfig(
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        lr=args.lr,
        min_lr=args.lr * 0.1,
        warmup_steps=max(2, args.max_steps // 6),
        eval_every=max(10, args.max_steps // 4),
        log_every=max(1, args.max_steps // 8),
    )
    train_pretrain(model, train_ds, val_ds, device_cfg, cfg)

    saved = model.save_checkpoint(args.save_path, extra={"stage": "pretrain", "source": source})
    print(f"Saved pre-trained checkpoint -> {saved}")

    # Sample continuation
    prompt = "Once upon a time, a little robot"
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device_cfg.device)
    gen = model.generate(ids, max_new_tokens=40, temperature=0.8, eos_token_id=tokenizer.eos_token_id)
    print(f"\nSample completion:\n{tokenizer.decode(gen[0])}\n")


if __name__ == "__main__":
    main()
