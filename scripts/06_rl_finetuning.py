#!/usr/bin/env python3
"""Stage 6 (Post-Training): Runnable RL Fine-Tuning (RFT / STaR + RLOO).

Pulls verifiable grade-school math reasoning problems from Hugging Face (`openai/gsm8k`),
runs:
1. Rejection Sampling Fine-Tuning (RFT / STaR) using deterministic math verification.
2. REINFORCE Leave-One-Out (RLOO) critic-free online policy gradient optimization.

Example:
    python scripts/06_rl_finetuning.py --init-from checkpoints/02_sft.pt --rloo-updates 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

from llm_handbook.algorithms.rl_finetuning import (
    RFTConfig,
    RLOOConfig,
    run_rejection_sampling_ft,
    train_rloo,
)
from llm_handbook.data import load_math_reasoning_dataset
from llm_handbook.device import get_device_config, seed_everything
from llm_handbook.model import GPTModel, ModelConfig
from llm_handbook.tokenizer import ChatTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 6: RL Fine-Tuning (RFT/STaR + RLOO).")
    p.add_argument("--init-from", type=Path, default=Path("checkpoints/02_sft.pt"))
    p.add_argument("--preset", type=str, default="tiny", choices=["micro", "tiny", "small", "medium"])
    p.add_argument("--dataset", type=str, default="openai/gsm8k")
    p.add_argument("--max-samples", type=int, default=60)
    p.add_argument("--rft-steps", type=int, default=15)
    p.add_argument("--rloo-updates", type=int, default=10)
    p.add_argument("--k-samples", type=int, default=4)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-path", type=Path, default=Path("checkpoints/06_rl_finetuned.pt"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device_cfg = get_device_config(args.device, args.dtype)
    print(f"=== Stage 6: RL Fine-Tuning (RFT + RLOO) ===\n{device_cfg.summary()}")

    tokenizer = ChatTokenizer()
    if args.init_from.exists():
        policy, _ = GPTModel.load_checkpoint(args.init_from, map_location="cpu")
        print(f"Loaded checkpoint: {args.init_from}")
    else:
        cfg = ModelConfig.preset(args.preset, vocab_size=tokenizer.vocab_size, max_seq_len=256)
        policy = GPTModel(cfg)
        print(f"Initialized fresh {args.preset} policy.")

    problems, source = load_math_reasoning_dataset(
        dataset_name=args.dataset, max_samples=args.max_samples
    )
    print(f"Data source: {source} | math_problems={len(problems)}")

    print("\n--- Stage 6A: Rejection Sampling Fine-Tuning (RFT / STaR) ---")
    rft_cfg = RFTConfig(
        samples_per_prompt=2,
        max_new_tokens=32,
        sft_steps=args.rft_steps,
    )
    run_rejection_sampling_ft(policy, problems[: min(16, len(problems))], tokenizer, device_cfg, rft_cfg)

    print("\n--- Stage 6B: REINFORCE Leave-One-Out (RLOO) ---")
    rloo_cfg = RLOOConfig(
        total_updates=args.rloo_updates,
        prompts_per_update=2,
        k_samples=args.k_samples,
        max_new_tokens=28,
        lr=2e-5,
        kl_coef=0.04,
    )
    train_rloo(policy, problems, tokenizer, device_cfg, rloo_cfg)

    saved = policy.save_checkpoint(args.save_path, extra={"stage": "rl_finetuning", "source": source})
    print(f"Saved RL fine-tuned checkpoint -> {saved}")


if __name__ == "__main__":
    main()
