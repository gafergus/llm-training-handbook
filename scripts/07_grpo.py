#!/usr/bin/env python3
"""Stage 7 (Post-Training): Runnable Group Relative Policy Optimization (GRPO).

Pulls verifiable math reasoning problems (`openai/gsm8k`) from Hugging Face,
samples groups of G completions per prompt, computes critic-free group-relative
advantages, and optimizes the clipped GRPO surrogate with Schulman's unbiased k3
KL estimator against the frozen reference policy.

Example:
    python scripts/07_grpo.py --init-from checkpoints/06_rl_finetuned.pt --group-size 4 --updates 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

from llm_handbook.algorithms.grpo import GRPOConfig, train_grpo
from llm_handbook.data import load_math_reasoning_dataset
from llm_handbook.device import get_device_config, seed_everything
from llm_handbook.model import GPTModel, ModelConfig
from llm_handbook.tokenizer import ChatTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 7: Group Relative Policy Optimization (GRPO).")
    p.add_argument("--init-from", type=Path, default=Path("checkpoints/06_rl_finetuned.pt"))
    p.add_argument("--preset", type=str, default="tiny", choices=["micro", "tiny", "small", "medium"])
    p.add_argument("--dataset", type=str, default="openai/gsm8k")
    p.add_argument("--max-samples", type=int, default=60)
    p.add_argument("--updates", type=int, default=10)
    p.add_argument("--group-size", type=int, default=4, help="G rollouts sampled per prompt.")
    p.add_argument("--beta", type=float, default=0.04, help="Schulman k3 KL penalty weight.")
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-path", type=Path, default=Path("checkpoints/07_grpo.pt"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device_cfg = get_device_config(args.device, args.dtype)
    print(f"=== Stage 7: Group Relative Policy Optimization (GRPO) ===\n{device_cfg.summary()}")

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

    grpo_cfg = GRPOConfig(
        total_updates=args.updates,
        prompts_per_update=2,
        group_size=args.group_size,
        max_new_tokens=28,
        grpo_epochs=2,
        lr=2e-5,
        beta=args.beta,
        clip_eps=args.clip_eps,
    )
    train_grpo(policy, problems, tokenizer, device_cfg, grpo_cfg)

    saved = policy.save_checkpoint(args.save_path, extra={"stage": "grpo", "source": source})
    print(f"Saved GRPO checkpoint -> {saved}")


if __name__ == "__main__":
    main()
