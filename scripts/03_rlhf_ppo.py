#!/usr/bin/env python3
"""Stage 3: Runnable RLHF Script (Bradley-Terry Reward Model + PPO-Clip).

Pulls real human preference pairs from Hugging Face (`Anthropic/hh-rlhf`),
trains a scalar Reward Model initialized from the SFT backbone, and runs
online PPO-Clip with GAE and a KL penalty against the frozen SFT reference policy.

Example:
    python scripts/03_rlhf_ppo.py --init-from checkpoints/02_sft.pt --rm-steps 30 --ppo-updates 10
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from llm_handbook.algorithms.rlhf import (
    PPOConfig,
    RewardModelConfig,
    train_ppo_rlhf,
    train_reward_model,
)
from llm_handbook.data import load_preference_datasets
from llm_handbook.device import get_device_config, seed_everything
from llm_handbook.model import GPTModel, ModelConfig, RewardModel
from llm_handbook.tokenizer import ChatTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 3: Reward Modeling & PPO-Clip RLHF.")
    p.add_argument("--init-from", type=Path, default=Path("checkpoints/02_sft.pt"))
    p.add_argument("--preset", type=str, default="tiny", choices=["micro", "tiny", "small", "medium"])
    p.add_argument("--dataset", type=str, default="Anthropic/hh-rlhf")
    p.add_argument("--max-samples", type=int, default=200)
    p.add_argument("--max-seq-len", type=int, default=192)
    p.add_argument("--rm-steps", type=int, default=30)
    p.add_argument("--ppo-updates", type=int, default=10)
    p.add_argument("--kl-coef", type=float, default=0.05)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-path", type=Path, default=Path("checkpoints/03_rlhf_ppo.pt"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device_cfg = get_device_config(args.device, args.dtype)
    print(f"=== Stage 3: RLHF (Reward Model + PPO-Clip) ===\n{device_cfg.summary()}")

    tokenizer = ChatTokenizer()
    if args.init_from.exists():
        policy, _ = GPTModel.load_checkpoint(args.init_from, map_location="cpu")
        max_seq_len = min(args.max_seq_len, policy.config.max_seq_len)
        print(f"Loaded SFT checkpoint: {args.init_from}")
    else:
        max_seq_len = args.max_seq_len
        cfg = ModelConfig.preset(args.preset, vocab_size=tokenizer.vocab_size, max_seq_len=max_seq_len)
        policy = GPTModel(cfg)
        print(f"No checkpoint found at {args.init_from}; initialized fresh {args.preset} policy.")

    train_ds, val_ds, prompts, source = load_preference_datasets(
        tokenizer,
        dataset_name=args.dataset,
        max_seq_len=max_seq_len,
        max_samples=args.max_samples,
    )
    print(f"Data source: {source} | train_pairs={len(train_ds)} | val_pairs={len(val_ds)}")

    # Stage 3A: Bradley-Terry Reward Model
    print("\n--- Stage 3A: Training Bradley-Terry Reward Model ---")
    reward_model = RewardModel(copy.deepcopy(policy))
    rm_cfg = RewardModelConfig(
        batch_size=8,
        max_steps=args.rm_steps,
        lr=5e-5,
        log_every=max(1, args.rm_steps // 5),
    )
    train_reward_model(reward_model, train_ds, val_ds, tokenizer.pad_token_id, device_cfg, rm_cfg)

    # Stage 3B: Online PPO-Clip RLHF
    print("\n--- Stage 3B: Online PPO-Clip Optimization ---")
    ppo_cfg = PPOConfig(
        total_updates=args.ppo_updates,
        rollout_batch_size=4,
        max_new_tokens=24,
        ppo_epochs=2,
        lr=2e-5,
        kl_coef=args.kl_coef,
    )
    aligned_policy, _ = train_ppo_rlhf(policy, reward_model, prompts, tokenizer, device_cfg, ppo_cfg)

    saved = aligned_policy.save_checkpoint(args.save_path, extra={"stage": "rlhf_ppo", "source": source})
    print(f"Saved RLHF PPO checkpoint -> {saved}")


if __name__ == "__main__":
    main()
