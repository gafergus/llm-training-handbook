#!/usr/bin/env python3
"""Stage 4 (Post-Training): Runnable LoRA Fine-Tuning & Direct Preference Optimization (DPO).

Demonstrates:
1. Injecting low-rank LoRA adapters (A, B) into attention projections, freezing >95% of weights.
2. Fine-tuning LoRA adapters on real instruction data (`yahma/alpaca-cleaned`).
3. Merging LoRA weights losslessly into the base model.
4. Running Direct Preference Optimization (DPO) on `Anthropic/hh-rlhf` without a reward model.

Example:
    python scripts/04_lora_and_dpo.py --init-from checkpoints/02_sft.pt --lora-rank 8 --dpo-steps 30
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from llm_handbook.algorithms.peft_lora import (
    DPOConfig,
    inject_lora,
    merge_lora_weights,
    train_dpo,
)
from llm_handbook.algorithms.sft import SFTConfig, train_sft
from llm_handbook.data import load_preference_datasets, load_sft_datasets
from llm_handbook.device import get_device_config, seed_everything
from llm_handbook.model import GPTModel, ModelConfig
from llm_handbook.tokenizer import ChatTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 4: LoRA PEFT + Direct Preference Optimization (DPO).")
    p.add_argument("--init-from", type=Path, default=Path("checkpoints/02_sft.pt"))
    p.add_argument("--preset", type=str, default="tiny", choices=["micro", "tiny", "small", "medium"])
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-steps", type=int, default=30)
    p.add_argument("--dpo-steps", type=int, default=30)
    p.add_argument("--dpo-beta", type=float, default=0.1)
    p.add_argument("--max-samples", type=int, default=200)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-path", type=Path, default=Path("checkpoints/04_dpo.pt"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device_cfg = get_device_config(args.device, args.dtype)
    print(f"=== Stage 4: Post-Training Fine-Tuning (LoRA + DPO) ===\n{device_cfg.summary()}")

    tokenizer = ChatTokenizer()
    if args.init_from.exists():
        model, _ = GPTModel.load_checkpoint(args.init_from, map_location="cpu")
        max_seq_len = model.config.max_seq_len
        print(f"Loaded checkpoint: {args.init_from}")
    else:
        max_seq_len = 192
        cfg = ModelConfig.preset(args.preset, vocab_size=tokenizer.vocab_size, max_seq_len=max_seq_len)
        model = GPTModel(cfg)
        print(f"Initialized fresh {args.preset} model.")

    total_params = model.num_parameters(trainable_only=False)

    # Part A: LoRA Parameter-Efficient SFT
    print("\n--- Stage 4A: LoRA Parameter-Efficient Fine-Tuning ---")
    replaced = inject_lora(model, rank=args.lora_rank, alpha=args.lora_alpha)
    trainable_params = model.num_parameters(trainable_only=True)
    print(
        f"Injected LoRA (r={args.lora_rank}, alpha={args.lora_alpha}) into {len(replaced)} layers | "
        f"trainable={trainable_params:,} / {total_params:,} ({100.0 * trainable_params / total_params:.2f}%)"
    )

    sft_train, sft_val, sft_src = load_sft_datasets(
        tokenizer, max_seq_len=max_seq_len, max_samples=args.max_samples
    )
    print(f"SFT Data source: {sft_src}")
    sft_cfg = SFTConfig(
        batch_size=8,
        max_steps=args.lora_steps,
        lr=3e-4,  # LoRA tolerates ~3-5x higher LR than full fine-tuning
        min_lr=5e-5,
        warmup_steps=max(2, args.lora_steps // 6),
        eval_every=args.lora_steps,
        log_every=max(1, args.lora_steps // 5),
    )
    train_sft(model, sft_train, sft_val, tokenizer.pad_token_id, device_cfg, sft_cfg)

    merged_count = merge_lora_weights(model)
    print(f"Merged {merged_count} LoRA adapters into base weights (zero inference overhead).")

    # Re-enable all weights cleanly into a fresh GPTModel for DPO
    # Copy merged linear weights back into standard GPTModel architecture
    clean_model = GPTModel(model.config)
    merged_state = {}
    for k, v in model.state_dict().items():
        if ".lora_A" in k or ".lora_B" in k:
            continue
        merged_state[k.replace(".base.", ".")] = v
    clean_model.load_state_dict(merged_state)

    # Part B: Direct Preference Optimization (DPO)
    print("\n--- Stage 4B: Direct Preference Optimization (DPO) ---")
    pref_train, _, _, pref_src = load_preference_datasets(
        tokenizer, max_seq_len=max_seq_len, max_samples=args.max_samples
    )
    print(f"Preference Data source: {pref_src} | train_pairs={len(pref_train)}")

    ref_model = copy.deepcopy(clean_model)
    dpo_cfg = DPOConfig(
        batch_size=8,
        max_steps=args.dpo_steps,
        lr=5e-5,
        beta=args.dpo_beta,
        log_every=max(1, args.dpo_steps // 5),
    )
    train_dpo(clean_model, pref_train, tokenizer.pad_token_id, device_cfg, dpo_cfg, ref_model=ref_model)

    saved = clean_model.save_checkpoint(args.save_path, extra={"stage": "lora_dpo", "source": pref_src})
    print(f"Saved LoRA+DPO checkpoint -> {saved}")


if __name__ == "__main__":
    main()
