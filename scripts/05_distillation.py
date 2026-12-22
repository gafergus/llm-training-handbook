#!/usr/bin/env python3
"""Stage 5 (Post-Training): Runnable Knowledge Distillation Script.

Distills a larger Teacher model (e.g., `tiny` or `small` SFT checkpoint) into a
smaller Student model (`micro`) using:
- Forward KL (Hinton et al., 2015 — mode-covering)
- Reverse KL (MiniLLM, Gu et al., 2024 — mode-seeking)
- Generalized JSD (interpolated)
and optional Sequence-Level Knowledge Distillation (SeqKD).

Example:
    python scripts/05_distillation.py --teacher-from checkpoints/02_sft.pt --divergence reverse_kl --max-steps 50
"""

from __future__ import annotations

import argparse
from pathlib import Path

from llm_handbook.algorithms.distillation import (
    DistillationConfig,
    generate_seqkd_dataset,
    train_logit_distillation,
)
from llm_handbook.algorithms.sft import SFTConfig, train_sft
from llm_handbook.data import load_sft_datasets
from llm_handbook.device import get_device_config, seed_everything
from llm_handbook.model import GPTModel, ModelConfig
from llm_handbook.tokenizer import ChatTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 5: Teacher-Student Knowledge Distillation.")
    p.add_argument("--teacher-from", type=Path, default=Path("checkpoints/02_sft.pt"))
    p.add_argument("--teacher-preset", type=str, default="tiny", choices=["tiny", "small", "medium"])
    p.add_argument("--student-preset", type=str, default="micro", choices=["micro", "tiny", "small"])
    p.add_argument("--divergence", type=str, default="forward_kl", choices=["forward_kl", "reverse_kl", "jsd"])
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--alpha", type=float, default=0.5, help="Weight on hard-label CE vs (1-alpha) soft KD.")
    p.add_argument("--max-samples", type=int, default=250)
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--run-seqkd", action="store_true", help="Also run Sequence-Level KD on teacher rollouts.")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-path", type=Path, default=Path("checkpoints/05_distilled_student.pt"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device_cfg = get_device_config(args.device, args.dtype)
    print(f"=== Stage 5: Knowledge Distillation ({args.divergence}) ===\n{device_cfg.summary()}")

    tokenizer = ChatTokenizer()
    if args.teacher_from.exists():
        teacher, _ = GPTModel.load_checkpoint(args.teacher_from, map_location="cpu")
        max_seq_len = teacher.config.max_seq_len
        print(f"Loaded Teacher from {args.teacher_from} ({teacher.num_parameters():,} params)")
    else:
        max_seq_len = 192
        t_cfg = ModelConfig.preset(args.teacher_preset, vocab_size=tokenizer.vocab_size, max_seq_len=max_seq_len)
        teacher = GPTModel(t_cfg)
        print(f"Initialized fresh {args.teacher_preset} Teacher ({teacher.num_parameters():,} params)")

    s_cfg = ModelConfig.preset(args.student_preset, vocab_size=tokenizer.vocab_size, max_seq_len=max_seq_len)
    student = GPTModel(s_cfg)
    compression = teacher.num_parameters() / max(1, student.num_parameters())
    print(f"Student preset={args.student_preset} ({student.num_parameters():,} params | {compression:.2f}x compression)")

    train_ds, val_ds, source = load_sft_datasets(
        tokenizer, max_seq_len=max_seq_len, max_samples=args.max_samples
    )
    print(f"Data source: {source} | train_examples={len(train_ds)}")

    kd_cfg = DistillationConfig(
        batch_size=8,
        max_steps=args.max_steps,
        lr=3e-4,
        temperature=args.temperature,
        alpha=args.alpha,
        divergence=args.divergence,
        log_every=max(1, args.max_steps // 5),
    )
    train_logit_distillation(teacher, student, train_ds, tokenizer.pad_token_id, device_cfg, kd_cfg)

    if args.run_seqkd:
        print("\n--- Optional: Sequence-Level KD (SeqKD) on Teacher Rollouts ---")
        prompts = [
            "Explain knowledge distillation in simple terms.",
            "Why does reverse KL behave differently from forward KL?",
            "List three benefits of smaller language models.",
            "What is the role of softmax temperature in distillation?",
        ]
        seqkd_ds = generate_seqkd_dataset(teacher, prompts, tokenizer, device_cfg, max_new_tokens=28)
        if len(seqkd_ds) > 0:
            train_sft(
                student,
                seqkd_ds,
                val_ds,
                tokenizer.pad_token_id,
                device_cfg,
                SFTConfig(batch_size=min(4, len(seqkd_ds)), max_steps=10, lr=1e-4, eval_every=10, log_every=5),
            )

    saved = student.save_checkpoint(
        args.save_path,
        extra={"stage": "distillation", "divergence": args.divergence, "source": source},
    )
    print(f"Saved distilled Student checkpoint -> {saved}")


if __name__ == "__main__":
    main()
