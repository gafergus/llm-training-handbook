#!/usr/bin/env python3
"""End-to-End Lifecycle Runner: Executes all 7 stages sequentially with chained checkpoints.

Runs:
  Part I:
    1. Pre-training (TinyStories)
    2. Supervised Fine-Tuning (Alpaca-Cleaned)
    3. RLHF: Bradley-Terry Reward Model + PPO-Clip (Anthropic HH-RLHF)
  Part II:
    4. Post-Training PEFT: LoRA SFT + Direct Preference Optimization (DPO)
    5. Knowledge Distillation (Forward/Reverse KL Teacher -> Student)
    6. RL Fine-Tuning: Rejection Sampling (RFT/STaR) + RLOO (GSM8K)
    7. Group Relative Policy Optimization (GRPO) (GSM8K)

Example (fast smoke test on Apple Silicon MPS / CUDA / CPU):
    python scripts/run_all.py --preset micro --fast
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time


def main() -> None:
    p = argparse.ArgumentParser(description="Run all 7 LLM training lifecycle stages end-to-end.")
    p.add_argument("--preset", type=str, default="micro", choices=["micro", "tiny", "small"])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--fast", action="store_true", help="Use minimal steps/samples for a ~1-2 min smoke test.")
    args = p.parse_args()

    s_mult = 1 if args.fast else 4
    stages = [
        [
            sys.executable, "scripts/01_pretrain.py",
            "--preset", args.preset, "--device", args.device,
            "--max-samples", str(60 * s_mult), "--max-steps", str(12 * s_mult),
        ],
        [
            sys.executable, "scripts/02_sft.py",
            "--preset", args.preset, "--device", args.device,
            "--max-samples", str(50 * s_mult), "--max-steps", str(10 * s_mult),
        ],
        [
            sys.executable, "scripts/03_rlhf_ppo.py",
            "--preset", args.preset, "--device", args.device,
            "--max-samples", str(40 * s_mult), "--rm-steps", str(8 * s_mult), "--ppo-updates", str(3 * s_mult),
        ],
        [
            sys.executable, "scripts/04_lora_and_dpo.py",
            "--preset", args.preset, "--device", args.device,
            "--max-samples", str(40 * s_mult), "--lora-steps", str(8 * s_mult), "--dpo-steps", str(8 * s_mult),
        ],
        [
            sys.executable, "scripts/05_distillation.py",
            "--student-preset", "micro", "--device", args.device,
            "--divergence", "reverse_kl", "--max-samples", str(40 * s_mult), "--max-steps", str(10 * s_mult),
        ],
        [
            sys.executable, "scripts/06_rl_finetuning.py",
            "--preset", args.preset, "--device", args.device,
            "--max-samples", str(20 * s_mult), "--rft-steps", str(6 * s_mult), "--rloo-updates", str(3 * s_mult),
        ],
        [
            sys.executable, "scripts/07_grpo.py",
            "--preset", args.preset, "--device", args.device,
            "--max-samples", str(20 * s_mult), "--updates", str(3 * s_mult), "--group-size", "4",
        ],
    ]

    t0 = time.time()
    for idx, cmd in enumerate(stages, start=1):
        print(f"\n{'=' * 72}\nRunning Stage {idx}/7: {' '.join(cmd)}\n{'=' * 72}")
        st = time.time()
        subprocess.run(cmd, check=True)
        print(f"Stage {idx}/7 completed in {time.time() - st:.1f}s")

    print(f"\nAll 7 stages completed successfully in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
