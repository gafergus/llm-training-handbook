# LLM Training Handbook: From Pre-training to Post-training & GRPO

An academic monograph and **fully runnable PyTorch codebase** covering the complete lifecycle of modern Large Language Models—from raw next-token pre-training through SFT, RLHF (PPO), LoRA, DPO, Knowledge Distillation, RL Fine-Tuning (RFT/RLOO), and Group Relative Policy Optimization (GRPO).

Built with a **hybrid architecture**:
- **From-scratch PyTorch implementations** of every core model component and training algorithm for maximum mathematical transparency (no black-box trainer wrappers hiding the math).
- **Real Hugging Face `datasets` integration** (`TinyStories`, `alpaca-cleaned`, `Anthropic/hh-rlhf`, `openai/gsm8k`) with automatic local caching and configurable dataset sizes.
- **Native Apple Silicon (Metal MPS), NVIDIA CUDA, and CPU support** via automatic hardware detection and precision handling.

---

## Live Usage Demo (All 7 Stages on Apple Silicon Metal MPS)

![LLM Training Handbook Live Demo](assets/demo.gif)

> Full HD recording: [`assets/demo.mp4`](assets/demo.mp4) | All-in-one starter notebook: [`notebooks/00_complete_lifecycle_quickstart.ipynb`](notebooks/00_complete_lifecycle_quickstart.ipynb)

---

## Architecture & Lifecycle Overview

```mermaid
flowchart LR
    subgraph Part1["Part I: Foundation & Classic Alignment"]
        PT["1. Pre-training\nNext-Token MLE"] --> SFT["2. SFT\nAssistant-Only Loss"]
        SFT --> RM["3A. Reward Model\nBradley-Terry"]
        RM --> PPO["3B. RLHF\nPPO-Clip + GAE"]
        SFT --> PPO
    end

    subgraph Part2["Part II: Modern Post-Training"]
        SFT --> PEFT["4. LoRA & DPO\nLow-Rank + Closed-Form"]
        SFT --> KD["5. Distillation\nFwd/Rev KL & SeqKD"]
        SFT --> RFT["6. RL Fine-Tuning\nRFT (STaR) & RLOO"]
        RFT --> GRPO["7. GRPO\nCritic-Free Group RL"]
    end
```

---

## Curriculum & Table of Contents

### Foundations
- **[00. Roadmap & Unified Mathematical Foundations](docs/00-roadmap-and-foundations.md)** — Forward vs. Reverse KL unifying MLE, RLHF, Distillation, and GRPO.

### Part I — Pre-training through SFT & RLHF
| # | Topic | Academic Monograph | Core Implementation | Runnable Script | Companion Notebook | Real Dataset |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Pre-training** (RMSNorm, RoPE, GQA, SwiGLU, Cosine AdamW) | [01-pretraining.md](docs/part1/01-pretraining.md) | [`model.py`](src/llm_handbook/model.py), [`pretrain.py`](src/llm_handbook/algorithms/pretrain.py) | [`01_pretrain.py`](scripts/01_pretrain.py) | [`01_pretraining.ipynb`](notebooks/01_pretraining.ipynb) | `roneneldan/TinyStories` |
| **2** | **Supervised Fine-Tuning (SFT)** (Assistant-only loss masking) | [02-supervised-fine-tuning.md](docs/part1/02-supervised-fine-tuning.md) | [`tokenizer.py`](src/llm_handbook/tokenizer.py), [`sft.py`](src/llm_handbook/algorithms/sft.py) | [`02_sft.py`](scripts/02_sft.py) | [`02_sft.ipynb`](notebooks/02_sft.ipynb) | `yahma/alpaca-cleaned` |
| **3** | **Reward Modeling & RLHF (PPO-Clip + GAE)** | [03-rlhf-and-reward-modeling.md](docs/part1/03-rlhf-and-reward-modeling.md) | [`rlhf.py`](src/llm_handbook/algorithms/rlhf.py) | [`03_rlhf_ppo.py`](scripts/03_rlhf_ppo.py) | [`03_rlhf_ppo.ipynb`](notebooks/03_rlhf_ppo.ipynb) | `Anthropic/hh-rlhf` |

### Part II — Post-Training (PEFT, Distillation, RL Fine-Tuning & GRPO)
| # | Topic | Academic Monograph | Core Implementation | Runnable Script | Companion Notebook | Real Dataset |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **4** | **Fine-Tuning: LoRA (PEFT) & DPO** | [04-post-training-finetuning.md](docs/part2/04-post-training-finetuning.md) | [`peft_lora.py`](src/llm_handbook/algorithms/peft_lora.py) | [`04_lora_and_dpo.py`](scripts/04_lora_and_dpo.py) | [`04_post_training_lora_dpo.ipynb`](notebooks/04_post_training_lora_dpo.ipynb) | `yahma/alpaca-cleaned` + `Anthropic/hh-rlhf` |
| **5** | **Knowledge Distillation** (Forward KL, Reverse KL / MiniLLM, JSD, SeqKD) | [05-knowledge-distillation.md](docs/part2/05-knowledge-distillation.md) | [`distillation.py`](src/llm_handbook/algorithms/distillation.py) | [`05_distillation.py`](scripts/05_distillation.py) | [`05_knowledge_distillation.ipynb`](notebooks/05_knowledge_distillation.ipynb) | `yahma/alpaca-cleaned` |
| **6** | **RL Fine-Tuning** (RLVR, RFT / STaR, REINFORCE & RLOO) | [06-rl-finetuning.md](docs/part2/06-rl-finetuning.md) | [`rl_finetuning.py`](src/llm_handbook/algorithms/rl_finetuning.py) | [`06_rl_finetuning.py`](scripts/06_rl_finetuning.py) | [`06_rl_finetuning.ipynb`](notebooks/06_rl_finetuning.ipynb) | `openai/gsm8k` |
| **7** | **GRPO** (Group Relative Policy Optimization + Schulman $k_3$ KL) | [07-grpo.md](docs/part2/07-grpo.md) | [`grpo.py`](src/llm_handbook/algorithms/grpo.py) | [`07_grpo.py`](scripts/07_grpo.py) | [`07_grpo.ipynb`](notebooks/07_grpo.ipynb) | `openai/gsm8k` |

---

## Quickstart

### 1. Installation (using `uv` or `pip`)

```bash
git clone https://github.com/gafergus/llm-training-handbook.git
cd llm-training-handbook

# Recommended: fast environment with uv
uv venv
source .venv/bin/activate
uv pip install -e ".[notebooks,dev]"

# Or with standard pip:
# python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[notebooks,dev]"
```

### 2. Run the Entire 7-Stage Pipeline End-to-End

Every stage automatically detects **CUDA → Apple Silicon MPS → CPU**, pulls real data from Hugging Face Hub (cached in `data_cache/`), and chains checkpoints from Pre-training through GRPO:

```bash
# Fast end-to-end smoke run (~1-2 minutes on Apple Silicon M-series or CUDA)
python scripts/run_all.py --preset micro --fast

# Larger local training run
python scripts/run_all.py --preset tiny
```

### 3. Run Individual Stages

```bash
# Part I
python scripts/01_pretrain.py --preset tiny --max-samples 500 --max-steps 80
python scripts/02_sft.py --init-from checkpoints/01_pretrained.pt --max-steps 60
python scripts/03_rlhf_ppo.py --init-from checkpoints/02_sft.pt --rm-steps 30 --ppo-updates 10

# Part II
python scripts/04_lora_and_dpo.py --init-from checkpoints/02_sft.pt --lora-rank 8 --dpo-steps 30
python scripts/05_distillation.py --teacher-from checkpoints/02_sft.pt --student-preset micro --divergence reverse_kl --run-seqkd
python scripts/06_rl_finetuning.py --init-from checkpoints/02_sft.pt --rft-steps 15 --rloo-updates 10
python scripts/07_grpo.py --init-from checkpoints/06_rl_finetuned.pt --group-size 4 --updates 10
```

### 4. Hardware & Scale Presets

| Preset | `d_model` | Layers | Heads (Q / KV) | Params (GPT-2 Vocab) | Recommended Hardware |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `micro` | 128 | 2 | 4 / 2 | ~6.8M | CPU / Instant smoke tests |
| `tiny` | 256 | 4 | 4 / 2 | ~15.8M | Apple Silicon (MPS) / Entry GPU |
| `small` | 512 | 6 | 8 / 4 | ~43.5M | Apple Silicon Pro/Max / Single CUDA GPU |
| `medium` | 768 | 12 | 12 / 4 | ~116M | NVIDIA A100 / H100 / 24GB+ CUDA GPU |

Override device or precision explicitly on any script:
```bash
python scripts/01_pretrain.py --device mps --dtype fp32     # Apple Silicon
python scripts/01_pretrain.py --device cuda --dtype bf16    # NVIDIA Ampere+
python scripts/01_pretrain.py --device cpu --dtype fp32     # CPU
```

### 5. Run the Test Suite

```bash
pytest -v
```

---

## License

MIT License — Copyright (c) 2026 Glen Ferguson.
