# Roadmap & Mathematical Foundations of the Modern LLM Lifecycle

Modern Large Language Models (LLMs) are not produced by a single optimization objective. Instead, they emerge from a **multi-stage distributional transformation** that progressively refines a raw statistical model of web text into a helpful, calibrated, reasoning-capable assistant.

```mermaid
flowchart LR
    subgraph Part1["Part I: Foundation & Classic Alignment"]
        PT["1. Pre-training\nNext-Token MLE\nP(x_t | x_<t)"]
        SFT["2. Supervised Fine-Tuning\nAssistant-Only NLL\npi_SFT(y | x)"]
        RM["3A. Reward Modeling\nBradley-Terry MLE\nr_phi(x, y)"]
        PPO["3B. RLHF (PPO-Clip)\nKL-Regularized RL\nActor + Critic + Ref"]
        PT --> SFT --> RM --> PPO
        SFT --> PPO
    end

    subgraph Part2["Part II: Modern Post-Training"]
        PEFT["4. PEFT (LoRA) & DPO\nLow-Rank Adaptation\nClosed-Form Preferences"]
        KD["5. Knowledge Distillation\nForward/Reverse KL\n& SeqKD"]
        RFT["6. RL Fine-Tuning\nRejection Sampling (STaR)\nREINFORCE & RLOO"]
        GRPO["7. GRPO\nCritic-Free Group\nRelative Optimization"]
        SFT --> PEFT
        SFT --> KD
        SFT --> RFT --> GRPO
    end
```

---

## 1. A Unified Distributional Perspective

Let $\mathcal{V}$ denote a finite vocabulary of subword tokens (e.g., $|\mathcal{V}| = 50{,}257$ for GPT-2 BPE) and let $\pi_\theta(y \mid x)$ denote an autoregressive policy parameterized by a decoder-only Transformer with weights $\theta \in \mathbb{R}^N$:

$$\pi_\theta(y \mid x) = \prod_{t=1}^{|y|} \pi_\theta(y_t \mid x, y_{<t}).$$

Every stage of the LLM lifecycle optimizes a distinct functional of $\pi_\theta$:

| Stage | Primary Objective | Supervision Signal | Reference Policy Needed? | Learned Critic? |
| :--- | :--- | :--- | :---: | :---: |
| **1. Pre-training** | Unconditional/causal MLE $-\mathbb{E}[\log \pi_\theta(x)]$ | Raw text corpora | No | No |
| **2. SFT** | Conditional MLE $-\mathbb{E}[\log \pi_\theta(y \mid x)]$ | Curated $(x, y)$ pairs | No | No |
| **3. RLHF (PPO)** | $\max_\theta \mathbb{E}[r_\phi(x, y)] - \beta D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})$ | Human preference pairs $(y_w \succ y_l)$ | Yes | Yes |
| **4. LoRA & DPO** | Low-rank subspace FT / Direct preference NLL | $(x, y)$ or $(x, y_w, y_l)$ | Yes (DPO) | No |
| **5. Distillation** | $\min_\theta \alpha \mathcal{L}_{\mathrm{CE}} + (1-\alpha) T^2 D(\pi_T \| \pi_S)$ | Teacher logits / rollouts | Teacher $\pi_T$ | No |
| **6. RFT / RLOO** | Filtered MLE / Leave-One-Out policy gradient | Verifiable rewards $R(x, y) \in \{0, 1\}$ | Optional | No |
| **7. GRPO** | Group-normalized clipped surrogate + unbiased KL | Verifiable rewards over $G$ rollouts | Yes | No |

---

## 2. Information-Theoretic Connections

All seven stages can be understood through **cross-entropy** and **Kullback–Leibler (KL) divergence**:

1. **Forward KL (Mode-Covering):** Minimizing $D_{\mathrm{KL}}(p_{\mathrm{data}} \| \pi_\theta) = \mathbb{E}_{x \sim p_{\mathrm{data}}}[\log p_{\mathrm{data}}(x) - \log \pi_\theta(x)]$ is equivalent to Maximum Likelihood Estimation (Pre-training, SFT, Forward-KL Distillation). Because $\log \pi_\theta(x) \to -\infty$ whenever $\pi_\theta(x) \to 0$ on support of $p_{\mathrm{data}}$, the model is forced to cover all modes of the data distribution—even at the cost of spreading probability mass thinly.
2. **Reverse KL (Mode-Seeking):** Minimizing $D_{\mathrm{KL}}(\pi_\theta \| p_{\mathrm{target}}) = \mathbb{E}_{y \sim \pi_\theta}[\log \pi_\theta(y) - \log p_{\mathrm{target}}(y)]$ is mathematically equivalent to **KL-regularized Reinforcement Learning** when $p_{\mathrm{target}}(y \mid x) \propto \pi_{\mathrm{ref}}(y \mid x) \exp(r(x, y)/\beta)$. Reverse KL allows $\pi_\theta$ to concentrate probability mass sharply on high-reward modes, which is why RLHF, RLOO, Reverse-KL Distillation, and GRPO produce decisive, high-precision outputs rather than hedged averages.

---

## 3. Hardware & Precision Portability (Apple Silicon, CUDA, CPU)

Every algorithm in this handbook is implemented in pure PyTorch (`src/llm_handbook/`) with automatic backend detection (`src/llm_handbook/device.py`):

- **Apple Silicon (Metal MPS):** Automatically selected via `torch.backends.mps.is_available()`. Rotary embeddings are computed with pure real-valued rotations (`rotate_half`) rather than complex tensors, avoiding MPS complex-op fallbacks. Default precision is `float32` on MPS to guarantee numerical stability in RL log-ratio and KL estimators.
- **NVIDIA CUDA:** Automatically selects `bfloat16` autocast on Ampere+ GPUs (or `float16` + `GradScaler` on older GPUs) with `pin_memory=True`.
- **CPU:** Full compatibility for deterministic unit tests and lightweight educational runs.
