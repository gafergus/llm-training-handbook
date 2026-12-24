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

## 0. Intuitive Story: One Book Through All 7 Stages

To see **where the data comes from** and **how each stage actually helps**, follow a single source book—*The Trail Safety & Mountain Weather Handbook*—from raw text to a phone-ready reasoning assistant:

| Stage | Where the Data Comes From | What a Raw Training Example Looks Like | How It Helps the Model |
| :--- | :--- | :--- | :--- |
| **1. Pre-training** | **The raw book itself** (plain chapters, manuals, Wikipedia, web text — no labels). | `"Chapter 4: Lightning strikes tall isolated trees first. When thunder follows lightning by 5 seconds, the storm is roughly 1 mile away. Temperature drops 3.5°F per 1,000 ft of elevation gain."` | Teaches **world facts & language patterns**. The model now knows the 5-second rule, *but* if you ask it a question it just keeps writing textbook prose instead of answering you. |
| **2. SFT** | **One section of the book turned into Q&A pairs** by human writers. | **Prompt:** `"I counted 15 seconds between lightning and thunder. How far is the storm?"`<br>**Target:** `"Divide 15 by 5: the storm is ~3 miles away. Move to indoor shelter now."` | Teaches **instruction following** (via `-100` prompt masking). The model stops rambling like a textbook and directly answers the hiker using facts learned in Stage 1. |
| **3. RLHF (RM + PPO)** | **Human annotators ranking pairs** of model answers (`Chosen > Rejected`). | **Chosen:** `"Move away from tall isolated trees and enter a sturdy building."`<br>**Rejected:** `"Stand under the tallest pine tree to stay dry from the rain."` | Teaches **safety, judgment, and tone**. Both answers are grammatical English, so SFT struggles; RLHF teaches *which* answer is safe and helpful. |
| **4. LoRA & DPO** | **500 park-specific preference pairs** from a local ranger team (e.g., Yosemite bear-box rules). | **Prompt:** `"Where do I store food overnight?"`<br>**Chosen:** `"Use a certified metal bear locker."` vs. **Rejected:** `"Hang it in your tent."` | **Fast, cheap specialization.** LoRA trains only **0.39%** of weights (fits on 1 GPU) and DPO learns directly from pairs without training a separate Reward Model. |
| **5. Distillation** | **The big 70B Teacher's soft logits & answers** on 10,000 trail questions. | Teacher assigns `0.75` to `"shelter"`, `0.01` to `"tree"`. Student puts `0.25` on `"tree"` → Reverse KL crushes that hallucination. | **Runs offline on a hiker's phone.** Compresses the 70B cloud Teacher into a fast 0.5B–1B Student without losing safety. |
| **6. RFT & RLOO** | **Trail math problems with a Python verifier** (no human labeler needed). | `"Start at 4,200 ft (68°F), climb 2,000 ft. Temp drops 3.5°F per 1,000 ft. Summit temp?"` → Verifier checks `#### 61.0`. | **Learns from verifiable trial-and-error.** RFT trains on winning attempts; RLOO uses leave-one-out baselines to reinforce wins *and* suppress arithmetic mistakes. |
| **7. GRPO** | **Hard multi-step navigation/weather problems** scored in groups of $G = 4$ rollouts. | Sample 4 full step-by-step traces (`o₁..o₄`), grade each with Python, rank them *against each other* inside the group. | **Frontier reasoning at half the memory.** Drops PPO's massive Critic network while keeping multi-epoch clipping and non-negative Schulman $k_3$ KL stability. |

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
