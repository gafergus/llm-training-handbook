# Chapter 7: Group Relative Policy Optimization (GRPO)

> **Code:** [`src/llm_handbook/algorithms/grpo.py`](../../src/llm_handbook/algorithms/grpo.py)  
> **Runnable Script:** [`scripts/07_grpo.py`](../../scripts/07_grpo.py) | **Notebook:** [`notebooks/07_grpo.ipynb`](../../notebooks/07_grpo.ipynb)

---

## 1. Motivation: Critic-Free Proximal Optimization at Reasoning Scale

Introduced in **DeepSeekMath** (Shao et al., 2024) and scaled to frontier reasoning in **DeepSeek-R1** (DeepSeek-AI, 2025), **Group Relative Policy Optimization (GRPO)** combines the best properties of PPO (clipped importance-sampling trust regions supporting multiple inner epochs per rollout batch) and RLOO (eliminating the learned Value/Critic network).

In standard PPO-RLHF, the Critic $V_\psi$ is as large as the Policy $\pi_\theta$, doubling GPU/unified memory requirements and introducing severe estimation noise when only a sparse terminal reward is available at the end of a long chain-of-thought. GRPO removes $V_\psi$ completely.

---

## 2. Mathematical Formulation of GRPO

For each prompt $q \sim P(Q)$, GRPO samples a **group** of $G$ completions $\{o_1, o_2, \dots, o_G\}$ from the old policy $\pi_{\theta_{\mathrm{old}}}(\cdot \mid q)$ and evaluates scalar rewards $\{r_1, r_2, \dots, r_G\}$ (e.g., from a verifiable math/code oracle or a reward model).

### 2.1 Group-Relative Advantage Normalization
Rather than subtracting a learned value function $V_\psi(s_t)$, GRPO standardizes rewards *within each prompt's group* (`compute_grpo_advantages` in `grpo.py`):

$$\hat{A}_i = \frac{r_i - \mathrm{mean}\bigl(\{r_1, \dots, r_G\}\bigr)}{\mathrm{std}\bigl(\{r_1, \dots, r_G\}\bigr) + \epsilon}.$$

Every token $t$ in completion $o_i$ receives advantage $\hat{A}_{i,t} = \hat{A}_i$:
- Completions scoring above the group mean receive positive advantage ($\hat{A}_i > 0$).
- Completions scoring below the group mean receive negative advantage ($\hat{A}_i < 0$).
- If all $G$ completions receive identical rewards (e.g., all wrong or all right), $\hat{A}_i = 0$, automatically skipping uninformative prompts.

### 2.2 Clipped Surrogate Objective
Let $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(o_{i,t} \mid q, o_{i,<t})}$ be the token-level importance sampling ratio. GRPO maximizes:

$$\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb{E}_{q \sim P(Q),\, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\mathrm{old}}}} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\!\Bigl( \rho_{i,t}(\theta)\hat{A}_i,\; \mathrm{clip}\bigl(\rho_{i,t}(\theta), 1-\epsilon, 1+\epsilon\bigr)\hat{A}_i \Bigr) - \beta \, \mathbb{D}_{\mathrm{KL}}^{k_3}\bigl(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\bigr) \right) \right].$$

### 2.3 Schulman's Unbiased $k_3$ KL Estimator
Unlike classic PPO—which adds $-\beta(\log \pi_\theta - \log \pi_{\mathrm{ref}})$ directly into the token reward—GRPO places the KL divergence **directly in the loss** using Schulman's (2020) $k_3$ estimator (`schulman_k3_kl` in `grpo.py`):

$$\mathbb{D}_{\mathrm{KL}}^{k_3}\bigl(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\bigr) = \frac{\pi_{\mathrm{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - \log \frac{\pi_{\mathrm{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - 1.$$

**Why $k_3$?**
1. **Guaranteed Non-Negative:** By $e^u - u - 1 \ge 0$ for all $u \in \mathbb{R}$, every single token estimate is $\ge 0$ (unlike the naive $\log \pi_\theta - \log \pi_{\mathrm{ref}}$, which can be negative on individual tokens).
2. **Provably Unbiased:** $\mathbb{E}_{o \sim \pi_\theta}\!\left[\frac{\pi_{\mathrm{ref}}(o)}{\pi_\theta(o)} - \log \frac{\pi_{\mathrm{ref}}(o)}{\pi_\theta(o)} - 1\right] = 1 + D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}}) - 1 = D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})$.
3. **Lower Variance:** Dramatically lower variance than naive Monte Carlo KL estimates, stabilizing long-horizon RL training.

---

## 3. Comparing Modern Alignment & Post-Training Algorithms

| Property | PPO-RLHF (Ch. 3) | DPO (Ch. 4) | RLOO (Ch. 6) | GRPO (Ch. 7) |
| :--- | :---: | :---: | :---: | :---: |
| **Online Sampling?** | Yes | No (offline pairs) | Yes | Yes |
| **Separate Critic Network?** | Yes ($2\times$ memory) | No | No | No |
| **Advantage Estimator** | Learned GAE($\lambda$) | Implicit reward margin | Leave-One-Out mean | Group z-score |
| **Multi-Epoch Clipping** | Yes ($\epsilon$-clip) | N/A | No (1 step / batch) | Yes ($\epsilon$-clip) |
| **KL Regularization** | In token reward | Implicit in loss | Explicit in loss | Schulman $k_3$ in loss |
| **Best Suited For** | Dense/general RM | Fast offline preferences | Simple critic-free RL | Reasoning & RLVR at scale |

### Note on Recent Variants (Dr. GRPO & DAPO)
Recent follow-up work (Liu et al., 2025, *Dr. GRPO*; Yu et al., 2025, *DAPO*) noted that dividing by $|o_i|$ and by $\mathrm{std}(r)$ can introduce subtle response-length bias (encouraging overly long incorrect traces) and difficulty-level weighting bias. Removing the std-normalization or normalizing by a fixed max token budget are straightforward one-line ablations inside `grpo_loss` in `src/llm_handbook/algorithms/grpo.py`.

---

## 4. Worked Input → Output Example (GRPO Group Update & $k_3$ KL)

**Input Prompt ($q$, Ground-Truth Answer $y^* = 52$):**
```text
### Instruction:
Compute (14 + 6) * 3 - 8 step by step. Put your final answer after ####.

### Response:
```

**Group Rollouts ($G = 4$ sampled from $\pi_{\theta_{\mathrm{old}}}(\cdot \mid q)$) & Group-Relative Advantages:**  
Verifier assigns `1.0` for correct answer + valid `####` format, `0.1` for wrong answer with valid format, and `0.0` for wrong answer + broken format.

- Group Mean: $\mu = \frac{1.0 + 0.1 + 1.0 + 0.0}{4} = 0.525$
- Group Std: $\sigma = \sqrt{\frac{0.475^2 + (-0.425)^2 + 0.475^2 + (-0.525)^2}{4}} = 0.4763$

| Completion $i$ | Generated Reasoning Trace $o_i$ | Reward $r_i$ | Group Advantage $\hat{A}_i = \frac{r_i - \mu}{\sigma}$ | Update Direction |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `"14 + 6 = 20. 20 * 3 = 60. 60 - 8 = 52. #### 52"` | `1.0` | **`+0.997`** | Strongly reinforce |
| 2 | `"14 + 6 = 20. 20 * 3 = 60. 60 + 8 = 68. #### 68"` | `0.1` | **`-0.892`** | Suppress sign error |
| 3 | `"First 14 + 6 = 20, times 3 is 60, minus 8 is 52. #### 52"` | `1.0` | **`+0.997`** | Strongly reinforce |
| 4 | `"The answer is around 54"` *(missing `####`)* | `0.0` | **`-1.102`** | Strongly suppress |

**Token-Level Clipping & Schulman $k_3$ KL Check (on a token where $\rho_{1,t} = 1.15$, $\frac{\pi_{\mathrm{ref}}}{\pi_\theta} = 0.80$, $\epsilon = 0.2$, $\beta = 0.04$):**
1. **Clipped Surrogate:** $\min(1.15 \times 0.997,\; \mathrm{clip}(1.15, 0.8, 1.2) \times 0.997) = 1.1466$.
2. **Schulman $k_3$ KL Penalty:** $\mathbb{D}_{\mathrm{KL}}^{k_3} = 0.80 - \ln(0.80) - 1 = 0.80 - (-0.2231) - 1 = \mathbf{+0.0231} \ge 0$.
3. **Token Objective Contribution:** $1.1466 - 0.04 \times 0.0231 = +1.1457$.

**Output (Before vs. After GRPO):**
- **Before GRPO:** Frequently skips intermediate arithmetic steps or drops the `####` delimiter (`pass@1` lower, noisy formatting).
- **After GRPO (`07_grpo.pt`):** Consistently emits structured step-by-step arithmetic terminating in `#### 52` while staying close to $\pi_{\mathrm{ref}}$ via non-negative $k_3$ KL regularization.

---

## 5. Running Stage 7

```bash
python scripts/07_grpo.py \
    --init-from checkpoints/06_rl_finetuned.pt \
    --dataset openai/gsm8k \
    --max-samples 60 \
    --group-size 4 \
    --updates 10 \
    --beta 0.04
```

---

## References
1. Schulman, J. (2020). *Approximating KL Divergence*. http://joschu.net/blog/kl-approx.html
2. Shao, Z., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300.
3. DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. arXiv:2501.12948.
4. Liu, Z., et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)*. arXiv:2503.20783.
