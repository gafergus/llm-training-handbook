# Chapter 6: RL Fine-Tuning — Verifiable Rewards, RFT (STaR), REINFORCE & RLOO

> **Code:** [`src/llm_handbook/algorithms/rl_finetuning.py`](../../src/llm_handbook/algorithms/rl_finetuning.py)  
> **Runnable Script:** [`scripts/06_rl_finetuning.py`](../../scripts/06_rl_finetuning.py) | **Notebook:** [`notebooks/06_rl_finetuning.ipynb`](../../notebooks/06_rl_finetuning.ipynb)

---

## 1. The Shift to Reinforcement Learning with Verifiable Rewards (RLVR)

Classic RLHF relies on a learned neural reward model $r_\phi(x, y)$ that is susceptible to reward hacking. In domains with **programmatically verifiable correctness**—mathematics (GSM8K, MATH), unit-tested code generation, formal proofs, and structured tool use—we can replace $r_\phi$ with a deterministic verifier $R(x, y) \in [0, 1]$ (`math_verifiable_reward` in `rl_finetuning.py`):

$$R(x, y) = \mathbb{1}\bigl[\mathrm{parse}(y) = y^*\bigr] + \lambda_{\mathrm{fmt}} \cdot \mathrm{format\_valid}(y).$$

Because $R(x, y)$ is ground-truth exact, policies can be trained with far longer RL horizons without collapsing into reward-model exploits.

---

## 2. Rejection Sampling Fine-Tuning (RFT / STaR)

The simplest RL fine-tuning algorithm requires no policy-gradient estimator at all:

1. For each prompt $x \in \mathcal{D}$, sample $K$ candidate reasoning traces $\{y^{(1)}, \dots, y^{(K)}\} \sim \pi_\theta(\cdot \mid x)$.
2. Evaluate the verifier $R(x, y^{(k)})$ and **reject** incorrect trajectories, keeping only $\mathcal{D}^+ = \{(x, y^{(k)}) : R(x, y^{(k)}) \ge \tau\}$.
3. Update $\theta$ by standard SFT (maximum likelihood) on $\mathcal{D}^+$.

In **STaR** (*Self-Taught Reasoner*; Zelikman et al., 2022), when all $K$ rollouts fail on a difficult prompt, the model can be conditioned on the ground-truth answer ("rationalization") to bootstrap a valid chain-of-thought.

### Theoretical Interpretation
RFT is an **Expectation-Maximization (EM)** / reward-weighted regression procedure: it only learns from *positive* trajectories ($R = 1$), never explicitly pushing down the probability of *incorrect* trajectories ($R = 0$). Online policy-gradient methods (RLOO and GRPO) exploit both positive and negative signals.

---

## 3. REINFORCE & Leave-One-Out Baseline (RLOO)

By the Policy Gradient Theorem (Williams, 1992), the gradient of expected reward $J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}[R(x, y)]$ is:

$$\nabla_\theta J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} \Bigl[ \bigl(R(x, y) - b(x)\bigr) \, \nabla_\theta \log \pi_\theta(y \mid x) \Bigr],$$

where any baseline $b(x)$ independent of the sampled action $y$ leaves the gradient **unbiased** ($\mathbb{E}[b(x)\nabla_\theta \log \pi_\theta(y \mid x)] = 0$) while dramatically reducing variance.

### 3.1 Why RLOO Beats a Learned Critic for LLMs
Ahmadian et al. (2024, *Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs*) showed that because LLM generation is a **bandit-like terminal-reward** problem starting from a strong pre-trained policy, a heavy learned Critic network $V_\psi$ (as in PPO) is often unnecessary.

Instead, **REINFORCE Leave-One-Out (RLOO)** (Kool et al., 2019) samples $K \ge 2$ independent rollouts $\{y_1, \dots, y_K\} \sim \pi_\theta(\cdot \mid x)$ and computes an exact, unbiased baseline for each sample $i$ from the *other* $K - 1$ samples (`compute_rloo_advantages`):

$$b_i = \frac{1}{K - 1} \sum_{j \ne i} R(x, y_j), \qquad A_i^{\mathrm{RLOO}} = R(x, y_i) - b_i.$$

Notice that because $y_1, \dots, y_K$ are conditionally independent given $x$, $b_i$ is strictly independent of $y_i$, making the RLOO gradient estimator **provably unbiased** with zero critic parameters!

**Exact Unbiasedness Proof:**
Because $y_i$ and $\{y_j\}_{j \ne i}$ are drawn independently from $\pi_\theta(\cdot \mid x)$, the baseline $b_i = \frac{1}{K-1}\sum_{j \ne i} R(x, y_j)$ factors out of the expectation over $y_i$:

$$\mathbb{E}_{y_1, \dots, y_K}\bigl[b_i \, \nabla_\theta \log \pi_\theta(y_i \mid x)\bigr] = \mathbb{E}[b_i] \cdot \underbrace{\mathbb{E}_{y_i \sim \pi_\theta}\bigl[\nabla_\theta \log \pi_\theta(y_i \mid x)\bigr]}_{\sum_y \pi_\theta(y) \frac{\nabla \pi_\theta(y)}{\pi_\theta(y)} = \nabla_\theta \sum_y \pi_\theta(y) = \nabla_\theta(1) = 0} = 0.$$

Contrast this with a naive batch mean $\bar{R} = \frac{1}{K}\sum_{j=1}^K R_j$: because $\bar{R}$ includes $R_i$, subtracting it shrinks the advantage by $(K-1)/K$. RLOO's exact leave-one-out subtraction avoids that shrinkage completely.

With KL regularization to $\pi_{\mathrm{ref}}$, the RLOO loss is:

$$\mathcal{L}_{\mathrm{RLOO}}(\theta) = -\frac{1}{K} \sum_{i=1}^K \mathrm{sg}\bigl(A_i^{\mathrm{RLOO}}\bigr) \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \log \pi_\theta(y_{i,t} \mid x, y_{i,<t}) + \beta \, D_{\mathrm{KL}}\bigl(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\bigr).$$

### 3.2 Step-by-Step RFT + RLOO Algorithm (`rl_finetuning.py`)
```text
Phase A — RFT / STaR Warm-Start:
1. Sample K rollouts per prompt x from pi_theta; score each with deterministic verifier R(x, y).
2. Keep only verified traces D+ = {(x, y) : R(x, y) >= threshold}.
3. Run masked SFT on D+ to raise pass@1 before online RL.

Phase B — Online RLOO:
1. Freeze pi_ref <- pi_theta (post-RFT).
2. For update = 1 .. total_updates:
   a. For each prompt x, sample K >= 2 independent completions {y_1, ..., y_K} ~ pi_theta(. | x).
   b. Score each rollout with verifier -> rewards R_1, ..., R_K.
   c. Compute leave-one-out baselines b_i = (sum_j R_j - R_i) / (K - 1) and advantages A_i = R_i - b_i.
      (If all R_i are identical, A_i = 0 -> zero gradient, automatically skipping trivial/impossible prompts.)
   d. Compute length-normalized response log-probs and KL penalty against pi_ref.
   e. Backprop L_RLOO (1 optimizer step per rollout batch — strictly on-policy!).
```

### 3.3 Failure Modes in Verifiable RL Fine-Tuning
- **Zero-Signal / Cold-Start Sparsity:** If a base model has `pass@K = 0%` on hard math prompts, every rollout gets $R = 0$ and $A_i = 0$ (zero learning signal). **Fix:** Warm-start with RFT / STaR or curriculum-order prompts from easy to hard.
- **Format vs. Outcome Reward Hacking:** If format reward $\lambda_{\mathrm{fmt}}$ is too large (e.g., `0.5`), the model can stop trying to solve the math and just emit `#### 0` quickly. **Fix:** Keep $\lambda_{\mathrm{fmt}} \le 0.1$ so solving the problem is always $10\times$ more rewarding than mere formatting.
- **Single-Step Efficiency Limit:** Because RLOO has no importance-sampling clipping, each expensive rollout batch can only be used for **1** gradient step. GRPO (Chapter 7) adds PPO-style clipping so each rollout group supports multiple inner epochs.

---

## 4. Worked Input → Output Example (RFT vs. RLOO on GSM8K)

### 4.1 Raw Input (GSM8K Problem Record & $K = 4$ Raw Policy Rollouts)
**Raw dataset record (`openai/gsm8k`):**
```json
{
  "question": "A store has 12 apples. It sells 5 and receives a shipment of 8. How many apples does it have now?",
  "answer": "12 - 5 = 7. 7 + 8 = 15. #### 15",
  "gold_number": "15"
}
```

**Raw formatted prompt & $K = 4$ sampled rollouts from $\pi_\theta(\cdot \mid x)$:**
```python
rollouts = [
    "12 - 5 = 7, then 7 + 8 = 15. #### 15<|endoftext|>",                   # y_1
    "12 + 5 + 8 = 25. #### 25<|endoftext|>",                               # y_2
    "Remaining: 12 - 5 = 7. After shipment: 7 + 8 = 15. #### 15<|endoftext|>",  # y_3
    "12 - 8 = 4, plus 5 = 9. #### 9<|endoftext|>",                         # y_4
]
rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])  # exact output of math_verifiable_reward()
```

### 4.2 Plugging in the Numbers (RFT Filter vs. RLOO Leave-One-Out Baseline)

| Rollout $i$ | Parsed Answer | Verifier $R(x, y_i)$ | Kept by RFT? | RLOO Baseline $b_i = \frac{1}{K-1}\sum_{j \ne i} R_j$ | RLOO Advantage $A_i^{\mathrm{RLOO}} = R_i - b_i$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `y_1` | `15` | **`1.0`** | **Yes** | `(0 + 1 + 0) / 3 = 0.333` | **`+0.667`** *(reinforce)* |
| `y_2` | `25` | **`0.0`** | No (dropped) | `(1 + 1 + 0) / 3 = 0.667` | **`-0.667`** *(suppress)* |
| `y_3` | `15` | **`1.0`** | **Yes** | `(1 + 0 + 0) / 3 = 0.333` | **`+0.667`** *(reinforce)* |
| `y_4` | `9` | **`0.0`** | No (dropped) | `(1 + 0 + 1) / 3 = 0.667` | **`-0.667`** *(suppress)* |

### 4.3 Raw Output (RFT Dataset, RLOO Tensor Return & CLI Log)
**Raw RFT output (filtered positive-only SFT batch):**
```python
rft_accepted_batch = [rollouts[0], rollouts[2]]  # 2 of 4 kept; y_2 and y_4 produce ZERO gradient
```

**Raw RLOO output (`compute_rloo_advantages(rewards)` + CLI log):**
```python
advantages = tensor([+0.6667, -0.6667, +0.6667, -0.6667])  # exact unbiased advantages, 0 critic params
```
```text
[RFT ] step 15/15 | accepted=28/60 (46.7%) | sft_loss=0.9412
[RLOO] update 10/10 | mean_reward=0.625 | mean_kl=0.028 | rloo_loss=-0.0418
```
```text
RAW OUTPUT (After RFT + RLOO — 06_rl_finetuned.pt):
"12 - 5 = 7 apples left, then 7 + 8 = 15 apples total. #### 15<|endoftext|>"
```

---

## 5. Running Stage 6

```bash
python scripts/06_rl_finetuning.py \
    --init-from checkpoints/02_sft.pt \
    --dataset openai/gsm8k \
    --max-samples 60 \
    --rft-steps 15 \
    --rloo-updates 10 \
    --k-samples 4
```

---

## References
1. Williams, R. J. (1992). *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*. Machine Learning.
2. Kool, W., van Hoof, H., & Welling, M. (2019). *Buy 4 REINFORCE Samples, Get a Baseline for Free!* ICLR DeepRLShift Workshop.
3. Zelikman, E., et al. (2022). *STaR: Bootstrapping Reasoning With Reasoning*. NeurIPS.
4. Yuan, Z., et al. (2023). *Scaling Relationship on Learning Mathematical Reasoning with Large Language Models (RFT)*. arXiv:2308.01825.
5. Ahmadian, A., et al. (2024). *Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs*. ACL.
