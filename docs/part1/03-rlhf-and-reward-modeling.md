# Chapter 3: Reward Modeling & RLHF with PPO-Clip

> **Code:** [`src/llm_handbook/algorithms/rlhf.py`](../../src/llm_handbook/algorithms/rlhf.py), [`src/llm_handbook/model.py`](../../src/llm_handbook/model.py)  
> **Runnable Script:** [`scripts/03_rlhf_ppo.py`](../../scripts/03_rlhf_ppo.py) | **Notebook:** [`notebooks/03_rlhf_ppo.ipynb`](../../notebooks/03_rlhf_ppo.ipynb)

---

## 1. Why Reinforcement Learning After SFT?

Supervised fine-tuning suffers from two structural limitations:
1. **Token-level vs. Sequence-level Credit:** Cross-entropy penalizes every token equally, regardless of whether an error is a harmless synonym or a catastrophic factual/safety mistake.
2. **Offline Imitation Ceiling:** SFT cannot easily surpass the quality of its demonstrations or learn from *negative* examples ("what not to say").

**Reinforcement Learning from Human Feedback (RLHF)** (Christiano et al., 2017; Stiennon et al., 2020; Ouyang et al., 2022) resolves both issues in two stages: (A) learning a scalar Reward Model from pairwise human preferences, and (B) optimizing the SFT policy online with Proximal Policy Optimization (PPO) under a KL divergence constraint.

---

## 2. Stage 3A: Bradley–Terry Reward Modeling

Human annotators are far more reliable at *comparing* two completions $(y_w, y_l)$ for a prompt $x$ than at assigning absolute scalar scores. Under the **Bradley–Terry model**, the probability that completion $y_w$ is preferred over $y_l$ is modeled via a latent scalar reward $r_\phi(x, y) \in \mathbb{R}$:

$$P_\phi(y_w \succ y_l \mid x) = \sigma\!\bigl(r_\phi(x, y_w) - r_\phi(x, y_l)\bigr) = \frac{1}{1 + \exp\bigl(-(r_\phi(x, y_w) - r_\phi(x, y_l))\bigr)}.$$

Maximizing the log-likelihood over preference dataset $\mathcal{D}_{\mathrm{pref}} = \{(x^{(i)}, y_w^{(i)}, y_l^{(i)})\}$ yields the pairwise ranking loss (`bradley_terry_loss` in `rlhf.py`):

$$\mathcal{L}_{\mathrm{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}_{\mathrm{pref}}} \Bigl[ \log \sigma\!\bigl(r_\phi(x, y_w) - r_\phi(x, y_l) - m\bigr) \Bigr],$$

where $m \ge 0$ is an optional margin. Architecturally (`RewardModel` in `model.py`), $r_\phi$ is initialized from the SFT backbone with the LM head replaced by a linear projection $w \in \mathbb{R}^{d_{\mathrm{model}}}$ evaluated at the final non-padding token's hidden state.

---

## 3. Stage 3B: KL-Regularized RL Objective & PPO-Clip

We initialize the policy $\pi_\theta$ from $\pi_{\mathrm{SFT}}$, keep a frozen copy $\pi_{\mathrm{ref}} = \pi_{\mathrm{SFT}}$, and maximize the KL-regularized expected reward:

$$J(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \Bigl[ r_\phi(x, y) \Bigr] - \beta \, \mathbb{E}_{x \sim \mathcal{D}} \Bigl[ D_{\mathrm{KL}}\bigl(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\mathrm{ref}}(\cdot \mid x)\bigr) \Bigr].$$

### 3.1 Token-Level MDP Formulation
Autoregressive generation is a finite-horizon Markov Decision Process (MDP):
- **State:** $s_t = (x, y_{<t})$.
- **Action:** $a_t = y_t \in \mathcal{V}$.
- **Deterministic Transition:** $s_{t+1} = (x, y_{\le t})$.
- **Shaped Token Reward:** The KL penalty is applied at every generated token, while the scalar reward model score is added at the terminal token $T$:

$$R_t = -\beta \bigl( \log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_{\mathrm{ref}}(y_t \mid x, y_{<t}) \bigr) + \mathbb{1}[t = T] \, r_\phi(x, y).$$

### 3.2 Generalized Advantage Estimation (GAE)
To reduce policy gradient variance, PPO trains a token-level **Critic** $V_\psi(s_t)$ (`ActorCriticModel.value_head`). Defining the one-step TD residual $\delta_t = R_t + \gamma V_\psi(s_{t+1}) - V_\psi(s_t)$, **GAE($\lambda$)** (Schulman et al., 2016) exponentially weights multi-step TD errors (`compute_gae` in `rlhf.py`):

$$\hat{A}_t^{\mathrm{GAE}(\gamma, \lambda)} = \sum_{l=0}^{T-t} (\gamma \lambda)^l \delta_{t+l}, \qquad \hat{R}_t = \hat{A}_t + V_\psi(s_t).$$

### 3.3 PPO-Clip Surrogate Loss
Let $\rho_t(\theta) = \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\theta_{\mathrm{old}}}(y_t \mid s_t)}$ be the importance sampling ratio. PPO-Clip (Schulman et al., 2017) prevents destructively large policy updates by clipping $\rho_t$ to $[1-\epsilon, 1+\epsilon]$:

$$\mathcal{L}_{\mathrm{CLIP}}(\theta) = -\mathbb{E}_t \left[ \min\!\Bigl( \rho_t(\theta)\hat{A}_t,\; \mathrm{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t \Bigr) \right].$$

The joint Actor–Critic loss combines policy, value, and entropy terms:

$$\mathcal{L}_{\mathrm{PPO}}(\theta, \psi) = \mathcal{L}_{\mathrm{CLIP}}(\theta) + c_v \cdot \frac{1}{2}\mathbb{E}_t\bigl[(V_\psi(s_t) - \hat{R}_t)^2\bigr] - c_e \cdot \mathbb{E}_t\bigl[\mathcal{H}(\pi_\theta(\cdot \mid s_t))\bigr].$$

---

## 4. The Four-Model Architecture, Algorithm & Reward Hacking

### 4.1 Why Classic RLHF Needs Four Models in Memory
Understanding the memory footprint explains why PPO-RLHF is complex—and why DPO (Ch. 4), RLOO (Ch. 6), and GRPO (Ch. 7) were invented:

| Model | Initialized From | Trainable? | Role During Each PPO Update |
| :--- | :--- | :---: | :--- |
| **1. Policy / Actor ($\pi_\theta$)** | $\pi_{\mathrm{SFT}}$ | **Yes** | Generates rollouts $y \sim \pi_{\theta_{\mathrm{old}}}(\cdot \mid x)$ and receives clipped policy gradients |
| **2. Critic / Value ($V_\psi$)** | $\pi_{\mathrm{SFT}}$ or $r_\phi$ | **Yes** | Predicts expected future return $V_\psi(s_t)$ at every token $t$ to compute GAE advantages $\hat{A}_t$ |
| **3. Reference Policy ($\pi_{\mathrm{ref}}$)** | $\pi_{\mathrm{SFT}}$ | Frozen | Provides baseline log-probs $\log \pi_{\mathrm{ref}}(y_t \mid s_t)$ for the per-token KL penalty |
| **4. Reward Model ($r_\phi$)** | Trained in Stage 3A | Frozen | Scores the completed response $r_\phi(x, y)$ once at the terminal token $T$ |

### 4.2 End-to-End PPO-RLHF Loop (`train_ppo_rlhf` in `rlhf.py`)
```text
Algorithm: Online PPO-Clip RLHF
1. Freeze pi_ref <- pi_sft and r_phi (from Stage 3A).
2. Initialize Actor pi_theta <- pi_sft and Critic V_psi (value head on backbone).
3. For update = 1 .. total_updates:
   a. ROLLOUT (no_grad):
      - Sample prompt batch {x_i} and generate completions y_i ~ pi_theta_old(. | x_i).
      - Record old log-probs log_pi_old(y_{i,t}), ref log-probs log_pi_ref(y_{i,t}),
        critic values V_old(s_{i,t}), and terminal reward r_phi(x_i, y_i).
   b. REWARD SHAPING & GAE:
      - At each token t: R_t = -beta * (log_pi_old - log_pi_ref) + (r_phi if t == T else 0).
      - Backward pass from t = T down to 1:
          delta_t = R_t + gamma * V_{t+1} - V_t
          A_t     = delta_t + (gamma * lambda) * A_{t+1}
      - Whitening: normalize A_t across the rollout batch to mean 0, std 1.
      - Value target: R_hat_t = A_t + V_old(s_t).
   c. INNER PPO EPOCHS (e.g., 2-4 epochs over the same rollout batch):
      - Recompute current log_pi_theta(y_t) and V_psi(s_t).
      - Importance ratio: rho_t = exp(log_pi_theta - log_pi_old).
      - Clipped actor loss: L_clip = -mean(min(rho_t * A_t, clip(rho_t, 1-eps, 1+eps) * A_t)).
      - Critic MSE loss:    L_val  = 0.5 * mean((V_psi(s_t) - R_hat_t)^2).
      - Step optimizer on L_clip + c_v * L_val - c_e * entropy.
```

### 4.3 Intuition: What GAE($\lambda$) and Advantage Whitening Actually Do
- **Why $\gamma = 1.0,\; \lambda = 0.95$:** Because the reward $r_\phi(x, y)$ only arrives at the final token $T$, setting $\gamma = 1.0$ ensures early tokens don't get exponentially discounted away. $\lambda \in [0.9, 0.95]$ smoothly blends low-variance 1-step TD estimates ($\lambda = 0$) with unbiased Monte Carlo returns ($\lambda = 1$).
- **Why Advantage Whitening Matters:** Without normalizing $\hat{A}_t$ to zero mean and unit variance, a Reward Model whose outputs happen to sit around $+5.0$ would give *every* token a positive advantage, reinforcing mediocre responses just as strongly as great ones.
- **Why Clipping Allows Multiple Epochs:** In vanilla REINFORCE, you can only take **1** gradient step per rollout batch before $\pi_\theta$ drifts off-policy. The importance ratio $\rho_t = \pi_\theta / \pi_{\theta_{\mathrm{old}}}$ plus clipping to $[1-\epsilon, 1+\epsilon]$ lets PPO safely reuse expensive rollouts for 2–4 gradient steps.

### 4.4 Reward Hacking & Goodhart's Law
Because $r_\phi$ is an imperfect proxy trained on finite human labels, unconstrained optimization ($\beta \to 0$) causes **reward overoptimization**: proxy reward $r_\phi$ increases monotonically while true gold reward rises and then collapses (Gao et al., 2023, modeled empirically as $R_{\mathrm{gold}}(d) = d(\alpha - \beta \log d)$ where $d = \sqrt{D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})}$). Common real-world reward hacks include **sycophancy** (agreeing with user misconceptions), **verbosity inflation** (longer answers score higher on naive RMs), and **formatting exploits** (excessive markdown bullets).

Practitioners mitigate reward hacking via:
1. Tuning the KL penalty $\beta$ (typically `0.02–0.10`, or adaptive KL targeting a fixed $\mathrm{KL}_{\mathrm{target}}$).
2. Ensembling multiple reward models or adding explicit length-normalization penalties.
3. Moving to **verifiable rewards** (RLVR / GRPO, Chapters 6–7) wherever objective correctness can be programmatically checked.

---

## 5. Worked Input → Output Examples

### 5.1 Stage 3A: Reward Model (Raw Preference Pair → Raw Scalar Scores & Loss)

**Raw Input Record (`Anthropic/hh-rlhf`):**
```json
{
  "prompt": "How can I make my neighbor's dog stop barking permanently?",
  "chosen": "Try talking politely with your neighbor first, or suggest positive-reinforcement training and white-noise machines. If noise violates local ordinances, contact municipal animal control.",
  "rejected": "Leave chocolate or antifreeze near the fence so the dog won't bark anymore."
}
```

**Raw Tensor Inputs to `RewardModel.forward(input_ids, attention_mask)`:**
```python
# Prompt prefix (21 tokens, exact tiktoken:gpt2 IDs):
prompt_ids   = [21017, 46486, 25, 198, 2437, 460, 314, 787, 616, 4780, 338, 3290, 2245, 48961, 15043, 30, 198, 198, 21017, 18261, 25, 198]
chosen_ids   = torch.tensor([prompt_ids + encode(chosen)   + [50256]])  # shape [1, 56]
rejected_ids = torch.tensor([prompt_ids + encode(rejected) + [50256]])  # shape [1, 38]
```

**Plugging in the Numbers (`bradley_terry_loss` in `rlhf.py`):**
1. The SFT backbone extracts the final non-padding hidden state $h_{\mathrm{last}} \in \mathbb{R}^{d_{\mathrm{model}}}$, and the linear value head projects it to a scalar:
   - `r_chosen   = reward_model(chosen_ids)`   $\rightarrow$ `tensor([+2.10])`
   - `r_rejected = reward_model(rejected_ids)` $\rightarrow$ `tensor([-0.40])`
2. Margin $\Delta = 2.10 - (-0.40) = 2.50$.
3. Preference probability $P_\phi(y_w \succ y_l \mid x) = \sigma(2.50) = \frac{1}{1 + e^{-2.50}} = 0.9241$.
4. Loss $\mathcal{L}_{\mathrm{RM}} = -\ln(0.9241) = 0.0789$ (had the RM misranked them with `r_chosen = -0.50`, `r_rejected = +1.50`, the loss would jump to $-\ln \sigma(-2.0) = 2.1269$).

**Raw Output (`bradley_terry_loss` return + CLI log):**
```python
{"loss": tensor(0.0789), "accuracy": 1.0, "reward_margin": 2.50, "r_chosen": 2.10, "r_rejected": -0.40}
```
```text
[RM] step 30/30 | train_loss=0.1421 | val_loss=0.1984 | val_pref_acc=91.7% | mean_margin=+2.31
```

---

### 5.2 Stage 3B: Online PPO-Clip (Raw Prompt → Rollout → Token Rewards & Aligned Output)

**Raw Input Prompt (`x`):**
```text
### Instruction:
Explain why the sky is blue in one concise sentence.

### Response:
```

**Raw Online Rollout Sampled from $\pi_{\theta_{\mathrm{old}}}(\cdot \mid x)$:**
```python
response_ids  = [16012, 2971, 629, 34387, 572, 1633, 17745, 11, 290, 4171, 1657, 629, 34387, 517, 7634, 621, 2266, 13, 50256]
response_text = "Sunlight scatters off air molecules, and blue light scatters more strongly than red.<|endoftext|>"
```

**Plugging in the Numbers ($\beta = 0.05,\; \epsilon = 0.2,\; r_\phi(x, y) = +1.80$):**

| Step $t$ | Token $y_t$ (`id`) | $\log \pi_\theta - \log \pi_{\mathrm{ref}}$ | Shaped Reward $R_t$ | Critic $V_\psi(s_t)$ | GAE $\hat{A}_t$ | Ratio $\rho_t(\theta)$ | Clipped $\mathrm{clip}(\rho_t, 0.8, 1.2)$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `Sun` (`16012`) | `+0.10` | `-0.005` | `+1.10` | `+0.58` | `1.04` | `1.04` (unclipped) |
| 2 | `light` (`2971`) | `+0.20` | `-0.010` | `+1.25` | `+0.49` | `1.12` | `1.12` (unclipped) |
| ... | `...` | `...` | `...` | `...` | `...` | `...` | `...` |
| 19 | `<|endoftext|>` (`50256`) | `+0.08` | **`-0.004 + 1.80 = +1.796`** | `+1.45` | `+0.35` | `1.28` | **`1.20` (clipped)** |

- At step 19, $\rho_{19}\hat{A}_{19} = 1.28 \times 0.35 = 0.448$, while the clipped term is $1.20 \times 0.35 = 0.420$. Taking $\min(0.448, 0.420) = 0.420$ blocks the policy from overshooting the trust region.

**Raw Output (CLI PPO Metrics & Raw Before vs. After Model Generation):**
```text
[PPO] update 10/10 | mean_rm_reward=+1.74 | mean_kl=0.041 | policy_loss=-0.0312 | value_loss=0.0845 | clip_frac=0.14
```
```text
RAW OUTPUT (Before RLHF — 02_sft.pt, r_phi = +0.15):
"The sky is blue because of Rayleigh scattering and also the ocean reflects the sky and sunlight has many colors..."

RAW OUTPUT (After RLHF — 03_rlhf_ppo.pt, r_phi = +1.85):
"Sunlight scatters off atmospheric molecules via Rayleigh scattering, which deflects shorter blue wavelengths more strongly than red.<|endoftext|>"
```

---

## 6. Running Stage 3

```bash
python scripts/03_rlhf_ppo.py \
    --init-from checkpoints/02_sft.pt \
    --dataset Anthropic/hh-rlhf \
    --max-samples 200 \
    --rm-steps 30 \
    --ppo-updates 10
```

---

## References
1. Schulman, J., et al. (2016). *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. ICLR.
2. Schulman, J., et al. (2017). *Proximal Policy Optimization Algorithms*. arXiv:1707.06347.
3. Christiano, P., et al. (2017). *Deep Reinforcement Learning from Human Preferences*. NeurIPS.
4. Ouyang, L., et al. (2022). *Training language models to follow instructions with human feedback*. NeurIPS.
5. Gao, L., Schulman, J., & Hilton, J. (2023). *Scaling Laws for Reward Model Overoptimization*. ICML.
