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

## 4. Reward Hacking & Goodhart's Law

Because $r_\phi$ is an imperfect proxy trained on finite human labels, unconstrained optimization ($\beta \to 0$) causes **reward overoptimization**: proxy reward $r_\phi$ increases monotonically while true gold reward rises and then collapses (Gao et al., 2023, modeled empirically as $R_{\mathrm{gold}}(d) = d(\alpha - \beta \log d)$ where $d = \sqrt{D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})}$).

Practitioners mitigate reward hacking via:
1. Tuning the KL penalty $\beta$ (or adaptive KL targeting a fixed $\mathrm{KL}_{\mathrm{target}}$).
2. Ensembling multiple reward models or adding length penalties.
3. Moving to **verifiable rewards** (RLVR / GRPO, Chapters 6–7) wherever objective correctness can be programmatically checked.

---

## 5. Running Stage 3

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
