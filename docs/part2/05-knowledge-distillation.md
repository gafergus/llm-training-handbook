# Chapter 5: Knowledge Distillation — Compressing Frontier Capabilities

> **Code:** [`src/llm_handbook/algorithms/distillation.py`](../../src/llm_handbook/algorithms/distillation.py)  
> **Runnable Script:** [`scripts/05_distillation.py`](../../scripts/05_distillation.py) | **Notebook:** [`notebooks/05_knowledge_distillation.ipynb`](../../notebooks/05_knowledge_distillation.ipynb)

---

## 1. Motivation: Transferring "Dark Knowledge"

Large frontier models are expensive to serve. **Knowledge Distillation (KD)** (Buciluǎ et al., 2006; Hinton et al., 2015) transfers the capabilities of a large, high-capacity **Teacher** $\pi_T$ into a compact **Student** $\pi_S$.

Unlike hard one-hot ground-truth targets—which carry only $\log_2 |\mathcal{V}|$ bits of information per token—the teacher's softened probability distribution $p_T^{(\tau)}(v \mid x_{<t})$ encodes rich **dark knowledge**: relative plausibility across all $|\mathcal{V}|$ tokens, syntactic equivalences, semantic synonyms, and calibrated uncertainty.

---

## 2. Temperature-Scaled Logit Distillation

Given teacher logits $z_T \in \mathbb{R}^{|\mathcal{V}|}$ and student logits $z_S \in \mathbb{R}^{|\mathcal{V}|}$ at token position $t$, define temperature-scaled distributions with temperature $\tau > 1$:

$$p_T^{(\tau)}(v) = \frac{\exp(z_{T,v} / \tau)}{\sum_{v'} \exp(z_{T,v'} / \tau)}, \qquad p_S^{(\tau)}(v) = \frac{\exp(z_{S,v} / \tau)}{\sum_{v'} \exp(z_{S,v'} / \tau)}.$$

The combined distillation objective balances hard-label cross-entropy with soft teacher matching:

$$\mathcal{L}_{\mathrm{KD}}(\theta_S) = \alpha \, \mathcal{L}_{\mathrm{CE}}\bigl(y, z_S\bigr) + (1 - \alpha) \, \tau^2 \, D\!\left(p_T^{(\tau)},\; p_S^{(\tau)}\right).$$

**Why multiply by $\tau^2$?** Because dividing logits by $\tau$ scales the gradient $\partial D / \partial z_S$ by $1/\tau^2$ in the high-temperature limit (Hinton et al., 2015). Multiplying by $\tau^2$ restores scale invariance so the relative weighting $\alpha$ remains meaningful across temperatures.

---

## 3. Forward KL vs. Reverse KL vs. JSD for Autoregressive LLMs

Choosing the divergence $D$ fundamentally changes student behavior—especially when the student has strictly lower capacity than the teacher (`distillation_divergence` in `distillation.py`):

### 3.1 Forward KL (Mode-Covering)
$$D_{\mathrm{KL}}\bigl(p_T^{(\tau)} \,\|\, p_S^{(\tau)}\bigr) = \sum_{v \in \mathcal{V}} p_T^{(\tau)}(v) \log \frac{p_T^{(\tau)}(v)}{p_S^{(\tau)}(v)}.$$
- Penalizes the student heavily wherever $p_T(v) > 0$ and $p_S(v) \approx 0$.
- **Failure mode on small students:** Forces a low-capacity student to spread probability mass over *all* modes of a complex teacher distribution, leading to blurry, over-smoothed, or hallucinated continuations.

### 3.2 Reverse KL (Mode-Seeking — MiniLLM)
$$D_{\mathrm{KL}}\bigl(p_S^{(\tau)} \,\|\, p_T^{(\tau)}\bigr) = \sum_{v \in \mathcal{V}} p_S^{(\tau)}(v) \log \frac{p_S^{(\tau)}(v)}{p_T^{(\tau)}(v)}.$$
- Penalizes the student heavily wherever $p_S(v) > 0$ and $p_T(v) \approx 0$ (preventing hallucinations).
- Allows the student to **focus its limited capacity on the primary high-probability modes** of the teacher (Gu et al., 2024, *MiniLLM*), consistently improving generative precision and instruction-following fidelity.

### 3.3 Generalized Jensen–Shannon Divergence (JSD)
$$D_{\mathrm{JSD}}^{(\beta)}\bigl(p_T \,\|\, p_S\bigr) = \beta \, D_{\mathrm{KL}}(p_T \| M) + (1 - \beta) \, D_{\mathrm{KL}}(p_S \| M), \qquad M = \beta p_T + (1-\beta) p_S.$$
- Bounded, smooth, and symmetric when $\beta = 0.5$; smoothly interpolates between Forward KL ($\beta \to 0$) and Reverse KL ($\beta \to 1$) (Agarwal et al., 2024, *GKD*).

---

## 4. Sequence-Level Knowledge Distillation (SeqKD) & Reasoning Distillation

When teacher logits are unavailable (e.g., black-box API teachers or mismatched tokenizers), **Sequence-Level KD** (Kim & Rush, 2016) approximates the teacher distribution via Monte Carlo rollouts:

1. Sample synthetic completions $\hat{y} \sim \pi_T(\cdot \mid x)$ from the teacher (`generate_seqkd_dataset`).
2. Optionally filter rollouts with a verifier or reward model (rejection-sampled distillation).
3. Fine-tune the student $\pi_S$ via standard SFT on $(x, \hat{y})$.

This exact paradigm powered DeepSeek-R1's distilled Qwen and Llama models (DeepSeek-AI, 2025), where 800k verified chain-of-thought trajectories from the 671B R1 teacher endowed 1.5B–70B dense students with strong mathematical reasoning.

---

## 5. Worked Input → Output Examples

### 5.1 Logit Distillation: Forward KL vs. Reverse KL on a Single Token Step

**Input Prompt Prefix:** `"The capital of France is"` (ground-truth next token: `" Paris"`).  
Suppose at temperature $\tau = 2.0$, the large Teacher and compact Student assign the following probabilities over a 4-token slice:

| Next Token $v$ | Hard One-Hot $y$ | Teacher $p_T^{(\tau=2)}(v)$ | Student $p_S^{(\tau=2)}(v)$ | Forward KL term $p_T \log \frac{p_T}{p_S}$ | Reverse KL term $p_S \log \frac{p_S}{p_T}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `" Paris"` | `1.00` | `0.75` | `0.55` | `+0.2326` | `-0.1706` |
| `" Lyon"` | `0.00` | `0.15` | `0.10` | `+0.0608` | `-0.0405` |
| `" France"` | `0.00` | `0.09` | `0.10` | `-0.0095` | `+0.0105` |
| `" banana"` *(hallucination)* | `0.00` | `0.01` | **`0.25`** | `-0.0322` | **`+0.8047`** |
| **Total Divergence** | — | `1.00` | `1.00` | **`0.2517`** | **`0.6041`** |

- **Key Takeaway:** When the small student puts `0.25` mass on a hallucinated token (`" banana"`) where the teacher puts `0.01`, **Reverse KL is $2.4\times$ larger** (`0.6041` vs `0.2517`), aggressively zeroing out student hallucinations while letting it concentrate capacity on `" Paris"`.
- **Output Combined Loss** ($\alpha = 0.5, \tau = 2.0$):
  $$\mathcal{L}_{\mathrm{KD}} = 0.5 \cdot (-\log 0.55) + 0.5 \cdot 2.0^2 \cdot (0.6041) = 0.2989 + 1.2082 = 1.5071.$$

---

### 5.2 Sequence-Level KD (SeqKD) Input → Output

- **Input Prompt ($x$):** `"A train travels 60 mph for 2.5 hours. How far does it travel?"`
- **Teacher Rollout ($\hat{y} \sim \pi_T(\cdot \mid x)$, verified correct):** `"Distance = speed × time = 60 × 2.5 = 150 miles. #### 150"`
- **Student Output Before Distillation (`micro` preset):** `"The train travels 60 + 2.5 = 62.5 miles."` *(arithmetic formula error)*
- **Student Output After Reverse-KL + SeqKD (`05_distilled_student.pt`):** `"Multiply speed by time: 60 × 2.5 = 150 miles. #### 150"` *(matches teacher reasoning at a fraction of the parameter count)*

---

## 6. Running Stage 5

```bash
# Reverse-KL logit distillation + optional SeqKD
python scripts/05_distillation.py \
    --teacher-from checkpoints/02_sft.pt \
    --student-preset micro \
    --divergence reverse_kl \
    --temperature 2.0 \
    --max-steps 50 \
    --run-seqkd
```

---

## References
1. Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network*. arXiv:1503.02531.
2. Kim, Y., & Rush, A. M. (2016). *Sequence-Level Knowledge Distillation*. EMNLP.
3. Gu, Y., et al. (2024). *MiniLLM: Knowledge Distillation of Large Language Models*. ICLR.
4. Agarwal, R., et al. (2024). *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes (GKD)*. ICLR.
5. DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. arXiv:2501.12948.
