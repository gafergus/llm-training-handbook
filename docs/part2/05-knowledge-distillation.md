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

**Why multiply by $\tau^2$? (Exact Gradient Proof):**
Differentiating Forward KL with respect to student logit $z_{S,v}$ gives:

$$\frac{\partial D_{\mathrm{KL}}(p_T^{(\tau)} \| p_S^{(\tau)})}{\partial z_{S,v}} = \frac{1}{\tau}\bigl(p_S^{(\tau)}(v) - p_T^{(\tau)}(v)\bigr).$$

When $\tau$ is large relative to the logit magnitudes, Taylor-expanding $e^{z/\tau} \approx 1 + z/\tau$ (assuming zero-mean logits) yields $p_S^{(\tau)}(v) - p_T^{(\tau)}(v) \approx \frac{1}{|\mathcal{V}|\tau}(z_{S,v} - z_{T,v})$, so the raw gradient shrinks by **$1/\tau^2$**:

$$\frac{\partial D_{\mathrm{KL}}}{\partial z_{S,v}} \approx \frac{1}{|\mathcal{V}|\tau^2}\bigl(z_{S,v} - z_{T,v}\bigr).$$

Multiplying the KL term by $\tau^2$ cancels that $1/\tau^2$ shrinkage exactly, keeping the soft-target gradient on the same scale as the hard-label cross-entropy gradient regardless of $\tau \in [1.5, 4.0]$.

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

### 4.1 On-Policy Distillation (GKD) & Tokenizer Mismatch
- **Exposure Bias in Offline KD:** Standard logit distillation evaluates $p_T$ and $p_S$ on fixed ground-truth prefixes $x_{<t}^*$. At inference time, however, the small student makes small mistakes and enters prefixes $y_{<t}$ it never saw during training. **Generalized Knowledge Distillation (GKD)** (Agarwal et al., 2024) fixes this by sampling rollouts **from the student** $y \sim \pi_S(\cdot \mid x)$ and then scoring those student-generated tokens with the teacher $\pi_T$ (using Reverse KL or JSD)—teaching the student how to *recover* from its own mistakes.
- **What If Teacher and Student Have Different Tokenizers?** Token-level logit KL requires identical vocabularies ($|\mathcal{V}_T| = |\mathcal{V}_S|$). When tokenizers differ (e.g., distilling a Llama teacher into a Qwen student), use **SeqKD** (text-level transfer, completely tokenizer-agnostic) or optimal-transport logit alignment (ULD / MinED).

### 4.2 Choosing the Right Distillation Method
| Scenario | Recommended Method | Why |
| :--- | :--- | :--- |
| Same tokenizer, white-box teacher, small student | **Reverse KL** or **JSD ($\beta=0.5$)** | Prevents capacity blur and hallucinations; concentrates student mass on teacher's best modes |
| Same tokenizer, student suffers mid-generation drift | **On-Policy GKD** (student rollouts + teacher KL) | Directly eliminates train/inference exposure bias |
| Black-box API teacher or different tokenizers | **SeqKD + Verifier Filtering** | Only requires text completions from teacher; scales cleanly to reasoning traces |
| Teacher & student similar size, full coverage needed | **Forward KL** ($\tau \in [1.5, 2.0]$) | Transfers full calibrated uncertainty across synonyms |

---

## 5. Worked Input → Output Examples

### 5.1 Logit Distillation: Raw Logits → Forward KL vs. Reverse KL → Raw Loss

**Raw Input Prefix (`tiktoken:gpt2` IDs) & Target Token:**
```python
prefix_text = "The capital of France is"
input_ids   = torch.tensor([[464, 3139, 286, 4881, 318]])  # shape [1, 5]
target_id   = 6342                                         # " Paris"

# Raw temperature-scaled (tau = 2.0) probabilities over 4 candidate tokens:
# IDs: 6342 (" Paris"), 35193 (" Lyon"), 4881 (" France"), 25996 (" banana")
p_teacher = torch.tensor([0.75, 0.15, 0.09, 0.01])
p_student = torch.tensor([0.55, 0.10, 0.10, 0.25])  # small student leaks 0.25 mass onto " banana"
```

**Plugging in the Numbers:**

| Next Token (`id`) | Hard One-Hot $y$ | Teacher $p_T^{(\tau=2)}$ | Student $p_S^{(\tau=2)}$ | Forward KL $p_T \ln \frac{p_T}{p_S}$ | Reverse KL $p_S \ln \frac{p_S}{p_T}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `" Paris"` (`6342`) | `1.00` | `0.75` | `0.55` | `+0.2326` | `-0.1706` |
| `" Lyon"` (`35193`) | `0.00` | `0.15` | `0.10` | `+0.0608` | `-0.0405` |
| `" France"` (`4881`) | `0.00` | `0.09` | `0.10` | `-0.0095` | `+0.0105` |
| `" banana"` (`25996`) | `0.00` | `0.01` | **`0.25`** | `-0.0322` | **`+0.8047`** |
| **Total Divergence** | — | `1.00` | `1.00` | **`0.2517`** | **`0.6041`** |

- Because the student assigned `0.25` mass to hallucinated `" banana"` where the teacher put `0.01`, **Reverse KL is $2.4\times$ harsher** (`0.6041` vs `0.2517`), aggressively zeroing out hallucinations.
- Combined loss ($\alpha = 0.5,\; \tau = 2.0$): $\mathcal{L}_{\mathrm{KD}} = 0.5(-\ln 0.55) + 0.5 \cdot 2.0^2 \cdot 0.6041 = 0.2989 + 1.2082 = \mathbf{1.5071}$.

**Raw Output (`distillation_loss` return + CLI log):**
```python
{"loss": tensor(1.5071), "ce_loss": 0.5978, "div_loss": 0.6041, "scaled_div_loss": 2.4164, "mode": "reverse_kl"}
```
```text
[Distill:reverse_kl] step 50/50 | total_loss=1.3420 | ce_loss=0.8110 | kl_div=0.4682 | student_params=1.8M (vs teacher 12.4M)
```

---

### 5.2 Sequence-Level KD (SeqKD) Raw Input → Raw Output

```text
RAW INPUT PROMPT:
### Instruction:
A train travels 60 mph for 2.5 hours. How far does it travel?

### Response:

RAW TEACHER ROLLOUT (kept in SeqKD synthetic dataset):
"Distance = speed * time = 60 * 2.5 = 150 miles. #### 150<|endoftext|>"

RAW STUDENT OUTPUT (Before Distillation — micro preset):
"The train travels 60 + 2.5 = 62.5 miles.<|endoftext|>"

RAW STUDENT OUTPUT (After Reverse-KL + SeqKD — 05_distilled_student.pt):
"Multiply speed by time: 60 * 2.5 = 150 miles. #### 150<|endoftext|>"
```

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
