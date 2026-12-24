# Chapter 2: Supervised Fine-Tuning (SFT) — Instruction Alignment

> **Code:** [`src/llm_handbook/tokenizer.py`](../../src/llm_handbook/tokenizer.py), [`src/llm_handbook/algorithms/sft.py`](../../src/llm_handbook/algorithms/sft.py)  
> **Runnable Script:** [`scripts/02_sft.py`](../../scripts/02_sft.py) | **Notebook:** [`notebooks/02_sft.ipynb`](../../notebooks/02_sft.ipynb)

---

## 1. From Document Completion to Conditional Instruction Following

A pre-trained base model $p_{\theta_0}$ models the unconditional distribution of internet documents. When given a question such as `"What is the capital of France?"`, a base model may equally continue with another question (`"What is the capital of Germany?"`) because its pre-training data contains quizzes and FAQs.

**Supervised Fine-Tuning (SFT)** adapts $\theta_0 \to \theta_{\mathrm{SFT}}$ on curated prompt-response demonstrations $\mathcal{D}_{\mathrm{SFT}} = \{(x^{(i)}, y^{(i)})\}_{i=1}^M$, teaching the model to behave as a conversational assistant.

---

## 2. Assistant-Only Loss Masking

A critical implementation detail distinguishing SFT from pre-training is **loss masking**. Each example is serialized with a deterministic chat template (`ChatTokenizer.format_prompt`):

```text
### Instruction:
{instruction}

### Response:
{response}<|endoftext|>
```

Let $L_x$ be the length of the formatted prompt and $L_y$ the length of the assistant response (including EOS). We assign a binary mask $m_t = \mathbb{1}[t > L_x]$ (implemented by setting `labels[t] = -100` for $t \le L_x$ in PyTorch's `F.cross_entropy(..., ignore_index=-100)`):

$$\mathcal{L}_{\mathrm{SFT}}(\theta) = -\mathbb{E}_{(x, y) \sim \mathcal{D}_{\mathrm{SFT}}} \left[ \frac{1}{\sum_t m_t} \sum_{t=1}^{L_x + L_y} m_t \log \pi_\theta(z_t \mid z_{<t}) \right].$$

### Why Mask Prompt Tokens?
1. **Conditional Distribution Purity:** We want to learn $\pi_\theta(y \mid x)$, not $p_\theta(x)$. Computing gradients over user prompts wastes model capacity memorizing prompt phrasing.
2. **Preventing Prompt Degeneracy:** On multi-turn or template-heavy datasets, unmasked loss can bias the model toward generating new user turns instead of terminating cleanly at `<|endoftext|>`.
3. **Gradient Variance:** Response lengths vary widely; normalizing by response token count (or packing with per-token weighting) prevents short responses from being drowned out by long prompts.

---

## 3. Data Quality vs. Quantity & The Superficial Alignment Hypothesis

Zhou et al. (2023, *LIMA: Less Is More for Alignment*) demonstrated that fine-tuning a 65B base model on just 1,000 carefully curated, diverse, high-quality demonstrations rivaled models trained on orders of magnitude more noisy pairs. This motivated the **Superficial Alignment Hypothesis**:

> *Almost all factual knowledge and reasoning primitives are acquired during pre-training; SFT primarily teaches the model which sub-distribution of formats, styles, and interaction protocols to activate.*

### Key Failure Modes of SFT
- **Catastrophic Forgetting:** Excessive learning rates or too many epochs (>3–5 epochs on small datasets) erode pre-trained world knowledge and calibration. Standard practice uses $\eta_{\mathrm{SFT}} \approx 0.1\text{–}0.3 \times \eta_{\mathrm{PT}}$ and low weight decay ($\lambda \approx 0.01$).
- **Hallucination Amplification:** When SFT targets contain facts absent from pre-training, maximum likelihood forces the model to confidently emit unsupported claims (Gekhman et al., 2024).
- **Exposure Bias:** During SFT, the model always conditions on *ground-truth* prefix tokens $y_{<t}^*$ (teacher forcing), never on its own sampled errors. Online RL (Chapters 3, 6, 7) directly addresses this distribution mismatch.

---

## 4. Worked Input → Output Example

### 4.1 Raw Input (Dataset JSON → Formatted Chat String → Exact Tensors)
**Raw dataset record (`yahma/alpaca-cleaned`):**
```json
{
  "instruction": "What is the capital of France? Answer in one sentence.",
  "input": "",
  "output": "The capital of France is Paris."
}
```

**Raw formatted string (`ChatTokenizer.format_prompt` + response + EOS):**
```text
### Instruction:
What is the capital of France? Answer in one sentence.

### Response:
The capital of France is Paris.<|endoftext|>
```

**Raw `ChatExample` tensors produced by `tokenizer.encode_sft_example(...)` (`prompt_len = 22`):**
```python
input_ids = [
    21017, 46486, 25, 198, 2061, 318, 262, 3139, 286, 4881, 30, 23998, 287, 530, 6827, 13,
    198, 198, 21017, 18261, 25, 198,             # <-- 22 prompt tokens
    464, 3139, 286, 4881, 318, 6342, 13, 50256   # <-- 8 assistant response tokens (incl. EOS)
]
labels = [
    -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100,
    -100, -100, -100, -100, -100, -100,          # <-- masked out (ignore_index=-100)
    464, 3139, 286, 4881, 318, 6342, 13, 50256   # <-- ONLY these 8 tokens contribute to loss
]
```

### 4.2 Plugging in the Numbers (Assistant-Only Cross-Entropy)
Inside `F.cross_entropy(logits[:, :-1], labels[:, 1:], ignore_index=-100)`, all 21 prompt-internal predictions are ignored and the denominator is strictly $\sum m_t = 8$:

| Target Position | Target Token (`id`) | Predicted Prob $\pi_\theta(z_t \mid z_{<t})$ | Masked? | Loss Term $-\ln \pi_\theta$ |
| :---: | :--- | :---: | :---: | :---: |
| `0..21` | Prompt tokens (`### Instruction: ... ### Response:\n`) | *(ignored)* | **`-100`** | `0.000` (excluded) |
| `22` | `The` (`464`) | `0.62` | No | `0.478` |
| `23` | ` capital` (`3139`) | `0.81` | No | `0.211` |
| `24` | ` of` (`286`) | `0.95` | No | `0.051` |
| `25` | ` France` (`4881`) | `0.93` | No | `0.073` |
| `26` | ` is` (`318`) | `0.91` | No | `0.094` |
| `27` | ` Paris` (`6342`) | `0.89` | No | `0.117` |
| `28` | `.` (`13`) | `0.92` | No | `0.083` |
| `29` | `<|endoftext|>` (`50256`) | `0.84` | No | `0.174` |

$$\mathcal{L}_{\mathrm{SFT}} = \frac{0.478 + 0.211 + 0.051 + 0.073 + 0.094 + 0.117 + 0.083 + 0.174}{8} = \mathbf{0.1601}.$$

### 4.3 Raw Output (Before vs. After SFT)
**Raw Prompt String Sent at Inference:**
```text
### Instruction:
What is the capital of France? Answer in one sentence.

### Response:
```

**Raw Output — Before SFT (`01_pretrained.pt`):**
```text
What is the capital of Germany? Answer in one sentence.
What is the capital of Italy? Answer in one sentence.
1. Paris 2. Berlin 3. Rome
```

**Raw Output — After SFT (`02_sft.pt`):**
```text
RAW IDS OUT: [464, 3139, 286, 4881, 318, 6342, 13, 50256]
RAW TEXT   : "The capital of France is Paris.<|endoftext|>"
```

---

## 5. Running Stage 2

```bash
python scripts/02_sft.py \
    --init-from checkpoints/01_pretrained.pt \
    --dataset yahma/alpaca-cleaned \
    --max-samples 300 \
    --max-steps 60
```

---

## References
1. Wei, J., et al. (2022). *Finetuned Language Models Are Zero-Shot Learners (FLAN)*. ICLR.
2. Ouyang, L., et al. (2022). *Training language models to follow instructions with human feedback (InstructGPT)*. NeurIPS.
3. Zhou, C., et al. (2023). *LIMA: Less Is More for Alignment*. NeurIPS.
4. Gekhman, Z., et al. (2024). *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* EMNLP.
