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

### Key Failure Modes of SFT & How to Diagnose Them
| Failure Mode | What You Observe | Why It Happens | Engineering Fix |
| :--- | :--- | :--- | :--- |
| **Catastrophic Forgetting** | Model follows format well but loses math/coding/world knowledge | $\eta_{\mathrm{SFT}}$ too high or too many epochs (>3–5) overwrite pre-trained features | Use $\eta_{\mathrm{SFT}} \approx 0.1\text{–}0.3 \times \eta_{\mathrm{PT}}$, low weight decay ($\lambda = 0.01$), mix 5–10% pre-training replay data |
| **Prompt Degeneracy** | Model answers, then generates fake `### Instruction:` follow-ups | Prompt tokens were not masked, or `<|endoftext|>` was omitted from labels | Verify `labels[:prompt_len] == -100` AND `labels[-1] == eos_token_id` |
| **Hallucination Amplification** | Confident, fluent fabrication on unfamiliar entities | SFT targets contain facts absent from pre-training; MLE forces high confidence (Gekhman et al., 2024) | Filter SFT data for knowledge grounded in pre-training or teach explicit `"I don't know"` refusals |
| **Exposure Bias** | First sentence is great, later sentences drift off-topic | Teacher forcing always conditions on gold prefix $y_{<t}^*$, never on the model's own sampled errors | Move to online RL (Chapters 3, 6, 7) where the model rolls out its own trajectories |
| **Length Bias / Over-verbosity** | Unnecessarily long, padded answers | Averaging loss per token weights 500-token examples $25\times$ more than 20-token examples | Normalize loss per-example or pack balanced length buckets |

### 3.1 Step-by-Step SFT Algorithm (`train_sft` in `sft.py`)
```text
Algorithm: Supervised Fine-Tuning with Assistant-Only Masking
1. Initialize policy theta <- theta_pretrained (from Stage 1 checkpoint)
2. For each mini-batch of (instruction, response) pairs:
   a. Format each pair with deterministic template:
        prompt = "### Instruction:\n{instruction}\n\n### Response:\n"
        full   = encode(prompt) + encode(response) + [EOS]
   b. Construct labels = [-100] * len(encode(prompt)) + encode(response) + [EOS]
   c. Pad sequences in batch to max_len (pad input_ids with PAD, pad labels with -100)
   d. Forward pass: logits = model(input_ids[:, :-1])
   e. Masked CE loss: L = cross_entropy(logits, labels[:, 1:], ignore_index=-100)
   f. Backprop L, clip global grad norm <= 1.0, AdamW step with cosine decay
3. Evaluate validation loss ONLY on unmasked assistant tokens; save best checkpoint.
```

### 3.2 Multi-Turn Conversation Masking
In multi-turn chat (`User 1 -> Assistant 1 -> User 2 -> Assistant 2`), masking extends cleanly: **all** system and user turns receive `-100`, while **every** assistant turn (including its turn-ending EOS/EOT token) receives real token IDs. This teaches the model both *when to speak* and *when to stop* across arbitrarily long dialogues.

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
