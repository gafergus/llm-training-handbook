# Chapter 1: Pre-training — Autoregressive Language Modeling

> **Code:** [`src/llm_handbook/model.py`](../../src/llm_handbook/model.py), [`src/llm_handbook/algorithms/pretrain.py`](../../src/llm_handbook/algorithms/pretrain.py)  
> **Runnable Script:** [`scripts/01_pretrain.py`](../../scripts/01_pretrain.py) | **Notebook:** [`notebooks/01_pretraining.ipynb`](../../notebooks/01_pretraining.ipynb)

---

## 1. Objective Formulation

Given a corpus $\mathcal{D}$ of token sequences $\mathbf{x} = (x_1, x_2, \dots, x_T)$ drawn from an unknown natural language distribution $p_{\mathrm{data}}$, autoregressive pre-training factorizes the joint probability via the chain rule:

$$p_\theta(\mathbf{x}) = \prod_{t=1}^{T} p_\theta(x_t \mid x_1, \dots, x_{t-1}).$$

We minimize the **expected negative log-likelihood (cross-entropy)** per token:

$$\mathcal{L}_{\mathrm{PT}}(\theta) = -\mathbb{E}_{\mathbf{x} \sim \mathcal{D}} \left[ \frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}) \right].$$

Perplexity is the exponentiated cross-entropy, $\mathrm{PPL}(\theta) = \exp(\mathcal{L}_{\mathrm{PT}}(\theta))$, representing the effective branching factor (uniform vocabulary size) at each token step.

In practice, documents are concatenated with an end-of-sequence delimiter (`<|endoftext|>`) and **packed** into fixed-length context blocks of length $T$ (`PackedPretrainDataset` in `src/llm_handbook/data.py`), eliminating padding waste and ensuring 100% token utilization per step.

---

## 2. Modern Decoder-Only Transformer Architecture

While Vaswani et al. (2017) introduced Post-LN Transformers with sinusoidal positional encodings and ReLU FFNs, modern frontier models (LLaMA, Qwen, Mistral, DeepSeek) have converged on four key architectural refinements—all implemented from scratch in `src/llm_handbook/model.py`:

### 2.1 Pre-Norm with RMSNorm
Instead of Post-LN ($x + \mathrm{Sublayer}(x)$ followed by LayerNorm), Pre-Norm applies normalization *before* each sublayer, preserving an unobstructed gradient highway through the residual stream:

$$h^{(\ell)} = x^{(\ell)} + \mathrm{GQA}(\mathrm{RMSNorm}(x^{(\ell)})), \qquad x^{(\ell+1)} = h^{(\ell)} + \mathrm{SwiGLU}(\mathrm{RMSNorm}(h^{(\ell)})).$$

**RMSNorm** (Zhang & Sennrich, 2019) drops mean-centering from LayerNorm, reducing memory bandwidth and computation by ~10–15% with identical empirical stability:

$$\mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma, \quad \gamma \in \mathbb{R}^d.$$

### 2.2 Rotary Positional Embeddings (RoPE)
**RoPE** (Su et al., 2021) encodes relative token positions by rotating 2D subspaces of query and key vectors by position-dependent angles $\theta_i = \Theta^{-2i/d_h}$ (typically $\Theta = 10{,}000$, or higher for long context):

$$R_m^{(i)} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix}.$$

Because $(R_m q)^\top (R_n k) = q^\top R_m^\top R_n k = q^\top R_{n-m} k$, the attention dot product depends *strictly* on the relative displacement $(n - m)$. In `RotaryEmbedding`, we implement RoPE via real-valued `rotate_half` so it executes identically on CUDA, Apple Silicon MPS, and CPU without complex-number fallbacks.

### 2.3 Grouped-Query Attention (GQA)
Standard Multi-Head Attention (MHA) stores $H$ Key and Value heads per layer in the KV cache during inference. **GQA** (Ainslie et al., 2023) shares $H_{\mathrm{kv}} < H$ key-value heads across groups of $H / H_{\mathrm{kv}}$ query heads:
- $H_{\mathrm{kv}} = H$: standard MHA.
- $H_{\mathrm{kv}} = 1$: Multi-Query Attention (MQA).
- $1 < H_{\mathrm{kv}} < H$: GQA—cuts KV-cache memory bandwidth by $H / H_{\mathrm{kv}}$ while retaining near-MHA quality.

### 2.4 SwiGLU Feed-Forward Network
**SwiGLU** (Shazeer, 2020) replaces the two-matrix ReLU MLP with a gated linear unit using SiLU ($\mathrm{SiLU}(z) = z \cdot \sigma(z)$):

$$\mathrm{SwiGLU}(x) = W_{\mathrm{down}} \bigl( \mathrm{SiLU}(W_{\mathrm{gate}} x) \odot W_{\mathrm{up}} x \bigr).$$

To match the parameter count of a standard $4d$ FFN, the intermediate width is scaled to $d_{\mathrm{ff}} \approx \frac{8}{3} d_{\mathrm{model}}$ (rounded to a hardware-friendly multiple of 16 or 64).

---

## 3. Scaling Laws & Optimization Dynamics

### 3.1 Chinchilla Compute-Optimal Scaling
Hoffmann et al. (2022) modeled validation loss as a function of non-embedding parameters $N$ and training tokens $D$:

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \qquad \alpha \approx 0.34,\ \beta \approx 0.28.$$

Under a fixed FLOP budget $C \approx 6ND$, minimizing $L(N, D)$ yields the **Chinchilla ratio**: $D^* \approx 20 N$ (roughly 20 tokens per parameter). Modern inference-constrained models (e.g., Llama-3 8B trained on 15T tokens) intentionally **over-train** far past the Chinchilla optimum ($D \gg 20N$) to minimize serving FLOPs at a target quality level.

### 3.2 Optimization Recipe
- **Decoupled AdamW** ($\beta_1 = 0.9, \beta_2 = 0.95$, weight decay $\lambda = 0.1$): Weight decay is applied *only* to 2D+ weight matrices, never to 1D RMSNorm scales or biases (`build_adamw` in `pretrain.py`).
- **Cosine Decay with Linear Warmup:** Linear warmup over the first ~5–15% of steps prevents early Adam variance instability; cosine decay down to $0.1 \times \eta_{\max}$ steadily anneals into flatter minima.
- **Residual Init Scaling:** Output projections (`o_proj`, `down_proj`) are initialized with $\sigma = 0.02 / \sqrt{2 L}$ to keep residual stream variance $\mathcal{O}(1)$ at initialization regardless of depth $L$.
- **Global Gradient Clipping:** Clamping $\|\nabla \mathcal{L}\|_2 \le 1.0$ prevents occasional loss spikes from destabilizing momentum buffers.

---

## 4. Worked Input → Output Example

### Input (Raw Corpus Documents → Packed Token Block)
Suppose two short documents from `TinyStories` are tokenized and packed with `<|endoftext|>` (token ID `50256`):

```text
Doc 1: "Once upon a time, a tiny fox found a key."
Doc 2: "The sun rose over the quiet hill."

Packed sequence (length T + 1):
[Once, upon, a, time, ,, a, tiny, fox, found, a, key, ., <|endoftext|>, The, sun, rose, ...]
```

At training time, inputs $\mathbf{x}$ and targets $\mathbf{y}$ are shifted by exactly one token:

| Step $t$ | Input Token $x_t$ | Target Token $y_t = x_{t+1}$ | Model Prob $p_\theta(y_t \mid x_{\le t})$ | Token Loss $-\log p_\theta$ |
| :---: | :--- | :--- | :---: | :---: |
| 1 | `Once` | `upon` | `0.82` | `0.198` |
| 2 | `upon` | `a` | `0.94` | `0.062` |
| 3 | `a` | `time` | `0.71` | `0.342` |
| 4 | `time` | `,` | `0.65` | `0.431` |
| ... | `key` | `.` | `0.88` | `0.128` |
| 12 | `.` | `<|endoftext|>` | `0.55` | `0.598` |

### Output (Loss, Perplexity & Base-Model Generation)
- **Batch Mean Cross-Entropy:** $\mathcal{L}_{\mathrm{PT}} \approx 0.293$ nats/token → **Perplexity** $\mathrm{PPL} = e^{0.293} \approx 1.34$.
- **Inference Input Prompt:** `"Once upon a time, a tiny fox"`
- **Inference Output (Base Model Completion):** `"Once upon a time, a tiny fox lived near a blue river and liked to chase butterflies."`
- **Notice:** If you prompt this base model with a question (`"What is the capital of France?"`), it may continue with `"What is the capital of Spain?"`—because pre-training learns document continuation, not assistant dialogue (which SFT fixes in Chapter 2).

---

## 5. Running Stage 1

```bash
python scripts/01_pretrain.py \
    --preset tiny \
    --dataset roneneldan/TinyStories \
    --max-samples 500 \
    --max-steps 80
```

---

## References
1. Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS.
2. Zhang, B., & Sennrich, R. (2019). *Root Mean Square Layer Normalization*. NeurIPS.
3. Shazeer, N. (2020). *GLU Variants Improve Transformer*. arXiv:2002.05202.
4. Su, J., et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. arXiv:2104.09864.
5. Hoffmann, J., et al. (2022). *Training Compute-Optimal Large Language Models (Chinchilla)*. NeurIPS.
6. Ainslie, J., et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP.
