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

### 3.2 Optimization Recipe & Training Stability Mechanics
- **Decoupled AdamW** ($\beta_1 = 0.9, \beta_2 = 0.95$, weight decay $\lambda = 0.1$): Standard L2 regularization couples weight decay with Adam's adaptive denominator $\sqrt{\hat{v}_t}$. Decoupled AdamW applies $-\eta \lambda \theta$ directly to 2D+ projection matrices while **excluding** 1D RMSNorm scales and biases (`build_adamw` in `pretrain.py`), preventing normalization scales from shrinking toward zero.
- **Cosine Decay with Linear Warmup:** At initialization, Adam's second-moment estimate $v_t$ is noisy; linear warmup over the first 5–15% of steps prevents early gradient spikes from poisoning momentum buffers. Cosine annealing down to $0.1 \times \eta_{\max}$ lets the optimizer settle into wider, lower-loss basins.
- **Residual Init Scaling:** Without scaling, summing $L$ residual branches grows variance as $\mathcal{O}(L)$, saturating attention softmaxes. Scaling output projections (`o_proj`, `down_proj`) by $\sigma = 0.02 / \sqrt{2 L}$ keeps the residual stream variance $\mathcal{O}(1)$ at step 0 regardless of depth.
- **Global Gradient Clipping:** Clamping $\|\nabla \mathcal{L}\|_2 \le 1.0$ catches rare corrupt/outlier batches before they corrupt Adam's exponential moving averages.
- **Mixed Precision (`bf16` / `fp16`):** Matrix multiplications run in 16-bit for $2\times$ throughput while master weights, Adam moments, and softmax/RMSNorm reductions stay in `fp32` for numerical stability.

### 3.3 Tensor-Shape Walkthrough of One Forward & Backward Pass
Trace a single batch of $B = 2$ packed sequences of length $T = 128$ through `GPTModel` (`tiny`: $d_{\mathrm{model}} = 256,\; H = 8,\; H_{\mathrm{kv}} = 2,\; d_h = 32,\; d_{\mathrm{ff}} = 704,\; V = 50{,}257$):

| Stage | Operation | Input Shape | Output Shape | What Happens Mechanically |
| :--- | :--- | :---: | :---: | :--- |
| 1 | Token Embedding (`wte`) | `[2, 128]` (int64) | `[2, 128, 256]` | Table lookup mapping each BPE ID to a dense vector |
| 2 | Pre-Norm (`RMSNorm`) | `[2, 128, 256]` | `[2, 128, 256]` | Normalizes RMS magnitude to 1 without mean-centering |
| 3 | Q / K / V Projections | `[2, 128, 256]` | Q: `[2, 8, 128, 32]`<br>K,V: `[2, 2, 128, 32]` | GQA uses $4\times$ fewer KV heads; each KV head is shared by 4 query heads |
| 4 | RoPE (`apply_rope`) | Q, K | Same | Rotates adjacent coordinate pairs by angle $m\theta_i$ so $q_m^\top k_n$ depends only on $n - m$ |
| 5 | Causal Attention | Q, K, V | `[2, 128, 256]` | Upper-triangular $-\infty$ mask prevents token $t$ from attending to future tokens $> t$ |
| 6 | Residual + SwiGLU FFN | `[2, 128, 256]` | `[2, 128, 256]` | `w_down(silu(w_gate(x)) * w_up(x))` acts as a learned key-value memory lookup |
| 7 | LM Head (Weight-Tied) | `[2, 128, 256]` | `[2, 128, 50257]` | Projects hidden states to vocabulary logits using transposed `wte` weights |
| 8 | Cross-Entropy + Backprop | Logits & Targets | Scalar loss | Gradient $\frac{\partial \mathcal{L}}{\partial z_{t,v}} = p_\theta(v \mid x_{\le t}) - \mathbb{1}[v = y_t]$ pushes true token logit up and all others down |

### 3.4 Exact Gradient Mechanics on a Single Token
At step $t$, the gradient of cross-entropy with respect to the raw logit vector $z_t \in \mathbb{R}^{|\mathcal{V}|}$ is remarkably clean:

$$\frac{\partial \mathcal{L}_t}{\partial z_{t, v}} = p_\theta(v \mid x_{\le t}) - \mathbb{1}[v = y_t].$$

- For the **true next token** $y_t$: gradient is $p_\theta(y_t) - 1 < 0$, so gradient descent (`z -= lr * grad`) **increases** $z_{t, y_t}$. If the model was confident ($p = 0.94$), the update is tiny (`-0.06`); if surprised ($p = 0.01$), the update is massive (`-0.99`).
- For every **wrong token** $v \ne y_t$: gradient is $+p_\theta(v) > 0$, so gradient descent **decreases** $z_{t, v}$ in exact proportion to how much probability mass the model mistakenly placed on it.

### 3.5 Common Pre-training Failure Modes & Remedies
| Failure Mode | Symptom | Root Cause | Concrete Fix |
| :--- | :--- | :--- | :--- |
| **Loss Spikes / NaNs** | Loss jumps $2\times\text{–}10\times$ then diverges | High LR, unclipped gradients, or `fp16` overflow in attention | Enable `grad_clip = 1.0`, use `bf16`, lower $\beta_2$ to `0.95`, add QK-Norm |
| **Padding Waste** | Low GPU utilization, slow convergence | Short documents padded to `max_seq_len` | Concatenate documents with `<|endoftext|>` and pack (`PackedPretrainDataset`) |
| **Repetition Loops at Inference** | Model repeats phrases indefinitely | Greedy decoding on under-trained distribution | Use temperature $T \in [0.7, 1.0]$ + top-$p$ / top-$k$ sampling + repetition penalty |
| **Overfitting Small Corpora** | Train loss $\to 0.1$, val loss rises | Too many epochs over duplicate text | Deduplicate corpus (MinHash LSH), increase weight decay, stop at val-loss minimum |

---

## 4. Worked Input → Output Example

### 4.1 Raw Input (Dataset Text → Packed `tiktoken:gpt2` Tensors)
Two raw documents from `roneneldan/TinyStories` are tokenized and packed by `PackedPretrainDataset` with EOS token `50256` (`<|endoftext|>`):

```json
[
  {"text": "Once upon a time, a tiny fox found a key."},
  {"text": "The sun rose over the quiet hill."}
]
```

**Raw Packed Token Tensors fed into `GPTModel.forward(input_ids, targets)`:**
```python
# Exact tiktoken:gpt2 BPE IDs (doc1 + EOS + doc2...)
stream    = [7454, 2402, 257, 640, 11, 257, 7009, 21831, 1043, 257, 1994, 13, 50256, 464, 4252, ...]
input_ids = torch.tensor([[7454, 2402, 257, 640, 11, 257, 7009, 21831, 1043, 257, 1994, 13]])       # shape [1, 12]
targets   = torch.tensor([[2402,  257, 640,  11, 257, 7009, 21831, 1043,  257, 1994, 13, 50256]])   # shape [1, 12]
```

### 4.2 Plugging in the Numbers (Next-Token Cross-Entropy)
`GPTModel` outputs raw logits `logits` of shape `[1, 12, 50257]`. Applying softmax at each position $t$ gives the probability of the target token $y_t = x_{t+1}$:

| Step $t$ | Input Token $x_t$ (`id`) | Target Token $y_t$ (`id`) | Raw Logit $z_{t, y_t}$ | Prob $p_\theta(y_t \mid x_{\le t})$ | Token Loss $-\ln p_\theta$ |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 0 | `Once` (`7454`) | ` upon` (`2402`) | `11.42` | `0.82` | `0.198` |
| 1 | ` upon` (`2402`) | ` a` (`257`) | `13.05` | `0.94` | `0.062` |
| 2 | ` a` (`257`) | ` time` (`640`) | `10.18` | `0.71` | `0.342` |
| 3 | ` time` (`640`) | `,` (`11`) | `9.74` | `0.65` | `0.431` |
| ... | ` key` (`1994`) | `.` (`13`) | `12.11` | `0.88` | `0.128` |
| 11 | `.` (`13`) | `<|endoftext|>` (`50256`) | `8.92` | `0.55` | `0.598` |

$$\mathcal{L}_{\mathrm{PT}} = \frac{1}{T}\sum_{t=1}^{T} -\ln p_\theta(y_t \mid x_{\le t}) \approx 0.293\text{ nats/token}, \qquad \mathrm{PPL} = e^{0.293} = 1.34.$$

### 4.3 Raw Output (Model Return Dict, Training Log & Raw Generation)
**Raw PyTorch forward return:**
```python
logits.shape  # torch.Size([1, 12, 50257])
loss          # tensor(0.2932, grad_fn=<NllLossBackward0>)
```

**Raw CLI training output (`scripts/01_pretrain.py`):**
```text
step   1/80 | train_loss=10.8194 | ppl=49981.2 | lr=1.00e-04
step  40/80 | train_loss= 4.1820 | ppl=   65.5 | lr=5.00e-04
step  80/80 | train_loss= 2.6145 | ppl=   13.7 | val_loss=2.7410 | val_ppl=15.5
```

**Raw Inference Input → Raw Inference Output (`GPTModel.generate`):**
```text
RAW INPUT  : "Once upon a time, a tiny fox"
RAW IDS IN : [7454, 2402, 257, 640, 11, 257, 7009, 21831]
RAW IDS OUT: [7454, 2402, 257, 640, 11, 257, 7009, 21831, 5615, 1474, 257, 4171, 7850, 13, 50256]
RAW OUTPUT : "Once upon a time, a tiny fox lived near a blue river.<|endoftext|>"
```
> **Why SFT is needed next:** If you feed a raw question (`"What is the capital of France?"`) to this pre-trained base model, its raw output is often `"What is the capital of Spain?\nWhat is the capital of Italy?"` because it models unconditional document continuation, not assistant Q&A.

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
