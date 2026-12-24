# Chapter 4: Post-Training Fine-Tuning — LoRA, PEFT & Direct Preference Optimization (DPO)

> **Code:** [`src/llm_handbook/algorithms/peft_lora.py`](../../src/llm_handbook/algorithms/peft_lora.py)  
> **Runnable Script:** [`scripts/04_lora_and_dpo.py`](../../scripts/04_lora_and_dpo.py) | **Notebook:** [`notebooks/04_post_training_lora_dpo.ipynb`](../../notebooks/04_post_training_lora_dpo.ipynb)

---

## 1. Parameter-Efficient Fine-Tuning (PEFT) & LoRA

Full fine-tuning updates all $N$ parameters of an LLM. With AdamW, storing fp32 master weights, gradients, first moments, and second moments requires $16 N$ bytes—exceeding 110 GB for a 7B model before activations.

Aghajanyan et al. (2021) observed that pre-trained language models have a very low **intrinsic dimension** when adapting to downstream tasks. Building on this insight, **Low-Rank Adaptation (LoRA)** (Hu et al., 2021) freezes the pre-trained weight matrix $W_0 \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$ and constrains the weight update $\Delta W$ to a rank-$r$ decomposition ($r \ll \min(d_{\mathrm{in}}, d_{\mathrm{out}})$):

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r} B A x, \qquad A \in \mathbb{R}^{r \times d_{\mathrm{in}}},\ B \in \mathbb{R}^{d_{\mathrm{out}} \times r}.$$

### 1.1 Initialization & Zero-Overhead Merging
- **Initialization:** $A$ is initialized with Kaiming-Uniform (or Gaussian) and $B = \mathbf{0}$, guaranteeing $\Delta W = B A = \mathbf{0}$ at step 0 so training begins from the exact pre-trained function.
- **Scaling Factor $\alpha / r$:** Stabilizes hyperparameter transfer when varying rank $r$.
- **Exact Merging (`LoRALinear.merge_weights`):** After training, $W_{\mathrm{merged}} = W_0 + \frac{\alpha}{r} B A$ is folded directly into the base linear weight matrix, yielding **zero extra inference latency**.
- **Extensions:**
  - **QLoRA** (Dettmers et al., 2023): Quantizes frozen $W_0$ to 4-bit NormalFloat (NF4) with double quantization while training bf16 LoRA adapters.
  - **DoRA** (Liu et al., 2024): Decomposes $W$ into magnitude $m \in \mathbb{R}^{d_{\mathrm{out}}}$ and directional component $(W_0 + BA) / \|W_0 + BA\|_c$, closing the gap with full fine-tuning.

### 1.2 Which Layers to Target & Memory Math (7B Model)
Early LoRA papers adapted only `q_proj` and `v_proj`. Subsequent ablations (QLoRA; Biderman et al., 2024, *LoRA Learns Less and Forgets Less*) established that targeting **all linear projections**—attention (`q_proj, k_proj, v_proj, o_proj`) **and** SwiGLU MLP (`gate_proj, up_proj, down_proj`)—matches full fine-tuning much more closely than increasing rank $r$ on attention alone.

| Method (7B Model) | Base Weights | Optimizer States (AdamW) | Gradients | Approx. VRAM (excl. activations) |
| :--- | :---: | :---: | :---: | :---: |
| **Full Fine-Tuning (bf16 + fp32 master)** | 14 GB + 28 GB | 56 GB (`m`, `v`) | 14 GB | **~112 GB** |
| **LoRA ($r=16$, all linear layers, bf16)** | 14 GB (frozen) | ~0.32 GB | ~0.08 GB | **~14.5 GB** |
| **QLoRA (NF4 base + bf16 LoRA $r=16$)** | ~4.2 GB (frozen) | ~0.32 GB | ~0.08 GB | **~5.0 GB** |

- **Practical Hyperparameters:** Start with $r \in \{8, 16, 32\}$, $\alpha = 2r$, dropout `0.05`, and a learning rate **$5\times\text{–}10\times$ higher** than full fine-tuning (e.g., `1e-4` to `3e-4` for LoRA SFT; `5e-6` to `5e-5` for LoRA DPO).

---

## 2. Direct Preference Optimization (DPO)

RLHF with PPO (Chapter 3) requires maintaining four models in memory simultaneously (Actor, Critic, Reference Policy, Reward Model) and tuning sensitive RL hyperparameters. **DPO** (Rafailov et al., 2023) eliminates both the explicit Reward Model and the online RL loop via an exact closed-form reparameterization.

### 2.1 Closed-Form Derivation
Recall the KL-regularized RLHF objective:

$$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \bigl[ r(x, y) \bigr] - \beta \, D_{\mathrm{KL}}\bigl(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\mathrm{ref}}(\cdot \mid x)\bigr).$$

By Gibbs' inequality, this concave functional has a unique closed-form optimal policy:

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\mathrm{ref}}(y \mid x) \exp\!\left( \frac{1}{\beta} r(x, y) \right), \qquad Z(x) = \sum_y \pi_{\mathrm{ref}}(y \mid x) \exp\!\left( \frac{1}{\beta} r(x, y) \right).$$

Rearranging for the reward function $r(x, y)$ in terms of the optimal policy $\pi^*$:

$$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta \log Z(x).$$

Now substitute this expression into the Bradley–Terry preference probability $P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$. Crucially, the intractable partition function $\beta \log Z(x)$ **cancels out exactly**:

$$P^*(y_w \succ y_l \mid x) = \sigma\!\left( \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)} \right).$$

Maximizing the log-likelihood over preference pairs yields the **DPO Loss** (`dpo_loss` in `peft_lora.py`):

$$\mathcal{L}_{\mathrm{DPO}}(\theta; \pi_{\mathrm{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)} \right) \right].$$

### 2.2 Gradient Intuition
Differentiating $\mathcal{L}_{\mathrm{DPO}}$ with respect to $\theta$ gives:

$$\nabla_\theta \mathcal{L}_{\mathrm{DPO}}(\theta) = -\beta \, \mathbb{E}_{(x, y_w, y_l)} \Bigl[ \underbrace{\sigma\!\bigl(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\bigr)}_{\text{higher weight when model is wrong}} \Bigl( \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \Bigr) \Bigr],$$

where $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$ is the **implicit reward**. DPO increases the likelihood of $y_w$ and decreases the likelihood of $y_l$, weighted dynamically by how badly the implicit reward currently misranks the pair.

### 2.3 Step-by-Step DPO Algorithm (`train_dpo` in `peft_lora.py`)
```text
Algorithm: Offline Direct Preference Optimization (DPO) with LoRA
1. Freeze reference policy pi_ref <- pi_sft (or disable LoRA adapters on the same base model!).
2. Attach trainable LoRA adapters to pi_theta (B = 0 so pi_theta == pi_ref at step 0).
3. For each mini-batch of preference triples {(x, y_w, y_l)}:
   a. Mask prompt tokens (-100) so sequence log-probs sum ONLY over response tokens:
        log_pi_w  = sum_{t in y_w} log pi_theta(y_{w,t} | x, y_{w,<t})
        log_pi_l  = sum_{t in y_l} log pi_theta(y_{l,t} | x, y_{l,<t})
   b. Compute frozen reference log-probs (no_grad):
        log_ref_w = sum_{t in y_w} log pi_ref(y_{w,t} | x, y_{w,<t})
        log_ref_l = sum_{t in y_l} log pi_ref(y_{l,t} | x, y_{l,<t})
   c. Compute implicit reward margin:
        logits = beta * ((log_pi_w - log_ref_w) - (log_pi_l - log_ref_l))
   d. DPO loss: L_DPO = -mean(logsigmoid(logits))
   e. Backprop through LoRA adapters only; AdamW step.
4. Call merge_weights() to fold delta_W into W_0 for zero-overhead serving.
```
> **Memory Trick:** When using LoRA, you do **not** even need a second copy of the base model in VRAM for $\pi_{\mathrm{ref}}$—simply toggle the LoRA adapters off (`disable_adapter()`) under `torch.no_grad()` to evaluate $\pi_{\mathrm{ref}}$!

### 2.4 Practical Trade-offs, Likelihood Displacement & Modern Variants
- **Strengths:** Simple supervised-style training, stable convergence, low memory (no Critic or RM), pairs seamlessly with LoRA.
- **Key Failure Mode — Likelihood Displacement:** DPO only constrains the *difference* $\log \pi_\theta(y_w) - \log \pi_\theta(y_l)$. In practice, when $y_w$ and $y_l$ share many tokens, DPO can drive **both** $\log \pi_\theta(y_w)$ and $\log \pi_\theta(y_l)$ downward while widening their gap—causing probability mass to leak onto out-of-distribution garbage tokens!
- **Remedies & Variants:**
  - **DPO + NLL Anchor (`RPO`):** Add a small SFT cross-entropy term $+\lambda_{\mathrm{nll}} \mathcal{L}_{\mathrm{SFT}}(y_w)$ (e.g., $\lambda_{\mathrm{nll}} = 0.1$) to keep $\log \pi_\theta(y_w)$ anchored high.
  - **IPO** (Azar et al., 2023): Replaces $-\log \sigma(\Delta)$ with squared hinge $(\Delta - \frac{1}{2\beta})^2$ to stop overfitting when preference labels are deterministic.
  - **SimPO** (Meng et al., 2024): Uses length-normalized average log-prob $\frac{1}{|y|}\log \pi_\theta(y|x)$ with a target margin $\gamma$, eliminating $\pi_{\mathrm{ref}}$ altogether.
  - **Iterative / Online DPO:** Periodically sample fresh $(y_1, y_2) \sim \pi_\theta$, label them with a verifier/judge, and re-run DPO to eliminate off-policy drift.

---

## 3. Worked Input → Output Examples

### 3.1 LoRA Adapter Forward Pass & Weight Merge (Raw Tensors → Merged Output)

**Raw Input & Layer Shapes (`LoRALinear` on a $4096 \times 4096$ projection with $r = 8,\; \alpha = 16$):**
```python
x       = torch.randn(1, 128, 4096)        # hidden state input
W_0     = torch.nn.Parameter(..., requires_grad=False)  # [4096, 4096] = 16,777,216 frozen params
lora_A  = torch.nn.Parameter(torch.empty(8, 4096))      # 32,768 trainable params (Kaiming init)
lora_B  = torch.nn.Parameter(torch.zeros(4096, 8))      # 32,768 trainable params (zero init)
scale   = alpha / r                                     # 16 / 8 = 2.0
```

**Plugging in the Numbers:**
- Trainable parameter ratio: $\frac{32{,}768 + 32{,}768}{16{,}777{,}216} = \frac{65{,}536}{16{,}777{,}216} = \mathbf{0.39\%}$.
- At step 0 ($B = \mathbf{0}$): $h = x W_0^\top + 2.0 \cdot (x A^\top) \mathbf{0}^\top = x W_0^\top$ (exact identity with base checkpoint).

**Raw Output (Before vs. After `merge_weights()`):**
```python
# During training: two paths (base + low-rank adapter)
h_train  = F.linear(x, W_0) + 2.0 * F.linear(F.linear(x, lora_A), lora_B)  # shape [1, 128, 4096]

# After merge_weights(): W_merged = W_0 + 2.0 * (lora_B @ lora_A)
h_merged = F.linear(x, W_merged)                                           # shape [1, 128, 4096]
assert torch.allclose(h_train, h_merged, atol=1e-5)  # True -> 0 ms inference overhead
```

---

### 3.2 DPO Preference Step (Raw Pair → Implicit Rewards → Raw Output)

**Raw Input Preference Record ($\beta = 0.1$):**
```json
{
  "prompt": "Summarize the difference between TCP and UDP in one sentence.",
  "chosen": "TCP guarantees reliable, ordered delivery via handshakes and acknowledgments, whereas UDP sends low-latency datagrams without delivery guarantees.",
  "rejected": "TCP and UDP are both internet protocols used by computers to send data packets across networks every day."
}
```

**Plugging in the Numbers (`dpo_loss` in `peft_lora.py`):**

| Completion | $\log \pi_\theta(y \mid x)$ | $\log \pi_{\mathrm{ref}}(y \mid x)$ | Log-Ratio $\log \frac{\pi_\theta}{\pi_{\mathrm{ref}}}$ | Implicit Reward $\hat{r}_\theta = \beta \log \frac{\pi_\theta}{\pi_{\mathrm{ref}}}$ |
| :--- | :---: | :---: | :---: | :---: |
| **Chosen ($y_w$)** | `-12.40` | `-14.00` | `+1.60` | **`+0.16`** |
| **Rejected ($y_l$)** | `-16.80` | `-15.00` | `-1.80` | **`-0.18`** |

- Margin: $\hat{r}_w - \hat{r}_l = 0.16 - (-0.18) = +0.34$.
- Loss: $\mathcal{L}_{\mathrm{DPO}} = -\ln \sigma(0.34) = -\ln(0.5842) = \mathbf{0.5375}$.
- Gradient weight: $\sigma(\hat{r}_l - \hat{r}_w) = \sigma(-0.34) = \mathbf{0.4158}$.

**Raw Output (`dpo_loss` return dict, CLI log & Raw Generation):**
```python
{"loss": tensor(0.5375), "chosen_reward": 0.16, "rejected_reward": -0.18, "reward_margin": 0.34, "accuracy": 1.0}
```
```text
[DPO+LoRA] step 30/30 | dpo_loss=0.3812 | reward_margin=+0.64 | pref_acc=87.5% | trainable_params=0.39%
```
```text
RAW OUTPUT (Before DPO — 02_sft.pt):
"TCP and UDP are internet protocols that computers use to transfer packets over networks."

RAW OUTPUT (After LoRA + DPO — 04_dpo_lora.pt):
"TCP provides connection-oriented, ordered delivery with retransmission, while UDP is connectionless and prioritizes low latency over reliability.<|endoftext|>"
```

---

## 4. Running Stage 4

```bash
python scripts/04_lora_and_dpo.py \
    --init-from checkpoints/02_sft.pt \
    --lora-rank 8 \
    --lora-steps 30 \
    --dpo-steps 30
```

---

## References
1. Hu, E. J., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
2. Dettmers, T., et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS.
3. Rafailov, R., et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS.
4. Liu, S.-Y., et al. (2024). *DoRA: Weight-Decomposed Low-Rank Adaptation*. ICML.
