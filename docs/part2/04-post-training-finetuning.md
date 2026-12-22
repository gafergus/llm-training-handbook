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

### 2.3 Practical Trade-offs: DPO vs. Online RLHF
- **Strengths:** Simple supervised-style training, stable convergence, low memory (no Critic or RM), pairs seamlessly with LoRA.
- **Limitations:** Strictly *off-policy*—can overfit to static preference datasets and suffer from likelihood displacement (where both $\log \pi(y_w)$ and $\log \pi(y_l)$ decrease while their gap widens). Online/iterative DPO and verifiable RL (Chapters 6–7) mitigate this.

---

## 3. Running Stage 4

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
