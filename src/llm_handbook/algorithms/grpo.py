"""Stage 7 (Post-Training): Group Relative Policy Optimization (GRPO).

Introduced in DeepSeekMath (Shao et al., 2024) and scaled to reasoning models in
DeepSeek-R1 (DeepSeek-AI, 2025).

Key innovations over PPO:
1. Critic-Free Advantage Estimation:
   For each prompt q, sample a group of G completions {o_1, ..., o_G} ~ pi_{theta_old}(.|q)
   and compute scalar rewards {r_1, ..., r_G}. Normalize within the group:
       A_hat_i = (r_i - mean(r)) / (std(r) + eps)
   This eliminates the Value Network (Critic) entirely, cutting memory & compute nearly in half.

2. Clipped Importance-Sampling Surrogate + Unbiased Schulman k3 KL Estimator:
   For each token t in completion o_i:
       rho_{i,t}(theta) = exp(log pi_theta(o_{i,t}) - log pi_{theta_old}(o_{i,t}))
       L_clip = min(rho * A_hat_i, clip(rho, 1 - eps, 1 + eps) * A_hat_i)
       D_KL^{k3}(pi_theta || pi_ref) = exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1
   Notice D_KL^{k3} is guaranteed non-negative (>= 0) and is an unbiased estimator of KL(pi_theta || pi_ref).
   Objective:
       J_GRPO(theta) = E[ (1/G) sum_i (1/|o_i|) sum_t ( L_clip(i, t) - beta * D_KL^{k3}(i, t) ) ]
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch

from llm_handbook.algorithms.pretrain import build_adamw
from llm_handbook.algorithms.rl_finetuning import MATH_SYSTEM_PROMPT, math_verifiable_reward
from llm_handbook.data import MathProblem
from llm_handbook.device import DeviceConfig
from llm_handbook.model import GPTModel
from llm_handbook.tokenizer import ChatTokenizer


@dataclass
class GRPOConfig:
    total_updates: int = 12
    prompts_per_update: int = 2
    group_size: int = 4  # G completions per prompt
    max_new_tokens: int = 32
    grpo_epochs: int = 2  # inner PPO-style optimization epochs per rollout batch
    lr: float = 2e-5
    beta: float = 0.04  # KL penalty weight
    clip_eps: float = 0.2
    temperature: float = 0.9
    grad_clip: float = 1.0


def compute_grpo_advantages(group_rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute critic-free group-relative z-score advantages.

    Args:
        group_rewards: Tensor of shape (num_prompts, group_size) or (group_size,)
    Returns:
        Normalized advantages of identical shape.
    """
    mean = group_rewards.mean(dim=-1, keepdim=True)
    std = group_rewards.std(dim=-1, unbiased=False, keepdim=True)
    return (group_rewards - mean) / (std + eps)


def schulman_k3_kl(logp_policy: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """Schulman's unbiased, non-negative k3 estimator for KL(pi_theta || pi_ref):
        r - log(r) - 1,   where r = pi_ref / pi_theta = exp(logp_ref - logp_policy).
    """
    log_ratio = (logp_ref - logp_policy).clamp(-10.0, 10.0)
    return torch.exp(log_ratio) - log_ratio - 1.0


def grpo_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_eps: float = 0.2,
    beta: float = 0.04,
) -> tuple[torch.Tensor, float, float]:
    """Compute token-level GRPO loss, mean KL, and clip fraction.

    Args:
        new_logprobs:  (B, T) log pi_theta(o_{i,t} | q, o_{i,<t})
        old_logprobs:  (B, T) detached log pi_{theta_old}
        ref_logprobs:  (B, T) detached log pi_ref
        advantages:    (B,)   group-normalized scalar advantage per completion
        response_mask: (B, T) 1.0 on response tokens, 0.0 on prompt/padding
    """
    log_ratio = (new_logprobs - old_logprobs).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)

    adv_expanded = advantages.unsqueeze(-1)  # (B, 1)
    surr1 = ratio * adv_expanded
    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_expanded
    pg_term = torch.minimum(surr1, surr2)

    kl_term = schulman_k3_kl(new_logprobs, ref_logprobs)
    per_token_obj = pg_term - beta * kl_term

    # Per-sequence average over response tokens, then batch average (exact DeepSeekMath Eq. 3)
    seq_lens = response_mask.sum(dim=-1).clamp(min=1.0)
    seq_obj = (per_token_obj * response_mask).sum(dim=-1) / seq_lens
    loss = -seq_obj.mean()

    mean_kl = float(((kl_term * response_mask).sum() / response_mask.sum().clamp(min=1.0)).item())
    clipped = ((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).float()
    clip_frac = float(((clipped * response_mask).sum() / response_mask.sum().clamp(min=1.0)).item())
    return loss, mean_kl, clip_frac


def train_grpo(
    policy_model: GPTModel,
    problems: list[MathProblem],
    tokenizer: ChatTokenizer,
    device_cfg: DeviceConfig,
    cfg: GRPOConfig,
    verbose: bool = True,
) -> list[dict[str, float]]:
    """Run critic-free GRPO training with verifiable math rewards."""
    ref_policy = copy.deepcopy(policy_model).to(device_cfg.device)
    ref_policy.eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    policy_model.to(device_cfg.device)
    optimizer = build_adamw(policy_model, lr=cfg.lr, weight_decay=0.0)
    history: list[dict[str, float]] = []
    max_prompt_len = max(16, policy_model.config.max_seq_len - cfg.max_new_tokens - 1)

    prob_idx = 0
    for update in range(1, cfg.total_updates + 1):
        batch_probs = [
            problems[(prob_idx + i) % len(problems)] for i in range(cfg.prompts_per_update)
        ]
        prob_idx += cfg.prompts_per_update

        seqs: list[list[int]] = []
        p_lens: list[int] = []
        raw_rewards: list[float] = []
        correctness_hits = 0

        # 1. Sample G rollouts per prompt under pi_{theta_old}
        policy_model.eval()
        with torch.no_grad():
            for prob in batch_probs:
                prompt_text = tokenizer.format_prompt(prob.question, system=MATH_SYSTEM_PROMPT)
                p_ids = tokenizer.encode(prompt_text, add_eos=False)[:max_prompt_len]
                p_tensor = torch.tensor(
                    [p_ids] * cfg.group_size, dtype=torch.long, device=device_cfg.device
                )
                gens = policy_model.generate(
                    p_tensor,
                    max_new_tokens=cfg.max_new_tokens,
                    temperature=cfg.temperature,
                    eos_token_id=tokenizer.eos_token_id,
                    do_sample=True,
                )
                for g in range(cfg.group_size):
                    seq = gens[g].tolist()
                    if len(seq) <= len(p_ids):
                        seq.append(tokenizer.eos_token_id)
                    comp = tokenizer.decode(seq[len(p_ids) :])
                    scores = math_verifiable_reward(comp, prob.ground_truth)
                    seqs.append(seq)
                    p_lens.append(len(p_ids))
                    raw_rewards.append(scores["total"])
                    if scores["correctness"] > 0.5:
                        correctness_hits += 1

        seq_ids, attn_mask = tokenizer.pad_batch(seqs, left_pad=False)
        seq_ids = seq_ids.to(device_cfg.device)
        attn_mask = attn_mask.to(device_cfg.device)
        bsz, total_len = seq_ids.shape
        action_len = total_len - 1

        resp_mask = torch.zeros((bsz, action_len), device=device_cfg.device, dtype=torch.float32)
        for i, (seq, p_len) in enumerate(zip(seqs, p_lens)):
            start = max(0, p_len - 1)
            end = min(action_len, len(seq) - 1)
            resp_mask[i, start : max(start + 1, end)] = 1.0

        # 2. Compute group-relative normalized advantages
        group_rew = torch.tensor(raw_rewards, device=device_cfg.device, dtype=torch.float32).view(
            cfg.prompts_per_update, cfg.group_size
        )
        advantages = compute_grpo_advantages(group_rew).reshape(-1)

        with torch.no_grad():
            old_logprobs = policy_model.sequence_logprobs(seq_ids, attention_mask=attn_mask)
            ref_logprobs = ref_policy.sequence_logprobs(seq_ids, attention_mask=attn_mask)

        # 3. Inner GRPO optimization epochs
        policy_model.train()
        last_loss, last_kl, last_clip = 0.0, 0.0, 0.0
        for _ in range(cfg.grpo_epochs):
            new_logprobs = policy_model.sequence_logprobs(seq_ids, attention_mask=attn_mask)
            loss, mean_kl, clip_frac = grpo_loss(
                new_logprobs,
                old_logprobs,
                ref_logprobs,
                advantages,
                resp_mask,
                clip_eps=cfg.clip_eps,
                beta=cfg.beta,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), cfg.grad_clip)
            optimizer.step()

            last_loss = float(loss.item())
            last_kl = mean_kl
            last_clip = clip_frac

        rec = {
            "update": float(update),
            "reward": float(group_rew.mean().item()),
            "acc": correctness_hits / float(bsz),
            "kl": last_kl,
            "clip_frac": last_clip,
            "loss": last_loss,
        }
        history.append(rec)
        if verbose:
            print(
                f"[GRPO] update {update:3d}/{cfg.total_updates} | "
                f"reward={rec['reward']:.3f} | acc={rec['acc']:.1%} | "
                f"kl={rec['kl']:.4f} | clip={rec['clip_frac']:.2%} | loss={rec['loss']:+.4f}"
            )
    return history
