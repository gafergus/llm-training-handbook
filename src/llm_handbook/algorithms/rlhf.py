"""Stage 3: Reward Modeling (Bradley-Terry) & RLHF with PPO-Clip + GAE.

Part A - Reward Model:
    Under the Bradley-Terry preference model:
        P(y_w > y_l | x) = sigmoid(r_phi(x, y_w) - r_phi(x, y_l))
    Minimize:
        L_RM(phi) = - E_{(x, y_w, y_l)} [ log sigmoid(r_phi(x, y_w) - r_phi(x, y_l)) ]

Part B - PPO-Clip RLHF:
    Maximize the KL-regularized expected reward:
        J(theta) = E_{x ~ D, y ~ pi_theta(.|x)} [ r_phi(x, y) - beta * KL(pi_theta || pi_ref) ]
    Implemented with:
    - Per-token KL penalty shaped into the token rewards: r_t = -beta * (log pi_theta - log pi_ref)
    - Terminal scalar reward from r_phi(x, y) placed at the final response token
    - Generalized Advantage Estimation (GAE(lambda)) using a learned token-level Value Head
    - PPO-Clip surrogate objective + clipped value loss + entropy bonus
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from llm_handbook.algorithms.pretrain import build_adamw
from llm_handbook.data import make_preference_collate_fn
from llm_handbook.device import DeviceConfig, inference_mode_eval
from llm_handbook.model import ActorCriticModel, GPTModel, RewardModel
from llm_handbook.tokenizer import ChatTokenizer


@dataclass
class RewardModelConfig:
    batch_size: int = 8
    max_steps: int = 40
    lr: float = 5e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    margin: float = 0.0
    log_every: int = 10


def bradley_terry_loss(
    chosen_rewards: torch.Tensor,
    rejected_rewards: torch.Tensor,
    margin: float = 0.0,
) -> tuple[torch.Tensor, float, float]:
    """Compute Bradley-Terry pairwise preference loss, accuracy, and mean reward margin."""
    diff = chosen_rewards - rejected_rewards - margin
    loss = -F.logsigmoid(diff).mean()
    accuracy = float((chosen_rewards > rejected_rewards).float().mean().item())
    mean_margin = float((chosen_rewards - rejected_rewards).mean().item())
    return loss, accuracy, mean_margin


def train_reward_model(
    reward_model: RewardModel,
    train_dataset: Dataset,
    val_dataset: Dataset,
    pad_token_id: int,
    device_cfg: DeviceConfig,
    cfg: RewardModelConfig,
    verbose: bool = True,
) -> dict[str, list[dict[str, float]]]:
    """Train a Bradley-Terry scalar Reward Model on preference pairs."""
    reward_model.to(device_cfg.device)
    reward_model.train()

    collate_fn = make_preference_collate_fn(pad_token_id)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=device_cfg.pin_memory,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=device_cfg.pin_memory,
        num_workers=0,
    )

    optimizer = build_adamw(reward_model, lr=cfg.lr, weight_decay=cfg.weight_decay)
    history: dict[str, list[dict[str, float]]] = {"train": [], "val": []}
    data_iter = iter(train_loader)

    for step in range(1, cfg.max_steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        c_ids = batch["chosen_ids"].to(device_cfg.device)
        c_mask = batch["chosen_mask"].to(device_cfg.device)
        r_ids = batch["rejected_ids"].to(device_cfg.device)
        r_mask = batch["rejected_mask"].to(device_cfg.device)

        optimizer.zero_grad(set_to_none=True)
        with device_cfg.autocast():
            r_chosen = reward_model(c_ids, attention_mask=c_mask)
            r_rejected = reward_model(r_ids, attention_mask=r_mask)
            loss, acc, mean_margin = bradley_terry_loss(r_chosen, r_rejected, margin=cfg.margin)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(reward_model.parameters(), cfg.grad_clip)
        optimizer.step()

        history["train"].append(
            {"step": float(step), "loss": float(loss.item()), "acc": acc, "margin": mean_margin}
        )
        if verbose and (step == 1 or step % cfg.log_every == 0 or step == cfg.max_steps):
            print(
                f"[RewardModel] step {step:4d}/{cfg.max_steps} | "
                f"loss={loss.item():.4f} | pref_acc={acc:.2%} | margin={mean_margin:+.3f}"
            )

    # Final validation evaluation
    val_accs, val_losses = [], []
    with inference_mode_eval(reward_model):
        for batch in val_loader:
            c_ids = batch["chosen_ids"].to(device_cfg.device)
            c_mask = batch["chosen_mask"].to(device_cfg.device)
            r_ids = batch["rejected_ids"].to(device_cfg.device)
            r_mask = batch["rejected_mask"].to(device_cfg.device)
            r_chosen = reward_model(c_ids, attention_mask=c_mask)
            r_rejected = reward_model(r_ids, attention_mask=r_mask)
            v_loss, v_acc, _ = bradley_terry_loss(r_chosen, r_rejected)
            val_losses.append(float(v_loss.item()))
            val_accs.append(v_acc)
    if val_losses:
        val_rec = {
            "val_loss": sum(val_losses) / len(val_losses),
            "val_acc": sum(val_accs) / len(val_accs),
        }
        history["val"].append(val_rec)
        if verbose:
            print(
                f"  -> [RewardModel Eval] val_loss={val_rec['val_loss']:.4f} | "
                f"val_pref_acc={val_rec['val_acc']:.2%}"
            )
    return history


@dataclass
class PPOConfig:
    total_updates: int = 12
    rollout_batch_size: int = 4
    max_new_tokens: int = 32
    ppo_epochs: int = 2
    lr: float = 2e-5
    kl_coef: float = 0.05
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    grad_clip: float = 1.0
    temperature: float = 0.9


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE) over masked response tokens.

    Args:
        rewards: (B, T) token-level shaped rewards
        values:  (B, T) critic value estimates V(s_t)
        mask:    (B, T) 1.0 on response tokens, 0.0 on prompt/padding tokens
    Returns:
        (advantages, returns) each of shape (B, T)
    """
    bsz, seq_len = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(bsz, device=rewards.device, dtype=rewards.dtype)

    for t in reversed(range(seq_len)):
        next_val = values[:, t + 1] if t + 1 < seq_len else torch.zeros_like(values[:, t])
        next_mask = mask[:, t + 1] if t + 1 < seq_len else torch.zeros_like(mask[:, t])
        delta = rewards[:, t] + gamma * next_val * next_mask - values[:, t]
        last_gae = delta + gamma * gae_lambda * next_mask * last_gae
        last_gae = last_gae * mask[:, t]
        advantages[:, t] = last_gae

    returns = advantages + values
    return advantages, returns


def train_ppo_rlhf(
    policy_model: GPTModel,
    reward_model: RewardModel,
    prompts: list[str],
    tokenizer: ChatTokenizer,
    device_cfg: DeviceConfig,
    cfg: PPOConfig,
    verbose: bool = True,
) -> tuple[GPTModel, list[dict[str, float]]]:
    """Run online PPO-Clip RLHF optimization against a frozen reference policy & reward model."""
    # Freeze reference policy (pi_ref) and reward model (r_phi)
    ref_policy = copy.deepcopy(policy_model).to(device_cfg.device)
    ref_policy.eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    reward_model.to(device_cfg.device)
    reward_model.eval()
    for p in reward_model.parameters():
        p.requires_grad_(False)

    actor_critic = ActorCriticModel(policy_model).to(device_cfg.device)
    optimizer = build_adamw(actor_critic, lr=cfg.lr, weight_decay=0.0)
    history: list[dict[str, float]] = []

    prompt_idx = 0
    for update in range(1, cfg.total_updates + 1):
        # 1. Sample a mini-batch of prompts and collect rollouts from current policy
        batch_prompts = [
            prompts[(prompt_idx + i) % len(prompts)] for i in range(cfg.rollout_batch_size)
        ]
        prompt_idx += cfg.rollout_batch_size

        rollout_seqs: list[list[int]] = []
        prompt_lens: list[int] = []
        max_prompt_len = max(16, policy_model.config.max_seq_len - cfg.max_new_tokens - 1)

        actor_critic.eval()
        with torch.no_grad():
            for p_text in batch_prompts:
                formatted = tokenizer.format_prompt(p_text)
                p_ids = tokenizer.encode(formatted, add_eos=False)[:max_prompt_len]
                p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device_cfg.device)
                gen = actor_critic.policy.generate(
                    p_tensor,
                    max_new_tokens=cfg.max_new_tokens,
                    temperature=cfg.temperature,
                    eos_token_id=tokenizer.eos_token_id,
                    do_sample=True,
                )
                seq = gen[0].tolist()
                if len(seq) <= len(p_ids):
                    seq.append(tokenizer.eos_token_id)
                rollout_seqs.append(seq)
                prompt_lens.append(len(p_ids))

        seq_ids, attn_mask = tokenizer.pad_batch(rollout_seqs, left_pad=False)
        seq_ids = seq_ids.to(device_cfg.device)
        attn_mask = attn_mask.to(device_cfg.device)
        bsz, total_len = seq_ids.shape
        action_len = total_len - 1  # Shifted next-token actions

        # Response mask over action positions [0 .. total_len - 2]
        resp_mask = torch.zeros((bsz, action_len), device=device_cfg.device, dtype=torch.float32)
        last_action_indices = []
        for i, (seq, p_len) in enumerate(zip(rollout_seqs, prompt_lens)):
            start = max(0, p_len - 1)
            end = min(action_len, len(seq) - 1)
            if end > start:
                resp_mask[i, start:end] = 1.0
                last_action_indices.append(end - 1)
            else:
                resp_mask[i, max(0, end - 1)] = 1.0
                last_action_indices.append(max(0, end - 1))

        # 2. Compute old log-probs, ref log-probs, values, and terminal rewards
        with torch.no_grad():
            old_logits, old_values_full = actor_critic(seq_ids, attention_mask=attn_mask)
            old_logp_all = F.log_softmax(old_logits[:, :-1, :].float(), dim=-1)
            actions = seq_ids[:, 1:]
            old_logprobs = old_logp_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            old_values = old_values_full[:, :-1].float()

            ref_logprobs = ref_policy.sequence_logprobs(seq_ids, attention_mask=attn_mask)
            seq_rewards = reward_model(seq_ids, attention_mask=attn_mask).float()

            # Token-level KL penalty + terminal reward
            kl_per_tok = old_logprobs - ref_logprobs
            token_rewards = -cfg.kl_coef * kl_per_tok * resp_mask
            for i, last_idx in enumerate(last_action_indices):
                token_rewards[i, last_idx] += seq_rewards[i]

            advantages, returns = compute_gae(
                token_rewards, old_values, resp_mask, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda
            )
            # Normalize advantages across active response tokens
            active_adv = advantages[resp_mask > 0.5]
            if active_adv.numel() > 1:
                adv_mean = active_adv.mean()
                adv_std = active_adv.std(unbiased=False).clamp(min=1e-6)
                advantages = ((advantages - adv_mean) / adv_std) * resp_mask

        # 3. PPO optimization epochs
        actor_critic.train()
        last_pg_loss = 0.0
        last_vf_loss = 0.0
        for _ in range(cfg.ppo_epochs):
            logits, values_full = actor_critic(seq_ids, attention_mask=attn_mask)
            logp_all = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            probs_all = logp_all.exp()
            entropy = -(probs_all * logp_all).sum(dim=-1)

            new_logprobs = logp_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            new_values = values_full[:, :-1].float()

            log_ratio = (new_logprobs - old_logprobs).clamp(-10.0, 10.0)
            ratio = log_ratio.exp()

            surr1 = ratio * advantages
            surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advantages
            pg_loss = -((torch.minimum(surr1, surr2) * resp_mask).sum() / resp_mask.sum().clamp(min=1.0))

            vf_loss = 0.5 * (((new_values - returns).pow(2) * resp_mask).sum() / resp_mask.sum().clamp(min=1.0))
            ent_bonus = (entropy * resp_mask).sum() / resp_mask.sum().clamp(min=1.0)

            loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * ent_bonus

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_critic.parameters(), cfg.grad_clip)
            optimizer.step()

            last_pg_loss = float(pg_loss.item())
            last_vf_loss = float(vf_loss.item())

        mean_kl = float(((kl_per_tok * resp_mask).sum() / resp_mask.sum().clamp(min=1.0)).item())
        mean_rew = float(seq_rewards.mean().item())
        rec = {
            "update": float(update),
            "reward": mean_rew,
            "kl": mean_kl,
            "pg_loss": last_pg_loss,
            "vf_loss": last_vf_loss,
        }
        history.append(rec)
        if verbose:
            print(
                f"[PPO-RLHF] update {update:3d}/{cfg.total_updates} | "
                f"reward={mean_rew:+.3f} | kl={mean_kl:+.4f} | "
                f"pg_loss={last_pg_loss:+.4f} | vf_loss={last_vf_loss:.4f}"
            )

    return actor_critic.policy, history
