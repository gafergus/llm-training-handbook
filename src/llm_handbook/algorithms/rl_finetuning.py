"""Stage 6 (Post-Training): RL Fine-Tuning (RFT / STaR) & REINFORCE Leave-One-Out (RLOO).

Covers critic-free reinforcement learning with verifiable rewards (RLVR):
1. Verifiable Math Reward Function:
   Checks exact numeric equivalence against GSM8K ground truth + structured format tags.
2. Rejection Sampling Fine-Tuning (RFT / STaR; Zelikman et al., 2022; Yuan et al., 2023):
   Sample K rollouts per prompt, retain rollouts passing the verifier (R >= threshold),
   and perform supervised fine-tuning on the verified trajectories.
3. REINFORCE Leave-One-Out (RLOO; Kool et al., 2019; Ahmadian et al., 2024):
   Sample K completions {y_1, ..., y_K} ~ pi_theta(. | x) with rewards {r_1, ..., r_K}.
   For each completion i, use the unbiased leave-one-out baseline:
       b_i = (1 / (K - 1)) * sum_{j != i} r_j
       A_i = r_i - b_i
   Policy gradient loss with optional KL regularization to pi_ref:
       L_RLOO = - (1 / K) * sum_{i=1}^K [ A_i * log pi_theta(y_i | x) ] + beta * KL
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from llm_handbook.algorithms.pretrain import build_adamw
from llm_handbook.algorithms.sft import SFTConfig, train_sft
from llm_handbook.data import MathProblem, SFTDataset, extract_gsm8k_answer
from llm_handbook.device import DeviceConfig
from llm_handbook.model import GPTModel
from llm_handbook.tokenizer import ChatTokenizer


MATH_SYSTEM_PROMPT = (
    "Solve the math problem step by step. Put your reasoning inside "
    "<reasoning>...</reasoning> and your final numeric answer inside <answer>...</answer>."
)


def math_verifiable_reward(completion: str, ground_truth: str) -> dict[str, float]:
    """Deterministic verifiable reward for GSM8K math problems.

    Returns:
        dict with keys: 'total', 'correctness' (0.0 or 1.0), 'format' (0.0 to 0.25)
    """
    format_score = 0.0
    if re.search(r"<reasoning>.*?</reasoning>", completion, re.DOTALL | re.IGNORECASE):
        format_score += 0.1
    if re.search(r"<answer>\s*[-+]?\d+(?:,\d+)*(?:\.\d+)?\s*</answer>", completion, re.IGNORECASE):
        format_score += 0.15

    pred = extract_gsm8k_answer(completion)
    correct = 0.0
    if pred is not None:
        try:
            if abs(float(pred) - float(ground_truth)) < 1e-6:
                correct = 1.0
        except ValueError:
            if pred.strip() == ground_truth.strip():
                correct = 1.0

    return {
        "total": correct + format_score,
        "correctness": correct,
        "format": format_score,
    }


def compute_rloo_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """Compute unbiased Leave-One-Out advantages for a group of K rewards.

    Args:
        rewards: Tensor of shape (K,) or (B, K) with K >= 2.
    Returns:
        Tensor of same shape where A_i = r_i - mean_{j != i}(r_j).
    """
    k = rewards.size(-1)
    if k < 2:
        return torch.zeros_like(rewards)
    total = rewards.sum(dim=-1, keepdim=True)
    baseline = (total - rewards) / float(k - 1)
    return rewards - baseline


@dataclass
class RFTConfig:
    samples_per_prompt: int = 4
    max_new_tokens: int = 40
    temperature: float = 0.9
    reward_threshold: float = 0.15
    sft_steps: int = 20
    sft_lr: float = 5e-5


def run_rejection_sampling_ft(
    model: GPTModel,
    problems: list[MathProblem],
    tokenizer: ChatTokenizer,
    device_cfg: DeviceConfig,
    cfg: RFTConfig,
    verbose: bool = True,
) -> dict[str, float]:
    """Rejection Sampling Fine-Tuning (RFT / STaR): sample, verify, filter, and SFT."""
    model.to(device_cfg.device)
    model.eval()

    accepted_rows: list[dict[str, str]] = []
    total_rollouts = 0
    exact_hits = 0
    max_prompt_len = max(16, model.config.max_seq_len - cfg.max_new_tokens - 1)

    with torch.no_grad():
        for prob in problems:
            prompt_text = tokenizer.format_prompt(prob.question, system=MATH_SYSTEM_PROMPT)
            p_ids = tokenizer.encode(prompt_text, add_eos=False)[:max_prompt_len]
            p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device_cfg.device)

            for _ in range(cfg.samples_per_prompt):
                gen = model.generate(
                    p_tensor,
                    max_new_tokens=cfg.max_new_tokens,
                    temperature=cfg.temperature,
                    eos_token_id=tokenizer.eos_token_id,
                    do_sample=True,
                )
                completion = tokenizer.decode(gen[0, len(p_ids) :])
                score = math_verifiable_reward(completion, prob.ground_truth)
                total_rollouts += 1
                if score["correctness"] > 0.5:
                    exact_hits += 1
                if score["total"] >= cfg.reward_threshold:
                    accepted_rows.append(
                        {"instruction": prob.question, "input": "", "output": completion.strip()}
                    )

    # If tiny untrained model had zero verified rollouts, fall back to ground-truth bootstrap (STaR rationalization)
    bootstrapped = False
    if not accepted_rows:
        bootstrapped = True
        for prob in problems[: min(16, len(problems))]:
            accepted_rows.append(
                {
                    "instruction": prob.question,
                    "input": "",
                    "output": f"<reasoning>{prob.solution}</reasoning>\n<answer>{prob.ground_truth}</answer>",
                }
            )

    if verbose:
        print(
            f"[RFT] sampled={total_rollouts} | exact_correct={exact_hits} | "
            f"accepted={len(accepted_rows)} | star_bootstrap={bootstrapped}"
        )

    ds = SFTDataset(accepted_rows, tokenizer, max_seq_len=model.config.max_seq_len)
    if len(ds) > 0:
        sft_cfg = SFTConfig(
            batch_size=min(8, len(ds)),
            max_steps=cfg.sft_steps,
            lr=cfg.sft_lr,
            min_lr=cfg.sft_lr * 0.2,
            warmup_steps=max(1, cfg.sft_steps // 5),
            eval_every=cfg.sft_steps,
            log_every=max(1, cfg.sft_steps // 4),
        )
        train_sft(model, ds, ds, tokenizer.pad_token_id, device_cfg, sft_cfg, verbose=verbose)

    return {
        "total_rollouts": float(total_rollouts),
        "exact_hits": float(exact_hits),
        "accepted": float(len(accepted_rows)),
        "bootstrapped": float(bootstrapped),
    }


@dataclass
class RLOOConfig:
    total_updates: int = 12
    prompts_per_update: int = 2
    k_samples: int = 4
    max_new_tokens: int = 32
    lr: float = 2e-5
    kl_coef: float = 0.04
    temperature: float = 0.9
    grad_clip: float = 1.0


def train_rloo(
    policy_model: GPTModel,
    problems: list[MathProblem],
    tokenizer: ChatTokenizer,
    device_cfg: DeviceConfig,
    cfg: RLOOConfig,
    verbose: bool = True,
) -> list[dict[str, float]]:
    """Train policy with REINFORCE Leave-One-Out (RLOO) using verifiable math rewards."""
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

        policy_model.eval()
        with torch.no_grad():
            for prob in batch_probs:
                prompt_text = tokenizer.format_prompt(prob.question, system=MATH_SYSTEM_PROMPT)
                p_ids = tokenizer.encode(prompt_text, add_eos=False)[:max_prompt_len]
                p_tensor = torch.tensor([p_ids] * cfg.k_samples, dtype=torch.long, device=device_cfg.device)
                gens = policy_model.generate(
                    p_tensor,
                    max_new_tokens=cfg.max_new_tokens,
                    temperature=cfg.temperature,
                    eos_token_id=tokenizer.eos_token_id,
                    do_sample=True,
                )
                for g in range(cfg.k_samples):
                    seq = gens[g].tolist()
                    if len(seq) <= len(p_ids):
                        seq.append(tokenizer.eos_token_id)
                    comp = tokenizer.decode(seq[len(p_ids) :])
                    score = math_verifiable_reward(comp, prob.ground_truth)["total"]
                    seqs.append(seq)
                    p_lens.append(len(p_ids))
                    raw_rewards.append(score)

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

        # Shape rewards as (prompts_per_update, k_samples) for group-wise LOO baseline
        rew_tensor = torch.tensor(raw_rewards, device=device_cfg.device, dtype=torch.float32).view(
            cfg.prompts_per_update, cfg.k_samples
        )
        adv = compute_rloo_advantages(rew_tensor).reshape(-1)  # (B,)

        with torch.no_grad():
            ref_logp = ref_policy.sequence_logprobs(seq_ids, attention_mask=attn_mask)

        policy_model.train()
        pol_logp = policy_model.sequence_logprobs(seq_ids, attention_mask=attn_mask)

        # Sequence-level average log-prob & KL penalty
        tok_counts = resp_mask.sum(dim=-1).clamp(min=1.0)
        seq_logp = (pol_logp * resp_mask).sum(dim=-1) / tok_counts
        kl_per_tok = (pol_logp - ref_logp) * resp_mask
        mean_kl = kl_per_tok.sum() / resp_mask.sum().clamp(min=1.0)

        pg_loss = -(adv.detach() * seq_logp).mean()
        loss = pg_loss + cfg.kl_coef * mean_kl

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_model.parameters(), cfg.grad_clip)
        optimizer.step()

        rec = {
            "update": float(update),
            "reward": float(rew_tensor.mean().item()),
            "kl": float(mean_kl.item()),
            "loss": float(loss.item()),
        }
        history.append(rec)
        if verbose:
            print(
                f"[RLOO] update {update:3d}/{cfg.total_updates} | "
                f"mean_reward={rec['reward']:.3f} | kl={rec['kl']:+.4f} | loss={rec['loss']:+.4f}"
            )
    return history
