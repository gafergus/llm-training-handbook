"""Comprehensive unit & mathematical invariant tests for llm-training-handbook."""

from __future__ import annotations

import copy
import math

import pytest
import torch

from llm_handbook.algorithms.distillation import distillation_divergence
from llm_handbook.algorithms.grpo import compute_grpo_advantages, grpo_loss, schulman_k3_kl
from llm_handbook.algorithms.peft_lora import LoRALinear, dpo_loss, inject_lora, merge_lora_weights
from llm_handbook.algorithms.rl_finetuning import compute_rloo_advantages, math_verifiable_reward
from llm_handbook.algorithms.rlhf import bradley_terry_loss, compute_gae
from llm_handbook.device import get_device_config, seed_everything
from llm_handbook.model import ActorCriticModel, GPTModel, ModelConfig, RewardModel
from llm_handbook.tokenizer import ChatTokenizer


def _tiny_model(vocab_size: int = 257) -> GPTModel:
    cfg = ModelConfig(
        vocab_size=vocab_size,
        max_seq_len=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=176,
    )
    return GPTModel(cfg)


def test_device_auto_detection() -> None:
    cfg = get_device_config("auto", "auto")
    assert cfg.device.type in {"cuda", "mps", "cpu"}
    assert isinstance(cfg.summary(), str)


def test_gpt_forward_and_kv_cache_equivalence() -> None:
    seed_everything(0)
    model = _tiny_model()
    model.eval()
    ids = torch.randint(0, 200, (2, 12))

    # Full forward pass
    with torch.no_grad():
        full_logits = model(ids)["logits"]

        # Incremental KV-cache pass: prefill first 8 tokens, then 4 tokens one-by-one
        prefill = model(ids[:, :8])
        caches = prefill["kv_caches"]
        step_logits = [prefill["logits"]]
        for t in range(8, 12):
            out = model(ids[:, t : t + 1], kv_caches=caches)
            caches = out["kv_caches"]
            step_logits.append(out["logits"])
        cached_logits = torch.cat(step_logits, dim=1)

    assert torch.allclose(full_logits, cached_logits, atol=1e-4, rtol=1e-4)


def test_sft_assistant_only_loss_masking() -> None:
    tok = ChatTokenizer()
    ex = tok.encode_sft_example(
        instruction="What is 2 + 2?",
        response="4",
        max_seq_len=128,
    )
    assert all(lbl == -100 for lbl in ex.labels[: ex.prompt_len])
    assert ex.labels[ex.prompt_len :] == ex.input_ids[ex.prompt_len :]
    assert ex.input_ids[-1] == tok.eos_token_id


def test_bradley_terry_and_gae_invariants() -> None:
    chosen = torch.tensor([2.0, 1.5, 3.0])
    rejected = torch.tensor([0.5, -0.5, 1.0])
    loss, acc, margin = bradley_terry_loss(chosen, rejected)
    assert acc == 1.0
    assert margin > 0.0
    assert loss.item() > 0.0

    # GAE with lambda=1, gamma=1 should equal Monte Carlo return minus V(s_t)
    rewards = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    values = torch.tensor([[0.2, 0.3, 0.4, 0.0]])
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    adv, ret = compute_gae(rewards, values, mask, gamma=1.0, gae_lambda=1.0)
    assert torch.allclose(ret[0, :3], torch.tensor([1.0, 1.0, 1.0]), atol=1e-5)
    assert adv[0, 3].item() == 0.0


def test_lora_zero_init_and_exact_merge() -> None:
    seed_everything(1)
    model = _tiny_model()
    model.eval()
    x = torch.randint(0, 200, (2, 10))
    with torch.no_grad():
        base_logits = model(x)["logits"].clone()

    replaced = inject_lora(model, rank=4, alpha=8.0)
    assert len(replaced) > 0
    # At init, B = 0 so LoRA output must match base model identically
    with torch.no_grad():
        init_lora_logits = model(x)["logits"]
    assert torch.allclose(base_logits, init_lora_logits, atol=1e-5)

    # Perturb B and verify merged weights match unmerged forward pass exactly
    for m in model.modules():
        if isinstance(m, LoRALinear):
            with torch.no_grad():
                m.lora_B.normal_(0.0, 0.05)

    with torch.no_grad():
        unmerged_logits = model(x)["logits"].clone()
    merge_lora_weights(model)
    with torch.no_grad():
        merged_logits = model(x)["logits"]
    assert torch.allclose(unmerged_logits, merged_logits, atol=1e-5)


def test_dpo_loss_prefers_higher_chosen_margin() -> None:
    pol_c = torch.tensor([-5.0, -4.0])
    pol_r = torch.tensor([-10.0, -9.0])
    ref_c = torch.tensor([-6.0, -5.0])
    ref_r = torch.tensor([-6.0, -5.0])
    loss, acc, margin = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1)
    assert acc == 1.0
    assert margin > 0.0
    assert loss.item() < math.log(2.0)


@pytest.mark.parametrize("mode", ["forward_kl", "reverse_kl", "jsd"])
def test_distillation_divergences_non_negative_and_zero_at_identity(mode: str) -> None:
    logits = torch.randn(2, 8, 50)
    mask = torch.ones(2, 8)
    zero_div = distillation_divergence(logits, logits, mask, temperature=2.0, mode=mode)
    assert abs(zero_div.item()) < 1e-5

    other = logits + 0.5 * torch.randn_like(logits)
    pos_div = distillation_divergence(logits, other, mask, temperature=2.0, mode=mode)
    assert pos_div.item() > 0.0


def test_verifiable_math_reward_and_rloo_advantages() -> None:
    good = "<reasoning>2 + 3 = 5</reasoning><answer>5</answer>"
    r_good = math_verifiable_reward(good, "5")
    assert r_good["correctness"] == 1.0
    assert r_good["format"] == pytest.approx(0.25)

    bad = "<reasoning>guess</reasoning><answer>99</answer>"
    r_bad = math_verifiable_reward(bad, "5")
    assert r_bad["correctness"] == 0.0

    # RLOO advantages must sum to 0 within each group
    rews = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.2, 0.4, 0.6, 0.8]])
    adv = compute_rloo_advantages(rews)
    assert torch.allclose(adv.sum(dim=-1), torch.zeros(2), atol=1e-5)


def test_grpo_advantages_and_schulman_k3_non_negative() -> None:
    rews = torch.tensor([[1.0, 0.0, 0.25, 0.25]])
    adv = compute_grpo_advantages(rews)
    assert torch.allclose(adv.mean(dim=-1), torch.zeros(1), atol=1e-5)

    logp_pol = torch.randn(4, 16)
    logp_ref = torch.randn(4, 16)
    kl = schulman_k3_kl(logp_pol, logp_ref)
    assert (kl >= -1e-6).all()

    # GRPO loss smoke test
    mask = torch.ones(4, 16)
    loss, mean_kl, clip_frac = grpo_loss(
        logp_pol, logp_pol.detach(), logp_ref, adv.squeeze(0), mask, clip_eps=0.2, beta=0.04
    )
    assert torch.isfinite(loss)
    assert mean_kl >= -1e-6
    assert clip_frac == 0.0


def test_actor_critic_and_reward_model_shapes() -> None:
    base = _tiny_model()
    rm = RewardModel(copy.deepcopy(base))
    ac = ActorCriticModel(base)
    ids = torch.randint(0, 200, (3, 14))
    mask = torch.ones_like(ids)
    r = rm(ids, attention_mask=mask)
    logits, vals = ac(ids, attention_mask=mask)
    assert r.shape == (3,)
    assert logits.shape == (3, 14, 257)
    assert vals.shape == (3, 14)
