"""Training algorithms for Part I (Pre-training, SFT, RLHF) and Part II (Post-training)."""

from llm_handbook.algorithms.distillation import (
    DistillationConfig,
    distillation_divergence,
    generate_seqkd_dataset,
    train_logit_distillation,
)
from llm_handbook.algorithms.grpo import (
    GRPOConfig,
    compute_grpo_advantages,
    grpo_loss,
    schulman_k3_kl,
    train_grpo,
)
from llm_handbook.algorithms.peft_lora import (
    DPOConfig,
    LoRALinear,
    dpo_loss,
    inject_lora,
    merge_lora_weights,
    train_dpo,
)
from llm_handbook.algorithms.pretrain import PretrainConfig, evaluate_causal_lm, train_pretrain
from llm_handbook.algorithms.rl_finetuning import (
    RFTConfig,
    RLOOConfig,
    compute_rloo_advantages,
    math_verifiable_reward,
    run_rejection_sampling_ft,
    train_rloo,
)
from llm_handbook.algorithms.rlhf import (
    PPOConfig,
    RewardModelConfig,
    bradley_terry_loss,
    compute_gae,
    train_ppo_rlhf,
    train_reward_model,
)
from llm_handbook.algorithms.sft import SFTConfig, train_sft

__all__ = [
    "DPOConfig",
    "DistillationConfig",
    "GRPOConfig",
    "LoRALinear",
    "PPOConfig",
    "PretrainConfig",
    "RFTConfig",
    "RLOOConfig",
    "RewardModelConfig",
    "SFTConfig",
    "bradley_terry_loss",
    "compute_gae",
    "compute_grpo_advantages",
    "compute_rloo_advantages",
    "distillation_divergence",
    "dpo_loss",
    "evaluate_causal_lm",
    "generate_seqkd_dataset",
    "grpo_loss",
    "inject_lora",
    "math_verifiable_reward",
    "merge_lora_weights",
    "run_rejection_sampling_ft",
    "schulman_k3_kl",
    "train_dpo",
    "train_grpo",
    "train_logit_distillation",
    "train_ppo_rlhf",
    "train_pretrain",
    "train_reward_model",
    "train_rloo",
    "train_sft",
]
