"""S-GRPO++: Serial GRPO with Confidence Probe, Continuous Rewards, and Code Domain Support."""

from s_grpo_plus_plus.config import SGRPOConfig, load_ablation_preset, set_seed
from s_grpo_plus_plus.rewards import normalize_rewards
from s_grpo_plus_plus.trainer import SGRPOTrainer

__all__ = ["SGRPOConfig", "load_ablation_preset", "set_seed", "normalize_rewards", "SGRPOTrainer"]
