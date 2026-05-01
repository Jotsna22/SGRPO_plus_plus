"""SGRPOConfig dataclass and related utilities for S-GRPO++."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Ablation preset definitions
# ---------------------------------------------------------------------------

# Each preset maps to (use_confidence_probe, use_continuous_reward, use_serial_rollout)
_ABLATION_PRESETS: dict[str, tuple[bool, bool, bool]] = {
    "A0": (False, False, False),  # baseline — all disabled
    "A1": (False, False, True),   # serial rollout only
    "A2": (False, True,  False),  # continuous reward only
    "A3": (True,  False, False),  # confidence probe only
    "A4": (False, True,  True),   # serial rollout + continuous reward
    "A5": (True,  False, True),   # serial rollout + confidence probe
    "A6": (True,  True,  False),  # continuous reward + confidence probe
    "A7": (True,  True,  True),   # full S-GRPO++ — all enabled
}


def load_ablation_preset(preset: str) -> dict[str, bool]:
    """Return the flag dict for a named ablation preset (A0–A7).

    Args:
        preset: One of "A0" through "A7".

    Returns:
        Dict with keys ``use_confidence_probe``, ``use_continuous_reward``,
        ``use_serial_rollout`` set to the correct booleans for the preset.

    Raises:
        ValueError: If *preset* is not a recognised preset name.
    """
    if preset not in _ABLATION_PRESETS:
        valid = ", ".join(sorted(_ABLATION_PRESETS))
        raise ValueError(
            f"Unknown ablation preset {preset!r}. Valid presets: {valid}"
        )
    probe, reward, rollout = _ABLATION_PRESETS[preset]
    return {
        "use_confidence_probe": probe,
        "use_continuous_reward": reward,
        "use_serial_rollout": rollout,
    }


# ---------------------------------------------------------------------------
# Seed utility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Set random seeds for Python ``random``, NumPy, PyTorch, and CUDA.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class SGRPOConfig:
    """All hyperparameters, ablation flags, and domain settings for S-GRPO++.

    Attributes:
        model_path: Path or HuggingFace hub name of the base language model.
        seed: Global random seed (canonical values: 42, 123, 7).
        K: Total completions per prompt (1 full + K-1 truncated re-completions).
        all_steps: Total training steps across both phases.
        save_steps: Checkpoint save interval in steps.
        log_file: Path to the structured JSONL metrics log.

        use_confidence_probe: Enable the Confidence Probe early-exit mechanism.
        use_continuous_reward: Enable Continuous Process Reward (vs. binary).
        use_serial_rollout: Enable serial rollout generation strategy.
        ablation_preset: Named preset "A0"–"A7"; overrides the three flags above
            when set.

        alpha: Weighting coefficient in C_t = alpha*(1-H_t/H_max) + (1-alpha)*p_ind.
        tau_init: Initial value of the learnable exit-threshold parameter tau.

        w1: Outcome weight in Continuous_Reward (default 0.7).
        w2: Process weight in Continuous_Reward (default 0.3).
        prm_checkpoint: HuggingFace path to the Math-Shepherd PRM checkpoint.

        domain: Training/evaluation domain — "math" or "code".
        max_cot_length_math: Maximum CoT tokens for math domain.
        max_cot_length_code: Maximum CoT tokens for code domain.
        code_exec_timeout: Subprocess timeout (seconds) for code execution.

        phase1_steps: Number of Phase 1 (simple_GRPO) exploration steps.

        warmup_steps: Maximum warm-up steps before joint training begins.
        warmup_positive_samples: Maximum positive samples before warm-up ends.
    """

    # --- Core ---
    model_path: str = ""
    seed: int = 42
    K: int = 8
    all_steps: int = 1000
    save_steps: int = 200
    log_file: str = "sgrpo_log.jsonl"
    beta: float = 0.04  # KL penalty coefficient

    # --- Ablation flags ---
    use_confidence_probe: bool = True
    use_continuous_reward: bool = True
    use_serial_rollout: bool = True
    ablation_preset: Optional[str] = None  # "A0".."A7"

    # --- Confidence Probe ---
    alpha: float = 0.5
    tau_init: float = 0.0

    # --- Continuous Reward ---
    w1: float = 0.7
    w2: float = 0.3
    prm_checkpoint: Optional[str] = None

    # --- Domain ---
    domain: str = "math"  # "math" | "code"
    max_cot_length_math: int = 2048
    max_cot_length_code: int = 6144
    code_exec_timeout: int = 10

    # --- Two-phase pipeline ---
    phase1_steps: int = 500

    # --- Warm-up ---
    warmup_steps: int = 200
    warmup_positive_samples: int = 500

    def __post_init__(self) -> None:
        """Apply ablation preset if specified, then validate the config."""
        if self.ablation_preset is not None:
            flags = load_ablation_preset(self.ablation_preset)
            self.use_confidence_probe = flags["use_confidence_probe"]
            self.use_continuous_reward = flags["use_continuous_reward"]
            self.use_serial_rollout = flags["use_serial_rollout"]

        self._validate()

    def _validate(self) -> None:
        if self.K < 1:
            raise ValueError(f"K must be >= 1, got {self.K}")
        if self.domain not in ("math", "code"):
            raise ValueError(f"domain must be 'math' or 'code', got {self.domain!r}")
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}")
        if not (0.0 <= self.w1 <= 1.0) or not (0.0 <= self.w2 <= 1.0):
            raise ValueError(f"w1 and w2 must be in [0, 1], got w1={self.w1}, w2={self.w2}")
