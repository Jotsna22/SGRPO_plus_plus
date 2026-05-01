"""Unit tests for ablation preset validation (Task 14.1).

Validates Requirements 9.5 and 9.6:
- Each preset A0–A7 sets the correct flag combination
- Active configuration flags are logged at startup for each preset
"""

import logging
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from simple_GRPO.s_grpo_plus_plus.config import SGRPOConfig, load_ablation_preset
from simple_GRPO.s_grpo_plus_plus.trainer import SGRPOTrainer


# ---------------------------------------------------------------------------
# Expected flag combinations for each preset
# ---------------------------------------------------------------------------

EXPECTED_PRESETS = {
    "A0": {"use_confidence_probe": False, "use_continuous_reward": False, "use_serial_rollout": False},
    "A1": {"use_confidence_probe": False, "use_continuous_reward": False, "use_serial_rollout": True},
    "A2": {"use_confidence_probe": False, "use_continuous_reward": True,  "use_serial_rollout": False},
    "A3": {"use_confidence_probe": True,  "use_continuous_reward": False, "use_serial_rollout": False},
    "A4": {"use_confidence_probe": False, "use_continuous_reward": True,  "use_serial_rollout": True},
    "A5": {"use_confidence_probe": True,  "use_continuous_reward": False, "use_serial_rollout": True},
    "A6": {"use_confidence_probe": True,  "use_continuous_reward": True,  "use_serial_rollout": False},
    "A7": {"use_confidence_probe": True,  "use_continuous_reward": True,  "use_serial_rollout": True},
}


# ---------------------------------------------------------------------------
# Tests for load_ablation_preset()
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("preset,expected", EXPECTED_PRESETS.items())
def test_load_ablation_preset_flags(preset, expected):
    """load_ablation_preset returns the correct flag dict for each preset."""
    flags = load_ablation_preset(preset)
    assert flags == expected, (
        f"Preset {preset}: expected {expected}, got {flags}"
    )


def test_load_ablation_preset_invalid():
    """load_ablation_preset raises ValueError for unknown preset names."""
    with pytest.raises(ValueError, match="Unknown ablation preset"):
        load_ablation_preset("A8")

    with pytest.raises(ValueError, match="Unknown ablation preset"):
        load_ablation_preset("invalid")


# ---------------------------------------------------------------------------
# Tests for SGRPOConfig with ablation_preset
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("preset,expected", EXPECTED_PRESETS.items())
def test_sgrpo_config_preset_flags(preset, expected):
    """SGRPOConfig.__post_init__ applies the preset flags correctly."""
    cfg = SGRPOConfig(ablation_preset=preset)
    assert cfg.use_confidence_probe == expected["use_confidence_probe"], (
        f"Preset {preset}: use_confidence_probe mismatch"
    )
    assert cfg.use_continuous_reward == expected["use_continuous_reward"], (
        f"Preset {preset}: use_continuous_reward mismatch"
    )
    assert cfg.use_serial_rollout == expected["use_serial_rollout"], (
        f"Preset {preset}: use_serial_rollout mismatch"
    )


def test_sgrpo_config_preset_overrides_manual_flags():
    """Preset overrides any manually set flags in SGRPOConfig."""
    # A0 disables all; even if we set them True manually, preset wins
    cfg = SGRPOConfig(
        ablation_preset="A0",
        use_confidence_probe=True,
        use_continuous_reward=True,
        use_serial_rollout=True,
    )
    assert cfg.use_confidence_probe is False
    assert cfg.use_continuous_reward is False
    assert cfg.use_serial_rollout is False


def test_sgrpo_config_no_preset_preserves_flags():
    """Without a preset, manually set flags are preserved."""
    cfg = SGRPOConfig(
        ablation_preset=None,
        use_confidence_probe=False,
        use_continuous_reward=True,
        use_serial_rollout=False,
    )
    assert cfg.use_confidence_probe is False
    assert cfg.use_continuous_reward is True
    assert cfg.use_serial_rollout is False


# ---------------------------------------------------------------------------
# Tests for startup logging (Requirement 9.6)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("preset,expected", EXPECTED_PRESETS.items())
def test_trainer_logs_flags_at_startup(preset, expected, caplog):
    """SGRPOTrainer logs active configuration flags at startup for each preset.

    Validates: Requirements 9.6
    """
    from simple_GRPO.s_grpo_plus_plus.trainer import SGRPOTrainer

    cfg = SGRPOConfig(ablation_preset=preset)

    with caplog.at_level(logging.INFO, logger="s_grpo_plus_plus.trainer"):
        SGRPOTrainer(config=cfg)

    # The startup log message should contain all three flag values
    log_text = caplog.text
    assert f"use_confidence_probe={expected['use_confidence_probe']}" in log_text, (
        f"Preset {preset}: use_confidence_probe not logged correctly"
    )
    assert f"use_continuous_reward={expected['use_continuous_reward']}" in log_text, (
        f"Preset {preset}: use_continuous_reward not logged correctly"
    )
    assert f"use_serial_rollout={expected['use_serial_rollout']}" in log_text, (
        f"Preset {preset}: use_serial_rollout not logged correctly"
    )
    assert f"ablation_preset={preset}" in log_text, (
        f"Preset {preset}: ablation_preset name not logged"
    )


# ---------------------------------------------------------------------------
# Property 7: Ablation Flag Independence (Task 14.2)
# ---------------------------------------------------------------------------

@given(
    use_probe=st.booleans(),
    use_reward=st.booleans(),
    use_rollout=st.booleans(),
)
@settings(max_examples=50)
def test_ablation_flag_independence_property(use_probe, use_reward, use_rollout):
    """Property 7: Ablation Flag Independence.

    **Validates: Requirements 9.1, 9.2, 9.3, 9.4**

    For each pair of flags, disabling one does not change the behavior of the other.
    """
    config = SGRPOConfig(
        use_confidence_probe=use_probe,
        use_continuous_reward=use_reward,
        use_serial_rollout=use_rollout,
    )
    trainer = SGRPOTrainer(config=config)

    # Verify each flag is set independently
    assert trainer.config.use_confidence_probe == use_probe
    assert trainer.config.use_continuous_reward == use_reward
    assert trainer.config.use_serial_rollout == use_rollout

    # Verify rollout generator respects use_serial_rollout regardless of other flags
    assert trainer.rollout_generator.use_serial_rollout == use_rollout
