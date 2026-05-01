"""Unit tests for multi-seed reporting (Task 13).

Requirements: 8.2, 8.3, 8.5
"""

from __future__ import annotations

import pytest

from simple_GRPO.s_grpo_plus_plus.config import SGRPOConfig
from simple_GRPO.s_grpo_plus_plus.multi_seed import run_with_seeds


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _minimal_config() -> SGRPOConfig:
    """Return a config that completes quickly (no real model, no file I/O)."""
    return SGRPOConfig(
        model_path="",
        seed=42,
        phase1_steps=0,   # skip Phase 1 bridge
        warmup_steps=0,   # skip warm-up
        save_steps=0,     # no checkpoints
        log_file="/dev/null",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_run_with_seeds_no_error():
    """run_with_seeds completes without raising an exception."""
    config = _minimal_config()
    result = run_with_seeds(config, seeds=[42, 123], batches=[])
    assert isinstance(result, dict)


def test_result_contains_seeds_key():
    """Result dict includes the 'seeds' key with the correct list."""
    seeds = [42, 123, 7]
    config = _minimal_config()
    result = run_with_seeds(config, seeds=seeds, batches=[])
    assert result["seeds"] == seeds


def test_result_contains_mean_and_std_keys():
    """Result dict contains at least one mean_* and std_* key pair."""
    config = _minimal_config()
    result = run_with_seeds(config, seeds=[42, 123], batches=[])

    mean_keys = [k for k in result if k.startswith("mean_")]
    std_keys = [k for k in result if k.startswith("std_")]

    assert len(mean_keys) > 0, "Expected at least one mean_* key"
    assert len(std_keys) > 0, "Expected at least one std_* key"


def test_mean_and_std_keys_are_paired():
    """Every mean_<metric> key has a corresponding std_<metric> key."""
    config = _minimal_config()
    result = run_with_seeds(config, seeds=[42, 123], batches=[])

    mean_keys = {k[len("mean_"):] for k in result if k.startswith("mean_")}
    std_keys = {k[len("std_"):] for k in result if k.startswith("std_")}

    assert mean_keys == std_keys, (
        f"Unpaired keys — mean-only: {mean_keys - std_keys}, "
        f"std-only: {std_keys - mean_keys}"
    )


def test_default_seeds_are_canonical():
    """Default seeds are [42, 123, 7] as required by Req 8.2."""
    config = _minimal_config()
    result = run_with_seeds(config, batches=[])
    assert result["seeds"] == [42, 123, 7]


def test_correct_number_of_seeds_used():
    """Aggregation is computed across exactly the seeds provided."""
    config = _minimal_config()
    custom_seeds = [1, 2, 3, 4]
    result = run_with_seeds(config, seeds=custom_seeds, batches=[])
    assert result["seeds"] == custom_seeds


def test_std_is_zero_for_single_seed():
    """With a single seed, std should be 0.0 (no variance)."""
    config = _minimal_config()
    result = run_with_seeds(config, seeds=[42], batches=[])
    std_keys = [k for k in result if k.startswith("std_")]
    for k in std_keys:
        assert result[k] == 0.0, f"Expected std=0.0 for single seed, got {result[k]} for {k}"


def test_metric_values_are_floats():
    """All mean_* and std_* values are floats."""
    config = _minimal_config()
    result = run_with_seeds(config, seeds=[42, 123], batches=[])
    for k, v in result.items():
        if k.startswith("mean_") or k.startswith("std_"):
            assert isinstance(v, float), f"Expected float for {k}, got {type(v)}"
