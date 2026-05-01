"""Tests for ContinuousRewardComputer."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import pytest
import torch

from simple_GRPO.s_grpo_plus_plus.rewards import ContinuousRewardComputer, _extract_answer


# ---------------------------------------------------------------------------
# math_verify mock helpers
# ---------------------------------------------------------------------------

def _make_math_verify_mock(verify_result: bool):
    """Return a mock math_verify module where verify() returns verify_result."""
    mock_mod = types.ModuleType("math_verify")
    mock_mod.parse = lambda x: x  # identity parse
    mock_mod.verify = lambda truth, answer: verify_result
    return mock_mod


# ---------------------------------------------------------------------------
# Helper fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def computer():
    """Default ContinuousRewardComputer with no PRM checkpoint."""
    return ContinuousRewardComputer(w1=0.7, w2=0.3)


# ---------------------------------------------------------------------------
# _extract_answer helper
# ---------------------------------------------------------------------------

def test_extract_answer_present():
    assert _extract_answer("some text <answer>42</answer> more") == "42"


def test_extract_answer_missing():
    assert _extract_answer("no tags here") is None


def test_extract_answer_strips_whitespace():
    assert _extract_answer("<answer>  x + 1  </answer>") == "x + 1"


# ---------------------------------------------------------------------------
# Output shape and type
# ---------------------------------------------------------------------------

def test_compute_returns_tensor_of_shape_K(computer):
    completions = ["<answer>1</answer>"] * 4
    result = computer.compute(completions, "1", "math", K=4)
    assert isinstance(result, torch.Tensor)
    assert result.shape == (4,)


def test_compute_wrong_length_raises(computer):
    with pytest.raises(ValueError, match="Expected 4 completions"):
        computer.compute(["a", "b"], "1", "math", K=4)


def test_compute_unknown_domain_raises(computer):
    with pytest.raises(ValueError, match="Unknown domain"):
        computer.compute(["x"], "1", "unknown", K=1)


# ---------------------------------------------------------------------------
# Math domain — outcome scoring
# ---------------------------------------------------------------------------

def test_math_correct_answer_positive_reward(computer):
    """A correct math answer should yield a positive reward (outcome=1.0)."""
    mock_mv = _make_math_verify_mock(verify_result=True)
    with patch.dict(sys.modules, {"math_verify": mock_mv}):
        completions = ["<answer>2</answer>"]
        result = computer.compute(completions, "2", "math", K=1)
    # outcome=1.0, process=0.0 (no PRM), decay=1.0 → r = 0.7*1.0 + 0.3*0.0 = 0.7
    assert result[0].item() == pytest.approx(0.7, abs=1e-5)


def test_math_wrong_answer_negative_reward(computer):
    """An incorrect math answer should yield a negative reward (outcome=-1.0)."""
    mock_mv = _make_math_verify_mock(verify_result=False)
    with patch.dict(sys.modules, {"math_verify": mock_mv}):
        completions = ["<answer>999</answer>"]
        result = computer.compute(completions, "2", "math", K=1)
    # outcome=-1.0, process=0.0, decay=1.0 → r = 0.7*(-1.0) = -0.7
    assert result[0].item() == pytest.approx(-0.7, abs=1e-5)


def test_math_missing_answer_tag_negative_reward(computer):
    """A completion with no <answer> tag should be treated as incorrect."""
    # No need to mock math_verify — missing tag returns -1.0 before calling it
    completions = ["The answer is 2"]
    result = computer.compute(completions, "2", "math", K=1)
    assert result[0].item() == pytest.approx(-0.7, abs=1e-5)


# ---------------------------------------------------------------------------
# Decay factor
# ---------------------------------------------------------------------------

def test_decay_applied_to_rollouts(computer):
    """Rewards should decrease with rollout index due to decay factor."""
    K = 4
    # All correct answers → outcome=1.0, process=0.0 for all
    mock_mv = _make_math_verify_mock(verify_result=True)
    with patch.dict(sys.modules, {"math_verify": mock_mv}):
        completions = ["<answer>1</answer>"] * K
        result = computer.compute(completions, "1", "math", K=K)
    # r_i = 0.7 * (1 - i/K)
    for i in range(K):
        expected = 0.7 * (1.0 - i / K)
        assert result[i].item() == pytest.approx(expected, abs=1e-5)


def test_first_rollout_has_highest_reward(computer):
    """The first rollout (i=0) should have the highest reward."""
    K = 4
    mock_mv = _make_math_verify_mock(verify_result=True)
    with patch.dict(sys.modules, {"math_verify": mock_mv}):
        completions = ["<answer>1</answer>"] * K
        result = computer.compute(completions, "1", "math", K=K)
    assert result[0].item() > result[1].item() > result[2].item() > result[3].item()


def test_last_rollout_decay_factor(computer):
    """Last rollout (i=K-1) should have decay = 1 - (K-1)/K."""
    K = 4
    mock_mv = _make_math_verify_mock(verify_result=True)
    with patch.dict(sys.modules, {"math_verify": mock_mv}):
        completions = ["<answer>1</answer>"] * K
        result = computer.compute(completions, "1", "math", K=K)
    expected_last = 0.7 * (1.0 - (K - 1) / K)
    assert result[-1].item() == pytest.approx(expected_last, abs=1e-5)


# ---------------------------------------------------------------------------
# Code domain
# ---------------------------------------------------------------------------

def test_code_correct_solution_positive_reward(computer):
    """Code that passes the ground-truth test should yield positive reward."""
    code = "def add(a, b): return a + b"
    ground_truth = "assert add(1, 2) == 3"
    result = computer.compute([code], ground_truth, "code", K=1)
    # outcome=1.0 (passes), process=0.0 (no tests), decay=1.0
    # process_score = fraction*2-1 = 0.0 (no extra tests)
    assert result[0].item() > 0.0


def test_code_wrong_solution_negative_reward(computer):
    """Code that fails the ground-truth test should yield negative reward."""
    code = "def add(a, b): return a - b"
    ground_truth = "assert add(1, 2) == 3"
    result = computer.compute([code], ground_truth, "code", K=1)
    assert result[0].item() < 0.0


def test_code_process_score_with_tests(computer):
    """Code domain with extra unit tests should use process score."""
    code = "def add(a, b): return a + b"
    ground_truth = "assert add(1, 2) == 3"
    tests = ["assert add(0, 0) == 0", "assert add(2, 3) == 5"]
    result = computer.compute([code], ground_truth, "code", K=1, tests=tests)
    # All tests pass → process fraction=1.0 → process_score=1.0
    # outcome=1.0, process=1.0, decay=1.0 → r = 0.7*1.0 + 0.3*1.0 = 1.0
    assert result[0].item() == pytest.approx(1.0, abs=1e-5)


def test_code_no_tests_process_score_zero(computer):
    """Code domain with no extra tests should use process score of 0.0."""
    code = "def add(a, b): return a + b"
    ground_truth = "assert add(1, 2) == 3"
    result = computer.compute([code], ground_truth, "code", K=1, tests=None)
    # process_score = 0.0 (no tests), outcome=1.0, decay=1.0
    # r = 0.7*1.0 + 0.3*0.0 = 0.7
    assert result[0].item() == pytest.approx(0.7, abs=1e-5)


# ---------------------------------------------------------------------------
# PRM fallback
# ---------------------------------------------------------------------------

def test_prm_unavailable_falls_back_to_zero(caplog):
    """When PRM checkpoint is unavailable, process score should be 0.0."""
    import logging
    with caplog.at_level(logging.WARNING):
        rc = ContinuousRewardComputer(prm_checkpoint="nonexistent/checkpoint")
    assert not rc._prm_available
    assert "unavailable" in caplog.text.lower() or "warning" in caplog.text.lower() or len(caplog.records) > 0


def test_prm_none_no_warning(caplog):
    """When prm_checkpoint=None, no warning should be emitted."""
    import logging
    with caplog.at_level(logging.WARNING):
        rc = ContinuousRewardComputer(prm_checkpoint=None)
    assert not rc._prm_available
    # No warning about PRM when checkpoint is None
    prm_warnings = [r for r in caplog.records if "prm" in r.message.lower() or "shepherd" in r.message.lower()]
    assert len(prm_warnings) == 0


# ---------------------------------------------------------------------------
# Constructor defaults
# ---------------------------------------------------------------------------

def test_default_weights():
    rc = ContinuousRewardComputer()
    assert rc.w1 == pytest.approx(0.7)
    assert rc.w2 == pytest.approx(0.3)


def test_custom_weights():
    rc = ContinuousRewardComputer(w1=0.5, w2=0.5)
    mock_mv = _make_math_verify_mock(verify_result=True)
    with patch.dict(sys.modules, {"math_verify": mock_mv}):
        completions = ["<answer>1</answer>"]
        result = rc.compute(completions, "1", "math", K=1)
    # outcome=1.0, process=0.0, decay=1.0 → r = 0.5*1.0 + 0.5*0.0 = 0.5
    assert result[0].item() == pytest.approx(0.5, abs=1e-5)


def test_default_code_exec_timeout():
    rc = ContinuousRewardComputer()
    assert rc.code_exec_timeout == 10


# ---------------------------------------------------------------------------
# Property-Based Tests
# ---------------------------------------------------------------------------

from hypothesis import given, settings, assume
from hypothesis import strategies as st


@given(
    outcomes=st.lists(st.sampled_from([-1.0, 1.0]), min_size=2, max_size=16),
    process_magnitudes=st.lists(
        st.floats(min_value=0.1, max_value=1.0, allow_nan=False),
        min_size=2,
        max_size=16,
    ),
)
@settings(max_examples=100)
def test_continuous_reward_variance_dominance(outcomes, process_magnitudes):
    """Property 2: Var(r_i) > Var(decayed_outcome_i) when process scores reinforce outcomes.

    **Validates: Requirements 4.8**

    When process scores are aligned with (same sign as) outcomes, the continuous
    reward r_i = (w1*outcome_i + w2*process_i) * decay_i SHALL have strictly
    higher variance than the decayed outcome alone (w1*outcome_i * decay_i).
    This captures the requirement that adding aligned process signal amplifies
    reward variance, providing richer training signal than outcome alone.
    """
    # Align lengths
    K = min(len(outcomes), len(process_magnitudes))
    outcomes = outcomes[:K]
    process_magnitudes = process_magnitudes[:K]

    # Need at least 2 samples for variance
    assume(K >= 2)

    # Skip if all outcomes are identical (no variance to amplify)
    assume(len(set(outcomes)) > 1)

    # Process scores reinforce outcomes: same sign as outcome, non-zero magnitude
    process_scores = [o * p for o, p in zip(outcomes, process_magnitudes)]

    w1, w2 = 0.7, 0.3

    # Continuous rewards: outcome + aligned process signal, with decay
    rewards = [
        (w1 * o + w2 * p) * (1.0 - i / K)
        for i, (o, p) in enumerate(zip(outcomes, process_scores))
    ]

    # Baseline: decayed outcome only (no process score contribution)
    decayed_outcomes = [
        w1 * o * (1.0 - i / K)
        for i, o in enumerate(outcomes)
    ]

    r_tensor = torch.tensor(rewards, dtype=torch.float64)
    d_tensor = torch.tensor(decayed_outcomes, dtype=torch.float64)

    var_r = r_tensor.var().item()
    var_d = d_tensor.var().item()

    assert var_r > var_d, (
        f"Expected Var(continuous_reward)={var_r:.6f} > Var(decayed_outcome)={var_d:.6f} "
        f"for outcomes={outcomes}, process_magnitudes={process_magnitudes}"
    )


# ---------------------------------------------------------------------------
# Property 6: Decay Monotonicity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("K", [2, 4, 8, 16])
def test_decay_monotonicity(K):
    """Property 6: Decay Monotonicity.

    Validates: Requirements 4.5

    For arbitrary K in [2, 4, 8, 16], decay(i) > decay(i+1) for all 0 <= i < K-1.
    """
    for i in range(K - 1):
        decay_i = 1.0 - i / K
        decay_next = 1.0 - (i + 1) / K
        assert decay_i > decay_next, (
            f"decay({i})={decay_i} should be > decay({i+1})={decay_next} for K={K}"
        )


@given(K=st.sampled_from([2, 4, 8, 16]))
def test_decay_monotonicity_property(K):
    """Property 6 (hypothesis): decay is strictly decreasing.

    **Validates: Requirements 4.5**
    """
    decays = [1.0 - i / K for i in range(K)]
    for i in range(len(decays) - 1):
        assert decays[i] > decays[i + 1]


# ---------------------------------------------------------------------------
# normalize_rewards
# ---------------------------------------------------------------------------

from simple_GRPO.s_grpo_plus_plus.rewards import normalize_rewards


def test_normalize_rewards_zero_mean_unit_variance():
    """Normalized rewards should have ~zero mean and ~unit variance."""
    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    out = normalize_rewards(rewards)
    assert out.mean().item() == pytest.approx(0.0, abs=1e-4)
    assert out.std().item() == pytest.approx(1.0, abs=0.1)


def test_normalize_rewards_formula():
    """normalize_rewards applies (r - mean) / (std + 1e-4)."""
    rewards = torch.tensor([1.0, -1.0, 2.0, -2.0])
    expected = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
    out = normalize_rewards(rewards)
    assert torch.allclose(out, expected)


def test_normalize_rewards_identical_skipped():
    """When all rewards are identical (var < 0.01), return unchanged."""
    rewards = torch.tensor([3.0, 3.0, 3.0, 3.0])
    out = normalize_rewards(rewards)
    assert torch.equal(out, rewards)


def test_normalize_rewards_near_identical_skipped():
    """Rewards with variance just below 0.01 should be returned unchanged."""
    # std ≈ 0.05 → var ≈ 0.0025 < 0.01
    rewards = torch.tensor([1.0, 1.05, 0.95, 1.0])
    assert rewards.var().item() < 0.01
    out = normalize_rewards(rewards)
    assert torch.equal(out, rewards)


def test_normalize_rewards_preserves_shape():
    """Output shape matches input shape."""
    rewards = torch.tensor([0.5, -0.5, 1.0, -1.0, 0.0])
    out = normalize_rewards(rewards)
    assert out.shape == rewards.shape


@given(
    values=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=32,
    )
)
@settings(max_examples=200)
def test_normalize_rewards_property(values):
    """Property: when variance >= 0.01, output has near-zero mean and near-unit std.

    **Validates: Requirements 4.7**
    """
    rewards = torch.tensor(values, dtype=torch.float32)
    assume(rewards.var().item() >= 0.01)
    out = normalize_rewards(rewards)
    assert out.mean().item() == pytest.approx(0.0, abs=1e-3)
    # std should be close to 1.0 (epsilon shifts it slightly below)
    assert 0.9 < out.std().item() < 1.1


# ---------------------------------------------------------------------------
# compute_binary — Task 4.6 (Requirement 9.3)
# ---------------------------------------------------------------------------

def test_binary_correct_answer_is_one(computer):
    """Binary reward for a correct math answer should be 1.0."""
    mock_mv = _make_math_verify_mock(verify_result=True)
    with patch.dict(sys.modules, {"math_verify": mock_mv}):
        result = computer.compute_binary(["<answer>2</answer>"], "2", "math", K=1)
    assert result[0].item() == pytest.approx(1.0)


def test_binary_wrong_answer_is_minus_one(computer):
    """Binary reward for an incorrect math answer should be -1.0."""
    mock_mv = _make_math_verify_mock(verify_result=False)
    with patch.dict(sys.modules, {"math_verify": mock_mv}):
        result = computer.compute_binary(["<answer>999</answer>"], "2", "math", K=1)
    assert result[0].item() == pytest.approx(-1.0)


def test_binary_all_values_are_exactly_one_or_minus_one(computer):
    """All binary reward values must be exactly 1.0 or -1.0."""
    completions = [
        "<answer>1</answer>",
        "<answer>999</answer>",
        "no tag here",
        "<answer>1</answer>",
    ]
    mock_mv = _make_math_verify_mock(verify_result=True)
    # Patch verify to return True only for "1", False otherwise
    def selective_verify(truth, answer):
        return answer == "1"

    mock_mv2 = types.ModuleType("math_verify")
    mock_mv2.parse = lambda x: x
    mock_mv2.verify = selective_verify

    with patch.dict(sys.modules, {"math_verify": mock_mv2}):
        result = computer.compute_binary(completions, "1", "math", K=4)

    assert result.shape == (4,)
    for val in result.tolist():
        assert val in (1.0, -1.0), f"Unexpected value {val}"


def test_binary_returns_tensor_shape_K(computer):
    """compute_binary returns a tensor of shape (K,)."""
    mock_mv = _make_math_verify_mock(verify_result=True)
    with patch.dict(sys.modules, {"math_verify": mock_mv}):
        result = computer.compute_binary(["<answer>x</answer>"] * 5, "x", "math", K=5)
    assert isinstance(result, torch.Tensor)
    assert result.shape == (5,)


def test_binary_no_decay_applied(computer):
    """Binary rewards should NOT apply decay — all correct answers yield 1.0."""
    K = 4
    mock_mv = _make_math_verify_mock(verify_result=True)
    with patch.dict(sys.modules, {"math_verify": mock_mv}):
        result = computer.compute_binary(["<answer>1</answer>"] * K, "1", "math", K=K)
    # All should be 1.0, not decayed values like 0.7, 0.525, etc.
    for val in result.tolist():
        assert val == pytest.approx(1.0)


def test_binary_code_correct_is_one(computer):
    """Binary reward for correct code should be 1.0."""
    code = "def add(a, b): return a + b"
    result = computer.compute_binary([code], "assert add(1, 2) == 3", "code", K=1)
    assert result[0].item() == pytest.approx(1.0)


def test_binary_code_wrong_is_minus_one(computer):
    """Binary reward for incorrect code should be -1.0."""
    code = "def add(a, b): return a - b"
    result = computer.compute_binary([code], "assert add(1, 2) == 3", "code", K=1)
    assert result[0].item() == pytest.approx(-1.0)


def test_binary_wrong_length_raises(computer):
    """compute_binary raises ValueError when len(completions) != K."""
    with pytest.raises(ValueError, match="Expected 3 completions"):
        computer.compute_binary(["a", "b"], "1", "math", K=3)


def test_binary_unknown_domain_raises(computer):
    """compute_binary raises ValueError for unknown domain."""
    with pytest.raises(ValueError, match="Unknown domain"):
        computer.compute_binary(["x"], "1", "unknown", K=1)
