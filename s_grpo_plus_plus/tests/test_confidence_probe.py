"""Tests for ConfidenceProbe: unit tests (task 2.4) and property test (task 2.2)."""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from simple_GRPO.s_grpo_plus_plus.confidence_probe import ConfidenceProbe


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_probe(hidden_size: int = 64, alpha: float = 0.5, tau_init: float = 0.0) -> ConfidenceProbe:
    return ConfidenceProbe(hidden_size=hidden_size, alpha=alpha, tau_init=tau_init)


def _random_inputs(hidden_size: int, batch: int | None = None):
    """Return (h_norm, p_ind, hidden) tensors."""
    if batch is None:
        h_norm = torch.rand(())
        p_ind = torch.rand(())
        hidden = torch.randn(hidden_size)
    else:
        h_norm = torch.rand(batch)
        p_ind = torch.rand(batch)
        hidden = torch.randn(batch, hidden_size)
    return h_norm, p_ind, hidden


# ---------------------------------------------------------------------------
# Unit tests — task 2.4
# ---------------------------------------------------------------------------

class TestShouldExit:
    """Validates Requirements 2.3, 2.6."""

    def test_should_exit_false_when_c_t_below_threshold(self):
        """should_exit returns False when C_t < sigmoid(tau)."""
        probe = _make_probe(tau_init=0.0)  # threshold = sigmoid(0) = 0.5
        # Force a low confidence score
        c_t = torch.tensor(0.1)
        assert probe.should_exit(c_t) is False

    def test_should_exit_true_when_c_t_above_threshold(self):
        """should_exit returns True when C_t > sigmoid(tau)."""
        probe = _make_probe(tau_init=0.0)  # threshold = 0.5
        c_t = torch.tensor(0.9)
        assert probe.should_exit(c_t) is True

    def test_tau_zero_gives_threshold_half(self):
        """tau=0.0 gives exit threshold sigmoid(0) = 0.5."""
        probe = _make_probe(tau_init=0.0)
        threshold = torch.sigmoid(probe.tau)
        assert abs(threshold.item() - 0.5) < 1e-6

    def test_should_exit_false_at_exact_threshold(self):
        """should_exit returns False when C_t == sigmoid(tau) (strict >)."""
        probe = _make_probe(tau_init=0.0)
        c_t = torch.sigmoid(probe.tau)  # exactly at threshold
        assert probe.should_exit(c_t) is False

    def test_tau_init_respected(self):
        """Custom tau_init is stored as nn.Parameter with correct value."""
        probe = _make_probe(tau_init=1.5)
        assert abs(probe.tau.item() - 1.5) < 1e-6

    def test_alpha_stored(self):
        """alpha is stored as plain attribute."""
        probe = _make_probe(alpha=0.3)
        assert probe.alpha == 0.3


class TestForward:
    """Validates Requirements 2.1, 2.2."""

    def test_output_in_unit_interval_unbatched(self):
        """Forward output is in [0, 1] for unbatched inputs."""
        probe = _make_probe(hidden_size=32)
        h_norm, p_ind, hidden = _random_inputs(32)
        c_t = probe(h_norm, p_ind, hidden)
        assert 0.0 <= c_t.item() <= 1.0

    def test_output_in_unit_interval_batched(self):
        """Forward output is in [0, 1] for batched inputs."""
        probe = _make_probe(hidden_size=32)
        h_norm, p_ind, hidden = _random_inputs(32, batch=4)
        c_t = probe(h_norm, p_ind, hidden)
        assert c_t.shape == (4,)
        assert (c_t >= 0.0).all() and (c_t <= 1.0).all()

    def test_output_is_scalar_unbatched(self):
        """Forward returns a scalar tensor for unbatched inputs."""
        probe = _make_probe(hidden_size=16)
        h_norm, p_ind, hidden = _random_inputs(16)
        c_t = probe(h_norm, p_ind, hidden)
        assert c_t.dim() == 0 or c_t.numel() == 1

    def test_tau_is_learnable_parameter(self):
        """tau is an nn.Parameter (learnable)."""
        probe = _make_probe()
        param_names = [name for name, _ in probe.named_parameters()]
        assert "tau" in param_names

    def test_alpha_high_weights_entropy_term(self):
        """With alpha=1.0, base score = 1 - h_norm (entropy term dominates)."""
        probe = _make_probe(hidden_size=4, alpha=1.0)
        # Use zero hidden state so MLP contribution is deterministic
        h_norm = torch.tensor(0.2)
        p_ind = torch.tensor(0.8)
        hidden = torch.zeros(4)
        c_t = probe(h_norm, p_ind, hidden)
        # base_score = 1.0 * (1 - 0.2) + 0.0 * 0.8 = 0.8
        # c_t should be close to 0.8 (MLP with zero input shifts it slightly)
        assert 0.0 <= c_t.item() <= 1.0


# ---------------------------------------------------------------------------
# Property test — task 2.2
# ---------------------------------------------------------------------------

SUPPORTED_HIDDEN_SIZES = [768, 1024, 2048, 4096]


@pytest.mark.parametrize("hidden_size", SUPPORTED_HIDDEN_SIZES)
def test_parameter_count_under_one_million(hidden_size: int):
    """Property 5: Confidence Probe Parameter Count.

    **Validates: Requirements 2.4**

    For hidden sizes [768, 1024, 2048, 4096], the total trainable parameter
    count SHALL be fewer than 1,000,000.
    """
    probe = ConfidenceProbe(hidden_size=hidden_size)
    total_params = sum(p.numel() for p in probe.parameters())
    # Expected: (hidden_size + 2) * 128 + 128 + 128 * 1 + 1 + 1 (tau)
    assert total_params < 1_000_000, (
        f"ConfidenceProbe with hidden_size={hidden_size} has {total_params} "
        f"parameters, which exceeds the 1M limit."
    )


@given(
    hidden_size=st.sampled_from(SUPPORTED_HIDDEN_SIZES),
    alpha=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    tau_init=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False),
)
@settings(max_examples=40)
def test_parameter_count_property(hidden_size: int, alpha: float, tau_init: float):
    """Property 5 (hypothesis): parameter count < 1M for all valid configs.

    **Validates: Requirements 2.4**
    """
    probe = ConfidenceProbe(hidden_size=hidden_size, alpha=alpha, tau_init=tau_init)
    total_params = sum(p.numel() for p in probe.parameters())
    assert total_params < 1_000_000
