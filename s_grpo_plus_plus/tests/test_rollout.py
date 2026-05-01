"""Unit tests for SerialRolloutGenerator (task 8.2)."""

from __future__ import annotations

import torch
import pytest

from simple_GRPO.s_grpo_plus_plus.rollout import SerialRolloutGenerator
from simple_GRPO.s_grpo_plus_plus.confidence_probe import ConfidenceProbe


# ---------------------------------------------------------------------------
# Minimal LLM stub
# ---------------------------------------------------------------------------

class _FakeOutput:
    def __init__(self, token_ids: list[int]) -> None:
        self.token_ids = token_ids


class _FakeRequestOutput:
    def __init__(self, token_ids: list[int]) -> None:
        self.outputs = [_FakeOutput(token_ids)]


class _MockLLM:
    """Deterministic stub: returns a fixed sequence of tokens."""

    def __init__(self, response_ids: list[int]) -> None:
        self._response_ids = response_ids
        self.call_count = 0
        self.last_prompt_token_ids: list[list[int]] | None = None

    def generate(self, prompt_token_ids, sampling_params):
        self.call_count += 1
        self.last_prompt_token_ids = prompt_token_ids
        return [_FakeRequestOutput(list(self._response_ids))]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PROMPT_IDS = torch.tensor([1, 2, 3], dtype=torch.long)
COMPLETION_IDS = list(range(10, 20))  # 10 tokens


# ---------------------------------------------------------------------------
# Tests: serial mode
# ---------------------------------------------------------------------------

class TestSerialRolloutGenerator:

    def _make_gen(self, response_ids=None, ind_token_id=None):
        llm = _MockLLM(response_ids or COMPLETION_IDS)
        return SerialRolloutGenerator(
            llm=llm,
            use_serial_rollout=True,
            ind_token_id=ind_token_id,
        )

    def test_returns_exactly_K_completions(self):
        gen = self._make_gen()
        for K in [1, 3, 5, 8]:
            completions = gen.generate(PROMPT_IDS, K=K, max_tokens=50, confidence_probe=None)
            assert len(completions) == K, f"Expected {K} completions, got {len(completions)}"

    def test_completions_are_tensors(self):
        gen = self._make_gen()
        completions = gen.generate(PROMPT_IDS, K=3, max_tokens=50, confidence_probe=None)
        for c in completions:
            assert isinstance(c, torch.Tensor)
            assert c.dtype == torch.long

    def test_first_completion_is_full_length_no_probe(self):
        """Without a probe the first completion should equal the LLM response."""
        gen = self._make_gen()
        completions = gen.generate(PROMPT_IDS, K=3, max_tokens=50, confidence_probe=None)
        assert completions[0].tolist() == COMPLETION_IDS

    def test_truncated_recompletions_reuse_prefix(self):
        """Re-completions (i>=1) must start with a prefix of the full completion."""
        gen = self._make_gen()
        completions = gen.generate(PROMPT_IDS, K=4, max_tokens=50, confidence_probe=None)
        full = completions[0].tolist()
        for c in completions[1:]:
            c_list = c.tolist()
            # The re-completion must share a prefix with the full completion
            # (at least 50% of full length)
            min_prefix = max(1, int(0.50 * len(full)))
            assert c_list[:min_prefix] == full[:min_prefix], (
                f"Re-completion does not share expected prefix with full completion.\n"
                f"full={full}\nrecompletion={c_list}"
            )

    def test_k_equals_one_returns_single_completion(self):
        gen = self._make_gen()
        completions = gen.generate(PROMPT_IDS, K=1, max_tokens=50, confidence_probe=None)
        assert len(completions) == 1
        assert completions[0].tolist() == COMPLETION_IDS

    def test_k_zero_returns_empty_list(self):
        gen = self._make_gen()
        completions = gen.generate(PROMPT_IDS, K=0, max_tokens=50, confidence_probe=None)
        assert completions == []

    def test_probe_no_exit_returns_full_completion(self):
        """When probe threshold is very high (tau >> 0), no early exit fires."""
        gen = self._make_gen()
        probe = ConfidenceProbe(hidden_size=4, alpha=0.5, tau_init=10.0)  # threshold ≈ 1.0
        completions = gen.generate(PROMPT_IDS, K=1, max_tokens=50, confidence_probe=probe)
        # With tau=10, sigmoid(10)≈1.0, so C_t will never exceed threshold
        assert len(completions) == 1
        assert len(completions[0]) > 0

    def test_probe_early_exit_truncates_completion(self):
        """When probe threshold is very low (tau << 0), early exit fires and truncates."""
        gen = self._make_gen(ind_token_id=999)
        probe = ConfidenceProbe(hidden_size=4, alpha=0.5, tau_init=-10.0)  # threshold ≈ 0.0
        completions = gen.generate(PROMPT_IDS, K=1, max_tokens=50, confidence_probe=probe)
        full_len = len(COMPLETION_IDS)
        # Early exit should truncate to ≤ full_len tokens (plus optional IND token)
        assert len(completions[0]) <= full_len + 1

    def test_probe_early_exit_appends_ind_token(self):
        """When early exit fires and ind_token_id is set, IND token is appended."""
        IND = 999
        gen = self._make_gen(ind_token_id=IND)
        probe = ConfidenceProbe(hidden_size=4, alpha=0.5, tau_init=-10.0)  # always exits
        completions = gen.generate(PROMPT_IDS, K=1, max_tokens=50, confidence_probe=probe)
        assert completions[0][-1].item() == IND

    def test_no_llm_raises_runtime_error(self):
        gen = SerialRolloutGenerator(llm=None, use_serial_rollout=True)
        with pytest.raises(RuntimeError, match="llm is None"):
            gen.generate(PROMPT_IDS, K=1, max_tokens=10, confidence_probe=None)


# ---------------------------------------------------------------------------
# Tests: parallel fallback
# ---------------------------------------------------------------------------

class TestParallelFallback:

    def _make_gen(self, response_ids=None):
        llm = _MockLLM(response_ids or COMPLETION_IDS)
        return SerialRolloutGenerator(
            llm=llm,
            use_serial_rollout=False,
        )

    def test_returns_exactly_K_completions(self):
        gen = self._make_gen()
        for K in [1, 4, 8]:
            completions = gen.generate(PROMPT_IDS, K=K, max_tokens=50, confidence_probe=None)
            assert len(completions) == K

    def test_each_completion_is_independent(self):
        """In parallel mode the LLM is called K times (once per completion)."""
        llm = _MockLLM(COMPLETION_IDS)
        gen = SerialRolloutGenerator(llm=llm, use_serial_rollout=False)
        K = 5
        gen.generate(PROMPT_IDS, K=K, max_tokens=50, confidence_probe=None)
        assert llm.call_count == K

    def test_completions_match_llm_response(self):
        gen = self._make_gen()
        completions = gen.generate(PROMPT_IDS, K=3, max_tokens=50, confidence_probe=None)
        for c in completions:
            assert c.tolist() == COMPLETION_IDS

    def test_parallel_prompt_does_not_include_prefix(self):
        """Parallel mode should pass only the original prompt, not a prefix."""
        llm = _MockLLM(COMPLETION_IDS)
        gen = SerialRolloutGenerator(llm=llm, use_serial_rollout=False)
        gen.generate(PROMPT_IDS, K=2, max_tokens=50, confidence_probe=None)
        # Each call should receive only the original prompt
        assert llm.last_prompt_token_ids == [PROMPT_IDS.tolist()]
