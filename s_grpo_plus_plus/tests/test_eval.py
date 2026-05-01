"""Unit tests for SGRPOTrainer.evaluate_math() (Task 12.1).

Covers:
- Answer extraction from <answer>...</answer> tags
- math_verify integration
- pass@1 computation
- mean_tokens_per_correct computation

Requirements: 5.1, 5.2, 5.4, 5.5
"""

from __future__ import annotations

import re
import sys
import tempfile
import types
from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest

from simple_GRPO.s_grpo_plus_plus.config import SGRPOConfig
from simple_GRPO.s_grpo_plus_plus.trainer import SGRPOTrainer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def _make_trainer(**kwargs) -> SGRPOTrainer:
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
        log_file = f.name
    config = SGRPOConfig(log_file=log_file, **kwargs)
    return SGRPOTrainer(config=config)


def _example(completion: str, ground_truth: str, token_count: int = 100) -> dict:
    return {"completion": completion, "ground_truth": ground_truth, "token_count": token_count}


@contextmanager
def _mock_math_verify(verify_fn):
    """Inject a fake math_verify module into sys.modules."""
    mock_module = types.ModuleType("math_verify")
    mock_module.parse = lambda x: x  # identity parse
    mock_module.verify = verify_fn
    sys.modules["math_verify"] = mock_module
    try:
        yield mock_module
    finally:
        sys.modules.pop("math_verify", None)


# ---------------------------------------------------------------------------
# Answer extraction from <answer> tags
# ---------------------------------------------------------------------------

class TestAnswerExtraction:
    """Verify that <answer>...</answer> tags are correctly parsed."""

    def test_extracts_simple_number(self):
        text = "Some reasoning. <answer>42</answer>"
        m = _ANSWER_RE.search(text)
        assert m is not None
        assert m.group(1).strip() == "42"

    def test_extracts_fraction(self):
        text = "<answer>\\frac{3}{4}</answer>"
        m = _ANSWER_RE.search(text)
        assert m is not None
        assert m.group(1).strip() == "\\frac{3}{4}"

    def test_extracts_multiline_answer(self):
        text = "<answer>\n  x = 5\n</answer>"
        m = _ANSWER_RE.search(text)
        assert m is not None
        assert m.group(1).strip() == "x = 5"

    def test_no_answer_tag_returns_none(self):
        text = "No answer tags here."
        m = _ANSWER_RE.search(text)
        assert m is None

    def test_evaluate_math_skips_completion_without_answer_tag(self):
        """Completions without <answer> tags are counted as incorrect."""
        trainer = _make_trainer()
        examples = [
            _example("No tags here", "42", token_count=50),
        ]
        result = trainer.evaluate_math(examples, step=0)
        assert result["pass_at_1"] == pytest.approx(0.0)
        assert result["mean_tokens_per_correct"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# math_verify integration
# ---------------------------------------------------------------------------

class TestMathVerifyIntegration:
    """Verify that math_verify.parse and math_verify.verify are used correctly."""

    def test_correct_answer_marked_correct(self):
        """When math_verify.verify returns True, the example is counted as correct."""
        trainer = _make_trainer()
        examples = [_example("<answer>42</answer>", "42", token_count=80)]

        with _mock_math_verify(verify_fn=lambda truth, answer: True):
            result = trainer.evaluate_math(examples, step=0)

        assert result["pass_at_1"] == pytest.approx(1.0)

    def test_incorrect_answer_marked_incorrect(self):
        """When math_verify.verify returns False, the example is counted as incorrect."""
        trainer = _make_trainer()
        examples = [_example("<answer>99</answer>", "42", token_count=80)]

        with _mock_math_verify(verify_fn=lambda truth, answer: False):
            result = trainer.evaluate_math(examples, step=0)

        assert result["pass_at_1"] == pytest.approx(0.0)

    def test_math_verify_called_with_parsed_values(self):
        """math_verify.parse is called on both extracted answer and ground truth."""
        trainer = _make_trainer()
        examples = [_example("<answer>5</answer>", "5", token_count=10)]

        parse_calls: list = []
        verify_calls: list = []

        def tracking_parse(x):
            parse_calls.append(x)
            return x

        def tracking_verify(truth, answer):
            verify_calls.append((truth, answer))
            return True

        mock_module = types.ModuleType("math_verify")
        mock_module.parse = tracking_parse
        mock_module.verify = tracking_verify
        sys.modules["math_verify"] = mock_module
        try:
            trainer.evaluate_math(examples, step=0)
        finally:
            sys.modules.pop("math_verify", None)

        # parse should have been called for both extracted answer and ground truth
        assert len(parse_calls) == 2
        assert len(verify_calls) == 1

    def test_math_verify_unavailable_counts_all_incorrect(self):
        """When math_verify is unavailable, all answers are counted as incorrect."""
        trainer = _make_trainer()
        examples = [
            _example("<answer>42</answer>", "42", token_count=50),
            _example("<answer>7</answer>", "7", token_count=60),
        ]

        # Ensure math_verify is not available
        original = sys.modules.get("math_verify")
        sys.modules.pop("math_verify", None)
        try:
            result = trainer.evaluate_math(examples, step=0)
            # Without math_verify, no answers can be verified → pass@1 = 0
            assert result["pass_at_1"] == pytest.approx(0.0)
        finally:
            if original is not None:
                sys.modules["math_verify"] = original

    def test_math_verify_exception_counts_as_incorrect(self):
        """When math_verify.verify raises, the example is counted as incorrect."""
        trainer = _make_trainer()
        examples = [_example("<answer>bad</answer>", "42", token_count=50)]

        def raising_verify(truth, answer):
            raise ValueError("parse error")

        with _mock_math_verify(verify_fn=raising_verify):
            result = trainer.evaluate_math(examples, step=0)

        assert result["pass_at_1"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# pass@1 computation
# ---------------------------------------------------------------------------

class TestPassAt1:
    """Verify pass@1 = correct_count / total_count."""

    def _run(
        self,
        trainer: SGRPOTrainer,
        examples: list[dict],
        correct_indices: set[int],
        step: int = 0,
    ) -> dict:
        """Run evaluate_math with math_verify mocked to return True for correct_indices."""
        call_count = [0]

        def mock_verify(truth, answer):
            idx = call_count[0]
            call_count[0] += 1
            return idx in correct_indices

        with _mock_math_verify(verify_fn=mock_verify):
            return trainer.evaluate_math(examples, step=step)

    def test_all_correct(self):
        trainer = _make_trainer()
        examples = [
            _example("<answer>1</answer>", "1", token_count=10),
            _example("<answer>2</answer>", "2", token_count=20),
            _example("<answer>3</answer>", "3", token_count=30),
        ]
        result = self._run(trainer, examples, {0, 1, 2})
        assert result["pass_at_1"] == pytest.approx(1.0)

    def test_none_correct(self):
        trainer = _make_trainer()
        examples = [
            _example("<answer>1</answer>", "99", token_count=10),
            _example("<answer>2</answer>", "99", token_count=20),
        ]
        result = self._run(trainer, examples, set())
        assert result["pass_at_1"] == pytest.approx(0.0)

    def test_partial_correct(self):
        trainer = _make_trainer()
        examples = [
            _example("<answer>1</answer>", "1", token_count=10),
            _example("<answer>2</answer>", "99", token_count=20),
            _example("<answer>3</answer>", "3", token_count=30),
            _example("<answer>4</answer>", "99", token_count=40),
        ]
        result = self._run(trainer, examples, {0, 2})
        assert result["pass_at_1"] == pytest.approx(0.5)

    def test_empty_examples_returns_zero(self):
        trainer = _make_trainer()
        result = trainer.evaluate_math([], step=0)
        assert result["pass_at_1"] == pytest.approx(0.0)

    def test_returns_pass_at_1_key(self):
        trainer = _make_trainer()
        result = trainer.evaluate_math([], step=0)
        assert "pass_at_1" in result

    def test_pass_at_1_is_float(self):
        trainer = _make_trainer()
        examples = [_example("<answer>1</answer>", "1", token_count=10)]
        result = self._run(trainer, examples, {0})
        assert isinstance(result["pass_at_1"], float)

    def test_single_example_correct(self):
        trainer = _make_trainer()
        examples = [_example("<answer>7</answer>", "7", token_count=50)]
        result = self._run(trainer, examples, {0})
        assert result["pass_at_1"] == pytest.approx(1.0)

    def test_single_example_incorrect(self):
        trainer = _make_trainer()
        examples = [_example("<answer>7</answer>", "99", token_count=50)]
        result = self._run(trainer, examples, set())
        assert result["pass_at_1"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# mean_tokens_per_correct computation
# ---------------------------------------------------------------------------

class TestMeanTokensPerCorrect:
    """Verify mean_tokens_per_correct = mean(token_count for correct examples)."""

    def _run(
        self,
        trainer: SGRPOTrainer,
        examples: list[dict],
        correct_indices: set[int],
        step: int = 0,
    ) -> dict:
        call_count = [0]

        def mock_verify(truth, answer):
            idx = call_count[0]
            call_count[0] += 1
            return idx in correct_indices

        with _mock_math_verify(verify_fn=mock_verify):
            return trainer.evaluate_math(examples, step=step)

    def test_mean_tokens_single_correct(self):
        trainer = _make_trainer()
        examples = [_example("<answer>1</answer>", "1", token_count=150)]
        result = self._run(trainer, examples, {0})
        assert result["mean_tokens_per_correct"] == pytest.approx(150.0)

    def test_mean_tokens_multiple_correct(self):
        trainer = _make_trainer()
        examples = [
            _example("<answer>1</answer>", "1", token_count=100),
            _example("<answer>2</answer>", "2", token_count=200),
            _example("<answer>3</answer>", "3", token_count=300),
        ]
        result = self._run(trainer, examples, {0, 1, 2})
        assert result["mean_tokens_per_correct"] == pytest.approx(200.0)

    def test_mean_tokens_only_correct_counted(self):
        """Only token counts from correct examples contribute to the mean."""
        trainer = _make_trainer()
        examples = [
            _example("<answer>1</answer>", "1", token_count=100),  # correct
            _example("<answer>2</answer>", "99", token_count=999),  # incorrect
            _example("<answer>3</answer>", "3", token_count=200),  # correct
        ]
        result = self._run(trainer, examples, {0, 2})
        # mean of [100, 200] = 150, not influenced by 999
        assert result["mean_tokens_per_correct"] == pytest.approx(150.0)

    def test_mean_tokens_zero_when_none_correct(self):
        trainer = _make_trainer()
        examples = [
            _example("<answer>1</answer>", "99", token_count=100),
            _example("<answer>2</answer>", "99", token_count=200),
        ]
        result = self._run(trainer, examples, set())
        assert result["mean_tokens_per_correct"] == pytest.approx(0.0)

    def test_mean_tokens_zero_when_empty(self):
        trainer = _make_trainer()
        result = trainer.evaluate_math([], step=0)
        assert result["mean_tokens_per_correct"] == pytest.approx(0.0)

    def test_returns_mean_tokens_per_correct_key(self):
        trainer = _make_trainer()
        result = trainer.evaluate_math([], step=0)
        assert "mean_tokens_per_correct" in result

    def test_mean_tokens_is_float(self):
        trainer = _make_trainer()
        examples = [_example("<answer>1</answer>", "1", token_count=50)]
        result = self._run(trainer, examples, {0})
        assert isinstance(result["mean_tokens_per_correct"], float)

    def test_mean_tokens_excludes_no_tag_completions(self):
        """Completions without <answer> tags don't contribute to mean tokens."""
        trainer = _make_trainer()
        examples = [
            _example("no tags", "1", token_count=999),  # no tag → skipped
            _example("<answer>2</answer>", "2", token_count=100),  # correct
        ]
        # Only index 0 in verify calls (the one with a tag)
        result = self._run(trainer, examples, {0})
        assert result["mean_tokens_per_correct"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# Metrics logging
# ---------------------------------------------------------------------------

class TestEvalMetricsLogging:
    """Verify that evaluate_math logs via metrics_logger.log_eval."""

    def test_log_eval_called_once(self):
        trainer = _make_trainer()
        logged: list[dict] = []

        def capturing_log_eval(**kwargs):
            logged.append(kwargs)

        trainer.metrics_logger.log_eval = capturing_log_eval  # type: ignore[method-assign]
        trainer.evaluate_math([], step=5)

        assert len(logged) == 1

    def test_log_eval_receives_correct_step(self):
        trainer = _make_trainer()
        logged: list[dict] = []

        def capturing_log_eval(**kwargs):
            logged.append(kwargs)

        trainer.metrics_logger.log_eval = capturing_log_eval  # type: ignore[method-assign]
        trainer.evaluate_math([], step=42)

        assert logged[0]["step"] == 42

    def test_log_eval_receives_pass_at_1(self):
        trainer = _make_trainer()
        logged: list[dict] = []

        def capturing_log_eval(**kwargs):
            logged.append(kwargs)

        trainer.metrics_logger.log_eval = capturing_log_eval  # type: ignore[method-assign]
        trainer.evaluate_math([], step=0)

        assert "pass_at_1" in logged[0]

    def test_log_eval_receives_mean_tokens_per_correct(self):
        trainer = _make_trainer()
        logged: list[dict] = []

        def capturing_log_eval(**kwargs):
            logged.append(kwargs)

        trainer.metrics_logger.log_eval = capturing_log_eval  # type: ignore[method-assign]
        trainer.evaluate_math([], step=0)

        assert "mean_tokens_per_correct" in logged[0]

    def test_log_eval_values_match_computed_metrics(self):
        """Values passed to log_eval match the returned metrics dict."""
        trainer = _make_trainer()
        logged: list[dict] = []

        def capturing_log_eval(**kwargs):
            logged.append(kwargs)

        trainer.metrics_logger.log_eval = capturing_log_eval  # type: ignore[method-assign]

        examples = [_example("<answer>1</answer>", "1", token_count=120)]

        with _mock_math_verify(verify_fn=lambda t, a: True):
            result = trainer.evaluate_math(examples, step=10)

        assert logged[0]["pass_at_1"] == pytest.approx(result["pass_at_1"])
        assert logged[0]["mean_tokens_per_correct"] == pytest.approx(result["mean_tokens_per_correct"])
        assert logged[0]["step"] == 10


# ===========================================================================
# Tests for SGRPOTrainer.evaluate_code() (Task 12.2)
#
# Requirements: 6.1, 6.4, 6.7
# ===========================================================================


def _code_example(completion: str, tests: list[str], token_count: int = 100) -> dict:
    return {"completion": completion, "tests": tests, "token_count": token_count}


# ---------------------------------------------------------------------------
# pass@1 computation from sandbox results
# ---------------------------------------------------------------------------

class TestEvaluateCodePassAt1:
    """Verify pass@1 = correct_count / total_count for code evaluation."""

    def test_all_pass(self):
        """All completions pass → pass@1 = 1.0."""
        trainer = _make_trainer()
        examples = [
            _code_example("x = 1", ["assert x == 1"], token_count=10),
            _code_example("y = 2", ["assert y == 2"], token_count=20),
        ]
        result = trainer.evaluate_code(examples, step=0)
        assert result["pass_at_1"] == pytest.approx(1.0)

    def test_none_pass(self):
        """No completions pass → pass@1 = 0.0."""
        trainer = _make_trainer()
        examples = [
            _code_example("x = 99", ["assert x == 1"], token_count=10),
            _code_example("y = 99", ["assert y == 2"], token_count=20),
        ]
        result = trainer.evaluate_code(examples, step=0)
        assert result["pass_at_1"] == pytest.approx(0.0)

    def test_partial_pass(self):
        """Half the completions pass → pass@1 = 0.5."""
        trainer = _make_trainer()
        examples = [
            _code_example("x = 1", ["assert x == 1"], token_count=10),   # correct
            _code_example("x = 99", ["assert x == 1"], token_count=20),  # incorrect
        ]
        result = trainer.evaluate_code(examples, step=0)
        assert result["pass_at_1"] == pytest.approx(0.5)

    def test_empty_examples_returns_zero(self):
        """Empty example list → pass@1 = 0.0."""
        trainer = _make_trainer()
        result = trainer.evaluate_code([], step=0)
        assert result["pass_at_1"] == pytest.approx(0.0)

    def test_returns_pass_at_1_key(self):
        trainer = _make_trainer()
        result = trainer.evaluate_code([], step=0)
        assert "pass_at_1" in result

    def test_pass_at_1_is_float(self):
        trainer = _make_trainer()
        examples = [_code_example("x = 1", ["assert x == 1"], token_count=10)]
        result = trainer.evaluate_code(examples, step=0)
        assert isinstance(result["pass_at_1"], float)

    def test_at_least_one_test_passes_counts_as_correct(self):
        """A completion is correct if fraction > 0.0 (at least one test passes)."""
        trainer = _make_trainer()
        # Two tests: first passes, second fails
        examples = [
            _code_example(
                "x = 1",
                ["assert x == 1", "assert x == 99"],
                token_count=50,
            )
        ]
        result = trainer.evaluate_code(examples, step=0)
        # fraction = 0.5 > 0.0 → correct
        assert result["pass_at_1"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Timeout handling returns ProcessScore = 0.0
# ---------------------------------------------------------------------------

class TestEvaluateCodeTimeout:
    """Verify that timed-out code is treated as incorrect (fraction = 0.0)."""

    def test_timeout_counts_as_incorrect(self):
        """Code that exceeds the timeout is counted as incorrect."""
        trainer = _make_trainer(code_exec_timeout=1)
        # Infinite loop will time out
        examples = [
            _code_example(
                "while True: pass",
                ["assert True"],
                token_count=30,
            )
        ]
        result = trainer.evaluate_code(examples, step=0)
        assert result["pass_at_1"] == pytest.approx(0.0)

    def test_timeout_mean_tokens_zero(self):
        """When all completions time out, mean_tokens_per_correct = 0.0."""
        trainer = _make_trainer(code_exec_timeout=1)
        examples = [
            _code_example("while True: pass", ["assert True"], token_count=100),
        ]
        result = trainer.evaluate_code(examples, step=0)
        assert result["mean_tokens_per_correct"] == pytest.approx(0.0)

    def test_exception_counts_as_incorrect(self):
        """Code that raises an exception is counted as incorrect."""
        trainer = _make_trainer()
        examples = [
            _code_example(
                "raise ValueError('boom')",
                ["assert True"],
                token_count=20,
            )
        ]
        result = trainer.evaluate_code(examples, step=0)
        assert result["pass_at_1"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# mean_tokens_per_correct computation
# ---------------------------------------------------------------------------

class TestEvaluateCodeMeanTokens:
    """Verify mean_tokens_per_correct = mean(token_count for correct examples)."""

    def test_single_correct(self):
        trainer = _make_trainer()
        examples = [_code_example("x = 5", ["assert x == 5"], token_count=150)]
        result = trainer.evaluate_code(examples, step=0)
        assert result["mean_tokens_per_correct"] == pytest.approx(150.0)

    def test_multiple_correct(self):
        trainer = _make_trainer()
        examples = [
            _code_example("x = 1", ["assert x == 1"], token_count=100),
            _code_example("x = 2", ["assert x == 2"], token_count=200),
            _code_example("x = 3", ["assert x == 3"], token_count=300),
        ]
        result = trainer.evaluate_code(examples, step=0)
        assert result["mean_tokens_per_correct"] == pytest.approx(200.0)

    def test_only_correct_counted(self):
        """Incorrect completions do not contribute to mean_tokens_per_correct."""
        trainer = _make_trainer()
        examples = [
            _code_example("x = 1", ["assert x == 1"], token_count=100),   # correct
            _code_example("x = 99", ["assert x == 1"], token_count=999),  # incorrect
            _code_example("x = 3", ["assert x == 3"], token_count=200),   # correct
        ]
        result = trainer.evaluate_code(examples, step=0)
        # mean of [100, 200] = 150, not influenced by 999
        assert result["mean_tokens_per_correct"] == pytest.approx(150.0)

    def test_zero_when_none_correct(self):
        trainer = _make_trainer()
        examples = [
            _code_example("x = 99", ["assert x == 1"], token_count=100),
        ]
        result = trainer.evaluate_code(examples, step=0)
        assert result["mean_tokens_per_correct"] == pytest.approx(0.0)

    def test_zero_when_empty(self):
        trainer = _make_trainer()
        result = trainer.evaluate_code([], step=0)
        assert result["mean_tokens_per_correct"] == pytest.approx(0.0)

    def test_returns_mean_tokens_per_correct_key(self):
        trainer = _make_trainer()
        result = trainer.evaluate_code([], step=0)
        assert "mean_tokens_per_correct" in result

    def test_mean_tokens_is_float(self):
        trainer = _make_trainer()
        examples = [_code_example("x = 1", ["assert x == 1"], token_count=50)]
        result = trainer.evaluate_code(examples, step=0)
        assert isinstance(result["mean_tokens_per_correct"], float)


# ---------------------------------------------------------------------------
# Separate ConfidenceProbe for code domain (Req 6.4)
# ---------------------------------------------------------------------------

class TestCodeDomainConfidenceProbe:
    """Verify that a separate ConfidenceProbe exists for the code domain."""

    def test_code_probe_exists(self):
        """SGRPOTrainer must have a confidence_probe_code attribute."""
        trainer = _make_trainer()
        assert hasattr(trainer, "confidence_probe_code")

    def test_code_probe_is_independent(self):
        """confidence_probe_code must be a different object from confidence_probe."""
        trainer = _make_trainer()
        assert trainer.confidence_probe is not trainer.confidence_probe_code

    def test_code_probe_has_independent_tau(self):
        """Modifying tau on one probe must not affect the other."""
        import torch

        trainer = _make_trainer()
        with torch.no_grad():
            trainer.confidence_probe.tau.fill_(1.0)
        # The code probe's tau should remain at its initial value
        assert trainer.confidence_probe_code.tau.item() != pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Metrics logging for evaluate_code
# ---------------------------------------------------------------------------

class TestEvaluateCodeMetricsLogging:
    """Verify that evaluate_code logs via metrics_logger.log_eval."""

    def test_log_eval_called_once(self):
        trainer = _make_trainer()
        logged: list[dict] = []

        def capturing_log_eval(**kwargs):
            logged.append(kwargs)

        trainer.metrics_logger.log_eval = capturing_log_eval  # type: ignore[method-assign]
        trainer.evaluate_code([], step=7)

        assert len(logged) == 1

    def test_log_eval_receives_correct_step(self):
        trainer = _make_trainer()
        logged: list[dict] = []

        def capturing_log_eval(**kwargs):
            logged.append(kwargs)

        trainer.metrics_logger.log_eval = capturing_log_eval  # type: ignore[method-assign]
        trainer.evaluate_code([], step=99)

        assert logged[0]["step"] == 99

    def test_log_eval_values_match_returned_metrics(self):
        trainer = _make_trainer()
        logged: list[dict] = []

        def capturing_log_eval(**kwargs):
            logged.append(kwargs)

        trainer.metrics_logger.log_eval = capturing_log_eval  # type: ignore[method-assign]

        examples = [_code_example("x = 1", ["assert x == 1"], token_count=80)]
        result = trainer.evaluate_code(examples, step=3)

        assert logged[0]["pass_at_1"] == pytest.approx(result["pass_at_1"])
        assert logged[0]["mean_tokens_per_correct"] == pytest.approx(
            result["mean_tokens_per_correct"]
        )
        assert logged[0]["step"] == 3
