"""Continuous reward computation for S-GRPO++.

Implements ContinuousRewardComputer which combines outcome correctness and
process quality into a decayed per-rollout reward signal.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import torch
from torch import Tensor

from s_grpo_plus_plus.code_sandbox import CodeSandbox

logger = logging.getLogger(__name__)

# Regex to extract answer from <answer>...</answer> tags
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def normalize_rewards(rewards: torch.Tensor) -> torch.Tensor:
    """Normalize K rewards to zero mean and unit variance.

    Applies ``(r - r.mean()) / (r.std() + 1e-4)``.  When all rewards are
    identical (variance < 0.01) the tensor is returned unchanged, consistent
    with the pattern in ``grpo_vllm_one.py``.

    Args:
        rewards: 1-D float tensor of shape ``(K,)``.

    Returns:
        Normalized tensor of the same shape, or the original tensor when
        variance is below the skip threshold.
    """
    if rewards.var().item() < 0.01:
        return rewards
    return (rewards - rewards.mean()) / (rewards.std() + 1e-4)


def _extract_answer(completion: str) -> Optional[str]:
    """Extract the content of the first <answer>...</answer> block."""
    m = _ANSWER_RE.search(completion)
    return m.group(1).strip() if m else None


class ContinuousRewardComputer:
    """Computes per-rollout continuous rewards combining outcome and process scores.

    For each rollout index i (0-based):
        outcome_i  = 1.0 if correct else -1.0
        process_i  = PRM score (math) or unit-test fraction (code)
        r_i        = (w1 * outcome_i + w2 * process_i) * (1 - i / K)

    Args:
        w1: Weight for outcome score (default 0.7).
        w2: Weight for process score (default 0.3).
        prm_checkpoint: HuggingFace path to Math-Shepherd PRM checkpoint.
            If None or unavailable, process score falls back to 0.0.
        code_exec_timeout: Subprocess timeout in seconds for code execution.
    """

    def __init__(
        self,
        w1: float = 0.7,
        w2: float = 0.3,
        prm_checkpoint: Optional[str] = None,
        code_exec_timeout: int = 10,
    ) -> None:
        self.w1 = w1
        self.w2 = w2
        self.prm_checkpoint = prm_checkpoint
        self.code_exec_timeout = code_exec_timeout

        self._prm_model = None
        self._prm_tokenizer = None
        self._prm_available = False

        if prm_checkpoint is not None:
            self._load_prm(prm_checkpoint)

        self._sandbox = CodeSandbox()

    # ------------------------------------------------------------------
    # PRM loading
    # ------------------------------------------------------------------

    def _load_prm(self, checkpoint: str) -> None:
        """Attempt to load the Math-Shepherd PRM from a HuggingFace checkpoint."""
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._prm_tokenizer = AutoTokenizer.from_pretrained(checkpoint)
            self._prm_model = AutoModelForSequenceClassification.from_pretrained(
                checkpoint
            )
            self._prm_model.eval()
            self._prm_available = True
            logger.info("Loaded Math-Shepherd PRM from %s", checkpoint)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Math-Shepherd PRM checkpoint %r unavailable (%s). "
                "Falling back to ProcessScore=0.0.",
                checkpoint,
                exc,
            )
            self._prm_available = False

    # ------------------------------------------------------------------
    # Score helpers
    # ------------------------------------------------------------------

    def _math_outcome_score(self, completion: str, ground_truth: str) -> float:
        """Return 1.0 if the math answer is correct, -1.0 otherwise."""
        answer = _extract_answer(completion)
        if answer is None:
            return -1.0
        try:
            from math_verify import parse, verify

            parsed_answer = parse(answer)
            parsed_truth = parse(ground_truth)
            return 1.0 if verify(parsed_truth, parsed_answer) else -1.0
        except Exception:  # noqa: BLE001
            return -1.0

    def _math_process_score(self, completion: str) -> float:
        """Return the mean PRM step score, or 0.0 if PRM is unavailable."""
        if not self._prm_available:
            return 0.0
        try:
            inputs = self._prm_tokenizer(
                completion,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )
            with torch.no_grad():
                outputs = self._prm_model(**inputs)
            # Use the mean of logits as a proxy for step-level quality
            score = float(torch.sigmoid(outputs.logits).mean().item())
            # Map from [0, 1] to [-1, 1] to be consistent with outcome range
            return score * 2.0 - 1.0
        except Exception:  # noqa: BLE001
            return 0.0

    def _code_outcome_score(self, completion: str, ground_truth: str) -> float:
        """Return 1.0 if the code passes the ground-truth check, -1.0 otherwise.

        For code domain the ground_truth is treated as a test string.
        """
        fraction = self._sandbox.run(
            completion, [ground_truth], timeout=self.code_exec_timeout
        )
        return 1.0 if fraction > 0.0 else -1.0

    def _code_process_score(self, completion: str, tests: list[str]) -> float:
        """Return the fraction of unit tests passed, mapped to [-1, 1]."""
        if not tests:
            return 0.0
        fraction = self._sandbox.run(
            completion, tests, timeout=self.code_exec_timeout
        )
        # Map [0, 1] → [-1, 1] to be consistent with outcome score range
        return fraction * 2.0 - 1.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(
        self,
        completions: list[str],
        ground_truth: str,
        domain: str,
        K: int,
        tests: Optional[list[str]] = None,
    ) -> Tensor:
        """Compute continuous rewards for K rollout completions.

        Args:
            completions: List of K completion strings.
            ground_truth: Ground-truth answer string (math) or primary test (code).
            domain: ``"math"`` or ``"code"``.
            K: Total number of rollouts (must equal ``len(completions)``).
            tests: Optional list of unit-test strings for code domain process scoring.

        Returns:
            Float tensor of shape ``(K,)`` with per-rollout rewards.
        """
        if len(completions) != K:
            raise ValueError(
                f"Expected {K} completions, got {len(completions)}"
            )

        rewards: list[float] = []

        for i, completion in enumerate(completions):
            decay = 1.0 - i / K

            if domain == "math":
                outcome = self._math_outcome_score(completion, ground_truth)
                process = self._math_process_score(completion)
            elif domain == "code":
                outcome = self._code_outcome_score(completion, ground_truth)
                process = self._code_process_score(completion, tests or [])
            else:
                raise ValueError(f"Unknown domain {domain!r}. Expected 'math' or 'code'.")

            r_i = (self.w1 * outcome + self.w2 * process) * decay
            rewards.append(r_i)

        return torch.tensor(rewards, dtype=torch.float32)

    def compute_binary(
        self,
        completions: list[str],
        ground_truth: str,
        domain: str,
        K: int,
        tests: Optional[list[str]] = None,
    ) -> Tensor:
        """Compute binary rewards for K rollout completions (S-GRPO v1 behavior).

        Returns 1.0 for correct completions and -1.0 for incorrect ones,
        without process scores or decay. This matches the S-GRPO v1 baseline
        and is used when ``use_continuous_reward=False``.

        Args:
            completions: List of K completion strings.
            ground_truth: Ground-truth answer string (math) or primary test (code).
            domain: ``"math"`` or ``"code"``.
            K: Total number of rollouts (must equal ``len(completions)``).
            tests: Unused; accepted for API compatibility with ``compute()``.

        Returns:
            Float tensor of shape ``(K,)`` with values 1.0 (correct) or -1.0 (incorrect).
        """
        if len(completions) != K:
            raise ValueError(
                f"Expected {K} completions, got {len(completions)}"
            )

        rewards: list[float] = []

        for completion in completions:
            if domain == "math":
                outcome = self._math_outcome_score(completion, ground_truth)
            elif domain == "code":
                outcome = self._code_outcome_score(completion, ground_truth)
            else:
                raise ValueError(f"Unknown domain {domain!r}. Expected 'math' or 'code'.")

            rewards.append(outcome)

        return torch.tensor(rewards, dtype=torch.float32)
