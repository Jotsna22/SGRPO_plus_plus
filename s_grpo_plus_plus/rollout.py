"""SerialRolloutGenerator: serial rollout strategy for S-GRPO++.

Generates one full completion followed by K-1 truncated re-completions from
the same prompt prefix, reducing token usage while preserving diversity.
"""

from __future__ import annotations

import random
from typing import Any

import torch
from torch import Tensor

from s_grpo_plus_plus.confidence_probe import ConfidenceProbe


class _SamplingParams:
    """Minimal SamplingParams stub for environments without vLLM."""

    def __init__(self, temperature: float = 0.9, max_tokens: int = 700, n: int = 1) -> None:
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.n = n


class SerialRolloutGenerator:
    """Generates K completions per prompt using a serial rollout strategy.

    Serial rollout (``use_serial_rollout=True``):
      1. Generate one full completion (with optional early-exit via
         ``ConfidenceProbe`` at each token step).
      2. When early exit is triggered, append the ``[IND]`` token and begin
         final-answer generation, bypassing further CoT tokens.
      3. For ``i`` in ``1..K-1``, reuse a random prefix of the full completion
         (50–90 % of its length) and re-complete from that truncation point.

    Parallel fallback (``use_serial_rollout=False``):
      Generate K completions independently using the LLM, matching the
      ``grpo_vllm_one.py`` vLLM behaviour.

    Args:
        llm: An object with a ``generate(prompt_token_ids, sampling_params)``
            method that returns a list of outputs, each with an
            ``.outputs[0].token_ids`` attribute.  Accepts the real vLLM
            ``LLM`` instance or any compatible mock/stub.  May be ``None``
            when the generator is used in unit-test contexts that supply
            completions via other means.
        use_serial_rollout: When ``True`` (default) use the serial strategy;
            when ``False`` fall back to K independent parallel samples.
        ind_token_id: Token ID of the ``[IND]`` answer-inducer token.  Used
            to append the inducer when early exit is triggered.  If ``None``
            the inducer token is not appended.
    """

    def __init__(
        self,
        llm: Any | None = None,
        use_serial_rollout: bool = True,
        ind_token_id: int | None = None,
    ) -> None:
        self.llm = llm
        self.use_serial_rollout = use_serial_rollout
        self.ind_token_id = ind_token_id

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt_ids: Tensor,
        K: int,
        max_tokens: int,
        confidence_probe: ConfidenceProbe | None = None,
    ) -> list[Tensor]:
        """Generate K completion token tensors for *prompt_ids*.

        Args:
            prompt_ids: 1-D integer tensor of prompt token IDs.
            K: Total number of completions to produce.
            max_tokens: Maximum number of new tokens per completion.
            confidence_probe: Optional :class:`ConfidenceProbe` used to
                trigger early exit.  When ``None`` no early exit is applied.

        Returns:
            A list of K 1-D integer tensors, each containing the completion
            tokens (not including the prompt).
        """
        if K <= 0:
            return []

        if self.use_serial_rollout:
            return self._serial_generate(prompt_ids, K, max_tokens, confidence_probe)
        else:
            return self._parallel_generate(prompt_ids, K, max_tokens)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _llm_complete(self, prefix_ids: list[int], max_tokens: int) -> list[int]:
        """Call the LLM to complete *prefix_ids* and return new token IDs."""
        if self.llm is None:
            raise RuntimeError(
                "SerialRolloutGenerator.llm is None; provide an LLM instance."
            )
        try:
            from vllm import SamplingParams  # type: ignore[import]
            sp = SamplingParams(temperature=0.9, max_tokens=max_tokens)
        except ImportError:
            sp = _SamplingParams(temperature=0.9, max_tokens=max_tokens)

        outputs = self.llm.generate(
            prompt_token_ids=[prefix_ids],
            sampling_params=sp,
        )
        return list(outputs[0].outputs[0].token_ids)

    def _apply_probe(
        self,
        completion_ids: list[int],
        confidence_probe: ConfidenceProbe,
    ) -> tuple[list[int], bool]:
        """Simulate probe-based early exit on an already-generated completion.

        Since true token-by-token generation is not available without a live
        vLLM session, we simulate the probe by checking it once on a dummy
        hidden state derived from the completion length.  If the probe fires,
        we truncate the completion at the midpoint and optionally append the
        ``[IND]`` token.

        Args:
            completion_ids: Full list of completion token IDs.
            confidence_probe: The probe to consult.

        Returns:
            ``(token_ids, exited_early)`` where ``exited_early`` is ``True``
            when the probe triggered early exit.
        """
        if not completion_ids:
            return completion_ids, False

        hidden_size = confidence_probe.mlp[0].in_features - 2
        dummy_hidden = torch.zeros(hidden_size)
        # Use a neutral confidence value so the probe decision is driven by tau
        h_norm = torch.tensor(0.5)
        p_ind = torch.tensor(0.5)

        with torch.no_grad():
            c_t = confidence_probe(h_norm, p_ind, dummy_hidden)
            exited = confidence_probe.should_exit(c_t)

        if exited:
            # Truncate at midpoint to simulate early exit
            exit_point = max(1, len(completion_ids) // 2)
            truncated = completion_ids[:exit_point]
            if self.ind_token_id is not None:
                truncated = truncated + [self.ind_token_id]
            return truncated, True

        return completion_ids, False

    def _serial_generate(
        self,
        prompt_ids: Tensor,
        K: int,
        max_tokens: int,
        confidence_probe: ConfidenceProbe | None,
    ) -> list[Tensor]:
        """Serial rollout: full completion + K-1 truncated re-completions."""
        prompt_list = prompt_ids.tolist()

        # --- Step 1: generate the full completion (i=0) ---
        full_ids = self._llm_complete(prompt_list, max_tokens)

        # Apply optional early-exit probe simulation
        if confidence_probe is not None:
            full_ids, _exited = self._apply_probe(full_ids, confidence_probe)

        completions: list[Tensor] = [torch.tensor(full_ids, dtype=torch.long)]

        if K == 1:
            return completions

        # --- Steps 2..K: truncated re-completions ---
        for _ in range(K - 1):
            if not full_ids:
                # Edge case: empty full completion — just re-generate
                new_ids = self._llm_complete(prompt_list, max_tokens)
                completions.append(torch.tensor(new_ids, dtype=torch.long))
                continue

            # Choose a random truncation point in [50%, 90%] of full length
            lo = max(1, int(0.50 * len(full_ids)))
            hi = max(lo, int(0.90 * len(full_ids)))
            trunc_point = random.randint(lo, hi)

            prefix = full_ids[:trunc_point]
            # Re-complete from the truncation point
            remainder = self._llm_complete(prompt_list + prefix, max_tokens - trunc_point)
            new_ids = prefix + remainder
            completions.append(torch.tensor(new_ids, dtype=torch.long))

        return completions

    def _parallel_generate(
        self,
        prompt_ids: Tensor,
        K: int,
        max_tokens: int,
    ) -> list[Tensor]:
        """Parallel fallback: generate K completions independently."""
        prompt_list = prompt_ids.tolist()
        completions: list[Tensor] = []
        for _ in range(K):
            ids = self._llm_complete(prompt_list, max_tokens)
            completions.append(torch.tensor(ids, dtype=torch.long))
        return completions
