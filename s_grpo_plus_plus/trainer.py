"""SGRPOTrainer: S-GRPO++ trainer subclassing TRL's GRPOTrainer.

Implements serial rollout generation, confidence probe early-exit,
continuous process rewards, two-phase training, checkpointing, and
metrics logging.
"""

from __future__ import annotations

import logging
from typing import Optional, Any

import torch

from s_grpo_plus_plus.config import SGRPOConfig, set_seed, load_ablation_preset
from s_grpo_plus_plus.confidence_probe import ConfidenceProbe
from s_grpo_plus_plus.rewards import ContinuousRewardComputer, normalize_rewards
from s_grpo_plus_plus.rollout import SerialRolloutGenerator
from s_grpo_plus_plus.checkpointing import CheckpointManager
from s_grpo_plus_plus.metrics import MetricsLogger

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Graceful TRL import
# ---------------------------------------------------------------------------

try:
    from trl import GRPOTrainer
    _BASE_CLASS = GRPOTrainer
    _TRL_AVAILABLE = True
except ImportError:
    class _GRPOTrainerStub:  # type: ignore[no-redef]
        """Minimal stub used when TRL is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

    _BASE_CLASS = _GRPOTrainerStub  # type: ignore[assignment,misc]
    _TRL_AVAILABLE = False


# ---------------------------------------------------------------------------
# SGRPOTrainer
# ---------------------------------------------------------------------------

class SGRPOTrainer(_BASE_CLASS):  # type: ignore[misc]
    """S-GRPO++ trainer extending TRL's GRPOTrainer.

    Adds:
    - Serial rollout generation (one full + K-1 truncated re-completions)
    - Confidence Probe for dynamic early-exit
    - Continuous Process Reward replacing binary rewards
    - Two-phase training (warm-up probe-only → joint probe+policy)
    - Structured checkpointing and metrics logging

    Args:
        config: :class:`SGRPOConfig` holding all hyperparameters and flags.
        model: The policy language model (optional; may be ``None`` in tests).
        tokenizer: The tokenizer (optional). When provided, the ``[IND]``
            answer-inducer token is added to its vocabulary.
        **kwargs: Additional keyword arguments forwarded to the TRL base class
            when TRL is available.
    """

    def __init__(
        self,
        config: SGRPOConfig,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        # ------------------------------------------------------------------
        # 1. Set random seeds
        # ------------------------------------------------------------------
        set_seed(config.seed)

        # ------------------------------------------------------------------
        # 2. Apply ablation preset (already handled in SGRPOConfig.__post_init__,
        #    but we re-apply here in case config was mutated after construction)
        # ------------------------------------------------------------------
        if config.ablation_preset is not None:
            flags = load_ablation_preset(config.ablation_preset)
            config.use_confidence_probe = flags["use_confidence_probe"]
            config.use_continuous_reward = flags["use_continuous_reward"]
            config.use_serial_rollout = flags["use_serial_rollout"]

        # ------------------------------------------------------------------
        # 3. Log startup info
        # ------------------------------------------------------------------
        logger.info(
            "SGRPOTrainer initializing | seed=%d | phase=warm_up | "
            "use_confidence_probe=%s | use_continuous_reward=%s | "
            "use_serial_rollout=%s | ablation_preset=%s",
            config.seed,
            config.use_confidence_probe,
            config.use_continuous_reward,
            config.use_serial_rollout,
            config.ablation_preset,
        )

        # ------------------------------------------------------------------
        # 4. Store config
        # ------------------------------------------------------------------
        self.config = config

        # ------------------------------------------------------------------
        # 5. Determine hidden size from model (fall back to 768)
        # ------------------------------------------------------------------
        hidden_size = 768
        if model is not None:
            # Try common attribute paths used by HuggingFace models
            for attr in ("config.hidden_size", "hidden_size"):
                try:
                    parts = attr.split(".")
                    obj = model
                    for part in parts:
                        obj = getattr(obj, part)
                    hidden_size = int(obj)
                    break
                except AttributeError:
                    continue

        # ------------------------------------------------------------------
        # 6. Initialize sub-components
        # ------------------------------------------------------------------
        self.confidence_probe = ConfidenceProbe(
            hidden_size=hidden_size,
            alpha=config.alpha,
            tau_init=config.tau_init,
        )

        # Separate ConfidenceProbe calibration parameters for the code domain
        # (Req 6.4): independent of the math domain probe.
        self.confidence_probe_code = ConfidenceProbe(
            hidden_size=hidden_size,
            alpha=config.alpha,
            tau_init=config.tau_init,
        )

        self.reward_computer = ContinuousRewardComputer(
            w1=config.w1,
            w2=config.w2,
            prm_checkpoint=config.prm_checkpoint,
            code_exec_timeout=config.code_exec_timeout,
        )

        self.rollout_generator = SerialRolloutGenerator(
            llm=None,
            use_serial_rollout=config.use_serial_rollout,
        )

        self.checkpoint_manager = CheckpointManager()

        self.metrics_logger = MetricsLogger(
            log_file=config.log_file,
            seed=config.seed,
        )

        # ------------------------------------------------------------------
        # 7. Add [IND] token to tokenizer vocabulary
        # ------------------------------------------------------------------
        if tokenizer is not None:
            self._add_ind_token(tokenizer)

        # ------------------------------------------------------------------
        # 8. Training-state bookkeeping
        # ------------------------------------------------------------------
        self._current_phase: str = "warm_up"
        self._warmup_step_count: int = 0
        self._positive_sample_count: int = 0
        self._warmup_done: bool = False

        # ------------------------------------------------------------------
        # 9. Call base-class __init__ when TRL is available
        # ------------------------------------------------------------------
        if _TRL_AVAILABLE and model is not None:
            try:
                super().__init__(model=model, tokenizer=tokenizer, **kwargs)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "SGRPOTrainer: base-class __init__ raised %s — "
                    "continuing without TRL initialisation.",
                    exc,
                )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Core generation override
    # ------------------------------------------------------------------

    def _generate_completions(self, prompt_ids: Any, **kwargs: Any) -> list[Any]:
        """Generate K completions for the given prompt.

        Delegates to :class:`SerialRolloutGenerator` when
        ``config.use_serial_rollout`` is ``True``.  Domain-specific max CoT
        lengths are applied: 2048 tokens for math, 6144 tokens for code.
        For the code domain, the answer-inducer pattern is a Python code block
        (triple-backtick fenced block).

        Args:
            prompt_ids: 1-D integer tensor of prompt token IDs.
            **kwargs: Additional keyword arguments (ignored; present for
                compatibility with the TRL base-class signature).

        Returns:
            A list of K completion tensors.
        """
        # Select domain-specific max CoT length (Req 5.3, 6.3)
        if self.config.domain == "code":
            max_tokens = self.config.max_cot_length_code   # 6144
        else:
            max_tokens = self.config.max_cot_length_math   # 2048

        # Optionally pass the confidence probe (Req 2.3, 9.2)
        probe_or_none = (
            self.confidence_probe if self.config.use_confidence_probe else None
        )

        # Delegate to the rollout generator (Req 1.1, 1.2)
        return self.rollout_generator.generate(
            prompt_ids,
            K=self.config.K,
            max_tokens=max_tokens,
            confidence_probe=probe_or_none,
        )

    def _compute_rewards(
        self,
        completions: list[str],
        ground_truth: str,
        tests: list[str] | None = None,
    ) -> torch.Tensor:
        """Compute normalized rewards for K completions.

        Delegates to :class:`ContinuousRewardComputer` based on the
        ``use_continuous_reward`` flag, then normalizes the result.

        Args:
            completions: List of K completion strings.
            ground_truth: Ground-truth answer (math) or primary test (code).
            tests: Optional unit-test strings for code domain process scoring.

        Returns:
            Normalized float tensor of shape ``(K,)``.
        """
        K = len(completions)
        if self.config.use_continuous_reward:
            rewards = self.reward_computer.compute(
                completions,
                ground_truth,
                self.config.domain,
                K=K,
                tests=tests,
            )
        else:
            rewards = self.reward_computer.compute_binary(
                completions,
                ground_truth,
                self.config.domain,
                K=K,
                tests=tests,
            )
        return normalize_rewards(rewards)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _warmup_step(self, batch: dict, global_step: int = 0) -> dict:
        """Execute one warm-up training step (probe only, policy frozen).

        Returns dict with 'probe_loss', 'probe_precision', 'warmup_done'.
        """
        # 1. Freeze policy model parameters
        model = getattr(self, "model", None)
        if model is not None:
            for param in model.parameters():
                param.requires_grad = False

        # 2. Compute probe supervision loss via BCE
        probe_target = batch.get("probe_target", torch.tensor(0.5))
        if not isinstance(probe_target, torch.Tensor):
            probe_target = torch.tensor(float(probe_target))

        # Build dummy inputs from batch or zeros
        hidden_size = self.confidence_probe.mlp[0].in_features - 2
        h_norm = torch.tensor(batch.get("h_norm", 0.5))
        p_ind = torch.tensor(batch.get("p_ind", 0.5))
        hidden = batch.get("hidden", torch.zeros(hidden_size))
        if not isinstance(hidden, torch.Tensor):
            hidden = torch.tensor(hidden, dtype=torch.float32)

        probe_output = self.confidence_probe(h_norm, p_ind, hidden)
        probe_loss = torch.nn.functional.binary_cross_entropy(
            probe_output.reshape(1),
            probe_target.reshape(1).float(),
        )

        # probe_precision: fraction of steps where probe output matches target
        probe_precision = float((probe_output > 0.5) == (probe_target > 0.5))

        # 3. Increment warm-up step count
        self._warmup_step_count += 1

        # 4. Count positive samples
        positive_count = batch.get("positive_count", 0)
        self._positive_sample_count += positive_count

        # 5. Check termination conditions
        warmup_done = False
        if (
            self._warmup_step_count >= self.config.warmup_steps
            or self._positive_sample_count >= self.config.warmup_positive_samples
        ):
            self._warmup_done = True
            self._current_phase = "joint"
            warmup_done = True

        # 6. Log metrics
        self.metrics_logger.log_step(
            step=global_step,
            phase="warm_up",
            policy_loss=0.0,
            mean_reward=0.0,
            mean_token_length=0.0,
            probe_precision=probe_precision,
        )

        # 7. Return results
        return {
            "probe_loss": probe_loss.item(),
            "probe_precision": probe_precision,
            "warmup_done": warmup_done,
        }

    def _joint_step(self, batch: dict, global_step: int = 0) -> dict:
        """Execute one joint training step (probe + policy).

        Returns dict with 'policy_loss', 'probe_loss', 'total_loss'.
        """
        # 1. Unfreeze policy model parameters
        model = getattr(self, "model", None)
        if model is not None:
            for param in model.parameters():
                param.requires_grad = True

        # 2. Compute probe supervision loss (same as in _warmup_step)
        probe_target = batch.get("probe_target", torch.tensor(0.5))
        if not isinstance(probe_target, torch.Tensor):
            probe_target = torch.tensor(float(probe_target))

        hidden_size = self.confidence_probe.mlp[0].in_features - 2
        h_norm = torch.tensor(batch.get("h_norm", 0.5))
        p_ind = torch.tensor(batch.get("p_ind", 0.5))
        hidden = batch.get("hidden", torch.zeros(hidden_size))
        if not isinstance(hidden, torch.Tensor):
            hidden = torch.tensor(hidden, dtype=torch.float32)

        probe_output = self.confidence_probe(h_norm, p_ind, hidden)
        probe_loss = torch.nn.functional.binary_cross_entropy(
            probe_output.reshape(1),
            probe_target.reshape(1).float(),
        )

        # 3. Compute policy gradient loss (placeholder; full GRPO loss requires TRL loop)
        policy_loss = batch.get("policy_loss", torch.tensor(0.0))
        if not isinstance(policy_loss, torch.Tensor):
            policy_loss = torch.tensor(float(policy_loss))

        # 4. Combine losses
        total_loss = policy_loss + probe_loss

        # 5. Log metrics
        self.metrics_logger.log_step(
            step=global_step,
            phase="joint",
            policy_loss=policy_loss.item(),
            mean_reward=0.0,
            mean_token_length=0.0,
            probe_precision=0.0,
        )

        # 6. Return results
        return {
            "policy_loss": policy_loss.item(),
            "probe_loss": probe_loss.item(),
            "total_loss": total_loss.item(),
        }

    def train(
        self,
        batches: "list[dict] | None" = None,
        resume_from_checkpoint: "str | None" = None,
    ) -> None:
        """Run the full S-GRPO++ training loop.

        Args:
            batches: Optional list of batch dicts to iterate over.  When
                ``None`` an empty list is used (no-op loop, useful for tests).
            resume_from_checkpoint: Optional path to a checkpoint file.  When
                provided, all training state is restored and the warm-up phase
                is skipped if it was already completed.
        """
        from s_grpo_plus_plus.phase1_bridge import run_phase1, transfer_weights

        if batches is None:
            batches = []

        # ------------------------------------------------------------------
        # 1. Resume from checkpoint (Req 10.3)
        # ------------------------------------------------------------------
        global_step: int = 0
        if resume_from_checkpoint is not None:
            logger.info(
                "Resuming training from checkpoint '%s'", resume_from_checkpoint
            )
            state = self.checkpoint_manager.load(resume_from_checkpoint)

            # Restore training-state bookkeeping
            global_step = state.get("step", 0)
            self._current_phase = state.get("phase", "warm_up")
            self._positive_sample_count = state.get("positive_sample_count", 0)
            self._warmup_done = state.get("warmup_done", False)
            self._warmup_step_count = global_step if not self._warmup_done else self._warmup_step_count

            # Restore probe weights and tau
            probe_state = state.get("probe_state_dict")
            if probe_state is not None:
                self.confidence_probe.load_state_dict(probe_state)

            tau_val = state.get("tau")
            if tau_val is not None:
                with torch.no_grad():
                    self.confidence_probe.tau.fill_(float(tau_val))

            # Restore policy model weights
            policy_state = state.get("policy_state_dict")
            model = getattr(self, "model", None)
            if policy_state is not None and model is not None:
                model.load_state_dict(policy_state, strict=False)

            logger.info(
                "Checkpoint restored: step=%d phase=%s warmup_done=%s",
                global_step,
                self._current_phase,
                self._warmup_done,
            )

        # ------------------------------------------------------------------
        # 2. Phase 1 → Phase 2 weight transfer (Req 7.1, 7.2, 7.3)
        # ------------------------------------------------------------------
        elif self.config.phase1_steps > 0:
            logger.info(
                "Starting Phase 1 training for %d steps", self.config.phase1_steps
            )
            phase1_ckpt = run_phase1(self.config)
            transfer_weights(phase1_ckpt, self)
            logger.info("Phase 1 complete; weights transferred to Phase 2 trainer")

        # ------------------------------------------------------------------
        # 3. Warm-up phase (Req 3.1, 3.2, 3.3)
        # ------------------------------------------------------------------
        batch_iter = iter(batches)
        batch_index = 0

        if not self._warmup_done:
            logger.info("Entering warm-up phase")
            for batch in batch_iter:
                batch_index += 1
                global_step += 1
                result = self._warmup_step(batch, global_step=global_step)

                # Save checkpoint at save_steps intervals (Req 10.1)
                if self.config.save_steps > 0 and global_step % self.config.save_steps == 0:
                    self._save_checkpoint(global_step)

                if result.get("warmup_done"):
                    logger.info(
                        "Warm-up phase complete at step %d", global_step
                    )
                    break

        # ------------------------------------------------------------------
        # 4. Joint phase (Req 3.4)
        # ------------------------------------------------------------------
        logger.info("Entering joint training phase")
        for batch in batch_iter:
            batch_index += 1
            global_step += 1
            self._joint_step(batch, global_step=global_step)

            # Save checkpoint at save_steps intervals (Req 10.1)
            if self.config.save_steps > 0 and global_step % self.config.save_steps == 0:
                self._save_checkpoint(global_step)

        # ------------------------------------------------------------------
        # 5. Final summary (Req 11.4)
        # ------------------------------------------------------------------
        self.metrics_logger.log_summary()
        logger.info("Training complete at step %d", global_step)

    def _save_checkpoint(self, step: int) -> None:
        """Save a checkpoint at the given step."""
        model = getattr(self, "model", None)
        optimizer = getattr(self, "optimizer", None)

        state = {
            "step": step,
            "phase": self._current_phase,
            "positive_sample_count": self._positive_sample_count,
            "warmup_done": self._warmup_done,
            "policy_state_dict": model.state_dict() if model is not None else {},
            "probe_state_dict": self.confidence_probe.state_dict(),
            "tau": self.confidence_probe.tau.item(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else {},
        }

        path = f"checkpoint_step_{step}.pt"
        self.checkpoint_manager.save(path, state)
        logger.info("Checkpoint saved to '%s'", path)

    # ------------------------------------------------------------------
    # Math evaluation (Req 5.1, 5.2, 5.4, 5.5)
    # ------------------------------------------------------------------

    def evaluate_math(self, examples: list[dict], step: int = 0) -> dict:
        """Evaluate on math examples.

        Each example: {'completion': str, 'ground_truth': str, 'token_count': int}
        Returns: {'pass_at_1': float, 'mean_tokens_per_correct': float}
        """
        import re

        _answer_re = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

        try:
            from math_verify import parse, verify as math_verify_verify
            _math_verify_available = True
        except Exception:  # noqa: BLE001
            _math_verify_available = False

        correct_token_counts: list[int] = []
        total = len(examples)

        for example in examples:
            completion = example["completion"]
            ground_truth = example["ground_truth"]
            token_count = example["token_count"]

            # Extract answer from <answer>...</answer> tags
            m = _answer_re.search(completion)
            if m is None:
                continue

            extracted = m.group(1).strip()

            # Verify with math_verify
            is_correct = False
            if _math_verify_available:
                try:
                    parsed_answer = parse(extracted)
                    parsed_truth = parse(ground_truth)
                    is_correct = bool(math_verify_verify(parsed_truth, parsed_answer))
                except Exception:  # noqa: BLE001
                    is_correct = False

            if is_correct:
                correct_token_counts.append(token_count)

        correct_count = len(correct_token_counts)
        pass_at_1 = correct_count / total if total > 0 else 0.0
        mean_tokens_per_correct = (
            sum(correct_token_counts) / correct_count if correct_count > 0 else 0.0
        )

        self.metrics_logger.log_eval(
            step=step,
            pass_at_1=pass_at_1,
            mean_tokens_per_correct=mean_tokens_per_correct,
            token_reduction_rate=0.0,
            training_overhead_pct=0.0,
        )

        return {
            "pass_at_1": pass_at_1,
            "mean_tokens_per_correct": mean_tokens_per_correct,
        }

    # ------------------------------------------------------------------
    # Code evaluation (Req 6.1, 6.4, 6.7)
    # ------------------------------------------------------------------

    def evaluate_code(self, examples: list[dict], step: int = 0) -> dict:
        """Evaluate on code examples.

        Each example: {'completion': str, 'tests': list[str], 'token_count': int}
        Returns: {'pass_at_1': float, 'mean_tokens_per_correct': float}

        A completion is "correct" if the sandbox returns a fraction > 0.0
        (at least one test passes).  Uses the separate code-domain
        ``ConfidenceProbe`` calibration parameters (``self.confidence_probe_code``)
        as required by Req 6.4.
        """
        correct_token_counts: list[int] = []
        total = len(examples)

        for example in examples:
            completion = example["completion"]
            tests = example["tests"]
            token_count = example["token_count"]

            # Run code in sandbox; fraction > 0.0 means at least one test passed
            fraction = self.reward_computer._sandbox.run(
                completion,
                tests,
                timeout=self.config.code_exec_timeout,
            )

            if fraction > 0.0:
                correct_token_counts.append(token_count)

        correct_count = len(correct_token_counts)
        pass_at_1 = correct_count / total if total > 0 else 0.0
        mean_tokens_per_correct = (
            sum(correct_token_counts) / correct_count if correct_count > 0 else 0.0
        )

        self.metrics_logger.log_eval(
            step=step,
            pass_at_1=pass_at_1,
            mean_tokens_per_correct=mean_tokens_per_correct,
            token_reduction_rate=0.0,
            training_overhead_pct=0.0,
        )

        return {
            "pass_at_1": pass_at_1,
            "mean_tokens_per_correct": mean_tokens_per_correct,
        }

    def _add_ind_token(self, tokenizer: Any) -> None:
        """Add the ``[IND]`` answer-inducer token to *tokenizer* if absent."""
        ind_token = "[IND]"
        if ind_token not in tokenizer.get_vocab():
            num_added = tokenizer.add_tokens([ind_token])
            if num_added > 0:
                logger.info(
                    "Added '%s' answer-inducer token to tokenizer vocabulary "
                    "(new vocab size: %d).",
                    ind_token,
                    len(tokenizer),
                )
                # Propagate the new token ID to the rollout generator
                self.rollout_generator.ind_token_id = tokenizer.convert_tokens_to_ids(
                    ind_token
                )
            else:
                logger.debug("'%s' token already present in tokenizer.", ind_token)
        else:
            logger.debug("'%s' token already present in tokenizer.", ind_token)
            self.rollout_generator.ind_token_id = tokenizer.convert_tokens_to_ids(
                ind_token
            )
