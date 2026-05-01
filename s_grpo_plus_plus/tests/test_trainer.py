"""Unit tests for SGRPOTrainer initialization (Task 10.1)."""

from __future__ import annotations

import pytest

from simple_GRPO.s_grpo_plus_plus.config import SGRPOConfig
from simple_GRPO.s_grpo_plus_plus.trainer import SGRPOTrainer
from simple_GRPO.s_grpo_plus_plus.confidence_probe import ConfidenceProbe
from simple_GRPO.s_grpo_plus_plus.rewards import ContinuousRewardComputer
from simple_GRPO.s_grpo_plus_plus.rollout import SerialRolloutGenerator
from simple_GRPO.s_grpo_plus_plus.checkpointing import CheckpointManager
from simple_GRPO.s_grpo_plus_plus.metrics import MetricsLogger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_trainer(**kwargs) -> SGRPOTrainer:
    """Create a minimal SGRPOTrainer with no model/tokenizer."""
    config = SGRPOConfig(**kwargs)
    return SGRPOTrainer(config=config)


# ---------------------------------------------------------------------------
# Basic construction
# ---------------------------------------------------------------------------

class TestSGRPOTrainerInit:
    def test_creates_without_model_or_tokenizer(self):
        trainer = _make_trainer()
        assert isinstance(trainer, SGRPOTrainer)

    def test_config_stored(self):
        config = SGRPOConfig(seed=123)
        trainer = SGRPOTrainer(config=config)
        assert trainer.config is config

    def test_default_phase_is_warm_up(self):
        trainer = _make_trainer()
        assert trainer._current_phase == "warm_up"

    def test_warmup_counters_initialized_to_zero(self):
        trainer = _make_trainer()
        assert trainer._warmup_step_count == 0
        assert trainer._positive_sample_count == 0
        assert trainer._warmup_done is False

    # ------------------------------------------------------------------
    # Sub-component types
    # ------------------------------------------------------------------

    def test_confidence_probe_initialized(self):
        trainer = _make_trainer()
        assert isinstance(trainer.confidence_probe, ConfidenceProbe)

    def test_reward_computer_initialized(self):
        trainer = _make_trainer()
        assert isinstance(trainer.reward_computer, ContinuousRewardComputer)

    def test_rollout_generator_initialized(self):
        trainer = _make_trainer()
        assert isinstance(trainer.rollout_generator, SerialRolloutGenerator)

    def test_checkpoint_manager_initialized(self):
        trainer = _make_trainer()
        assert isinstance(trainer.checkpoint_manager, CheckpointManager)

    def test_metrics_logger_initialized(self):
        trainer = _make_trainer()
        assert isinstance(trainer.metrics_logger, MetricsLogger)

    # ------------------------------------------------------------------
    # Config values propagated to sub-components
    # ------------------------------------------------------------------

    def test_confidence_probe_alpha_matches_config(self):
        trainer = _make_trainer(alpha=0.3)
        assert trainer.confidence_probe.alpha == pytest.approx(0.3)

    def test_reward_computer_weights_match_config(self):
        trainer = _make_trainer(w1=0.6, w2=0.4)
        assert trainer.reward_computer.w1 == pytest.approx(0.6)
        assert trainer.reward_computer.w2 == pytest.approx(0.4)

    def test_rollout_generator_serial_flag_matches_config(self):
        trainer_serial = _make_trainer(use_serial_rollout=True)
        trainer_parallel = _make_trainer(use_serial_rollout=False)
        assert trainer_serial.rollout_generator.use_serial_rollout is True
        assert trainer_parallel.rollout_generator.use_serial_rollout is False

    def test_metrics_logger_seed_matches_config(self):
        trainer = _make_trainer(seed=7)
        assert trainer.metrics_logger.seed == 7

    # ------------------------------------------------------------------
    # Default hidden size fallback
    # ------------------------------------------------------------------

    def test_confidence_probe_default_hidden_size(self):
        trainer = _make_trainer()
        # Default hidden_size=768 → MLP input dim = 768 + 2 = 770
        assert trainer.confidence_probe.mlp[0].in_features == 770


# ---------------------------------------------------------------------------
# Ablation preset application
# ---------------------------------------------------------------------------

class TestAblationPreset:
    def test_preset_a0_disables_all(self):
        config = SGRPOConfig(ablation_preset="A0")
        trainer = SGRPOTrainer(config=config)
        assert trainer.config.use_confidence_probe is False
        assert trainer.config.use_continuous_reward is False
        assert trainer.config.use_serial_rollout is False

    def test_preset_a7_enables_all(self):
        config = SGRPOConfig(ablation_preset="A7")
        trainer = SGRPOTrainer(config=config)
        assert trainer.config.use_confidence_probe is True
        assert trainer.config.use_continuous_reward is True
        assert trainer.config.use_serial_rollout is True

    def test_preset_a1_serial_only(self):
        config = SGRPOConfig(ablation_preset="A1")
        trainer = SGRPOTrainer(config=config)
        assert trainer.config.use_serial_rollout is True
        assert trainer.config.use_confidence_probe is False
        assert trainer.config.use_continuous_reward is False


# ---------------------------------------------------------------------------
# Tokenizer [IND] token injection
# ---------------------------------------------------------------------------

class _MockTokenizer:
    """Minimal tokenizer stub for testing [IND] token injection."""

    def __init__(self, existing_tokens: list[str] | None = None) -> None:
        self._vocab: dict[str, int] = {t: i for i, t in enumerate(existing_tokens or [])}
        self._next_id = len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def add_tokens(self, tokens: list[str]) -> int:
        added = 0
        for tok in tokens:
            if tok not in self._vocab:
                self._vocab[tok] = self._next_id
                self._next_id += 1
                added += 1
        return added

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._vocab[token]

    def __len__(self) -> int:
        return len(self._vocab)


class TestIndTokenInjection:
    def test_ind_token_added_when_absent(self):
        tokenizer = _MockTokenizer(["hello", "world"])
        config = SGRPOConfig()
        SGRPOTrainer(config=config, tokenizer=tokenizer)
        assert "[IND]" in tokenizer.get_vocab()

    def test_ind_token_not_duplicated_when_present(self):
        tokenizer = _MockTokenizer(["hello", "[IND]", "world"])
        initial_size = len(tokenizer)
        config = SGRPOConfig()
        SGRPOTrainer(config=config, tokenizer=tokenizer)
        assert len(tokenizer) == initial_size

    def test_ind_token_id_propagated_to_rollout_generator(self):
        tokenizer = _MockTokenizer(["hello", "world"])
        config = SGRPOConfig()
        trainer = SGRPOTrainer(config=config, tokenizer=tokenizer)
        expected_id = tokenizer.convert_tokens_to_ids("[IND]")
        assert trainer.rollout_generator.ind_token_id == expected_id


# ---------------------------------------------------------------------------
# Seed setting (smoke test — determinism is hardware-dependent)
# ---------------------------------------------------------------------------

class TestSeedSetting:
    def test_canonical_seeds_accepted(self):
        for seed in (42, 123, 7):
            trainer = _make_trainer(seed=seed)
            assert trainer.config.seed == seed


# ---------------------------------------------------------------------------
# _generate_completions (Task 10.2)
# ---------------------------------------------------------------------------

import torch
from unittest.mock import MagicMock


class _MockLLM:
    """Minimal LLM stub that returns fixed-length completions."""

    def __init__(self, token_count: int = 10) -> None:
        self._token_count = token_count

    def generate(self, prompt_token_ids, sampling_params):
        ids = list(range(self._token_count))
        output = MagicMock()
        output.outputs[0].token_ids = ids
        return [output]


def _make_trainer_with_llm(token_count: int = 10, **kwargs) -> SGRPOTrainer:
    """Create a trainer whose rollout generator has a mock LLM."""
    config = SGRPOConfig(**kwargs)
    trainer = SGRPOTrainer(config=config)
    trainer.rollout_generator.llm = _MockLLM(token_count=token_count)
    return trainer


class TestGenerateCompletions:
    """Tests for SGRPOTrainer._generate_completions (Req 1.1, 1.2, 5.3, 6.2, 6.3)."""

    def test_returns_k_completions(self):
        """_generate_completions returns exactly K completion tensors."""
        K = 4
        trainer = _make_trainer_with_llm(K=K, use_serial_rollout=True)
        prompt_ids = torch.tensor([1, 2, 3], dtype=torch.long)
        completions = trainer._generate_completions(prompt_ids)
        assert len(completions) == K

    def test_completions_are_tensors(self):
        """Each completion is a 1-D torch.Tensor."""
        trainer = _make_trainer_with_llm(K=3, use_serial_rollout=True)
        prompt_ids = torch.tensor([1, 2, 3], dtype=torch.long)
        completions = trainer._generate_completions(prompt_ids)
        for c in completions:
            assert isinstance(c, torch.Tensor)
            assert c.dim() == 1

    def test_math_domain_uses_max_cot_length_math(self):
        """Math domain passes max_cot_length_math (2048) to the rollout generator."""
        config = SGRPOConfig(domain="math", max_cot_length_math=2048, K=2)
        trainer = SGRPOTrainer(config=config)

        captured: dict = {}

        def mock_generate(prompt_ids, K, max_tokens, confidence_probe=None):
            captured["max_tokens"] = max_tokens
            return [torch.zeros(5, dtype=torch.long)] * K

        trainer.rollout_generator.generate = mock_generate  # type: ignore[method-assign]
        prompt_ids = torch.tensor([1, 2, 3], dtype=torch.long)
        trainer._generate_completions(prompt_ids)

        assert captured["max_tokens"] == 2048

    def test_code_domain_uses_max_cot_length_code(self):
        """Code domain passes max_cot_length_code (6144) to the rollout generator."""
        config = SGRPOConfig(domain="code", max_cot_length_code=6144, K=2)
        trainer = SGRPOTrainer(config=config)

        captured: dict = {}

        def mock_generate(prompt_ids, K, max_tokens, confidence_probe=None):
            captured["max_tokens"] = max_tokens
            return [torch.zeros(5, dtype=torch.long)] * K

        trainer.rollout_generator.generate = mock_generate  # type: ignore[method-assign]
        prompt_ids = torch.tensor([1, 2, 3], dtype=torch.long)
        trainer._generate_completions(prompt_ids)

        assert captured["max_tokens"] == 6144

    def test_confidence_probe_passed_when_enabled(self):
        """When use_confidence_probe=True, the probe is forwarded to generate()."""
        config = SGRPOConfig(use_confidence_probe=True, K=2)
        trainer = SGRPOTrainer(config=config)

        captured: dict = {}

        def mock_generate(prompt_ids, K, max_tokens, confidence_probe=None):
            captured["probe"] = confidence_probe
            return [torch.zeros(5, dtype=torch.long)] * K

        trainer.rollout_generator.generate = mock_generate  # type: ignore[method-assign]
        prompt_ids = torch.tensor([1, 2, 3], dtype=torch.long)
        trainer._generate_completions(prompt_ids)

        assert captured["probe"] is trainer.confidence_probe

    def test_confidence_probe_none_when_disabled(self):
        """When use_confidence_probe=False, None is forwarded to generate()."""
        config = SGRPOConfig(use_confidence_probe=False, K=2)
        trainer = SGRPOTrainer(config=config)

        captured: dict = {}

        def mock_generate(prompt_ids, K, max_tokens, confidence_probe=None):
            captured["probe"] = confidence_probe
            return [torch.zeros(5, dtype=torch.long)] * K

        trainer.rollout_generator.generate = mock_generate  # type: ignore[method-assign]
        prompt_ids = torch.tensor([1, 2, 3], dtype=torch.long)
        trainer._generate_completions(prompt_ids)

        assert captured["probe"] is None

    def test_k_forwarded_to_generator(self):
        """The configured K value is forwarded to the rollout generator."""
        config = SGRPOConfig(K=6)
        trainer = SGRPOTrainer(config=config)

        captured: dict = {}

        def mock_generate(prompt_ids, K, max_tokens, confidence_probe=None):
            captured["K"] = K
            return [torch.zeros(5, dtype=torch.long)] * K

        trainer.rollout_generator.generate = mock_generate  # type: ignore[method-assign]
        prompt_ids = torch.tensor([1, 2, 3], dtype=torch.long)
        trainer._generate_completions(prompt_ids)

        assert captured["K"] == 6


# ---------------------------------------------------------------------------
# _compute_rewards (Task 10.3)
# ---------------------------------------------------------------------------

class TestComputeRewards:
    """Tests for SGRPOTrainer._compute_rewards (Req 4.1, 4.7, 9.3)."""

    def _make_trainer_with_mock_computer(self, use_continuous_reward: bool) -> SGRPOTrainer:
        config = SGRPOConfig(use_continuous_reward=use_continuous_reward, domain="math")
        trainer = SGRPOTrainer(config=config)
        return trainer

    def test_continuous_reward_used_when_flag_true(self):
        """When use_continuous_reward=True, compute() is called on the reward computer."""
        trainer = self._make_trainer_with_mock_computer(use_continuous_reward=True)

        captured: dict = {}

        def mock_compute(completions, ground_truth, domain, K, tests=None):
            captured["method"] = "compute"
            return torch.tensor([0.5, -0.5, 0.3], dtype=torch.float32)

        trainer.reward_computer.compute = mock_compute  # type: ignore[method-assign]

        completions = ["ans1", "ans2", "ans3"]
        trainer._compute_rewards(completions, ground_truth="42")

        assert captured.get("method") == "compute"

    def test_binary_reward_used_when_flag_false(self):
        """When use_continuous_reward=False, compute_binary() is called on the reward computer."""
        trainer = self._make_trainer_with_mock_computer(use_continuous_reward=False)

        captured: dict = {}

        def mock_compute_binary(completions, ground_truth, domain, K, tests=None):
            captured["method"] = "compute_binary"
            return torch.tensor([1.0, -1.0, 1.0], dtype=torch.float32)

        trainer.reward_computer.compute_binary = mock_compute_binary  # type: ignore[method-assign]

        completions = ["ans1", "ans2", "ans3"]
        trainer._compute_rewards(completions, ground_truth="42")

        assert captured.get("method") == "compute_binary"

    def test_rewards_are_normalized(self):
        """Returned rewards have zero mean and unit variance (when variance > 0.01)."""
        trainer = self._make_trainer_with_mock_computer(use_continuous_reward=True)

        # Return rewards with non-trivial variance so normalization is applied
        def mock_compute(completions, ground_truth, domain, K, tests=None):
            return torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)

        trainer.reward_computer.compute = mock_compute  # type: ignore[method-assign]

        completions = ["a", "b", "c", "d"]
        result = trainer._compute_rewards(completions, ground_truth="x")

        assert result.shape == (4,)
        assert abs(result.mean().item()) < 1e-3
        assert abs(result.std().item() - 1.0) < 0.1

    def test_returns_tensor_of_correct_shape(self):
        """_compute_rewards returns a 1-D tensor of length K."""
        trainer = self._make_trainer_with_mock_computer(use_continuous_reward=False)

        def mock_compute_binary(completions, ground_truth, domain, K, tests=None):
            return torch.tensor([1.0] * K, dtype=torch.float32)

        trainer.reward_computer.compute_binary = mock_compute_binary  # type: ignore[method-assign]

        K = 5
        completions = [f"ans{i}" for i in range(K)]
        result = trainer._compute_rewards(completions, ground_truth="42")

        assert isinstance(result, torch.Tensor)
        assert result.shape == (K,)

    def test_tests_forwarded_to_reward_computer(self):
        """The tests argument is forwarded to the reward computer."""
        trainer = self._make_trainer_with_mock_computer(use_continuous_reward=True)

        captured: dict = {}

        def mock_compute(completions, ground_truth, domain, K, tests=None):
            captured["tests"] = tests
            return torch.tensor([0.5, -0.5], dtype=torch.float32)

        trainer.reward_computer.compute = mock_compute  # type: ignore[method-assign]

        unit_tests = ["assert f(1) == 1", "assert f(2) == 4"]
        trainer._compute_rewards(["c1", "c2"], ground_truth="gt", tests=unit_tests)

        assert captured["tests"] == unit_tests


# ---------------------------------------------------------------------------
# _warmup_step (Task 10.4)
# ---------------------------------------------------------------------------

import os
import tempfile


class TestWarmupStep:
    """Tests for SGRPOTrainer._warmup_step (Req 3.1, 3.2, 3.3, 3.6)."""

    def _make_trainer(self, warmup_steps=5, warmup_positive_samples=10, **kwargs) -> SGRPOTrainer:
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
            log_file = f.name
        config = SGRPOConfig(
            warmup_steps=warmup_steps,
            warmup_positive_samples=warmup_positive_samples,
            log_file=log_file,
            **kwargs,
        )
        return SGRPOTrainer(config=config)

    def test_returns_expected_keys(self):
        """_warmup_step returns a dict with probe_loss, probe_precision, warmup_done."""
        trainer = self._make_trainer()
        result = trainer._warmup_step({})
        assert "probe_loss" in result
        assert "probe_precision" in result
        assert "warmup_done" in result

    def test_increments_step_count(self):
        """Each call to _warmup_step increments _warmup_step_count by 1."""
        trainer = self._make_trainer()
        assert trainer._warmup_step_count == 0
        trainer._warmup_step({})
        assert trainer._warmup_step_count == 1
        trainer._warmup_step({})
        assert trainer._warmup_step_count == 2

    def test_terminates_after_warmup_steps(self):
        """Warm-up terminates when _warmup_step_count reaches warmup_steps."""
        warmup_steps = 3
        trainer = self._make_trainer(warmup_steps=warmup_steps, warmup_positive_samples=1000)
        for i in range(warmup_steps - 1):
            result = trainer._warmup_step({})
            assert result["warmup_done"] is False, f"Should not be done at step {i+1}"
        # Final step should trigger termination
        result = trainer._warmup_step({})
        assert result["warmup_done"] is True

    def test_terminates_after_warmup_positive_samples(self):
        """Warm-up terminates when _positive_sample_count reaches warmup_positive_samples."""
        trainer = self._make_trainer(warmup_steps=1000, warmup_positive_samples=5)
        # Send 4 positive samples — should not terminate yet
        result = trainer._warmup_step({"positive_count": 4})
        assert result["warmup_done"] is False
        # Send 1 more — total = 5, should terminate
        result = trainer._warmup_step({"positive_count": 1})
        assert result["warmup_done"] is True

    def test_phase_transitions_to_joint_after_warmup(self):
        """_current_phase transitions to 'joint' once warm-up completes."""
        trainer = self._make_trainer(warmup_steps=2, warmup_positive_samples=1000)
        assert trainer._current_phase == "warm_up"
        trainer._warmup_step({})
        assert trainer._current_phase == "warm_up"
        trainer._warmup_step({})
        assert trainer._current_phase == "joint"

    def test_warmup_done_flag_set(self):
        """_warmup_done is set to True after warm-up completes."""
        trainer = self._make_trainer(warmup_steps=1, warmup_positive_samples=1000)
        assert trainer._warmup_done is False
        trainer._warmup_step({})
        assert trainer._warmup_done is True

    def test_positive_sample_count_accumulated(self):
        """positive_count from batch is accumulated in _positive_sample_count."""
        trainer = self._make_trainer(warmup_steps=1000, warmup_positive_samples=1000)
        trainer._warmup_step({"positive_count": 3})
        trainer._warmup_step({"positive_count": 7})
        assert trainer._positive_sample_count == 10

    def test_probe_loss_is_float(self):
        """probe_loss in the returned dict is a Python float."""
        trainer = self._make_trainer()
        result = trainer._warmup_step({})
        assert isinstance(result["probe_loss"], float)

    def test_probe_precision_is_float(self):
        """probe_precision in the returned dict is a Python float."""
        trainer = self._make_trainer()
        result = trainer._warmup_step({})
        assert isinstance(result["probe_precision"], float)

    def test_metrics_logged_with_warm_up_phase(self):
        """log_step is called with phase='warm_up' during warm-up."""
        trainer = self._make_trainer()
        logged: list[dict] = []

        original_log_step = trainer.metrics_logger.log_step

        def capturing_log_step(**kwargs):
            logged.append(kwargs)
            # Call original but suppress file I/O side effects
            pass

        trainer.metrics_logger.log_step = capturing_log_step  # type: ignore[method-assign]
        trainer._warmup_step({})

        assert len(logged) == 1
        assert logged[0]["phase"] == "warm_up"
        assert "probe_precision" in logged[0]


# ---------------------------------------------------------------------------
# _joint_step (Task 10.5)
# ---------------------------------------------------------------------------


class TestJointStep:
    """Tests for SGRPOTrainer._joint_step (Req 3.4, 3.6)."""

    def _make_trainer(self, **kwargs) -> SGRPOTrainer:
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
            log_file = f.name
        config = SGRPOConfig(log_file=log_file, **kwargs)
        return SGRPOTrainer(config=config)

    def test_returns_expected_keys(self):
        """_joint_step returns a dict with policy_loss, probe_loss, total_loss."""
        trainer = self._make_trainer()
        result = trainer._joint_step({})
        assert "policy_loss" in result
        assert "probe_loss" in result
        assert "total_loss" in result

    def test_total_loss_is_sum_of_policy_and_probe(self):
        """total_loss equals policy_loss + probe_loss."""
        trainer = self._make_trainer()
        result = trainer._joint_step({"policy_loss": 0.4})
        assert abs(result["total_loss"] - (result["policy_loss"] + result["probe_loss"])) < 1e-5

    def test_phase_logged_as_joint(self):
        """log_step is called with phase='joint' during joint step."""
        trainer = self._make_trainer()
        logged: list[dict] = []

        def capturing_log_step(**kwargs):
            logged.append(kwargs)

        trainer.metrics_logger.log_step = capturing_log_step  # type: ignore[method-assign]
        trainer._joint_step({})

        assert len(logged) == 1
        assert logged[0]["phase"] == "joint"

    def test_policy_loss_from_batch(self):
        """policy_loss in result matches the value provided in the batch."""
        trainer = self._make_trainer()
        result = trainer._joint_step({"policy_loss": 1.23})
        assert abs(result["policy_loss"] - 1.23) < 1e-5

    def test_policy_loss_defaults_to_zero(self):
        """When batch has no policy_loss, policy_loss defaults to 0.0."""
        trainer = self._make_trainer()
        result = trainer._joint_step({})
        assert abs(result["policy_loss"] - 0.0) < 1e-5

    def test_all_values_are_floats(self):
        """All returned values are Python floats."""
        trainer = self._make_trainer()
        result = trainer._joint_step({})
        assert isinstance(result["policy_loss"], float)
        assert isinstance(result["probe_loss"], float)
        assert isinstance(result["total_loss"], float)

    def test_current_phase_is_joint_during_joint_step(self):
        """_current_phase is 'joint' when _joint_step is called after warm-up."""
        trainer = self._make_trainer(warmup_steps=1)
        # Complete warm-up to transition to joint phase
        trainer._warmup_step({})
        assert trainer._current_phase == "joint"
        # Joint step should work correctly in joint phase
        result = trainer._joint_step({})
        assert "total_loss" in result


# ---------------------------------------------------------------------------
# train() (Task 10.6)
# ---------------------------------------------------------------------------


class TestTrain:
    """Tests for SGRPOTrainer.train() (Req 3.7, 7.1, 7.2, 7.3, 10.1, 10.2, 10.3, 11.1)."""

    def _make_trainer(self, **kwargs) -> SGRPOTrainer:
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
            log_file = f.name
        config = SGRPOConfig(
            log_file=log_file,
            phase1_steps=0,  # skip Phase 1 subprocess by default
            **kwargs,
        )
        return SGRPOTrainer(config=config)

    # ------------------------------------------------------------------
    # Basic smoke tests
    # ------------------------------------------------------------------

    def test_train_runs_without_error_empty_batches(self):
        """train() completes without error when batches=None (empty list)."""
        trainer = self._make_trainer()
        trainer.train(batches=None)  # should not raise

    def test_train_runs_without_error_explicit_empty_list(self):
        """train() completes without error when batches=[]."""
        trainer = self._make_trainer()
        trainer.train(batches=[])

    def test_train_calls_log_summary(self):
        """train() calls metrics_logger.log_summary() at the end."""
        trainer = self._make_trainer()
        called = []
        trainer.metrics_logger.log_summary = lambda: called.append(True)
        trainer.train(batches=[])
        assert called, "log_summary() was not called"

    # ------------------------------------------------------------------
    # Warm-up → joint phase transition
    # ------------------------------------------------------------------

    def test_warmup_phase_runs_before_joint(self):
        """Warm-up batches are processed before joint batches."""
        trainer = self._make_trainer(warmup_steps=2, warmup_positive_samples=1000)
        phases_seen: list[str] = []

        original_warmup = trainer._warmup_step
        original_joint = trainer._joint_step

        def mock_warmup(batch):
            phases_seen.append("warm_up")
            return original_warmup(batch)

        def mock_joint(batch):
            phases_seen.append("joint")
            return original_joint(batch)

        trainer._warmup_step = mock_warmup
        trainer._joint_step = mock_joint

        batches = [{} for _ in range(5)]
        trainer.train(batches=batches)

        # First two should be warm_up, rest joint
        assert phases_seen[:2] == ["warm_up", "warm_up"]
        assert all(p == "joint" for p in phases_seen[2:])

    def test_warmup_done_flag_set_after_warmup(self):
        """_warmup_done is True after train() completes warm-up phase."""
        trainer = self._make_trainer(warmup_steps=1, warmup_positive_samples=1000)
        trainer.train(batches=[{}])
        assert trainer._warmup_done is True

    # ------------------------------------------------------------------
    # Checkpoint saving at save_steps intervals
    # ------------------------------------------------------------------

    def test_checkpoint_saved_at_save_steps_intervals(self):
        """CheckpointManager.save() is called at every save_steps interval."""
        save_steps = 2
        trainer = self._make_trainer(
            warmup_steps=1000,
            warmup_positive_samples=1000,
            save_steps=save_steps,
        )
        saved_steps: list[int] = []

        original_save = trainer.checkpoint_manager.save

        def mock_save(path, state, tokenizer=None):
            saved_steps.append(state["step"])

        trainer.checkpoint_manager.save = mock_save

        # 4 batches → steps 1, 2, 3, 4 → checkpoints at steps 2 and 4
        batches = [{} for _ in range(4)]
        trainer.train(batches=batches)

        assert 2 in saved_steps
        assert 4 in saved_steps

    def test_no_checkpoint_saved_when_save_steps_zero(self):
        """No checkpoint is saved when save_steps=0."""
        trainer = self._make_trainer(save_steps=0)
        saved: list = []
        trainer.checkpoint_manager.save = lambda path, state, tokenizer=None: saved.append(path)
        trainer.train(batches=[{}, {}])
        assert saved == []

    # ------------------------------------------------------------------
    # Resume from checkpoint: skip warm-up if already done
    # ------------------------------------------------------------------

    def test_resume_skips_warmup_when_warmup_done(self):
        """When resuming with warmup_done=True, warm-up phase is skipped."""
        trainer = self._make_trainer(warmup_steps=5, warmup_positive_samples=1000)

        # Build a minimal valid checkpoint with warmup_done=True
        ckpt_state = {
            "step": 10,
            "phase": "joint",
            "positive_sample_count": 500,
            "warmup_done": True,
            "policy_state_dict": {},
            "probe_state_dict": trainer.confidence_probe.state_dict(),
            "tau": 0.0,
            "optimizer_state_dict": {},
        }

        warmup_called: list = []
        original_warmup = trainer._warmup_step

        def mock_warmup(batch):
            warmup_called.append(batch)
            return original_warmup(batch)

        trainer._warmup_step = mock_warmup

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            ckpt_path = f.name

        try:
            trainer.checkpoint_manager.save(ckpt_path, ckpt_state)
            trainer.train(batches=[{}, {}], resume_from_checkpoint=ckpt_path)
        finally:
            os.unlink(ckpt_path)

        assert warmup_called == [], "Warm-up should be skipped when warmup_done=True"

    def test_resume_restores_warmup_done_state(self):
        """Resuming from checkpoint restores _warmup_done=True."""
        trainer = self._make_trainer()

        ckpt_state = {
            "step": 5,
            "phase": "joint",
            "positive_sample_count": 100,
            "warmup_done": True,
            "policy_state_dict": {},
            "probe_state_dict": trainer.confidence_probe.state_dict(),
            "tau": 0.0,
            "optimizer_state_dict": {},
        }

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            ckpt_path = f.name

        try:
            trainer.checkpoint_manager.save(ckpt_path, ckpt_state)
            trainer.train(batches=[], resume_from_checkpoint=ckpt_path)
        finally:
            os.unlink(ckpt_path)

        assert trainer._warmup_done is True
        assert trainer._current_phase == "joint"

    def test_resume_restores_positive_sample_count(self):
        """Resuming from checkpoint restores _positive_sample_count."""
        trainer = self._make_trainer()

        ckpt_state = {
            "step": 3,
            "phase": "warm_up",
            "positive_sample_count": 42,
            "warmup_done": False,
            "policy_state_dict": {},
            "probe_state_dict": trainer.confidence_probe.state_dict(),
            "tau": 0.0,
            "optimizer_state_dict": {},
        }

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            ckpt_path = f.name

        try:
            trainer.checkpoint_manager.save(ckpt_path, ckpt_state)
            trainer.train(batches=[], resume_from_checkpoint=ckpt_path)
        finally:
            os.unlink(ckpt_path)

        assert trainer._positive_sample_count == 42
