# Implementation Plan: S-GRPO++

## Overview

Implement `SGRPOTrainer` as a subclass of TRL's `GRPOTrainer` with serial rollout generation, a confidence probe for early exit, continuous process rewards, code domain support, two-phase training, checkpointing, and metrics logging. The implementation is organized as a Python package `s_grpo_plus_plus/` that builds incrementally from configuration through to the full training loop.

## Tasks

- [x] 1. Set up package structure and configuration
  - Create `s_grpo_plus_plus/` directory with `__init__.py`
  - Implement `SGRPOConfig` dataclass in `s_grpo_plus_plus/config.py` with all hyperparameters: `K`, `seed`, `alpha`, `tau_init`, `w1`, `w2`, `domain`, `max_cot_length_math`, `max_cot_length_code`, `code_exec_timeout`, `phase1_steps`, `warmup_steps`, `warmup_positive_samples`, `save_steps`, `log_file`, `prm_checkpoint`, `ablation_preset`
  - Implement ablation preset loader that maps `"A0"`–`"A7"` to the correct `use_confidence_probe`, `use_continuous_reward`, `use_serial_rollout` flag combinations
  - Add seed-setting utility that sets `random`, `numpy`, `torch`, and `torch.cuda` seeds
  - _Requirements: 8.1, 8.2, 9.1, 9.5_

- [x] 2. Implement ConfidenceProbe module
  - [x] 2.1 Implement `ConfidenceProbe` class in `s_grpo_plus_plus/confidence_probe.py`
    - 2-layer MLP: `Linear(hidden_size + 2, 128)` → `ReLU` → `Linear(128, 1)` → `Sigmoid`
    - Input: concatenation of `H_t/H_max` (scalar), `p([IND]|q,o<t)` (scalar), LLM hidden state (vector)
    - Output scalar `C_t = alpha*(1 - H_t/H_max) + (1-alpha)*p_ind`, refined by MLP
    - Learnable `tau` parameter initialized to `0.0`; expose `should_exit(c_t)` returning `c_t > sigmoid(tau)`
    - Expose `alpha` and `tau` as configurable via constructor
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.7_

  - [x] 2.2 Write property test for ConfidenceProbe parameter count
    - **Property 5: Confidence Probe Parameter Count**
    - **Validates: Requirements 2.4**
    - For hidden sizes [768, 1024, 2048, 4096], assert `sum(p.numel() for p in probe.parameters()) < 1_000_000`

  - [x] 2.3 Implement early-exit logic in `ConfidenceProbe`
    - `should_exit()` returns `True` when `C_t > sigmoid(tau)`
    - When `C_t` never exceeds threshold within max CoT length, generation continues to max token limit
    - _Requirements: 2.3, 2.6_

  - [x] 2.4 Write unit tests for ConfidenceProbe
    - Test `should_exit` returns `False` when `C_t < sigmoid(tau)`
    - Test `should_exit` returns `True` when `C_t > sigmoid(tau)`
    - Test that `tau=0.0` gives threshold `sigmoid(0)=0.5`
    - _Requirements: 2.3, 2.6_

- [x] 3. Implement CodeSandbox
  - [x] 3.1 Implement `CodeSandbox` class in `s_grpo_plus_plus/code_sandbox.py`
    - `run(code, tests, timeout)` executes each test in a sandboxed subprocess
    - Returns fraction of tests that pass (no exception, no timeout)
    - Assigns `ProcessScore = 0.0` if code raises exception or exceeds timeout
    - Default timeout: 10 seconds (configurable)
    - _Requirements: 6.5, 6.6_

  - [x] 3.2 Write unit tests for CodeSandbox
    - Test correct code returns 1.0 fraction
    - Test code with exception returns 0.0
    - Test code that times out returns 0.0
    - Test partial pass returns correct fraction
    - _Requirements: 6.5, 6.6_

- [ ] 4. Implement ContinuousRewardComputer
  - [x] 4.1 Implement `ContinuousRewardComputer` in `s_grpo_plus_plus/rewards.py`
    - `compute(completions, ground_truth, domain, K)` returns tensor of shape `(K,)`
    - Math `OutcomeScore`: use `math_verify.parse` and `math_verify.verify` to check answer in `<answer>...</answer>` tags
    - Math `ProcessScore`: load Math-Shepherd PRM checkpoint; fall back to `0.0` with warning if unavailable
    - Code `ProcessScore`: delegate to `CodeSandbox.run()`
    - Apply decay: `r_i = (w1 * outcome_i + w2 * process_i) * (1 - i/K)`
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6_

  - [x] 4.2 Write property test for Continuous Reward variance dominance
    - **Property 2: Continuous Reward Variance Dominance**
    - **Validates: Requirements 4.8**
    - Generate random mixed-outcome reward sets; assert `Var(r_i) > Var(outcome_i)` when outcomes are not all identical

  - [x] 4.3 Write property test for decay monotonicity
    - **Property 6: Decay Monotonicity**
    - **Validates: Requirements 4.5**
    - For arbitrary K in [2, 4, 8, 16], assert `decay(i) > decay(i+1)` for all `0 ≤ i < K-1`

  - [x] 4.4 Implement reward normalization
    - Normalize K rewards to zero mean, unit variance (matching `grpo_vllm_one.py` pattern: `(r - r.mean()) / (r.std() + 1e-4)`)
    - Skip normalization when all rewards are identical (variance < 0.01)
    - _Requirements: 4.7_

  - [x] 4.5 Write property test for reward normalization invariant
    - **Property 4: Reward Normalization Invariant**
    - **Validates: Requirements 4.7**
    - For random reward tensors of size K, assert `|mean(normalized)| < 1e-5` and `|std(normalized) - 1.0| < 1e-4`

  - [x] 4.6 Implement binary reward fallback for ablation
    - When `use_continuous_reward=False`, return binary `OutcomeScore` only (1 or -1), matching S-GRPO v1 behavior
    - _Requirements: 9.3_

- [x] 5. Checkpoint: Ensure reward and probe tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 6. Implement CheckpointManager
  - [x] 6.1 Implement `CheckpointManager` in `s_grpo_plus_plus/checkpointing.py`
    - `save(path, state)`: serialize using `torch.save`; include `version=CHECKPOINT_VERSION` field
    - `load(path)`: deserialize using `torch.load`; raise `CheckpointError` if file missing or fields incomplete; raise `CheckpointVersionError` if version mismatch
    - Checkpoint fields: `version`, `step`, `phase`, `positive_sample_count`, `warmup_done`, `policy_state_dict`, `probe_state_dict`, `tau`, `optimizer_state_dict`
    - Save tokenizer alongside model checkpoint (matching `grpo_vllm_one.py`)
    - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5_

  - [x] 6.2 Write property test for checkpoint round-trip consistency
    - **Property 3: Checkpoint Round-Trip Consistency**
    - **Validates: Requirements 12.2**
    - For arbitrary checkpoint state dicts, assert `load(save(state)) == state` (tensor equality for tensors, value equality for scalars)

  - [x] 6.3 Write unit tests for CheckpointManager error handling
    - Test `CheckpointError` raised on missing file
    - Test `CheckpointError` raised on missing required fields
    - Test `CheckpointVersionError` raised on version mismatch
    - _Requirements: 10.4, 12.3_

- [x] 7. Implement MetricsLogger
  - Implement `MetricsLogger` in `s_grpo_plus_plus/metrics.py`
  - Log to stdout and append to JSONL file at `log_file` path
  - Per-step fields: `step`, `phase`, `policy_loss`, `mean_reward`, `mean_token_length`, `probe_precision` (when probe active), `seed`
  - Evaluation fields: `pass_at_1`, `mean_tokens_per_correct`, `token_reduction_rate`, `training_overhead_pct`, `early_exit_mean_step`, `early_exit_fraction`, `max_token_fraction`
  - `log_summary()` emits final report at training end
  - _Requirements: 11.1, 11.2, 11.3, 11.4, 11.5_

- [x] 8. Implement SerialRolloutGenerator
  - [x] 8.1 Implement `SerialRolloutGenerator` in `s_grpo_plus_plus/rollout.py`
    - `generate(prompt_ids, K, max_tokens, confidence_probe)` returns list of K completion tensors
    - Step 1: generate one full completion using vLLM (with optional early-exit via `ConfidenceProbe` at each token step)
    - Step 2: when early exit triggered, append `[IND]` token and begin final answer generation; bypass further CoT tokens
    - Step 3: for `i` in `1..K-1`, reuse prefix tokens of full completion up to a truncation point; re-complete from that point
    - When `use_serial_rollout=False`, generate K completions in parallel (matching `grpo_vllm_one.py` vLLM behavior)
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 2.5, 2.6_

  - [x] 8.2 Write unit tests for SerialRolloutGenerator
    - Test that exactly K completions are returned
    - Test that first completion is full-length (no early exit when probe disabled)
    - Test that truncated re-completions reuse prefix tokens
    - Test parallel fallback when `use_serial_rollout=False`
    - _Requirements: 1.2, 1.3, 9.4_

- [x] 9. Implement Phase 1 bridge
  - Implement `run_phase1(config)` in `s_grpo_plus_plus/phase1_bridge.py`
    - Runs `simple_grpo_v1/grpo_ref_split.py` training for `config.phase1_steps` steps
    - Returns path to saved Phase 1 checkpoint
  - Implement `transfer_weights(phase1_checkpoint_path, trainer)` that loads Phase 1 model weights into the Phase 2 `SGRPOTrainer` without restarting from base model
  - Log phase transition event with step number
  - _Requirements: 7.1, 7.2, 7.3, 7.4_

- [x] 10. Implement SGRPOTrainer core
  - [x] 10.1 Create `SGRPOTrainer` class in `s_grpo_plus_plus/trainer.py`
    - Subclass TRL `GRPOTrainer`; accept `SGRPOConfig` in constructor
    - Set random seeds at initialization (Python `random`, `numpy`, `torch`, `torch.cuda`)
    - Log active seed, active phase, and ablation flags at startup
    - Add `[IND]` answer-inducer token to tokenizer vocabulary
    - Initialize `ConfidenceProbe`, `ContinuousRewardComputer`, `SerialRolloutGenerator`, `CheckpointManager`, `MetricsLogger`
    - Apply ablation preset if `config.ablation_preset` is set
    - _Requirements: 1.1, 8.1, 8.4, 9.1, 9.6_

  - [x] 10.2 Override `_generate_completions()` in `SGRPOTrainer`
    - Delegate to `SerialRolloutGenerator.generate()` when `use_serial_rollout=True`
    - Use domain-specific max CoT length (2048 for math, 6144 for code)
    - Use Python code block pattern as answer-inducer for code domain
    - _Requirements: 1.1, 1.2, 5.3, 6.2, 6.3_

  - [x] 10.3 Implement `_compute_rewards()` in `SGRPOTrainer`
    - Delegate to `ContinuousRewardComputer.compute()` when `use_continuous_reward=True`
    - Fall back to binary `OutcomeScore` when `use_continuous_reward=False`
    - Normalize rewards before returning
    - _Requirements: 4.1, 4.7, 9.3_

  - [x] 10.4 Implement warm-up phase training loop
    - `_warmup_step(batch)`: freeze policy parameters; train `ConfidenceProbe` only
    - Track step count and positive-sample count; terminate warm-up when either reaches threshold
    - Log `phase=warm_up` and probe precision at each evaluation step
    - _Requirements: 3.1, 3.2, 3.3, 3.6_

  - [x] 10.5 Implement joint training phase loop
    - `_joint_step(batch)`: train both `ConfidenceProbe` and policy jointly
    - Combined loss: GRPO policy gradient loss + probe supervision loss
    - Log `phase=joint` at each step
    - _Requirements: 3.4, 3.6_

  - [x] 10.6 Implement full `train()` method
    - Phase 1: call `run_phase1(config)`, then `transfer_weights()`
    - Warm-up phase: run `_warmup_step` until threshold
    - Joint phase: run `_joint_step` for remaining steps
    - Save checkpoint every `save_steps` steps via `CheckpointManager`
    - Resume from checkpoint: restore all state, skip warm-up if already completed
    - Log metrics every step via `MetricsLogger`
    - _Requirements: 3.7, 7.1, 7.2, 7.3, 10.1, 10.2, 10.3, 11.1_

- [ ] 11. Checkpoint: Ensure trainer integration tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 12. Implement domain-specific evaluation
  - [x] 12.1 Implement math evaluation in `SGRPOTrainer`
    - Extract answer from `<answer>...</answer>` tags; verify with `math_verify.verify`
    - Report `pass@1` and mean tokens-per-correct-answer on MATH500 at each eval checkpoint
    - Support GSM8K and MATH500 as training/eval datasets
    - _Requirements: 5.1, 5.2, 5.4, 5.5_

  - [x] 12.2 Implement code evaluation in `SGRPOTrainer`
    - Execute generated code via `CodeSandbox`; report `pass@1` and mean tokens-per-correct-answer on HumanEval+
    - Maintain separate `ConfidenceProbe` calibration parameters for code domain
    - _Requirements: 6.1, 6.4, 6.7_

  - [x] 12.3 Write unit tests for math evaluation
    - Test correct answer extraction from `<answer>` tags
    - Test `math_verify` integration returns correct boolean
    - _Requirements: 5.2, 5.4_

  - [x] 12.4 Write unit tests for code evaluation
    - Test `pass@1` computation from sandbox results
    - Test timeout handling returns `ProcessScore=0.0`
    - _Requirements: 6.5, 6.6_

- [x] 13. Implement multi-seed reporting
  - Add `run_with_seeds(config, seeds=[42, 123, 7])` utility that runs training for each seed and aggregates metrics
  - Compute and log mean ± std across seeds for all reported metrics
  - _Requirements: 8.2, 8.3, 8.5_

- [x] 14. Wire everything together and validate ablation presets
  - [x] 14.1 Implement ablation preset validation
    - Verify each preset A0–A7 sets the correct flag combination
    - Log active configuration flags at startup for each preset
    - _Requirements: 9.5, 9.6_

  - [x] 14.2 Write property test for ablation flag independence
    - **Property 7: Ablation Flag Independence**
    - **Validates: Requirements 9.1, 9.2, 9.3, 9.4**
    - For each pair of flags, assert that disabling one does not change the behavior of the other

  - [x] 14.3 Create entry-point script `s_grpo_plus_plus/run.py`
    - Parse CLI args for `model_path`, `domain`, `seed`, `ablation_preset`, and all config fields
    - Instantiate `SGRPOConfig`, create `SGRPOTrainer`, call `train()`
    - _Requirements: 8.4, 9.6, 11.3_

- [x] 15. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Each task references specific requirements for traceability
- The existing `ref_server.py` utilities (`tensor_to_bytes`, `bytes_to_tensor`) are reused in `CheckpointManager`
- The existing `math_verify` library (already in `requirements.txt`) is used for math answer checking
- DeepSpeed ZeRO-2 config and vLLM generation patterns are inherited from `grpo_vllm_one.py`
- Property tests validate universal correctness properties; unit tests validate specific examples and edge cases
