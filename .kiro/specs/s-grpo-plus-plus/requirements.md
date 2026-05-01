# Requirements Document

## Introduction

S-GRPO++ extends the existing simple GRPO training system with three key innovations: a Confidence Probe for dynamic early-exit during chain-of-thought generation, a Continuous Process Reward that replaces binary 0/1 rewards with weighted outcome+process scores, and a Code Domain Extension supporting HumanEval+ and MBPP benchmarks. The system introduces a serial rollout strategy — one full generation followed by K truncated re-completions — to reduce token usage while preserving reasoning quality. S-GRPO++ is implemented as `SGRPOTrainer`, a subclass of TRL's `GRPOTrainer`, overriding `_generate_completions()`. Training proceeds in two phases: Phase 1 uses the existing `simple_GRPO` for exploration; Phase 2 uses the TRL-based trainer for production.

## Glossary

- **SGRPOTrainer**: The main trainer class that subclasses TRL's `GRPOTrainer` and implements all S-GRPO++ innovations.
- **Confidence_Probe**: A 2-layer MLP that predicts early-exit readiness from token entropy, answer-inducer probability, and the LLM hidden state at each decoding step.
- **Confidence_Score**: The scalar value `C_t = alpha * (1 - H_t / H_max) + (1 - alpha) * p([IND] | q, o<t)` computed at each token step `t`.
- **Exit_Threshold**: The dynamic threshold `sigmoid(tau)` against which `C_t` is compared to decide early exit.
- **Answer_Inducer**: A special token `[IND]` whose predicted probability signals that the model is ready to produce a final answer.
- **H_t**: Token-level entropy of the LLM's output distribution at step `t`.
- **H_max**: Maximum possible entropy, used to normalize `H_t`.
- **alpha**: Weighting coefficient balancing entropy and answer-inducer probability in `C_t`; default `0.5`.
- **tau**: Learnable scalar parameter controlling the exit threshold via `sigmoid(tau)`.
- **Serial_Rollout**: The generation strategy of producing one full completion followed by K truncated re-completions from the same prompt, replacing parallel K completions.
- **Continuous_Reward**: The per-step reward `r_i = (w1 * OutcomeScore_i + w2 * ProcessScore_i) * Decay(i)` replacing binary 0/1 rewards.
- **OutcomeScore**: Binary correctness signal (1 for correct, -1 for incorrect) for a given completion.
- **ProcessScore**: For math: mean PRM step score from the Math-Shepherd checkpoint. For code: fraction of unit tests passed.
- **Decay**: The decay factor `1 - i/K` applied to reward at rollout index `i` out of `K` total rollouts.
- **PRM**: Process Reward Model; specifically the Math-Shepherd checkpoint used for math domain process scoring.
- **w1**: Outcome weight in Continuous_Reward; default `0.7`.
- **w2**: Process weight in Continuous_Reward; default `0.3`.
- **K**: Total number of completions per prompt (one full + K-1 truncated re-completions in serial rollout).
- **Warm_Up_Phase**: The initial training phase of 200 steps or 500 positive samples during which the Confidence_Probe is trained independently.
- **Joint_Training_Phase**: The subsequent phase where the Confidence_Probe is trained jointly with the policy.
- **CoT**: Chain-of-Thought reasoning tokens generated inside `<think>...</think>` tags.
- **HumanEval_Plus**: An extended version of the HumanEval benchmark for code generation evaluation.
- **MBPP**: Mostly Basic Python Problems benchmark for code generation evaluation.
- **GSM8K**: Grade School Math 8K dataset used for math domain training and evaluation.
- **MATH500**: A 500-problem subset of the MATH benchmark used for math evaluation.
- **Ablation_Study**: A controlled experiment disabling one or more components to measure their individual contribution.
- **Token_Reduction_Rate**: The percentage decrease in mean tokens-per-correct-answer compared to the S-GRPO v1 baseline.
- **Training_Overhead**: The percentage increase in wall-clock time per training step compared to S-GRPO v1.

---

## Requirements

### Requirement 1: Serial Rollout Generation

**User Story:** As a researcher, I want the trainer to generate one full completion and K-1 truncated re-completions per prompt, so that token usage is reduced while maintaining diversity across rollouts.

#### Acceptance Criteria

1. THE `SGRPOTrainer` SHALL subclass TRL's `GRPOTrainer` and override `_generate_completions()` to implement serial rollout.
2. WHEN `_generate_completions()` is called for a prompt, THE `SGRPOTrainer` SHALL produce exactly one full completion followed by `K-1` truncated re-completions from the same prompt prefix.
3. WHEN generating truncated re-completions, THE `SGRPOTrainer` SHALL reuse the prefix tokens of the full completion up to the truncation point rather than regenerating them from scratch.
4. THE `SGRPOTrainer` SHALL expose a configurable parameter `K` (default `8`) controlling the total number of completions per prompt.
5. WHEN the serial rollout strategy is active, THE `SGRPOTrainer` SHALL achieve a Token_Reduction_Rate of at least 40% on GSM8K/MATH500 compared to the S-GRPO v1 parallel baseline.
6. WHEN the serial rollout strategy is active, THE `SGRPOTrainer` SHALL achieve a Token_Reduction_Rate of at least 30% on HumanEval_Plus compared to the S-GRPO v1 parallel baseline.
7. FOR ALL prompts processed by serial rollout, the set of K completions SHALL contain at least the same answer diversity as K independent parallel samples (measured by unique final-answer count per prompt batch).

### Requirement 2: Confidence Probe Architecture

**User Story:** As a researcher, I want a lightweight MLP probe that predicts early-exit readiness at each decoding step, so that the model can stop generating CoT tokens as soon as it is confident enough.

#### Acceptance Criteria

1. THE `Confidence_Probe` SHALL be a 2-layer MLP accepting as input the concatenation of: normalized token entropy `H_t / H_max`, answer-inducer probability `p([IND] | q, o<t)`, and the LLM hidden state at step `t`.
2. THE `Confidence_Probe` SHALL output a scalar `C_t` computed as `alpha * (1 - H_t / H_max) + (1 - alpha) * p([IND] | q, o<t)`, where `alpha` is a configurable hyperparameter (default `0.5`).
3. THE `SGRPOTrainer` SHALL trigger early exit at step `t` WHEN `C_t > sigmoid(tau)`, where `tau` is a learnable scalar initialized to `0.0`.
4. THE `Confidence_Probe` SHALL be implemented as a `torch.nn.Module` with fewer than 1 million parameters.
5. WHEN early exit is triggered, THE `SGRPOTrainer` SHALL append the `[IND]` answer-inducer token and immediately begin generating the final answer, bypassing further CoT tokens.
6. IF `C_t` never exceeds `sigmoid(tau)` within the maximum CoT length, THEN THE `SGRPOTrainer` SHALL complete generation up to the configured maximum token limit without forced exit.
7. THE `Confidence_Probe` SHALL expose `alpha` and `tau` as configurable hyperparameters accessible via the trainer configuration.

### Requirement 3: Two-Stage Confidence Probe Training

**User Story:** As a researcher, I want the Confidence Probe to be pre-trained independently before joint training, so that it converges stably and does not destabilize early policy updates.

#### Acceptance Criteria

1. THE `SGRPOTrainer` SHALL execute a Warm_Up_Phase before Joint_Training_Phase begins.
2. WHEN the Warm_Up_Phase is active, THE `SGRPOTrainer` SHALL train the `Confidence_Probe` parameters exclusively, keeping the policy model parameters frozen.
3. THE Warm_Up_Phase SHALL terminate WHEN either 200 training steps have elapsed OR 500 positive-reward samples have been processed, whichever occurs first.
4. WHEN the Joint_Training_Phase begins, THE `SGRPOTrainer` SHALL train both the `Confidence_Probe` and the policy model jointly using the combined GRPO + probe loss.
5. AFTER the Warm_Up_Phase, THE `Confidence_Probe` SHALL achieve a precision greater than 60% on a held-out validation split of the training dataset.
6. THE `SGRPOTrainer` SHALL log the current training phase (`warm_up` or `joint`) and the probe precision metric at each evaluation step.
7. THE `SGRPOTrainer` SHALL save and restore Warm_Up_Phase state (step count, positive sample count) when training is resumed from a checkpoint.

### Requirement 4: Continuous Process Reward

**User Story:** As a researcher, I want each rollout to receive a continuous reward combining outcome correctness and process quality, so that the policy is guided by richer signal than binary pass/fail.

#### Acceptance Criteria

1. THE `SGRPOTrainer` SHALL compute `Continuous_Reward` for rollout index `i` as `r_i = (w1 * OutcomeScore_i + w2 * ProcessScore_i) * (1 - i/K)`.
2. THE `SGRPOTrainer` SHALL use default weights `w1 = 0.7` and `w2 = 0.3`, both configurable via trainer hyperparameters.
3. WHEN the domain is math, THE `SGRPOTrainer` SHALL compute `ProcessScore` as the mean step score produced by the Math-Shepherd PRM checkpoint over the reasoning steps of the completion.
4. WHEN the domain is code, THE `SGRPOTrainer` SHALL compute `ProcessScore` as the fraction of provided unit tests that the generated code passes.
5. THE `SGRPOTrainer` SHALL apply the decay factor `Decay(i) = 1 - i/K` to each rollout's reward, where `i` is the zero-based rollout index and `K` is the total number of rollouts.
6. IF the Math-Shepherd PRM checkpoint is unavailable at runtime, THEN THE `SGRPOTrainer` SHALL fall back to `ProcessScore = 0.0` and emit a warning log entry.
7. THE `SGRPOTrainer` SHALL normalize the `Continuous_Reward` values across the K rollouts of a prompt (zero mean, unit variance) before computing the GRPO policy gradient, consistent with the existing normalization in `grpo_vllm_one.py`.
8. FOR ALL prompts, the variance of `Continuous_Reward` across rollouts SHALL be greater than the variance of the binary `OutcomeScore` alone, verifiable on the GSM8K training split.

### Requirement 5: Math Domain Support

**User Story:** As a researcher, I want S-GRPO++ to train and evaluate on math reasoning benchmarks, so that I can measure token efficiency improvements on the math domain.

#### Acceptance Criteria

1. THE `SGRPOTrainer` SHALL support GSM8K and MATH500 as training and evaluation datasets for the math domain.
2. WHEN evaluating on math benchmarks, THE `SGRPOTrainer` SHALL use the existing `math_verify` library (already in `requirements.txt`) for answer correctness checking.
3. THE `SGRPOTrainer` SHALL use a maximum CoT length of 2048 tokens for math domain completions.
4. WHEN a math completion is generated, THE `SGRPOTrainer` SHALL extract the final answer from within `<answer>...</answer>` tags and compare it to the ground truth using `math_verify.verify`.
5. THE `SGRPOTrainer` SHALL report pass@1 accuracy and mean tokens-per-correct-answer on MATH500 at each evaluation checkpoint.

### Requirement 6: Code Domain Extension

**User Story:** As a researcher, I want S-GRPO++ to support code generation benchmarks, so that I can measure token efficiency improvements on the code domain.

#### Acceptance Criteria

1. THE `SGRPOTrainer` SHALL support HumanEval_Plus and MBPP as evaluation benchmarks for the code domain.
2. WHEN the domain is code, THE `SGRPOTrainer` SHALL use Python code blocks (triple-backtick fenced blocks) as the answer-inducer pattern for the `Confidence_Probe`.
3. WHEN the domain is code, THE `SGRPOTrainer` SHALL use a maximum CoT length of 6144 tokens per completion.
4. THE `SGRPOTrainer` SHALL maintain a separate set of `Confidence_Probe` calibration parameters for the code domain, independent of the math domain parameters.
5. WHEN evaluating on HumanEval_Plus or MBPP, THE `SGRPOTrainer` SHALL execute generated code in a sandboxed subprocess with a configurable timeout (default 10 seconds) and report pass@1.
6. IF generated code raises an exception or exceeds the execution timeout, THEN THE `SGRPOTrainer` SHALL assign `ProcessScore = 0.0` for that completion.
7. THE `SGRPOTrainer` SHALL report pass@1 and mean tokens-per-correct-answer on HumanEval_Plus at each evaluation checkpoint.

### Requirement 7: Two-Phase Training Pipeline

**User Story:** As a researcher, I want training to proceed in two distinct phases — exploration with simple_GRPO then production with TRL GRPOTrainer — so that the system benefits from fast early exploration before switching to the more capable production trainer.

#### Acceptance Criteria

1. THE `SGRPOTrainer` SHALL implement Phase 1 using the existing `simple_GRPO` codebase (`simple_grpo_v1/grpo_ref_split.py`) for initial exploration.
2. THE `SGRPOTrainer` SHALL transition to Phase 2 (TRL `GRPOTrainer`-based production training) after a configurable number of Phase 1 steps (default `500`).
3. WHEN transitioning from Phase 1 to Phase 2, THE `SGRPOTrainer` SHALL transfer the policy model weights from the Phase 1 checkpoint to the Phase 2 trainer without restarting from the base model.
4. THE `SGRPOTrainer` SHALL log the phase transition event with the step number at which it occurs.
5. THE Training_Overhead of S-GRPO++ Phase 2 compared to S-GRPO v1 SHALL be less than 5% as measured by wall-clock seconds per training step on equivalent hardware.

### Requirement 8: Reproducibility and Seeding

**User Story:** As a researcher, I want all experiments to be reproducible across three fixed seeds, so that results can be statistically validated and reported with confidence intervals.

#### Acceptance Criteria

1. THE `SGRPOTrainer` SHALL accept a `seed` parameter and set random seeds for Python `random`, `numpy`, and `torch` (including CUDA) at initialization.
2. THE `SGRPOTrainer` SHALL support the three canonical seeds: `42`, `123`, and `7`.
3. WHEN the same seed is provided, THE `SGRPOTrainer` SHALL produce identical reward trajectories across runs on the same hardware configuration.
4. THE `SGRPOTrainer` SHALL log the active seed value at the start of each training run.
5. FOR ALL reported metrics, THE `SGRPOTrainer` SHALL compute and log mean and standard deviation across the three seeds.

### Requirement 9: Ablation Study Support

**User Story:** As a researcher, I want to run controlled ablation experiments disabling individual components, so that I can quantify each innovation's contribution to token reduction and accuracy.

#### Acceptance Criteria

1. THE `SGRPOTrainer` SHALL expose boolean flags `use_confidence_probe`, `use_continuous_reward`, and `use_serial_rollout` that independently enable or disable each innovation.
2. WHEN `use_confidence_probe = False`, THE `SGRPOTrainer` SHALL generate completions to the full maximum token length without early exit.
3. WHEN `use_continuous_reward = False`, THE `SGRPOTrainer` SHALL use binary `OutcomeScore` rewards identical to the S-GRPO v1 baseline.
4. WHEN `use_serial_rollout = False`, THE `SGRPOTrainer` SHALL generate K completions in parallel, matching the S-GRPO v1 generation strategy.
5. THE `SGRPOTrainer` SHALL support the following ablation configurations as named presets: A0 (baseline, all disabled), A1 (serial rollout only), A2 (continuous reward only), A3 (confidence probe only), A4 (A1+A2), A5 (A1+A3), A6 (A2+A3), A7 (all enabled, full S-GRPO++).
6. WHEN an ablation preset is specified, THE `SGRPOTrainer` SHALL log the active configuration flags at startup.

### Requirement 10: Checkpointing and Resumption

**User Story:** As a researcher, I want training state to be saved and restored reliably, so that long training runs can be interrupted and resumed without losing progress.

#### Acceptance Criteria

1. THE `SGRPOTrainer` SHALL save checkpoints at a configurable interval (default every 200 steps), consistent with the `save_steps` parameter in the existing codebase.
2. WHEN saving a checkpoint, THE `SGRPOTrainer` SHALL persist: policy model weights, `Confidence_Probe` weights, `tau` value, optimizer state, current step count, current phase, and positive sample count.
3. WHEN resuming from a checkpoint, THE `SGRPOTrainer` SHALL restore all persisted state and continue training from the saved step without re-running the Warm_Up_Phase if it was already completed.
4. IF a checkpoint file is corrupted or missing required fields, THEN THE `SGRPOTrainer` SHALL raise a descriptive `CheckpointError` and halt rather than silently continuing with partial state.
5. THE `SGRPOTrainer` SHALL save the tokenizer alongside each model checkpoint, consistent with the existing `grpo_vllm_one.py` behavior.

### Requirement 11: Metrics Logging and Reporting

**User Story:** As a researcher, I want comprehensive metrics logged throughout training, so that I can monitor convergence, token efficiency, and probe behavior in real time.

#### Acceptance Criteria

1. THE `SGRPOTrainer` SHALL log the following metrics at every training step: policy loss, mean reward, mean token length per completion, probe precision (when probe is active), and current phase.
2. THE `SGRPOTrainer` SHALL log Token_Reduction_Rate relative to the S-GRPO v1 baseline at each evaluation checkpoint.
3. THE `SGRPOTrainer` SHALL support logging to both stdout and a structured JSON log file, with the log file path configurable via a `log_file` parameter.
4. WHEN training completes, THE `SGRPOTrainer` SHALL emit a summary report containing: final pass@1 accuracy, mean Token_Reduction_Rate, Training_Overhead percentage, and probe precision for each domain.
5. THE `SGRPOTrainer` SHALL log early-exit statistics per evaluation batch: mean exit step, fraction of completions that exited early, and fraction that reached the maximum token limit.

### Requirement 12: Round-Trip Serialization of Training State

**User Story:** As a researcher, I want training state serialized to disk and deserialized back to be byte-for-byte equivalent, so that resumed runs are truly identical to uninterrupted runs.

#### Acceptance Criteria

1. THE `SGRPOTrainer` SHALL serialize all checkpoint fields using `torch.save` and deserialize using `torch.load`, consistent with the existing `tensor_to_bytes` / `bytes_to_tensor` utilities in `ref_server.py`.
2. FOR ALL valid checkpoint objects, serializing then deserializing SHALL produce an object equal to the original (round-trip property).
3. THE `SGRPOTrainer` SHALL include a version field in each checkpoint file; IF the version field is missing or incompatible, THEN THE `SGRPOTrainer` SHALL raise a `CheckpointVersionError`.
