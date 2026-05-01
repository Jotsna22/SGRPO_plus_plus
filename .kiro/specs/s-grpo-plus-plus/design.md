# Design Document: S-GRPO++

## Overview

S-GRPO++ extends the existing simple GRPO training system (`simple_grpo_v1/grpo_ref_split.py` and `grpo_vllm_one.py`) with three innovations: a **Confidence Probe** for dynamic early-exit, a **Continuous Process Reward** replacing binary rewards, and a **Code Domain Extension**. The system is implemented as `SGRPOTrainer`, a subclass of TRL's `GRPOTrainer`, with a two-phase training pipeline.

## Architecture

```
s_grpo_plus_plus/
├── trainer.py          # SGRPOTrainer (main class)
├── confidence_probe.py # ConfidenceProbe nn.Module
├── rewards.py          # ContinuousRewardComputer
├── rollout.py          # SerialRolloutGenerator
├── checkpointing.py    # CheckpointManager
├── metrics.py          # MetricsLogger
├── config.py           # SGRPOConfig dataclass
├── code_sandbox.py     # Sandboxed code execution
└── phase1_bridge.py    # Phase 1 → Phase 2 weight transfer
```

## Component Design

### 1. SGRPOConfig

A dataclass holding all hyperparameters, ablation flags, and domain settings.

```python
@dataclass
class SGRPOConfig:
    # Core
    model_path: str
    seed: int = 42
    K: int = 8
    all_steps: int = 1000
    save_steps: int = 200
    log_file: str = "sgrpo_log.jsonl"

    # Ablation flags
    use_confidence_probe: bool = True
    use_continuous_reward: bool = True
    use_serial_rollout: bool = True
    ablation_preset: str | None = None  # "A0".."A7"

    # Confidence Probe
    alpha: float = 0.5
    tau_init: float = 0.0

    # Continuous Reward
    w1: float = 0.7
    w2: float = 0.3
    prm_checkpoint: str | None = None

    # Domain
    domain: str = "math"  # "math" | "code"
    max_cot_length_math: int = 2048
    max_cot_length_code: int = 6144
    code_exec_timeout: int = 10

    # Two-phase pipeline
    phase1_steps: int = 500

    # Warm-up
    warmup_steps: int = 200
    warmup_positive_samples: int = 500
```

### 2. ConfidenceProbe (`confidence_probe.py`)

A 2-layer MLP that predicts early-exit readiness.

```python
class ConfidenceProbe(nn.Module):
    def __init__(self, hidden_size: int, alpha: float = 0.5):
        # input: [H_t/H_max, p([IND]|q,o<t), hidden_state]  shape: (hidden_size + 2,)
        # layer1: Linear(hidden_size + 2, 128), ReLU
        # layer2: Linear(128, 1), Sigmoid  → C_t scalar
        self.alpha = alpha
        self.tau = nn.Parameter(torch.tensor(0.0))

    def forward(self, h_norm: Tensor, p_ind: Tensor, hidden: Tensor) -> Tensor:
        # Returns C_t = alpha*(1 - h_norm) + (1-alpha)*p_ind
        # MLP refines this with hidden state context
        ...

    def should_exit(self, c_t: Tensor) -> bool:
        return c_t > torch.sigmoid(self.tau)
```

Parameter count: `(hidden_size + 2) * 128 + 128 + 128 * 1 + 1`. For hidden_size=4096 (7B model): ~526,465 params — well under 1M.

### 3. SerialRolloutGenerator (`rollout.py`)

Implements the serial rollout strategy: one full completion + K-1 truncated re-completions.

```python
class SerialRolloutGenerator:
    def generate(self, prompt_ids: Tensor, K: int, max_tokens: int,
                 confidence_probe: ConfidenceProbe | None) -> list[Tensor]:
        # 1. Generate full completion (with optional early-exit via probe)
        # 2. Find truncation point (random prefix of full completion)
        # 3. For i in 1..K-1: re-complete from truncation point
        # Returns list of K completion token tensors
```

When `use_serial_rollout=False`, falls back to K parallel vLLM samples (matching `grpo_vllm_one.py` behavior).

### 4. ContinuousRewardComputer (`rewards.py`)

```python
class ContinuousRewardComputer:
    def compute(self, completions: list[str], ground_truth: str,
                domain: str, K: int) -> Tensor:
        # For each rollout i:
        #   outcome_i = 1 if correct else -1
        #   process_i = prm_score(completion) if math else unit_test_fraction(completion)
        #   r_i = (w1 * outcome_i + w2 * process_i) * (1 - i/K)
        # Returns tensor of shape (K,)
```

Math process score uses Math-Shepherd PRM checkpoint via HuggingFace. Falls back to `ProcessScore=0.0` with warning if unavailable.

Code process score executes code in `CodeSandbox` and returns fraction of tests passed.

### 5. CodeSandbox (`code_sandbox.py`)

```python
class CodeSandbox:
    def run(self, code: str, tests: list[str], timeout: int = 10) -> float:
        # Executes code + each test in subprocess with timeout
        # Returns fraction of tests that pass without exception/timeout
```

### 6. CheckpointManager (`checkpointing.py`)

```python
CHECKPOINT_VERSION = 1

class CheckpointManager:
    def save(self, path: str, state: dict): ...
    def load(self, path: str) -> dict: ...
    # Raises CheckpointError if file missing/corrupt
    # Raises CheckpointVersionError if version mismatch
```

Checkpoint fields: `version`, `step`, `phase`, `positive_sample_count`, `warmup_done`, `policy_state_dict`, `probe_state_dict`, `tau`, `optimizer_state_dict`.

### 7. MetricsLogger (`metrics.py`)

Logs to stdout and a structured JSONL file. Emits per-step metrics and evaluation summaries.

### 8. SGRPOTrainer (`trainer.py`)

Subclasses TRL `GRPOTrainer`, overrides `_generate_completions()`.

```python
class SGRPOTrainer(GRPOTrainer):
    def __init__(self, config: SGRPOConfig, ...): ...
    def _generate_completions(self, prompts, ...): ...
    def _compute_rewards(self, completions, ground_truths): ...
    def _warmup_step(self, batch): ...   # trains probe only
    def _joint_step(self, batch): ...    # trains probe + policy
    def train(self): ...
```

Training loop:
1. Phase 1: run `simple_grpo_v1` for `phase1_steps` steps
2. Transfer weights to Phase 2 trainer
3. Warm-up phase: train probe only until 200 steps or 500 positive samples
4. Joint phase: train probe + policy together

### 9. Phase 1 Bridge (`phase1_bridge.py`)

```python
def run_phase1(config: SGRPOConfig) -> str:
    # Runs simple_grpo_v1 training for config.phase1_steps
    # Returns path to saved checkpoint

def transfer_weights(phase1_checkpoint: str, trainer: SGRPOTrainer): ...
```

## Data Flow

```
Prompt
  │
  ▼
SerialRolloutGenerator._generate_completions()
  │  (K completions: 1 full + K-1 truncated)
  ▼
ConfidenceProbe (per token, optional early-exit)
  │
  ▼
ContinuousRewardComputer.compute()
  │  r_i = (w1*outcome + w2*process) * (1 - i/K)
  ▼
Normalize rewards (zero mean, unit variance)
  │
  ▼
GRPO policy gradient update (via TRL GRPOTrainer)
  │
  ▼
CheckpointManager.save() every save_steps
MetricsLogger.log() every step
```

## Correctness Properties

### Property 1: Serial Rollout Token Reduction
For any prompt batch, the mean token count across K serial rollout completions SHALL be ≤ 60% of the mean token count of K independent parallel completions on GSM8K/MATH500.

**Formal**: `mean_tokens(serial) / mean_tokens(parallel) ≤ 0.60`

### Property 2: Continuous Reward Variance Dominance
For any prompt, the variance of `Continuous_Reward` across K rollouts SHALL exceed the variance of binary `OutcomeScore` alone.

**Formal**: `Var(r_i) > Var(outcome_i)` for all prompts where not all outcomes are identical.

### Property 3: Checkpoint Round-Trip Consistency
For any valid checkpoint object `state`, serializing then deserializing SHALL produce an object equal to the original.

**Formal**: `load(save(state)) == state` (tensor equality for all tensor fields, value equality for scalars).

### Property 4: Reward Normalization Invariant
After normalization, the K rewards for any prompt SHALL have mean ≈ 0 and std ≈ 1 (within floating-point tolerance).

**Formal**: `|mean(normalized_rewards)| < 1e-5` and `|std(normalized_rewards) - 1.0| < 1e-4`

### Property 5: Confidence Probe Parameter Count
The `ConfidenceProbe` module SHALL have fewer than 1,000,000 trainable parameters for any supported model hidden size.

**Formal**: `sum(p.numel() for p in probe.parameters()) < 1_000_000`

### Property 6: Decay Monotonicity
The decay factor `1 - i/K` SHALL be strictly decreasing as rollout index `i` increases from 0 to K-1.

**Formal**: `decay(i) > decay(i+1)` for all `0 ≤ i < K-1`.

### Property 7: Ablation Flag Independence
Disabling any single ablation flag SHALL not affect the behavior controlled by other flags.

**Formal**: Setting `use_X=False` while `use_Y=True` SHALL produce identical behavior for component Y as when `use_X=True`.

## Implementation Notes

- The existing `ref_server.py` utilities (`tensor_to_bytes`, `bytes_to_tensor`, `make_bytes_list`, `bytes_list_to_list`) are reused for checkpoint serialization.
- The existing `math_verify` library is used for math answer correctness (Requirement 5.2).
- DeepSpeed ZeRO-2 config is inherited from `grpo_vllm_one.py`.
- vLLM is used for generation in Phase 2 (matching `grpo_vllm_one.py`).
- The `[IND]` answer-inducer token is added to the tokenizer vocabulary during initialization.
