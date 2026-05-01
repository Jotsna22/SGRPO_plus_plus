"""Multi-seed reporting utility for S-GRPO++.

Runs training for each seed and aggregates metrics with mean ± std.
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from typing import Any

from s_grpo_plus_plus.config import SGRPOConfig
from s_grpo_plus_plus.trainer import SGRPOTrainer


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    variance = sum((v - m) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(variance)


def _collect_metrics(trainer: SGRPOTrainer) -> dict[str, float]:
    """Extract scalar metrics from a trainer's metrics logger.

    Always returns at least the core step metrics (defaulting to 0.0 when no
    entries were logged, e.g. when training ran with empty batches).
    """
    step_entries = trainer.metrics_logger._step_entries
    eval_entries = trainer.metrics_logger._eval_entries

    # Core step metrics — always present
    if step_entries:
        policy_losses = [e["policy_loss"] for e in step_entries]
        mean_rewards = [e["mean_reward"] for e in step_entries]
        token_lengths = [e["mean_token_length"] for e in step_entries]
    else:
        policy_losses = [0.0]
        mean_rewards = [0.0]
        token_lengths = [0.0]

    result: dict[str, float] = {
        "policy_loss": _mean(policy_losses),
        "reward": _mean(mean_rewards),
        "token_length": _mean(token_lengths),
    }

    # Optional probe precision (only when probe entries exist)
    probe_precisions = [
        e["probe_precision"] for e in step_entries if "probe_precision" in e
    ]
    if probe_precisions:
        result["probe_precision"] = _mean(probe_precisions)

    # Eval metrics — only when eval entries exist
    if eval_entries:
        result["pass_at_1"] = _mean([e["pass_at_1"] for e in eval_entries])
        result["token_reduction_rate"] = _mean(
            [e["token_reduction_rate"] for e in eval_entries]
        )
        result["training_overhead_pct"] = _mean(
            [e["training_overhead_pct"] for e in eval_entries]
        )

    return result


def run_with_seeds(
    config: SGRPOConfig,
    seeds: list[int] | None = None,
    batches: list[dict] | None = None,
) -> dict[str, Any]:
    """Run training for each seed and aggregate metrics.

    For each seed, creates a copy of *config* with that seed set, instantiates
    a fresh :class:`SGRPOTrainer`, runs ``trainer.train(batches=batches)``, and
    collects metrics from the trainer's metrics logger.

    Args:
        config: Base :class:`SGRPOConfig`; a copy is made for each seed.
        seeds: List of integer seeds to run.  Defaults to ``[42, 123, 7]``.
        batches: Optional list of batch dicts forwarded to ``trainer.train()``.

    Returns:
        Dict containing:
        - ``"seeds"``: the list of seeds used
        - ``"mean_<metric>"`` / ``"std_<metric>"`` for every metric collected
          across seeds (e.g. ``mean_policy_loss``, ``std_policy_loss``, …)
    """
    if seeds is None:
        seeds = [42, 123, 7]

    per_seed_metrics: list[dict[str, float]] = []

    for seed in seeds:
        seed_config = replace(config, seed=seed)
        trainer = SGRPOTrainer(config=seed_config)
        trainer.train(batches=batches)
        metrics = _collect_metrics(trainer)
        per_seed_metrics.append(metrics)

    # Collect all metric keys seen across any seed run
    all_keys: set[str] = set()
    for m in per_seed_metrics:
        all_keys.update(m.keys())

    aggregated: dict[str, Any] = {"seeds": seeds}

    for key in sorted(all_keys):
        values = [m[key] for m in per_seed_metrics if key in m]
        aggregated[f"mean_{key}"] = _mean(values)
        aggregated[f"std_{key}"] = _std(values)

    return aggregated
