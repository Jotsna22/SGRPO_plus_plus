"""MetricsLogger: logs training metrics to stdout and a JSONL file."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any


class MetricsLogger:
    """Logs per-step and evaluation metrics to stdout and a JSONL file."""

    def __init__(self, log_file: str, seed: int) -> None:
        self.log_file = log_file
        self.seed = seed
        self._step_entries: list[dict[str, Any]] = []
        self._eval_entries: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _write(self, entry: dict[str, Any]) -> None:
        """Print entry to stdout and append as a JSON line to log_file."""
        line = json.dumps(entry)
        print(line)
        with open(self.log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log_step(
        self,
        step: int,
        phase: str,
        policy_loss: float,
        mean_reward: float,
        mean_token_length: float,
        probe_precision: float | None = None,
    ) -> None:
        """Log per-step training metrics."""
        entry: dict[str, Any] = {
            "type": "step",
            "step": step,
            "phase": phase,
            "policy_loss": policy_loss,
            "mean_reward": mean_reward,
            "mean_token_length": mean_token_length,
            "seed": self.seed,
        }
        if probe_precision is not None:
            entry["probe_precision"] = probe_precision
        self._step_entries.append(entry)
        self._write(entry)

    def log_eval(
        self,
        step: int,
        pass_at_1: float,
        mean_tokens_per_correct: float,
        token_reduction_rate: float,
        training_overhead_pct: float,
        early_exit_mean_step: float | None = None,
        early_exit_fraction: float | None = None,
        max_token_fraction: float | None = None,
    ) -> None:
        """Log evaluation metrics."""
        entry: dict[str, Any] = {
            "type": "eval",
            "step": step,
            "pass_at_1": pass_at_1,
            "mean_tokens_per_correct": mean_tokens_per_correct,
            "token_reduction_rate": token_reduction_rate,
            "training_overhead_pct": training_overhead_pct,
            "seed": self.seed,
        }
        if early_exit_mean_step is not None:
            entry["early_exit_mean_step"] = early_exit_mean_step
        if early_exit_fraction is not None:
            entry["early_exit_fraction"] = early_exit_fraction
        if max_token_fraction is not None:
            entry["max_token_fraction"] = max_token_fraction
        self._eval_entries.append(entry)
        self._write(entry)

    def log_summary(self) -> None:
        """Emit a final summary report at training end."""
        # Aggregate step metrics
        steps = [e["step"] for e in self._step_entries]
        losses = [e["policy_loss"] for e in self._step_entries]
        rewards = [e["mean_reward"] for e in self._step_entries]
        token_lengths = [e["mean_token_length"] for e in self._step_entries]
        probe_precisions = [
            e["probe_precision"]
            for e in self._step_entries
            if "probe_precision" in e
        ]

        # Aggregate eval metrics
        pass_at_1_vals = [e["pass_at_1"] for e in self._eval_entries]
        token_reduction_vals = [e["token_reduction_rate"] for e in self._eval_entries]
        overhead_vals = [e["training_overhead_pct"] for e in self._eval_entries]

        def _mean(vals: list[float]) -> float | None:
            return sum(vals) / len(vals) if vals else None

        summary: dict[str, Any] = {
            "type": "summary",
            "seed": self.seed,
            "total_steps": len(self._step_entries),
            "total_evals": len(self._eval_entries),
            "final_step": steps[-1] if steps else None,
            "mean_policy_loss": _mean(losses),
            "mean_reward": _mean(rewards),
            "mean_token_length": _mean(token_lengths),
            "mean_probe_precision": _mean(probe_precisions),
            "final_pass_at_1": pass_at_1_vals[-1] if pass_at_1_vals else None,
            "mean_token_reduction_rate": _mean(token_reduction_vals),
            "mean_training_overhead_pct": _mean(overhead_vals),
        }

        # Human-readable stdout summary
        print("=" * 60)
        print("S-GRPO++ Training Summary")
        print("=" * 60)
        print(f"  Seed                    : {self.seed}")
        print(f"  Total steps             : {summary['total_steps']}")
        print(f"  Final step              : {summary['final_step']}")
        if summary["mean_policy_loss"] is not None:
            print(f"  Mean policy loss        : {summary['mean_policy_loss']:.4f}")
        if summary["mean_reward"] is not None:
            print(f"  Mean reward             : {summary['mean_reward']:.4f}")
        if summary["mean_token_length"] is not None:
            print(f"  Mean token length       : {summary['mean_token_length']:.1f}")
        if summary["mean_probe_precision"] is not None:
            print(f"  Mean probe precision    : {summary['mean_probe_precision']:.4f}")
        if summary["final_pass_at_1"] is not None:
            print(f"  Final pass@1            : {summary['final_pass_at_1']:.4f}")
        if summary["mean_token_reduction_rate"] is not None:
            print(f"  Mean token reduction    : {summary['mean_token_reduction_rate']:.4f}")
        if summary["mean_training_overhead_pct"] is not None:
            print(f"  Mean training overhead  : {summary['mean_training_overhead_pct']:.2f}%")
        print("=" * 60)

        self._write(summary)
