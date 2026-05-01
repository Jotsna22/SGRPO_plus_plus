"""Unit tests for MetricsLogger."""

from __future__ import annotations

import json
import os
import tempfile

import pytest

from simple_GRPO.s_grpo_plus_plus.metrics import MetricsLogger


@pytest.fixture
def tmp_log(tmp_path):
    return str(tmp_path / "test_metrics.jsonl")


# ---------------------------------------------------------------------------
# log_step writes to JSONL file
# ---------------------------------------------------------------------------

def test_log_step_writes_jsonl(tmp_log):
    logger = MetricsLogger(log_file=tmp_log, seed=42)
    logger.log_step(step=1, phase="warm_up", policy_loss=0.5, mean_reward=0.3,
                    mean_token_length=128.0)

    assert os.path.exists(tmp_log)
    with open(tmp_log) as f:
        lines = f.readlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["type"] == "step"
    assert entry["step"] == 1
    assert entry["phase"] == "warm_up"
    assert entry["policy_loss"] == pytest.approx(0.5)
    assert entry["mean_reward"] == pytest.approx(0.3)
    assert entry["mean_token_length"] == pytest.approx(128.0)
    assert entry["seed"] == 42
    assert "probe_precision" not in entry


def test_log_step_with_probe_precision(tmp_log):
    logger = MetricsLogger(log_file=tmp_log, seed=7)
    logger.log_step(step=5, phase="joint", policy_loss=0.2, mean_reward=0.8,
                    mean_token_length=256.0, probe_precision=0.75)

    with open(tmp_log) as f:
        entry = json.loads(f.readline())
    assert entry["probe_precision"] == pytest.approx(0.75)


def test_log_step_appends_multiple_lines(tmp_log):
    logger = MetricsLogger(log_file=tmp_log, seed=42)
    for i in range(3):
        logger.log_step(step=i, phase="joint", policy_loss=float(i),
                        mean_reward=0.0, mean_token_length=100.0)

    with open(tmp_log) as f:
        lines = f.readlines()
    assert len(lines) == 3
    for i, line in enumerate(lines):
        assert json.loads(line)["step"] == i


# ---------------------------------------------------------------------------
# log_step prints to stdout
# ---------------------------------------------------------------------------

def test_log_step_prints_to_stdout(tmp_log, capsys):
    logger = MetricsLogger(log_file=tmp_log, seed=42)
    logger.log_step(step=10, phase="warm_up", policy_loss=0.1, mean_reward=0.9,
                    mean_token_length=64.0)

    captured = capsys.readouterr()
    assert captured.out.strip() != ""
    entry = json.loads(captured.out.strip())
    assert entry["type"] == "step"
    assert entry["step"] == 10


# ---------------------------------------------------------------------------
# log_eval writes to JSONL file
# ---------------------------------------------------------------------------

def test_log_eval_writes_jsonl(tmp_log):
    logger = MetricsLogger(log_file=tmp_log, seed=123)
    logger.log_eval(step=200, pass_at_1=0.65, mean_tokens_per_correct=512.0,
                    token_reduction_rate=0.42, training_overhead_pct=3.5,
                    early_exit_mean_step=150.0, early_exit_fraction=0.7,
                    max_token_fraction=0.1)

    with open(tmp_log) as f:
        entry = json.loads(f.readline())
    assert entry["type"] == "eval"
    assert entry["pass_at_1"] == pytest.approx(0.65)
    assert entry["token_reduction_rate"] == pytest.approx(0.42)
    assert entry["early_exit_mean_step"] == pytest.approx(150.0)
    assert entry["early_exit_fraction"] == pytest.approx(0.7)
    assert entry["max_token_fraction"] == pytest.approx(0.1)


def test_log_eval_optional_fields_absent(tmp_log):
    logger = MetricsLogger(log_file=tmp_log, seed=42)
    logger.log_eval(step=100, pass_at_1=0.5, mean_tokens_per_correct=400.0,
                    token_reduction_rate=0.3, training_overhead_pct=2.0)

    with open(tmp_log) as f:
        entry = json.loads(f.readline())
    assert "early_exit_mean_step" not in entry
    assert "early_exit_fraction" not in entry
    assert "max_token_fraction" not in entry


# ---------------------------------------------------------------------------
# log_summary runs without error and writes summary entry
# ---------------------------------------------------------------------------

def test_log_summary_runs_without_error(tmp_log):
    logger = MetricsLogger(log_file=tmp_log, seed=42)
    logger.log_step(step=1, phase="joint", policy_loss=0.4, mean_reward=0.6,
                    mean_token_length=200.0)
    logger.log_eval(step=1, pass_at_1=0.7, mean_tokens_per_correct=300.0,
                    token_reduction_rate=0.45, training_overhead_pct=2.5)
    # Should not raise
    logger.log_summary()


def test_log_summary_writes_summary_entry(tmp_log):
    logger = MetricsLogger(log_file=tmp_log, seed=42)
    logger.log_step(step=1, phase="joint", policy_loss=0.4, mean_reward=0.6,
                    mean_token_length=200.0)
    logger.log_summary()

    with open(tmp_log) as f:
        lines = f.readlines()
    # Last line should be the summary
    summary = json.loads(lines[-1])
    assert summary["type"] == "summary"
    assert summary["seed"] == 42
    assert summary["total_steps"] == 1


def test_log_summary_empty_logger(tmp_log):
    """log_summary on a fresh logger with no entries should not raise."""
    logger = MetricsLogger(log_file=tmp_log, seed=7)
    logger.log_summary()  # no entries — should be fine

    with open(tmp_log) as f:
        entry = json.loads(f.readline())
    assert entry["type"] == "summary"
    assert entry["total_steps"] == 0


def test_log_summary_prints_to_stdout(tmp_log, capsys):
    logger = MetricsLogger(log_file=tmp_log, seed=42)
    logger.log_summary()

    captured = capsys.readouterr()
    assert "S-GRPO++ Training Summary" in captured.out
