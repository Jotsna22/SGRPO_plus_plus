"""Unit tests for s_grpo_plus_plus/phase1_bridge.py."""

from __future__ import annotations

import os
import sys
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from simple_GRPO.s_grpo_plus_plus.config import SGRPOConfig
from simple_GRPO.s_grpo_plus_plus.phase1_bridge import run_phase1, transfer_weights


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config(**kwargs) -> SGRPOConfig:
    defaults = dict(model_path="dummy", phase1_steps=100)
    defaults.update(kwargs)
    return SGRPOConfig(**defaults)


class _SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)


def _make_trainer(model: nn.Module | None = None):
    trainer = MagicMock()
    trainer.model = model or _SimpleModel()
    return trainer


# ---------------------------------------------------------------------------
# run_phase1 tests
# ---------------------------------------------------------------------------

class TestRunPhase1:
    def test_raises_file_not_found_when_script_missing(self, tmp_path, monkeypatch):
        """run_phase1 raises FileNotFoundError if grpo_ref_split.py is absent."""
        monkeypatch.chdir(tmp_path)
        config = _make_config()
        with pytest.raises(FileNotFoundError, match="simple_grpo_v1"):
            run_phase1(config)

    def test_raises_runtime_error_on_nonzero_exit(self, tmp_path, monkeypatch):
        """run_phase1 raises RuntimeError when the subprocess exits non-zero."""
        # Create a fake script that exits with code 1
        script_dir = tmp_path / "simple_grpo_v1"
        script_dir.mkdir()
        script = script_dir / "grpo_ref_split.py"
        script.write_text("import sys; sys.exit(1)\n")
        monkeypatch.chdir(tmp_path)

        config = _make_config(phase1_steps=10)
        with pytest.raises(RuntimeError, match="return code"):
            run_phase1(config)

    def test_returns_checkpoint_path_on_success(self, tmp_path, monkeypatch):
        """run_phase1 returns the expected checkpoint path string on success."""
        script_dir = tmp_path / "simple_grpo_v1"
        script_dir.mkdir()
        script = script_dir / "grpo_ref_split.py"
        # Script that exits cleanly (ignores unknown args)
        script.write_text("import sys; sys.exit(0)\n")
        monkeypatch.chdir(tmp_path)

        config = _make_config(phase1_steps=42)
        result = run_phase1(config)
        assert result == "phase1_checkpoint_step_42.pt"

    def test_checkpoint_path_reflects_phase1_steps(self, tmp_path, monkeypatch):
        """Checkpoint path embeds the configured phase1_steps value."""
        script_dir = tmp_path / "simple_grpo_v1"
        script_dir.mkdir()
        (script_dir / "grpo_ref_split.py").write_text("import sys; sys.exit(0)\n")
        monkeypatch.chdir(tmp_path)

        for steps in (1, 100, 500, 999):
            config = _make_config(phase1_steps=steps)
            path = run_phase1(config)
            assert str(steps) in path


# ---------------------------------------------------------------------------
# transfer_weights tests
# ---------------------------------------------------------------------------

class TestTransferWeights:
    def test_raises_file_not_found_for_missing_checkpoint(self, tmp_path):
        """transfer_weights raises FileNotFoundError for a non-existent path."""
        trainer = _make_trainer()
        with pytest.raises(FileNotFoundError, match="checkpoint"):
            transfer_weights(str(tmp_path / "nonexistent.pt"), trainer)

    def test_loads_raw_state_dict(self, tmp_path):
        """transfer_weights loads a raw state dict checkpoint correctly."""
        model = _SimpleModel()
        # Save a modified state dict
        state_dict = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
        ckpt_path = str(tmp_path / "ckpt.pt")
        torch.save(state_dict, ckpt_path)

        trainer = _make_trainer(model)
        transfer_weights(ckpt_path, trainer)

        # All weights should now be zero
        for param in model.parameters():
            assert torch.all(param == 0)

    def test_loads_wrapped_state_dict(self, tmp_path):
        """transfer_weights handles checkpoints with a 'state_dict' key."""
        model = _SimpleModel()
        state_dict = {k: torch.ones_like(v) for k, v in model.state_dict().items()}
        ckpt_path = str(tmp_path / "ckpt_wrapped.pt")
        torch.save({"state_dict": state_dict, "step": 100}, ckpt_path)

        trainer = _make_trainer(model)
        transfer_weights(ckpt_path, trainer)

        for param in model.parameters():
            assert torch.all(param == 1)

    def test_raises_key_error_for_unrecognised_checkpoint(self, tmp_path):
        """transfer_weights raises KeyError when checkpoint format is unrecognised."""
        ckpt_path = str(tmp_path / "bad.pt")
        torch.save({"foo": "bar", "baz": 42}, ckpt_path)

        trainer = _make_trainer()
        with pytest.raises(KeyError, match="state dict"):
            transfer_weights(ckpt_path, trainer)

    def test_strict_false_allows_partial_weights(self, tmp_path):
        """transfer_weights uses strict=False so partial checkpoints don't raise."""
        model = _SimpleModel()
        # Only save part of the state dict
        partial = {"linear.weight": torch.zeros(4, 4)}
        ckpt_path = str(tmp_path / "partial.pt")
        torch.save(partial, ckpt_path)

        trainer = _make_trainer(model)
        # Should not raise even though 'linear.bias' is missing
        transfer_weights(ckpt_path, trainer)
        assert torch.all(model.linear.weight == 0)
