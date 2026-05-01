"""Tests for CheckpointManager (tasks 6.1, 6.2, 6.3)."""

import os
import tempfile

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from simple_GRPO.s_grpo_plus_plus.checkpointing import (
    CHECKPOINT_VERSION,
    REQUIRED_FIELDS,
    CheckpointError,
    CheckpointManager,
    CheckpointVersionError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _minimal_state() -> dict:
    """Return a minimal valid checkpoint state (no version field — manager adds it)."""
    return {
        "step": 0,
        "phase": "warm_up",
        "positive_sample_count": 0,
        "warmup_done": False,
        "policy_state_dict": {"weight": torch.tensor([1.0, 2.0])},
        "probe_state_dict": {"bias": torch.tensor([0.5])},
        "tau": 0.0,
        "optimizer_state_dict": {"state": {}, "param_groups": []},
    }


# ---------------------------------------------------------------------------
# Unit tests — error handling (task 6.3)
# ---------------------------------------------------------------------------

class TestCheckpointManagerErrors:
    def test_load_missing_file_raises_checkpoint_error(self, tmp_path):
        mgr = CheckpointManager()
        with pytest.raises(CheckpointError):
            mgr.load(str(tmp_path / "nonexistent.pt"))

    def test_load_missing_required_field_raises_checkpoint_error(self, tmp_path):
        path = str(tmp_path / "ckpt.pt")
        # Save a state that is missing 'step'
        state = _minimal_state()
        state["version"] = CHECKPOINT_VERSION
        del state["step"]
        torch.save(state, path)

        mgr = CheckpointManager()
        with pytest.raises(CheckpointError):
            mgr.load(path)

    def test_load_wrong_version_raises_checkpoint_version_error(self, tmp_path):
        path = str(tmp_path / "ckpt.pt")
        state = _minimal_state()
        state["version"] = CHECKPOINT_VERSION + 99  # incompatible version
        torch.save(state, path)

        mgr = CheckpointManager()
        with pytest.raises(CheckpointVersionError):
            mgr.load(path)

    def test_load_missing_version_field_raises_checkpoint_version_error(self, tmp_path):
        path = str(tmp_path / "ckpt.pt")
        state = _minimal_state()
        # Deliberately omit version
        torch.save(state, path)

        mgr = CheckpointManager()
        with pytest.raises(CheckpointVersionError):
            mgr.load(path)

    def test_save_adds_version_field(self, tmp_path):
        path = str(tmp_path / "ckpt.pt")
        mgr = CheckpointManager()
        mgr.save(path, _minimal_state())
        raw = torch.load(path, map_location="cpu")
        assert raw["version"] == CHECKPOINT_VERSION

    def test_save_and_load_roundtrip_scalars(self, tmp_path):
        path = str(tmp_path / "ckpt.pt")
        mgr = CheckpointManager()
        state = _minimal_state()
        mgr.save(path, state)
        loaded = mgr.load(path)
        assert loaded["step"] == state["step"]
        assert loaded["phase"] == state["phase"]
        assert loaded["tau"] == state["tau"]
        assert loaded["warmup_done"] == state["warmup_done"]

    def test_save_and_load_roundtrip_tensors(self, tmp_path):
        path = str(tmp_path / "ckpt.pt")
        mgr = CheckpointManager()
        state = _minimal_state()
        mgr.save(path, state)
        loaded = mgr.load(path)
        assert torch.equal(
            loaded["policy_state_dict"]["weight"],
            state["policy_state_dict"]["weight"],
        )

    def test_save_with_tokenizer(self, tmp_path):
        """Tokenizer.save_pretrained() should be called with the correct directory."""
        path = str(tmp_path / "ckpt.pt")

        class FakeTokenizer:
            def __init__(self):
                self.saved_to = None

            def save_pretrained(self, directory):
                self.saved_to = directory

        tok = FakeTokenizer()
        mgr = CheckpointManager()
        mgr.save(path, _minimal_state(), tokenizer=tok)
        assert tok.saved_to == f"{path}_tokenizer"

    def test_save_without_tokenizer_does_not_create_tokenizer_dir(self, tmp_path):
        path = str(tmp_path / "ckpt.pt")
        mgr = CheckpointManager()
        mgr.save(path, _minimal_state())
        assert not os.path.exists(f"{path}_tokenizer")


# ---------------------------------------------------------------------------
# Property test — round-trip consistency (task 6.2)
# **Property 3: Checkpoint Round-Trip Consistency**
# **Validates: Requirements 12.2**
# ---------------------------------------------------------------------------

# Strategy: generate scalar checkpoint fields with arbitrary values
_scalar_strategy = st.one_of(
    st.integers(min_value=0, max_value=10_000),
    st.floats(allow_nan=False, allow_infinity=False),
    st.booleans(),
    st.text(max_size=20),
)

_state_strategy = st.fixed_dictionaries(
    {
        "step": st.integers(min_value=0, max_value=100_000),
        "phase": st.sampled_from(["warm_up", "joint"]),
        "positive_sample_count": st.integers(min_value=0, max_value=10_000),
        "warmup_done": st.booleans(),
        "tau": st.floats(min_value=-10.0, max_value=10.0, allow_nan=False),
        "optimizer_state_dict": st.just({"state": {}, "param_groups": []}),
        # Use fixed small tensors to keep tests fast
        "policy_state_dict": st.just({"w": torch.tensor([1.0, 2.0, 3.0])}),
        "probe_state_dict": st.just({"b": torch.tensor([0.1])}),
    }
)


@given(state=_state_strategy)
@settings(max_examples=50)
def test_checkpoint_roundtrip_property(state, tmp_path_factory):
    """Property 3: load(save(state)) == state for all valid checkpoint states."""
    tmp_path = tmp_path_factory.mktemp("ckpt")
    path = str(tmp_path / "ckpt.pt")
    mgr = CheckpointManager()
    mgr.save(path, state)
    loaded = mgr.load(path)

    # Scalar fields must be equal
    for key in ("step", "phase", "positive_sample_count", "warmup_done", "tau"):
        assert loaded[key] == state[key], f"Mismatch on field {key!r}"

    # Tensor fields must be equal
    for key in ("policy_state_dict", "probe_state_dict"):
        for tensor_key, tensor_val in state[key].items():
            assert torch.equal(loaded[key][tensor_key], tensor_val), (
                f"Tensor mismatch on {key}[{tensor_key!r}]"
            )
