"""CheckpointManager for S-GRPO++ training state persistence."""

import os
import torch

CHECKPOINT_VERSION = 1

REQUIRED_FIELDS = {
    "version",
    "step",
    "phase",
    "positive_sample_count",
    "warmup_done",
    "policy_state_dict",
    "probe_state_dict",
    "tau",
    "optimizer_state_dict",
}


class CheckpointError(Exception):
    """Raised when a checkpoint file is missing or contains incomplete fields."""


class CheckpointVersionError(CheckpointError):
    """Raised when a checkpoint version is incompatible with the current version."""


class CheckpointManager:
    """Saves and loads training checkpoints using torch.save / torch.load."""

    def save(self, path: str, state: dict, tokenizer=None) -> None:
        """Serialize state to *path* using torch.save.

        Adds ``version=CHECKPOINT_VERSION`` to the saved dict.
        If *tokenizer* is provided, saves it to ``{path}_tokenizer/`` using
        ``tokenizer.save_pretrained()``.
        """
        payload = dict(state)
        payload["version"] = CHECKPOINT_VERSION
        torch.save(payload, path)

        if tokenizer is not None:
            tokenizer_dir = f"{path}_tokenizer"
            tokenizer.save_pretrained(tokenizer_dir)

    def load(self, path: str) -> dict:
        """Deserialize checkpoint from *path*.

        Raises:
            CheckpointError: if the file does not exist or required fields are missing.
            CheckpointVersionError: if the stored version does not match CHECKPOINT_VERSION.
        """
        if not os.path.exists(path):
            raise CheckpointError(f"Checkpoint file not found: {path!r}")

        try:
            state = torch.load(path, map_location="cpu")
        except Exception as exc:
            raise CheckpointError(f"Failed to load checkpoint {path!r}: {exc}") from exc

        # Version check first so we give the most specific error
        if "version" not in state:
            raise CheckpointVersionError(
                f"Checkpoint {path!r} is missing the 'version' field."
            )
        if state["version"] != CHECKPOINT_VERSION:
            raise CheckpointVersionError(
                f"Checkpoint version {state['version']} is incompatible with "
                f"current version {CHECKPOINT_VERSION}."
            )

        missing = REQUIRED_FIELDS - set(state.keys())
        if missing:
            raise CheckpointError(
                f"Checkpoint {path!r} is missing required fields: {sorted(missing)}"
            )

        return state
