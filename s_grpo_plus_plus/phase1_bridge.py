"""Phase 1 bridge: run simple_grpo_v1 training and transfer weights to Phase 2."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from s_grpo_plus_plus.config import SGRPOConfig

logger = logging.getLogger(__name__)


def run_phase1(config: "SGRPOConfig") -> str:
    """Run Phase 1 training using simple_grpo_v1/grpo_ref_split.py.

    Invokes ``simple_grpo_v1/grpo_ref_split.py`` as a subprocess for
    ``config.phase1_steps`` steps and returns the path to the saved checkpoint.

    Args:
        config: The S-GRPO++ configuration object.

    Returns:
        Path to the saved Phase 1 checkpoint directory/file.

    Raises:
        FileNotFoundError: If ``simple_grpo_v1/grpo_ref_split.py`` does not exist.
        RuntimeError: If the Phase 1 subprocess exits with a non-zero return code.
    """
    script_path = os.path.join("simple_grpo_v1", "grpo_ref_split.py")
    if not os.path.isfile(script_path):
        raise FileNotFoundError(
            f"Phase 1 training script not found at '{script_path}'. "
            "Ensure the simple_grpo_v1 directory is present in the working directory."
        )

    checkpoint_path = f"phase1_checkpoint_step_{config.phase1_steps}.pt"

    cmd = [
        sys.executable,
        script_path,
        "--steps", str(config.phase1_steps),
        "--checkpoint_path", checkpoint_path,
    ]

    logger.info(
        "Starting Phase 1 training for %d steps using %s",
        config.phase1_steps,
        script_path,
    )

    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        raise RuntimeError(
            f"Phase 1 training script '{script_path}' failed with return code "
            f"{result.returncode}. Check the subprocess output for details."
        )

    logger.info(
        "Phase 1 complete at step %d, transitioning to Phase 2",
        config.phase1_steps,
    )

    return checkpoint_path


def transfer_weights(phase1_checkpoint_path: str, trainer) -> None:
    """Load Phase 1 model weights into the Phase 2 trainer.

    Transfers the policy model weights from a Phase 1 checkpoint into the
    Phase 2 ``SGRPOTrainer`` without restarting from the base model.

    Args:
        phase1_checkpoint_path: Path to the Phase 1 checkpoint file saved by
            ``run_phase1()``.
        trainer: The Phase 2 trainer instance. Expected to have a ``model``
            attribute (the policy model).

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
        KeyError: If the checkpoint does not contain a recognisable state dict.
    """
    import torch

    if not os.path.isfile(phase1_checkpoint_path):
        raise FileNotFoundError(
            f"Phase 1 checkpoint not found at '{phase1_checkpoint_path}'."
        )

    logger.info("Loading Phase 1 checkpoint from '%s'", phase1_checkpoint_path)

    checkpoint = torch.load(phase1_checkpoint_path, map_location="cpu")

    # Support both raw state dicts and wrapped checkpoint dicts.
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and any(
        isinstance(v, torch.Tensor) for v in checkpoint.values()
    ):
        state_dict = checkpoint
    else:
        raise KeyError(
            f"Cannot extract a model state dict from checkpoint at "
            f"'{phase1_checkpoint_path}'. Expected a dict of tensors or a dict "
            "with a 'state_dict' key."
        )

    missing, unexpected = trainer.model.load_state_dict(state_dict, strict=False)

    if missing:
        logger.warning(
            "transfer_weights: %d missing keys when loading Phase 1 weights: %s",
            len(missing),
            missing[:10],
        )
    if unexpected:
        logger.warning(
            "transfer_weights: %d unexpected keys in Phase 1 checkpoint: %s",
            len(unexpected),
            unexpected[:10],
        )

    logger.info(
        "Phase 1 weights transferred successfully to Phase 2 trainer "
        "(missing=%d, unexpected=%d)",
        len(missing),
        len(unexpected),
    )
