"""ConfidenceProbe: 2-layer MLP for early-exit readiness prediction in S-GRPO++."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class ConfidenceProbe(nn.Module):
    """Predicts early-exit readiness at each decoding step.

    The probe accepts three inputs at step ``t``:
    - ``h_norm``: normalized token entropy ``H_t / H_max`` (scalar)
    - ``p_ind``: answer-inducer probability ``p([IND] | q, o<t)`` (scalar)
    - ``hidden``: LLM hidden state at step ``t`` (vector of length ``hidden_size``)

    These are concatenated into a vector of shape ``(hidden_size + 2,)`` and
    passed through a 2-layer MLP to produce a scalar confidence score ``C_t``.

    The base score is computed as::

        C_t = alpha * (1 - h_norm) + (1 - alpha) * p_ind

    The MLP refines this base score using the hidden state context.

    Args:
        hidden_size: Dimensionality of the LLM hidden state.
        alpha: Weighting coefficient balancing entropy and answer-inducer
            probability in the base score. Default ``0.5``.
        tau_init: Initial value of the learnable exit-threshold parameter
            ``tau``. The exit threshold is ``sigmoid(tau)``. Default ``0.0``.
    """

    def __init__(
        self,
        hidden_size: int,
        alpha: float = 0.5,
        tau_init: float = 0.0,
    ) -> None:
        super().__init__()

        self.alpha = alpha
        self.tau = nn.Parameter(torch.tensor(tau_init))

        input_dim = hidden_size + 2
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, h_norm: Tensor, p_ind: Tensor, hidden: Tensor) -> Tensor:
        """Compute the confidence score ``C_t`` for the current decoding step.

        Args:
            h_norm: Normalized token entropy ``H_t / H_max``, shape ``()`` or
                ``(batch,)``.
            p_ind: Answer-inducer probability ``p([IND] | q, o<t)``, shape
                ``()`` or ``(batch,)``.
            hidden: LLM hidden state, shape ``(hidden_size,)`` or
                ``(batch, hidden_size)``.

        Returns:
            Scalar confidence score ``C_t`` in ``[0, 1]``, same batch shape as
            inputs.
        """
        # Compute base score: alpha*(1 - h_norm) + (1-alpha)*p_ind
        base_score = self.alpha * (1.0 - h_norm) + (1.0 - self.alpha) * p_ind

        # Ensure h_norm and p_ind have a trailing dimension for concatenation
        if h_norm.dim() == 0:
            # Unbatched: scalars → shape (1,) each
            h_norm_2d = h_norm.unsqueeze(0)
            p_ind_2d = p_ind.unsqueeze(0)
            hidden_2d = hidden  # shape (hidden_size,)
            x = torch.cat([h_norm_2d, p_ind_2d, hidden_2d], dim=0)  # (hidden_size+2,)
            mlp_out = self.mlp(x).squeeze(-1)  # scalar
        else:
            # Batched: shape (batch,) and (batch, hidden_size)
            h_norm_2d = h_norm.unsqueeze(-1)   # (batch, 1)
            p_ind_2d = p_ind.unsqueeze(-1)     # (batch, 1)
            x = torch.cat([h_norm_2d, p_ind_2d, hidden], dim=-1)  # (batch, hidden_size+2)
            mlp_out = self.mlp(x).squeeze(-1)  # (batch,)

        # Blend base score with MLP output (MLP refines the base score)
        c_t = base_score + mlp_out - 0.5  # centre MLP output around 0 adjustment
        # Clamp to [0, 1] to keep C_t a valid confidence value
        c_t = c_t.clamp(0.0, 1.0)
        return c_t

    def should_exit(self, c_t: Tensor) -> bool:
        """Return ``True`` when the confidence score exceeds the exit threshold.

        Args:
            c_t: Confidence score produced by :meth:`forward`.

        Returns:
            ``True`` if ``c_t > sigmoid(tau)``, ``False`` otherwise.
        """
        threshold = torch.sigmoid(self.tau)
        return bool((c_t > threshold).item())
