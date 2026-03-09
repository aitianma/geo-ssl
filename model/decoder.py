"""
Modality-Specific Decoders  &  Masked Reconstruction Loss
==========================================================

Each modality gets its own small MLP decoder that reads the corresponding
*segment* of the region embedding and reconstructs the original feature
values for that modality.  This forces each embedding segment to carry
modality-specific information and prevents the model from collapsing
everything into an undifferentiated latent space.

The reconstruction loss is computed **only** over entries that are:
  (a) originally observed (not structurally missing), **and**
  (b) were corrupted during training (the self-supervised signal).

This avoids leakage from missingness and ensures the gradient comes only
from genuinely masked features.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ModalityDecoder(nn.Module):
    """MLP that reconstructs one modality from its embedding segment."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 num_layers: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(num_layers - 1):
            layers += [nn.Linear(d, hidden_dim), nn.ReLU()]
            d = hidden_dim
        layers.append(nn.Linear(d, out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, z_seg: torch.Tensor) -> torch.Tensor:
        return self.mlp(z_seg)


class MultiModalDecoder(nn.Module):
    """One :class:`ModalityDecoder` per modality, selected by embedding segment."""

    def __init__(self, embedding_dim: int, modality_dims: list[int],
                 hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.n_mod = len(modality_dims)
        self.embedding_dim = embedding_dim

        seg = embedding_dim // self.n_mod
        self.seg_sizes = [seg] * self.n_mod
        self.seg_sizes[-1] = embedding_dim - seg * (self.n_mod - 1)

        self.heads = nn.ModuleList([
            ModalityDecoder(self.seg_sizes[i], hidden_dim,
                            modality_dims[i], num_layers)
            for i in range(self.n_mod)
        ])

    def forward(self, z: torch.Tensor) -> list[torch.Tensor]:
        """Return list of (N, mod_dim) reconstructions."""
        out, col = [], 0
        for i, head in enumerate(self.heads):
            out.append(head(z[:, col : col + self.seg_sizes[i]]))
            col += self.seg_sizes[i]
        return out


# ------------------------------------------------------------------
# Loss
# ------------------------------------------------------------------

def reconstruction_loss(
    recons: list[torch.Tensor],
    targets: torch.Tensor,
    modality_dims: list[int],
    modality_masks: torch.Tensor,
    corruption_masks: torch.Tensor | None = None,
    loss_type: str = "huber",
    huber_delta: float = 1.0,
) -> torch.Tensor:
    """Masked reconstruction loss across modalities.

    Parameters
    ----------
    recons          : list of (N, dim_m) predicted features per modality.
    targets         : (N, D) ground-truth (uncorrupted) features.
    modality_dims   : per-modality feature dimensions.
    modality_masks  : (N, M) original observation masks (1 = observed).
    corruption_masks: (N, D) 1 = this entry was corrupted and should be
                      reconstructed.  ``None`` → reconstruct all observed.
    loss_type       : ``"mse"`` or ``"huber"``.
    huber_delta     : delta for Huber loss.

    Returns
    -------
    Scalar mean loss over valid elements.
    """
    fn = (nn.HuberLoss(reduction="none", delta=huber_delta)
          if loss_type == "huber" else nn.MSELoss(reduction="none"))

    total, count = torch.tensor(0.0, device=targets.device), 0.0
    col = 0
    for i, (rec, dim) in enumerate(zip(recons, modality_dims)):
        tgt = targets[:, col : col + dim]
        elem = fn(rec, tgt)                           # (N, dim)

        # Only observed modalities
        mask = modality_masks[:, i].unsqueeze(-1).expand_as(elem)

        # Only corrupted entries (the self-supervised signal)
        if corruption_masks is not None:
            mask = mask * corruption_masks[:, col : col + dim]

        total = total + (elem * mask).sum()
        count += mask.sum().item()
        col += dim

    return total / max(count, 1.0)
