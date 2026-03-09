"""
Part B  —  Self-Supervised Training Loop
=========================================

Corruption strategy (applied fresh each epoch)
-----------------------------------------------
1. **Modality-level masking** — for each modality, randomly select
   ``modality_mask_rate`` fraction of *observed* nodes and zero-out the
   entire modality block for those nodes.
2. **Feature-level masking** — for remaining observed entries, randomly
   zero-out ``feature_mask_rate`` of individual feature dimensions.
3. (Optional) additive Gaussian noise on surviving entries.

The model sees corrupted features and must reconstruct the *original*
values at corrupted positions.  The loss is Huber (default) or MSE,
computed only over positions that were (a) originally observed **and**
(b) corrupted in this epoch.

Training uses full-batch gradient descent (all nodes per step) with
Adam and early stopping on reconstruction loss.

Outputs
-------
* ``best_model.pt``  — encoder + decoder state dicts, config, loss curve.
* ``embeddings.pt``  — (N, d) embeddings from the best encoder using
  *uncorrupted, observed* features.
"""

from __future__ import annotations

import copy
import os
import sys
import time
from typing import Optional

import numpy as np
import torch
import torch.optim as optim
import yaml

# Allow imports from project root when run as a script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.generate import generate, load_dataset
from model.encoder import SpatialGNNEncoder
from model.decoder import MultiModalDecoder, reconstruction_loss


# ------------------------------------------------------------------
# Corruption
# ------------------------------------------------------------------

def _apply_corruption(
    features: torch.Tensor,
    modality_masks: torch.Tensor,
    modality_dims: list[int],
    feat_rate: float,
    mod_rate: float,
    noise_std: float,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (corrupted_features, updated_mod_masks, corruption_mask).

    ``corruption_mask`` is (N, D) with 1 wherever a value was zeroed and
    should be reconstructed.
    """
    N, D = features.shape
    corrupted = features.clone()
    corr_mod = modality_masks.clone()
    corr_feat = torch.zeros(N, D)

    col = 0
    for m, dim in enumerate(modality_dims):
        obs = (modality_masks[:, m] == 1.0).nonzero(as_tuple=True)[0]
        n_obs = len(obs)
        if n_obs == 0:
            col += dim
            continue

        # -- whole-modality masking for a subset of observed nodes --
        n_mask = max(1, int(n_obs * mod_rate))
        perm = obs[torch.randperm(n_obs, generator=rng)[:n_mask]]
        corrupted[perm, col : col + dim] = 0.0
        corr_mod[perm, m] = 0.0
        corr_feat[perm, col : col + dim] = 1.0

        # -- feature-level masking on remaining observed nodes --
        still_obs = (corr_mod[:, m] == 1.0) & (modality_masks[:, m] == 1.0)
        for node in still_obs.nonzero(as_tuple=True)[0]:
            n_dim_mask = max(0, int(dim * feat_rate))
            if n_dim_mask == 0:
                continue
            dims = torch.randperm(dim, generator=rng)[:n_dim_mask]
            for d in dims:
                c = col + d.item()
                corrupted[node, c] = 0.0
                corr_feat[node, c] = 1.0

        col += dim

    # Optional additive noise on surviving observed entries
    if noise_std > 0:
        noise = torch.randn_like(corrupted) * noise_std
        surviving = (corr_feat == 0).float()
        # Build full observation mask
        full_obs = torch.zeros(N, D)
        c = 0
        for m, dim in enumerate(modality_dims):
            full_obs[:, c : c + dim] = modality_masks[:, m : m + 1]
            c += dim
        corrupted = corrupted + noise * surviving * full_obs

    return corrupted, corr_mod, corr_feat


# ------------------------------------------------------------------
# Training entry point
# ------------------------------------------------------------------

def train(config_path: str, seed_override: Optional[int] = None):
    """Train the SSL model end-to-end and save checkpoint + embeddings."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    seed = seed_override if seed_override is not None else cfg["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- data ----
    data_dir = cfg["data"]["out_dir"]
    if not os.path.exists(os.path.join(data_dir, "dataset.pt")):
        print("Dataset not found -- generating...")
        generate(seed=seed, config=cfg["data"], out_dir=data_dir)

    ds = load_dataset(data_dir)
    features     = ds["features"].to(device)
    mod_masks    = ds["modality_masks"].to(device)
    edge_index   = ds["edge_index"].to(device)
    mod_dims     = ds["modality_dims"]
    mod_names    = ds["modality_names"]
    N, D = features.shape
    print(f"Dataset: N={N}  D={D}  E={edge_index.shape[1]}  modalities={mod_names}")

    # ---- model ----
    mc = cfg["model"]
    encoder = SpatialGNNEncoder(
        modality_dims=mod_dims,
        hidden_dim=mc["encoder"]["hidden_dim"],
        embedding_dim=mc["encoder"]["embedding_dim"],
        num_layers=mc["encoder"]["num_layers"],
        dropout=mc["encoder"]["dropout"],
        gnn_type=mc["encoder"]["type"],
    ).to(device)

    decoder = MultiModalDecoder(
        embedding_dim=mc["encoder"]["embedding_dim"],
        modality_dims=mod_dims,
        hidden_dim=mc["decoder"]["hidden_dim"],
        num_layers=mc["decoder"]["num_layers"],
    ).to(device)

    # ---- optimiser ----
    tc = cfg["training"]
    opt = optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=tc["lr"], weight_decay=tc["weight_decay"],
    )

    cc = mc["corruption"]
    rng = torch.Generator(device="cpu").manual_seed(seed)

    ckpt_dir = tc["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)

    best_loss, best_state, patience_ctr = float("inf"), None, 0
    history: list[float] = []

    print(f"\nTraining for up to {tc['epochs']} epochs  (patience={tc['patience']})")
    t0 = time.time()

    for epoch in range(1, tc["epochs"] + 1):
        encoder.train(); decoder.train()

        # Corrupt on CPU, transfer once
        c_feat, c_mod, c_mask = _apply_corruption(
            features.cpu(), mod_masks.cpu(), mod_dims,
            cc["feature_mask_rate"], cc["modality_mask_rate"],
            cc["noise_std"], rng,
        )
        c_feat = c_feat.to(device)
        c_mod  = c_mod.to(device)
        c_mask = c_mask.to(device)

        z = encoder(c_feat, edge_index, c_mod)
        recons = decoder(z)

        loss = reconstruction_loss(
            recons, features, mod_dims, mod_masks,
            corruption_masks=c_mask,
            loss_type=tc["loss"], huber_delta=tc["huber_delta"],
        )

        opt.zero_grad()
        loss.backward()
        opt.step()

        lv = loss.item()
        history.append(lv)

        if not np.isfinite(lv):
            print(f"  !! NaN/Inf loss at epoch {epoch} -- aborting.")
            break

        if lv < best_loss:
            best_loss = lv
            best_state = {
                "encoder": copy.deepcopy(encoder.state_dict()),
                "decoder": copy.deepcopy(decoder.state_dict()),
                "epoch": epoch,
                "loss": lv,
            }
            patience_ctr = 0
        else:
            patience_ctr += 1

        if epoch % tc["log_every"] == 0:
            print(f"  epoch {epoch:4d}/{tc['epochs']}  "
                  f"loss={lv:.6f}  best={best_loss:.6f}  "
                  f"pat={patience_ctr}/{tc['patience']}  "
                  f"t={time.time()-t0:.0f}s")

        if patience_ctr >= tc["patience"]:
            print(f"  Early stopping at epoch {epoch}.")
            break

    # ---- save checkpoint ----
    if best_state is None:
        print("No valid checkpoint -- training may have failed.")
        return None, None, None, history

    ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
    torch.save({
        "encoder_state_dict": best_state["encoder"],
        "decoder_state_dict": best_state["decoder"],
        "epoch": best_state["epoch"],
        "loss": best_state["loss"],
        "config": cfg,
        "modality_dims": mod_dims,
        "modality_names": mod_names,
        "embedding_dim": mc["encoder"]["embedding_dim"],
        "loss_history": history,
    }, ckpt_path)
    print(f"\nCheckpoint -> {ckpt_path}  (epoch {best_state['epoch']}, loss {best_state['loss']:.6f})")

    # ---- extract embeddings with uncorrupted features ----
    encoder.load_state_dict(best_state["encoder"])
    encoder.eval()
    with torch.no_grad():
        z = encoder(features, edge_index, mod_masks)

    emb_path = os.path.join(ckpt_dir, "embeddings.pt")
    torch.save({
        "embeddings": z.cpu(),
        "region_ids": ds["region_ids"],
        "embedding_dim": mc["encoder"]["embedding_dim"],
    }, emb_path)
    print(f"Embeddings -> {emb_path}  shape={tuple(z.shape)}")

    return encoder, decoder, z.cpu(), history


# ------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    pa = argparse.ArgumentParser(description="Train self-supervised GNN")
    pa.add_argument("--config", default="config/default.yaml")
    pa.add_argument("--seed", type=int, default=None)
    args = pa.parse_args()
    train(args.config, args.seed)
