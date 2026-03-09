"""
Extract Embeddings
==================
Load a trained encoder checkpoint, run a forward pass with uncorrupted
observed features, and save per-region embeddings.

Usage:
    python scripts/extract_embeddings.py --config config/default.yaml
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.generate import load_dataset
from model.encoder import SpatialGNNEncoder


def extract(config_path: str, checkpoint: str | None = None,
            output: str | None = None) -> torch.Tensor:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    ckpt_dir = cfg["training"]["checkpoint_dir"]
    checkpoint = checkpoint or os.path.join(ckpt_dir, "best_model.pt")
    output = output or os.path.join(ckpt_dir, "embeddings.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)

    ds = load_dataset(cfg["data"]["out_dir"])
    mc = cfg["model"]

    encoder = SpatialGNNEncoder(
        modality_dims=ckpt["modality_dims"],
        hidden_dim=mc["encoder"]["hidden_dim"],
        embedding_dim=mc["encoder"]["embedding_dim"],
        num_layers=mc["encoder"]["num_layers"],
        dropout=mc["encoder"]["dropout"],
        gnn_type=mc["encoder"]["type"],
    ).to(device)
    encoder.load_state_dict(ckpt["encoder_state_dict"])
    encoder.eval()

    with torch.no_grad():
        z = encoder(
            ds["features"].to(device),
            ds["edge_index"].to(device),
            ds["modality_masks"].to(device),
        )

    torch.save({
        "embeddings": z.cpu(),
        "region_ids": ds["region_ids"],
        "embedding_dim": mc["encoder"]["embedding_dim"],
    }, output)
    print(f"Embeddings saved -> {output}  shape={tuple(z.shape)}")
    return z.cpu()


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--config", default="config/default.yaml")
    pa.add_argument("--checkpoint", default=None)
    pa.add_argument("--output", default=None)
    args = pa.parse_args()
    extract(config_path=args.config, checkpoint=args.checkpoint,
            output=args.output)
