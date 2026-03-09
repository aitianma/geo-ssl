"""
Visualize dataset and predictions on a US map.

Coordinates are already (longitude, latitude) within the continental US
(generated via rejection sampling in generate.py).

Generates 5 high-resolution (300 DPI) figures in outputs/figures/:
  1. Ground-truth target maps
  2. Predictions vs ground truth (test set)
  3. Prediction error map
  4. Spatial graph + state clusters + missingness
  5. Training loss curve
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.generate import load_dataset

DPI = 300  # high resolution

# Continental US outline for visual reference
US_OUTLINE = np.array([
    [-124.7, 48.4], [-123.0, 46.2], [-124.2, 42.0], [-120.0, 39.0],
    [-117.1, 32.5], [-114.6, 32.7], [-111.0, 31.3], [-108.2, 31.8],
    [-106.6, 31.8], [-104.0, 30.0], [-103.0, 28.9], [-101.4, 29.8],
    [-99.5, 27.5],  [-97.1, 25.9],  [-97.1, 27.8],  [-94.0, 29.7],
    [-90.0, 29.0],  [-89.0, 29.0],  [-88.8, 30.4],  [-85.0, 30.0],
    [-84.9, 29.5],  [-82.0, 25.0],  [-80.0, 25.2],  [-80.5, 28.5],
    [-80.5, 32.0],  [-78.5, 33.9],  [-75.5, 35.5],  [-75.0, 38.0],
    [-74.0, 39.5],  [-73.7, 40.7],  [-72.0, 41.0],  [-71.0, 41.8],
    [-70.0, 42.0],  [-67.0, 44.8],  [-67.0, 47.3],  [-70.0, 46.0],
    [-75.0, 45.0],  [-79.0, 43.0],  [-83.0, 46.0],  [-84.5, 46.5],
    [-88.0, 48.0],  [-89.5, 48.0],  [-95.0, 49.0],  [-105.0, 49.0],
    [-117.0, 49.0], [-122.5, 48.5], [-124.7, 48.4],
])


def _draw_us(ax: plt.Axes):
    """Draw US outline and fill with light background."""
    ax.fill(US_OUTLINE[:, 0], US_OUTLINE[:, 1],
            facecolor="#f0f0f0", edgecolor="#999999", lw=1.0,
            zorder=0, alpha=0.6)


def _make_map(fig, pos, title_text):
    ax = fig.add_axes(pos)
    ax.set_xlim(-128, -64)
    ax.set_ylim(23, 51)
    ax.set_aspect(1.3)
    ax.set_xlabel("Longitude", fontsize=9)
    ax.set_ylabel("Latitude", fontsize=9)
    ax.set_title(title_text, fontsize=11, fontweight="bold", pad=8)
    ax.tick_params(labelsize=7)
    _draw_us(ax)
    return ax


def visualize(config_path: str = "config/default.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    ds = load_dataset(cfg["data"]["out_dir"])
    coords = ds["coords"].numpy()          # already (lon, lat)
    targets = ds["targets"].numpy()
    edge_index = ds["edge_index"].numpy()
    state_ids = ds["state_ids"].numpy()
    mod_masks = ds["modality_masks"].numpy()
    mod_names = ds["modality_names"]

    # Load embeddings and build predictions for test set
    emb_data = torch.load(
        os.path.join(cfg["training"]["checkpoint_dir"], "embeddings.pt"),
        weights_only=False,
    )
    Z = emb_data["embeddings"].numpy()

    seed = cfg["seed"]
    idx = np.arange(len(coords))
    tv, te = train_test_split(idx, test_size=0.2, random_state=seed,
                              stratify=state_ids)
    vf = 0.1 / 0.8
    tr, va = train_test_split(tv, test_size=vf, random_state=seed,
                              stratify=state_ids[tv])

    scaler = StandardScaler().fit(Z[tr])
    Ztr, Zva, Zte = scaler.transform(Z[tr]), scaler.transform(Z[va]), scaler.transform(Z[te])

    best_a, best_s = 1.0, -1e9
    for a in [0.01, 0.1, 1.0, 10.0, 100.0]:
        m = Ridge(alpha=a).fit(Ztr, targets[tr])
        s = m.score(Zva, targets[va])
        if s > best_s:
            best_a, best_s = a, s
    ridge = Ridge(alpha=best_a).fit(Ztr, targets[tr])
    preds_test = ridge.predict(Zte)

    fig_dir = "outputs/figures"
    os.makedirs(fig_dir, exist_ok=True)

    n_tgt = targets.shape[1]
    tlabels = ["Target 1 (Health Index)", "Target 2 (Env. Risk)"]

    # ------------------------------------------------------------------
    # Figure 1: Ground truth
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(15, 6))
    fig.suptitle("Ground-Truth Regression Targets", fontsize=14,
                 fontweight="bold", y=0.99)
    for t in range(n_tgt):
        ax = _make_map(fig, [0.04 + t * 0.48, 0.08, 0.43, 0.82], tlabels[t])
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=targets[:, t],
                        cmap="RdYlBu_r", s=22, edgecolors="k",
                        linewidths=0.3, zorder=2, alpha=0.9)
        cb = plt.colorbar(sc, ax=ax, shrink=0.72, pad=0.02)
        cb.ax.tick_params(labelsize=7)
    fig.savefig(os.path.join(fig_dir, "ground_truth.png"), dpi=DPI,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved ground_truth.png")

    # ------------------------------------------------------------------
    # Figure 2: Predictions vs Ground Truth
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(15, 11))
    fig.suptitle("Spatial Interpolation: Ground Truth vs. GNN-SSL + Ridge Predictions\n"
                 "(Test Set Regions Only)",
                 fontsize=13, fontweight="bold", y=0.99)
    for t in range(n_tgt):
        vmin = min(targets[te, t].min(), preds_test[:, t].min())
        vmax = max(targets[te, t].max(), preds_test[:, t].max())

        # Ground truth (test)
        ax = _make_map(fig, [0.04 + t * 0.48, 0.53, 0.43, 0.40],
                       f"{tlabels[t]} -- Ground Truth")
        ax.scatter(coords[tr, 0], coords[tr, 1], c="#dddddd", s=6,
                   zorder=1, alpha=0.35)
        sc = ax.scatter(coords[te, 0], coords[te, 1], c=targets[te, t],
                        cmap="RdYlBu_r", s=35, edgecolors="k",
                        linewidths=0.4, zorder=3, vmin=vmin, vmax=vmax)
        plt.colorbar(sc, ax=ax, shrink=0.72, pad=0.02).ax.tick_params(labelsize=7)

        # Predictions (test)
        ax2 = _make_map(fig, [0.04 + t * 0.48, 0.06, 0.43, 0.40],
                        f"{tlabels[t]} -- Prediction")
        ax2.scatter(coords[tr, 0], coords[tr, 1], c="#dddddd", s=6,
                    zorder=1, alpha=0.35)
        sc2 = ax2.scatter(coords[te, 0], coords[te, 1], c=preds_test[:, t],
                          cmap="RdYlBu_r", s=35, edgecolors="k",
                          linewidths=0.4, zorder=3, vmin=vmin, vmax=vmax)
        plt.colorbar(sc2, ax=ax2, shrink=0.72, pad=0.02).ax.tick_params(labelsize=7)

    fig.savefig(os.path.join(fig_dir, "predictions_vs_truth.png"), dpi=DPI,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved predictions_vs_truth.png")

    # ------------------------------------------------------------------
    # Figure 3: Prediction error
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(15, 6))
    fig.suptitle("Prediction Error (Test Set)", fontsize=14,
                 fontweight="bold", y=0.99)
    for t in range(n_tgt):
        err = preds_test[:, t] - targets[te, t]
        ax = _make_map(fig, [0.04 + t * 0.48, 0.08, 0.43, 0.82],
                       f"{tlabels[t]} -- Error (pred - truth)")
        elim = max(abs(err.min()), abs(err.max()))
        sc = ax.scatter(coords[te, 0], coords[te, 1], c=err,
                        cmap="RdBu_r", s=35, edgecolors="k",
                        linewidths=0.3, zorder=2, vmin=-elim, vmax=elim)
        plt.colorbar(sc, ax=ax, shrink=0.72, pad=0.02).ax.tick_params(labelsize=7)
    fig.savefig(os.path.join(fig_dir, "prediction_error.png"), dpi=DPI,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved prediction_error.png")

    # ------------------------------------------------------------------
    # Figure 4: Spatial graph + states + missingness
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(15, 6))

    # Panel A: Graph + states
    ax1 = _make_map(fig, [0.04, 0.08, 0.43, 0.82],
                    "Spatial Graph & State Clusters")
    segs = []
    for e in range(edge_index.shape[1]):
        i, j = edge_index[0, e], edge_index[1, e]
        segs.append([coords[i], coords[j]])
    lc = LineCollection(segs, colors="#bbbbbb", linewidths=0.15,
                        zorder=1, alpha=0.35)
    ax1.add_collection(lc)
    sc1 = ax1.scatter(coords[:, 0], coords[:, 1], c=state_ids,
                      cmap="tab10", s=22, edgecolors="k",
                      linewidths=0.3, zorder=2, alpha=0.9)
    cb1 = plt.colorbar(sc1, ax=ax1, shrink=0.72, pad=0.02, ticks=range(10))
    cb1.set_label("State ID", fontsize=9)
    cb1.ax.tick_params(labelsize=7)

    # Panel B: Missingness
    ax2 = _make_map(fig, [0.52, 0.08, 0.43, 0.82],
                    "Structured Missingness (Pollution Modality)")
    poll_idx = mod_names.index("pollution")
    observed = mod_masks[:, poll_idx] == 1
    ax2.scatter(coords[observed, 0], coords[observed, 1],
                c="#2196F3", s=20, edgecolors="k", linewidths=0.2,
                zorder=2, alpha=0.75, label="Observed")
    ax2.scatter(coords[~observed, 0], coords[~observed, 1],
                c="#E53935", s=30, linewidths=1.2,
                zorder=3, alpha=0.9, marker="x", label="Missing")
    ax2.legend(fontsize=9, loc="lower left", framealpha=0.9, edgecolor="#ccc")

    fig.savefig(os.path.join(fig_dir, "graph_and_missingness.png"), dpi=DPI,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved graph_and_missingness.png")

    # ------------------------------------------------------------------
    # Figure 5: Loss curve
    # ------------------------------------------------------------------
    ckpt = torch.load(
        os.path.join(cfg["training"]["checkpoint_dir"], "best_model.pt"),
        weights_only=False, map_location="cpu",
    )
    history = ckpt.get("loss_history", [])
    if history:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(range(1, len(history) + 1), history, lw=1.5, color="#1976D2")
        ax.axhline(ckpt["loss"], ls="--", color="#E53935", lw=1.0,
                    label=f"Best = {ckpt['loss']:.4f} (epoch {ckpt['epoch']})")
        ax.set_xlabel("Epoch", fontsize=10)
        ax.set_ylabel("Reconstruction Loss (Huber)", fontsize=10)
        ax.set_title("Self-Supervised Training Loss", fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "loss_curve.png"), dpi=DPI,
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("Saved loss_curve.png")

    print(f"\nAll figures saved to {fig_dir}/  (DPI={DPI})")


if __name__ == "__main__":
    visualize()
