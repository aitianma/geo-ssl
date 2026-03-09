"""
Part C  —  Downstream Interpolation Evaluation
================================================

Protocol
--------
1. **Stratified split** — regions are divided into train (70 %), validation
   (10 %), and test (20 %), stratified by ``state_id`` so that every state
   is represented in all folds.
2. **Preprocessing** — embedding features are standardised (zero mean,
   unit variance) using *training-set statistics only*.
3. **Embedding-based predictors**:
   * Ridge regression (α tuned on val).
   * Small MLP regressor (regularisation tuned on val).
4. **Non-embedding baselines** (coordinate-only):
   * k-NN regression (k = 5) in Euclidean coordinate space.
   * Inverse Distance Weighting (IDW, p = 2).
5. **Metrics**: RMSE and R2 for each target on the *test set* (used once).

Key safeguards against leakage:
  - SSL pretraining may use all regions (no labels involved).
  - Downstream training uses only ``train`` labels.
  - Hyperparameters selected on ``val``; test used once for reporting.
  - StandardScaler is fit on train only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import numpy as np
import torch
import yaml
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.generate import load_dataset


# ------------------------------------------------------------------
# Splitting
# ------------------------------------------------------------------

def stratified_split(
    state_ids: np.ndarray, test_frac: float, val_frac: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train_idx, val_idx, test_idx) stratified by state."""
    idx = np.arange(len(state_ids))
    tv, te = train_test_split(idx, test_size=test_frac,
                              random_state=seed, stratify=state_ids)
    vf = val_frac / (1.0 - test_frac)
    tr, va = train_test_split(tv, test_size=vf,
                              random_state=seed, stratify=state_ids[tv])
    return tr, va, te


# ------------------------------------------------------------------
# Baselines
# ------------------------------------------------------------------

def knn_predict(c_tr: np.ndarray, y_tr: np.ndarray,
                c_te: np.ndarray, k: int) -> np.ndarray:
    d = cdist(c_te, c_tr, "euclidean")
    nn = np.argsort(d, axis=1)[:, :k]
    return np.array([y_tr[nn[i]].mean(0) for i in range(len(c_te))])


def idw_predict(c_tr: np.ndarray, y_tr: np.ndarray,
                c_te: np.ndarray, power: float) -> np.ndarray:
    d = np.maximum(cdist(c_te, c_tr, "euclidean"), 1e-10)
    w = 1.0 / d**power
    w /= w.sum(axis=1, keepdims=True)
    return w @ y_tr


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def evaluate(
    config_path: str,
    embeddings_path: str | None = None,
    seed_override: int | None = None,
) -> dict[str, Any]:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    seed = seed_override or cfg["seed"]
    ec = cfg["evaluation"]
    emb_path = embeddings_path or os.path.join(
        cfg["training"]["checkpoint_dir"], "embeddings.pt"
    )

    ds = load_dataset(cfg["data"]["out_dir"])
    emb = torch.load(emb_path, weights_only=False)

    coords   = ds["coords"].numpy()
    targets  = ds["targets"].numpy()
    states   = ds["state_ids"].numpy()
    Z        = emb["embeddings"].numpy()
    n_tgt    = targets.shape[1]

    tr, va, te = stratified_split(states, ec["test_fraction"],
                                  ec["val_fraction"], seed)
    print(f"Split  train={len(tr)}  val={len(va)}  test={len(te)}")

    scaler = StandardScaler().fit(Z[tr])
    Ztr, Zva, Zte = scaler.transform(Z[tr]), scaler.transform(Z[va]), scaler.transform(Z[te])
    ytr, yva, yte = targets[tr], targets[va], targets[te]
    ctr, cte = coords[tr], coords[te]

    results: dict[str, dict] = {}

    def _record(name: str, y_pred: np.ndarray) -> None:
        m: dict[str, float] = {}
        for t in range(n_tgt):
            m[f"target_{t+1}_rmse"] = round(float(np.sqrt(mean_squared_error(yte[:, t], y_pred[:, t]))), 4)
            m[f"target_{t+1}_r2"]   = round(float(r2_score(yte[:, t], y_pred[:, t])), 4)
        results[name] = m
        print(f"  {name}:  {m}")

    # ---- baselines ----
    print("\n--- Baselines (coordinate-only) ---")
    for b in ec["baselines"]:
        if b["type"] == "knn":
            _record(f"kNN (k={b['k']})", knn_predict(ctr, ytr, cte, b["k"]))
        elif b["type"] == "idw":
            _record(f"IDW (p={b['power']})", idw_predict(ctr, ytr, cte, b["power"]))

    # ---- embedding predictors ----
    print("\n--- Embedding-based predictors ---")
    for p in ec["predictors"]:
        if p["type"] == "ridge":
            # Tune alpha on val
            best_a, best_s = p["alpha"], -1e9
            for a in [0.01, 0.1, 1.0, 10.0, 100.0]:
                m = Ridge(alpha=a).fit(Ztr, ytr)
                s = m.score(Zva, yva)
                if s > best_s:
                    best_a, best_s = a, s
            model = Ridge(alpha=best_a).fit(Ztr, ytr)
            _record(f"GNN-SSL + Ridge (a={best_a})", model.predict(Zte))

        elif p["type"] == "mlp":
            hd = p.get("hidden_dim", 64)
            mi = p.get("max_iter", 500)
            best_m, best_s = None, -1e9
            for reg in [1e-4, 1e-3, 1e-2]:
                m = MLPRegressor(hidden_layer_sizes=(hd,), max_iter=mi,
                                 random_state=seed, alpha=reg,
                                 early_stopping=True, validation_fraction=0.15)
                m.fit(Ztr, ytr)
                s = m.score(Zva, yva)
                if s > best_s:
                    best_s, best_m = s, m
            _record(f"GNN-SSL + MLP (h={hd})", best_m.predict(Zte))

    # ---- save ----
    out_dir = ec["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    payload = {
        "seed": seed,
        "split": {"train": len(tr), "val": len(va), "test": len(te)},
        "results": results,
    }
    rp = os.path.join(out_dir, "results.json")
    with open(rp, "w") as f:
        json.dump(payload, f, indent=2)

    torch.save({"train": torch.tensor(tr), "val": torch.tensor(va),
                "test": torch.tensor(te), "seed": seed},
               os.path.join(out_dir, "split_indices.pt"))

    # Pretty table
    print("\n" + "=" * 78)
    hdr = f"{'Method':<32}"
    for t in range(n_tgt):
        hdr += f"  {'T'+str(t+1)+' RMSE':>10}  {'T'+str(t+1)+' R2':>8}"
    print(hdr)
    print("-" * 78)
    for method, met in results.items():
        row = f"{method:<32}"
        for t in range(n_tgt):
            row += f"  {met[f'target_{t+1}_rmse']:>10.4f}  {met[f'target_{t+1}_r2']:>8.4f}"
        print(row)
    print("=" * 78)
    print(f"\nSaved -> {rp}")
    return payload


if __name__ == "__main__":
    pa = argparse.ArgumentParser(description="Downstream interpolation evaluation")
    pa.add_argument("--config", default="config/default.yaml")
    pa.add_argument("--embeddings", default=None)
    pa.add_argument("--seed", type=int, default=None)
    args = pa.parse_args()
    evaluate(config_path=args.config, embeddings_path=args.embeddings,
             seed_override=args.seed)
