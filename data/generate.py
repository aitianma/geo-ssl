"""
Part A  --  Synthetic Geospatial Dataset Generator
===================================================

Generative process
------------------
1. **Regions & coordinates**: N regions sampled as (longitude, latitude) pairs
   within the continental United States boundary.  Coordinates are generated
   by rejection sampling against a simplified US polygon.  Euclidean distance
   on (lon, lat) is the spatial metric (adequate for this synthetic setting).

2. **Hierarchy**: Regions are clustered into K "states" via k-means on
   coordinates.  State membership induces distributional shift (a per-state
   bias is added to each modality).

3. **Multimodal features**: Three modalities -- climate (3-d), pollution
   (3-d), sociodemographic (3-d) -- each generated as independent draws
   from a Gaussian Process (GP) with an RBF kernel over coordinates, plus
   per-state bias and iid observation noise.

4. **Targets**: Two continuous regression targets per region, each a
   weighted combination of (i) a smooth latent spatial field (fresh GP
   draw), (ii) a linear modality effect (features x random beta), and
   (iii) idiosyncratic Gaussian noise.

5. **Structured missingness**: The pollution modality is marked as missing
   for ~30% of regions.  Missingness probability is higher for regions far
   from the spatial centroid (periphery bias).

6. **Spatial graph**: A symmetric k-NN graph (k = 8) on Euclidean
   coordinates provides ``edge_index`` for PyTorch Geometric.

Saved artifacts  (``dataset.pt``)
---------------------------------
Key                  Shape / type          Description
``coords``           (N, 2) float32        (longitude, latitude)
``features``         (N, D) float32        Concatenated modality features
``modality_masks``   (N, M) float32        1 = observed, 0 = missing
``modality_indices`` (D,)   int64          Feature col -> modality id
``modality_names``   list[str]             Modality names in order
``modality_dims``    list[int]             Feature dims per modality
``state_ids``        (N,)   int64          Hierarchical state assignment
``edge_index``       (2, E) int64          k-NN graph edges
``targets``          (N, T) float32        Regression targets
``region_ids``       (N,)   int64          Region indices 0..N-1

Also writes ``metadata.json`` and ``dataset_hash.txt``.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict

import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans


# ------------------------------------------------------------------
# Continental US boundary (simplified polygon, ~50 vertices)
# ------------------------------------------------------------------
_US_POLY = np.array([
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


def _point_in_polygon(x: float, y: float, poly: np.ndarray) -> bool:
    """Ray-casting point-in-polygon test."""
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _sample_us_coords(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n points uniformly within the continental US polygon.

    Uses rejection sampling: draw from the bounding box, keep only those
    inside the polygon.
    """
    lon_min, lon_max = -124.7, -67.0
    lat_min, lat_max = 25.0, 49.0
    coords = np.empty((0, 2))
    while len(coords) < n:
        batch = 2 * n  # oversample
        lons = rng.uniform(lon_min, lon_max, batch)
        lats = rng.uniform(lat_min, lat_max, batch)
        inside = np.array([
            _point_in_polygon(lons[i], lats[i], _US_POLY)
            for i in range(batch)
        ])
        pts = np.column_stack([lons[inside], lats[inside]])
        coords = np.vstack([coords, pts]) if len(coords) else pts
    return coords[:n]


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _rbf_kernel(coords: np.ndarray, length_scale: float) -> np.ndarray:
    """Squared-exponential (RBF) covariance matrix."""
    sq_dists = cdist(coords, coords, metric="sqeuclidean")
    return np.exp(-0.5 * sq_dists / length_scale**2)


def _sample_gp(
    coords: np.ndarray,
    length_scale: float,
    noise_std: float,
    rng: np.random.Generator,
    n_samples: int = 1,
) -> np.ndarray:
    """Draw n_samples functions from a GP with RBF kernel.  Returns (N, n_samples)."""
    K = _rbf_kernel(coords, length_scale)
    K += (noise_std**2 + 1e-6) * np.eye(len(coords))
    L = np.linalg.cholesky(K)
    z = rng.standard_normal((len(coords), n_samples))
    return L @ z


def _build_knn_graph(coords: np.ndarray, k: int) -> np.ndarray:
    """Symmetric k-NN graph.  Returns (2, E) int64 array."""
    dists = cdist(coords, coords, metric="euclidean")
    n = len(coords)
    edges = set()
    for i in range(n):
        nbs = np.argsort(dists[i])[1 : k + 1]
        for j in nbs:
            edges.add((i, int(j)))
            edges.add((int(j), i))
    rows, cols = zip(*sorted(edges))
    return np.array([rows, cols], dtype=np.int64)


# ------------------------------------------------------------------
# Main generator
# ------------------------------------------------------------------

def generate(seed: int, config: Dict[str, Any], out_dir: str) -> str:
    """Write deterministic synthetic dataset to *out_dir* and return its path."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    N = config["n_regions"]
    n_states = config["n_states"]
    knn_k = config["knn_k"]
    gp_ls = config["gp_length_scale"]
    gp_ns = config["gp_noise_std"]
    mod_cfg = config["modalities"]
    n_tgt = config["n_targets"]
    tgt_noise = config["target_noise_std"]
    sp_w = config["spatial_field_weight"]
    mod_w = config["modality_effect_weight"]
    miss = config["missingness"]

    mod_names = list(mod_cfg.keys())
    mod_dims = [mod_cfg[m] for m in mod_names]
    D = sum(mod_dims)

    # 1. Coordinates inside continental US -------------------------
    coords = _sample_us_coords(N, rng)

    # 2. State hierarchy via k-means --------------------------------
    km = KMeans(n_clusters=n_states, random_state=seed, n_init=10)
    state_ids = km.fit_predict(coords)

    # Per-state biases -- strong enough to be visible in plots
    state_biases = rng.normal(0, 0.8, size=(n_states, D))

    # 3. Multimodal features ----------------------------------------
    features = np.zeros((N, D), dtype=np.float64)
    col = 0
    for _name, dim in zip(mod_names, mod_dims):
        gp = _sample_gp(coords, gp_ls, gp_ns, rng, n_samples=dim)
        noise = rng.normal(0, 0.2, size=(N, dim))
        features[:, col : col + dim] = gp + noise
        col += dim

    # Add hierarchical state bias
    for i in range(N):
        features[i] += state_biases[state_ids[i]]

    # 4. Modality masks (structured missingness) --------------------
    mod_masks = np.ones((N, len(mod_names)), dtype=np.float64)

    if miss["enabled"]:
        miss_idx = mod_names.index(miss["modality"])
        frac = miss["fraction"]

        if miss["spatial_bias"]:
            centroid = coords.mean(axis=0)
            dist_c = np.linalg.norm(coords - centroid, axis=1)
            prob = dist_c / dist_c.max()
            prob = prob * (frac / prob.mean())
            prob = np.clip(prob, 0.0, 0.95)
            is_missing = rng.random(N) < prob
        else:
            is_missing = rng.random(N) < frac

        mod_masks[is_missing, miss_idx] = 0.0
        m_lo = sum(mod_dims[:miss_idx])
        m_hi = m_lo + mod_dims[miss_idx]
        features[is_missing, m_lo:m_hi] = 0.0

    # 5. Regression targets -----------------------------------------
    targets = np.zeros((N, n_tgt), dtype=np.float64)
    for t in range(n_tgt):
        spatial = _sample_gp(coords, gp_ls, gp_ns, rng, 1).ravel()
        beta = rng.normal(0, 1.0, size=D)
        lin = features @ beta
        eps = rng.normal(0, tgt_noise, size=N)
        targets[:, t] = sp_w * spatial + mod_w * lin + eps

    # 6. k-NN spatial graph -----------------------------------------
    edge_index = _build_knn_graph(coords, knn_k)

    # 7. Modality-index vector --------------------------------------
    mod_indices = []
    for i, dim in enumerate(mod_dims):
        mod_indices.extend([i] * dim)
    mod_indices = np.array(mod_indices, dtype=np.int64)

    # 8. Save -------------------------------------------------------
    artifact = {
        "coords": torch.tensor(coords, dtype=torch.float32),
        "features": torch.tensor(features, dtype=torch.float32),
        "modality_masks": torch.tensor(mod_masks, dtype=torch.float32),
        "modality_indices": torch.tensor(mod_indices, dtype=torch.long),
        "modality_names": mod_names,
        "modality_dims": mod_dims,
        "state_ids": torch.tensor(state_ids, dtype=torch.long),
        "edge_index": torch.tensor(edge_index, dtype=torch.long),
        "targets": torch.tensor(targets, dtype=torch.float32),
        "region_ids": torch.arange(N, dtype=torch.long),
    }
    pt_path = os.path.join(out_dir, "dataset.pt")
    torch.save(artifact, pt_path)

    # Metadata
    actual_miss = (
        float(1.0 - mod_masks[:, mod_names.index(miss["modality"])].mean())
        if miss["enabled"]
        else 0.0
    )
    meta = {
        "seed": seed,
        "n_regions": N,
        "n_states": n_states,
        "coordinate_system": "lon/lat (continental US)",
        "knn_k": knn_k,
        "modalities": {m: d for m, d in zip(mod_names, mod_dims)},
        "total_feature_dim": D,
        "n_targets": n_tgt,
        "n_edges": int(edge_index.shape[1]),
        "missingness": {
            "enabled": miss["enabled"],
            "modality": miss.get("modality"),
            "fraction_actual": round(actual_miss, 4),
        },
    }
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # Hash for reproducibility checks
    with open(pt_path, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    with open(os.path.join(out_dir, "dataset_hash.txt"), "w") as f:
        f.write(sha + "\n")

    print(f"[generate] Saved to {out_dir}  |  N={N}  D={D}  E={edge_index.shape[1]}  SHA={sha[:12]}...")
    return out_dir


def load_dataset(data_dir: str) -> dict:
    """Load a dataset previously written by ``generate``."""
    return torch.load(os.path.join(data_dir, "dataset.pt"), weights_only=False)


# ------------------------------------------------------------------
if __name__ == "__main__":
    import argparse, yaml

    pa = argparse.ArgumentParser(description="Generate synthetic geospatial dataset")
    pa.add_argument("--config", default="config/default.yaml")
    pa.add_argument("--seed", type=int, default=None)
    pa.add_argument("--out-dir", default=None)
    args = pa.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    generate(
        seed=args.seed or cfg["seed"],
        config=cfg["data"],
        out_dir=args.out_dir or cfg["data"]["out_dir"],
    )
