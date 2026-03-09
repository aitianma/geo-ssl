# Geo-SSL: Self-Supervised Spatial Representation Learning on Synthetic Geospatial Data

End-to-end pipeline for the **AI for Healthy Climate Adaptation** homework.  The project generates a synthetic multimodal geospatial dataset, trains a self-supervised GNN model to learn region embeddings via masked reconstruction, and evaluates those embeddings on a spatial interpolation task against coordinate-only baselines.

---

## Quick start

```bash
# 1. Environment
pip install -r requirements.txt

# 2. Run the full pipeline (generate → train → embed → evaluate)
bash scripts/run_all.sh

# 3. Run tests
pytest -q tests/
```

All results, checkpoints, and embeddings are written to `outputs/`.

---

## Project structure

```
geo-ssl/
├── config/
│   └── default.yaml              # All seeds, hyperparameters, and paths
├── data/
│   └── generate.py               # Part A — synthetic dataset generator
├── model/
│   ├── encoder.py                # Modality-aware GNN encoder
│   ├── decoder.py                # Per-modality MLP decoders + masked loss
│   └── train_ssl.py              # Part B — SSL training loop
├── eval/
│   └── interpolation.py          # Part C — downstream interpolation eval
├── scripts/
│   ├── run_all.sh                # One-command full pipeline
│   └── extract_embeddings.py     # Standalone embedding extraction
├── tests/
│   └── test_pipeline.py          # pytest programmatic checks
├── report/
│   └── report.pdf                # 2-page research note
├── requirements.txt
└── README.md
```

---

## Step-by-step instructions

### 1. Generate the synthetic dataset

```bash
python data/generate.py --config config/default.yaml
```

**What it produces** (`outputs/data/`):

| File | Contents |
|------|----------|
| `dataset.pt` | All tensors: coords, features, masks, edge_index, targets, state_ids |
| `metadata.json` | Human-readable summary (N, D, E, missingness fraction, etc.) |
| `dataset_hash.txt` | SHA-256 hash for reproducibility verification |

**Seed used for reported results:** `42` (set in `config/default.yaml`).

### 2. Train the self-supervised model

```bash
python model/train_ssl.py --config config/default.yaml
```

Trains a GraphSAGE encoder + modality-specific MLP decoders with masked reconstruction.  Saves `outputs/checkpoints/best_model.pt` and `outputs/checkpoints/embeddings.pt`.

### 3. Extract embeddings (optional — also done at end of training)

```bash
python scripts/extract_embeddings.py --config config/default.yaml
```

### 4. Run downstream evaluation

```bash
python eval/interpolation.py --config config/default.yaml
```

Prints a results table and saves `outputs/eval/results.json`.

### 5. Run programmatic checks

```bash
pytest -q tests/
```

---

## Design overview

### Part A — Synthetic data

- **800 regions** with 2D planar coordinates in [0, 100]².
- **3 modalities** (climate, pollution, sociodemographic), each 3-dimensional, generated as GP samples (RBF kernel, length scale 25) + per-state bias + iid noise.
- **Hierarchy**: 10 "states" via k-means on coordinates; each state contributes a small bias to features.
- **Structured missingness**: Pollution modality missing for ~30% of regions, biased toward the spatial periphery (distance from centroid).
- **Targets**: 2 regression targets = GP spatial field + linear modality effects + Gaussian noise.
- **Spatial graph**: Symmetric k-NN (k=8) in Euclidean distance.

### Part B — Self-supervised model

- **Architecture**: Modality-specific input projections → 2-layer GraphSAGE → linear projection → 64-d embedding.
- **Modality awareness**: Embedding is partitioned into 3 equal segments; each segment is decoded by its own MLP head targeting the corresponding modality.
- **Missingness handling**: Input projections are gated by observation masks (missing → zero vector).  Loss is computed only over entries that are (a) originally observed and (b) corrupted during training.
- **Corruption**: Each epoch, 20% of nodes have an entire modality zeroed; 30% of individual feature dimensions are additionally masked.  The model reconstructs these corrupted values.
- **Loss**: Huber loss (δ=1.0), Adam optimiser, early stopping (patience 20).
- **Spatial inductive bias**: GraphSAGE message passing over the k-NN spatial graph ensures each node's embedding aggregates information from geographic neighbours.

### Part C — Downstream evaluation

- **Split**: 70/10/20 train/val/test, stratified by state_id.  Seed = 42.
- **Embedding predictors**: Ridge regression (α tuned on val) and MLP regressor (regularisation tuned on val) on standardised embeddings.
- **Baselines**: k-NN (k=5) and IDW (p=2) in coordinate space — no learned embeddings.
- **Metrics**: RMSE and R² per target on the held-out test set (used once).

---

## Reproducibility

| Item | Value |
|------|-------|
| Global seed | 42 |
| Python | ≥ 3.9 |
| PyTorch | ≥ 2.0 |
| PyG | ≥ 2.4 |
| Config file | `config/default.yaml` |
| Exact command | `bash scripts/run_all.sh` |

To verify dataset reproducibility:

```bash
python data/generate.py --config config/default.yaml
cat outputs/data/dataset_hash.txt
# Should match the hash from any other run with seed=42
```

---

## Computational resources

This pipeline was designed for a single CPU (no GPU required).  Training 200 epochs on 800 nodes with a 2-layer GraphSAGE takes under 2 minutes on a modern laptop.  The design intentionally uses a moderate dataset size (800 regions) and lightweight model to ensure reproducibility on any machine.

