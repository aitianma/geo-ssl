"""
Programmatic Checks  (``pytest -q tests/``)
=============================================

1. Reproducibility    — same seed → identical dataset hash.
2. Schema validity    — shapes, dtypes, no invalid edge indices.
3. Training sanity    — one forward/backward step with no NaN/Inf.
4. Embedding export   — correct shape and ordering.
5. Evaluation integrity — downstream predictor never sees test labels
   during fitting (verified by construction of the split).
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile

import numpy as np
import pytest
import torch
import yaml

# Ensure project root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.generate import generate, load_dataset
from model.encoder import SpatialGNNEncoder
from model.decoder import MultiModalDecoder, reconstruction_loss
from eval.interpolation import stratified_split


# Fixture: small config for fast tests
@pytest.fixture(scope="module")
def small_cfg() -> dict:
    """Minimal config that runs quickly."""
    return {
        "n_regions": 100,
        "n_states": 5,
        "coord_range": [0.0, 50.0],
        "knn_k": 4,
        "gp_length_scale": 15.0,
        "gp_noise_std": 0.05,
        "modalities": {"climate": 2, "pollution": 2, "sociodemographic": 2},
        "n_targets": 2,
        "target_noise_std": 0.3,
        "spatial_field_weight": 1.0,
        "modality_effect_weight": 0.5,
        "missingness": {
            "enabled": True,
            "modality": "pollution",
            "fraction": 0.30,
            "spatial_bias": True,
        },
        "out_dir": "",  # filled per test
    }


# ------------------------------------------------------------------
# 1. Reproducibility
# ------------------------------------------------------------------

class TestReproducibility:
    def test_same_seed_same_hash(self, small_cfg, tmp_path):
        """Two runs with the same seed must produce byte-identical files."""
        d1 = str(tmp_path / "run1")
        d2 = str(tmp_path / "run2")
        small_cfg["out_dir"] = d1
        generate(seed=123, config=small_cfg, out_dir=d1)
        small_cfg["out_dir"] = d2
        generate(seed=123, config=small_cfg, out_dir=d2)

        h1 = hashlib.sha256(open(os.path.join(d1, "dataset.pt"), "rb").read()).hexdigest()
        h2 = hashlib.sha256(open(os.path.join(d2, "dataset.pt"), "rb").read()).hexdigest()
        assert h1 == h2, "Datasets with the same seed must be identical"

    def test_different_seed_different(self, small_cfg, tmp_path):
        d1 = str(tmp_path / "s1")
        d2 = str(tmp_path / "s2")
        generate(seed=1, config=small_cfg, out_dir=d1)
        generate(seed=2, config=small_cfg, out_dir=d2)
        h1 = hashlib.sha256(open(os.path.join(d1, "dataset.pt"), "rb").read()).hexdigest()
        h2 = hashlib.sha256(open(os.path.join(d2, "dataset.pt"), "rb").read()).hexdigest()
        assert h1 != h2


# ------------------------------------------------------------------
# 2. Schema / shape validity
# ------------------------------------------------------------------

class TestSchema:
    @pytest.fixture(autouse=True)
    def _gen(self, small_cfg, tmp_path):
        d = str(tmp_path / "data")
        generate(seed=42, config=small_cfg, out_dir=d)
        self.ds = load_dataset(d)
        self.N = small_cfg["n_regions"]
        self.mod_dims = list(small_cfg["modalities"].values())
        self.D = sum(self.mod_dims)
        self.M = len(self.mod_dims)

    def test_coords_shape(self):
        assert self.ds["coords"].shape == (self.N, 2)

    def test_features_shape(self):
        assert self.ds["features"].shape == (self.N, self.D)

    def test_modality_masks_shape(self):
        assert self.ds["modality_masks"].shape == (self.N, self.M)

    def test_masks_binary(self):
        m = self.ds["modality_masks"]
        assert ((m == 0) | (m == 1)).all()

    def test_targets_shape(self):
        assert self.ds["targets"].shape == (self.N, 2)

    def test_edge_index_valid(self):
        ei = self.ds["edge_index"]
        assert ei.shape[0] == 2
        assert ei.min() >= 0
        assert ei.max() < self.N

    def test_state_ids_range(self):
        s = self.ds["state_ids"]
        assert s.min() >= 0
        assert s.max() < 10  # n_states ≤ 10

    def test_metadata_json(self, small_cfg, tmp_path):
        import json
        d = str(tmp_path / "data")
        meta = json.load(open(os.path.join(d, "metadata.json")))
        assert meta["n_regions"] == self.N

    def test_missingness_present(self):
        """Pollution modality should have some zeros in mask."""
        poll_idx = 1  # pollution is second modality
        assert (self.ds["modality_masks"][:, poll_idx] == 0).any()


# ------------------------------------------------------------------
# 3. One-step training sanity
# ------------------------------------------------------------------

class TestTrainingSanity:
    def test_forward_backward_no_nan(self, small_cfg, tmp_path):
        d = str(tmp_path / "data")
        generate(seed=42, config=small_cfg, out_dir=d)
        ds = load_dataset(d)
        mod_dims = list(small_cfg["modalities"].values())

        encoder = SpatialGNNEncoder(
            modality_dims=mod_dims, hidden_dim=32,
            embedding_dim=12, num_layers=1, dropout=0.0,
        )
        decoder = MultiModalDecoder(
            embedding_dim=12, modality_dims=mod_dims,
            hidden_dim=16, num_layers=1,
        )

        z = encoder(ds["features"], ds["edge_index"], ds["modality_masks"])
        recons = decoder(z)
        loss = reconstruction_loss(
            recons, ds["features"], mod_dims,
            ds["modality_masks"], loss_type="huber",
        )

        assert torch.isfinite(loss), "Loss must be finite"

        loss.backward()
        for p in list(encoder.parameters()) + list(decoder.parameters()):
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), "Gradients must be finite"


# ------------------------------------------------------------------
# 4. Embedding export
# ------------------------------------------------------------------

class TestEmbeddings:
    def test_embedding_shape(self, small_cfg, tmp_path):
        d = str(tmp_path / "data")
        generate(seed=42, config=small_cfg, out_dir=d)
        ds = load_dataset(d)
        mod_dims = list(small_cfg["modalities"].values())
        emb_dim = 12

        encoder = SpatialGNNEncoder(
            modality_dims=mod_dims, hidden_dim=32,
            embedding_dim=emb_dim, num_layers=1, dropout=0.0,
        )
        encoder.eval()
        with torch.no_grad():
            z = encoder(ds["features"], ds["edge_index"], ds["modality_masks"])

        assert z.shape == (small_cfg["n_regions"], emb_dim)

    def test_embeddings_deterministic(self, small_cfg, tmp_path):
        d = str(tmp_path / "data")
        generate(seed=42, config=small_cfg, out_dir=d)
        ds = load_dataset(d)
        mod_dims = list(small_cfg["modalities"].values())

        torch.manual_seed(99)
        enc = SpatialGNNEncoder(modality_dims=mod_dims, hidden_dim=32,
                                embedding_dim=12, num_layers=1, dropout=0.0)
        enc.eval()
        with torch.no_grad():
            z1 = enc(ds["features"], ds["edge_index"], ds["modality_masks"])
            z2 = enc(ds["features"], ds["edge_index"], ds["modality_masks"])
        assert torch.allclose(z1, z2)


# ------------------------------------------------------------------
# 5. Evaluation integrity
# ------------------------------------------------------------------

class TestEvalIntegrity:
    def test_split_no_overlap(self):
        states = np.random.randint(0, 5, size=200)
        tr, va, te = stratified_split(states, 0.2, 0.1, seed=42)
        all_idx = np.concatenate([tr, va, te])
        assert len(all_idx) == len(set(all_idx)), "No overlap between splits"
        assert set(all_idx) == set(range(200)), "All regions assigned"

    def test_split_proportions(self):
        states = np.random.randint(0, 5, size=500)
        tr, va, te = stratified_split(states, 0.2, 0.1, seed=42)
        assert abs(len(te) / 500 - 0.2) < 0.05
        assert abs(len(va) / 500 - 0.1) < 0.05

    def test_split_stratified(self):
        """Each state should appear in train, val, and test."""
        states = np.array([i % 5 for i in range(500)])
        tr, va, te = stratified_split(states, 0.2, 0.1, seed=42)
        for s in range(5):
            assert s in states[tr]
            assert s in states[va]
            assert s in states[te]
