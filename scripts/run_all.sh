#!/usr/bin/env bash
# ============================================================
#  Geo-SSL  —  Full pipeline (generate → train → evaluate)
# ============================================================
#  Usage:
#    bash scripts/run_all.sh                 # defaults
#    bash scripts/run_all.sh --seed 123      # override seed
# ============================================================
set -euo pipefail

CONFIG="${CONFIG:-config/default.yaml}"
SEED="${1:---seed}"
SEED_VAL="${2:-}"

echo "=============================="
echo " Step 1/4  Generate dataset"
echo "=============================="
python data/generate.py --config "$CONFIG" $SEED $SEED_VAL

echo ""
echo "=============================="
echo " Step 2/4  Train SSL model"
echo "=============================="
python model/train_ssl.py --config "$CONFIG" $SEED $SEED_VAL

echo ""
echo "=============================="
echo " Step 3/4  Extract embeddings"
echo "=============================="
python scripts/extract_embeddings.py --config "$CONFIG"

echo ""
echo "=============================="
echo " Step 4/4  Downstream eval"
echo "=============================="
python eval/interpolation.py --config "$CONFIG" $SEED $SEED_VAL

echo ""
echo "=============================="
echo " Pipeline complete."
echo "=============================="
