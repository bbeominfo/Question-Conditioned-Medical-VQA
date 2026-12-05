#!/usr/bin/env bash
# Step 4: train the 4 baselines x 3 seeds, then build results/baselines.md.
#
# Run from the repo root in Git Bash, with the medvqa env active, or point PYTHON at it:
#   PYTHON=~/anaconda3/envs/medvqa/python.exe bash scripts/run_baselines.sh
set -euo pipefail
PYTHON=${PYTHON:-python}
SEEDS=${SEEDS:-"0 1 2"}
MODELS=${MODELS:-"question_only global_only local_only concat"}

for model in $MODELS; do
  for seed in $SEEDS; do
    "$PYTHON" -m src.train --model "$model" --seed "$seed" --exp baselines "$@"
  done
done

"$PYTHON" scripts/make_tables.py --exp baselines
