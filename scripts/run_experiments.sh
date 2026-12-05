#!/usr/bin/env bash
# Steps 5-6: communication models and ablations, 3 seeds each, then the results tables.
#
# Runs that already finished (their metrics.json exists) are skipped, so the script can
# simply be started again after an interruption. Run from the repo root in Git Bash:
#   PYTHON=~/anaconda3/envs/medvqa/python.exe bash scripts/run_experiments.sh
set -euo pipefail
PYTHON=${PYTHON:-python}
SEEDS=${SEEDS:-"0 1 2"}
RUNS_DIR=${RUNS_DIR:-C:/medvqa_data/runs}   # only used to find finished runs

# run <exp> <model> <tag> [--set key=value ...]   trains every seed not finished yet
run() {
  local exp=$1 model=$2 tag=$3
  shift 3
  for seed in $SEEDS; do
    if [ -f "$RUNS_DIR/$exp/${model}${tag}_seed${seed}/metrics.json" ]; then
      echo "skip $exp/${model}${tag}_seed${seed} (already done)"
      continue
    fi
    "$PYTHON" -m src.train --model "$model" --seed "$seed" --exp "$exp" --tag "$tag" "$@"
  done
}

# --- Step 5: our model, its controls, and the parameter-matched concat (1 round) ---
for model in comm concat_matched comm_qindep joint_attn; do
  run main "$model" ""
done
"$PYTHON" scripts/make_tables.py --exp main --order concat_matched comm_qindep joint_attn comm

# --- Step 6: ablations ---
# Rounds: 0 rounds = concat (baselines), 1 round = comm (main), 2 rounds here.
run ablations comm _r2 --set model.rounds=2
# Same resolution: both experts see the 224 px grid.
run ablations concat _same_res --set data.local_size=224
run ablations comm _same_res --set data.local_size=224
"$PYTHON" scripts/make_tables.py --exp ablations --order comm_r2 concat_same_res comm_same_res
