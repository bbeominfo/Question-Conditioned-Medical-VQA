#!/usr/bin/env bash
# H1 and H2: bring every model they compare to 5 seeds (0-4), then build the final tables
# and analyses. Seeds 0-2 already exist from steps 4-6; finished runs are skipped.
#
#   H1: comm vs parameter-matched concat (concat_matched), plus plain concat.
#   H2: gain of comm over concat with different-resolution views (224/448)
#       vs same-resolution views (224/224).
#
# Run from the repo root in Git Bash (after scripts/run_h3.sh, or on its own):
#   PYTHON=~/anaconda3/envs/medvqa-xpu/python.exe bash scripts/run_h1_h2.sh
set -euo pipefail
PYTHON=${PYTHON:-python}
RUNS_DIR=${RUNS_DIR:-C:/medvqa_data/runs}
SEEDS=${SEEDS:-"0 1 2 3 4"}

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

# Baselines (also needed so every table has 5 seeds)
for model in question_only global_only local_only concat; do
  run baselines "$model" ""
done
# H1 control
run main concat_matched ""
# H2: same-resolution pair
run ablations concat _same_res --set data.local_size=224
run ablations comm   _same_res --set data.local_size=224
# Extra control kept in the final table
run main joint_attn ""

bash scripts/finish_all.sh
