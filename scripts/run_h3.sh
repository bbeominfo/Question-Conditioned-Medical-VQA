#!/usr/bin/env bash
# H3: question-conditioned (comm) vs question-independent (comm_noq) communication.
# Same visual inputs, same architecture and parameters; only z is removed from the
# communication queries. Pooling and the answer head stay question-conditioned.
#
# 5 seeds, 1 and 2 rounds. comm_qindep (no z, no attention) is kept as a weaker control.
# Finished runs (metrics.json exists) are skipped, so the script can be restarted.
# Run from the repo root in Git Bash:
#   PYTHON=~/anaconda3/envs/medvqa-xpu/python.exe bash scripts/run_h3.sh
set -euo pipefail
PYTHON=${PYTHON:-python}
RUNS_DIR=${RUNS_DIR:-C:/medvqa_data/runs}

# run <exp> <model> <tag> <seeds> [--set key=value ...]
run() {
  local exp=$1 model=$2 tag=$3 seeds=$4
  shift 4
  for seed in $seeds; do
    if [ -f "$RUNS_DIR/$exp/${model}${tag}_seed${seed}/metrics.json" ]; then
      echo "skip $exp/${model}${tag}_seed${seed} (already done)"
      continue
    fi
    "$PYTHON" -m src.train --model "$model" --seed "$seed" --exp "$exp" --tag "$tag" "$@"
  done
}

# 1 round. comm and comm_qindep seeds 0-2 already exist in runs/main.
run h3   comm_noq    ""  "0 1 2"
run main comm        ""  "3 4"
run h3   comm_noq    ""  "3 4"
run main comm_qindep ""  "3 4"

# 2 rounds. comm_r2 seeds 0-2 already exist in runs/ablations.
run h3        comm_noq _r2 "0 1 2 3 4" --set model.rounds=2
run ablations comm     _r2 "3 4"       --set model.rounds=2

"$PYTHON" -m src.h3
