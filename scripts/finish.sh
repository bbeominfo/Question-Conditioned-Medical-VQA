#!/usr/bin/env bash
# Steps 7-8, once all runs exist: the combined results table, the analyses + figures,
# and the cost benchmark.
#   PYTHON=~/anaconda3/envs/medvqa-xpu/python.exe bash scripts/finish.sh
set -euo pipefail
PYTHON=${PYTHON:-python}

"$PYTHON" scripts/make_tables.py --exp baselines main ablations --name final \
  --order question_only global_only local_only concat concat_matched comm_qindep joint_attn comm \
          comm_r2 concat_same_res comm_same_res
"$PYTHON" -m src.analysis
"$PYTHON" scripts/benchmark.py
