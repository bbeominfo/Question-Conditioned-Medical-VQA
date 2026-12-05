#!/usr/bin/env bash
# Final step once every run exists (5 seeds): combined tables, all analyses, cost.
#   PYTHON=~/anaconda3/envs/medvqa-xpu/python.exe bash scripts/finish_all.sh
set -euo pipefail
PYTHON=${PYTHON:-python}

"$PYTHON" scripts/make_tables.py --exp baselines main h3 ablations --name final \
  --order question_only global_only local_only concat concat_matched comm_qindep comm_noq \
          joint_attn comm comm_r2 comm_noq_r2 concat_same_res comm_same_res
"$PYTHON" -m src.hypotheses          # H1 + H2 -> results/h1.md, results/h2.md
"$PYTHON" -m src.h3                  # H3      -> results/h3.md
"$PYTHON" -m src.analysis            # masked-image cache already exists (built once in env medvqa)
"$PYTHON" scripts/benchmark.py       # cost.md (sec/epoch on the GPU + forward FLOPs)
