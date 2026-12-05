# Question-Conditioned Global/Local Expert Communication for Medical VQA

CS 4644/7643 project. We answer questions about medical images (SLAKE dataset) with two
"experts" that look at the same image at different resolutions:

- **global expert**: whole image at 224 px (16x16 patches), sees the overall picture
- **local expert**: same image at 448 px (32x32 patches), sees finer detail

Our idea: the experts exchange information through **question-conditioned cross-attention**
(Eq. 1 in the proposal) before answering. We test whether this beats simply combining them.

## How it works

```
SLAKE ─► 1. data.py ─► 2. extract_features.py ─► 3-6. train.py ─► 7. analysis.py
         filter         frozen encoders, run      train small       does the model use
         questions      ONCE, saved to disk       models on top     the messages?
                                                        │
                                              8. make_tables.py ─► results/*.md
```

The image encoder (DINOv2) and text encoder (BiomedBERT) are frozen, so we encode
everything once (step 2). All training then uses those saved features, which is why the
whole project runs on a laptop without a big GPU.

## Setup (Windows)

```powershell
conda env create -f environment.yml
conda activate medvqa
```

Data lives in `C:\medvqa_data\` (outside OneDrive, which locks big files).

## Running everything

```powershell
# 1. download and prepare SLAKE
huggingface-cli download BoKelvin/SLAKE --repo-type dataset --local-dir C:\medvqa_data\SLAKE
tar -xf C:\medvqa_data\SLAKE\imgs.zip -C C:\medvqa_data\SLAKE
python -m src.data

# 2. encode images and questions once
python -m src.extract_features

# 3-6. train (Git Bash; set PYTHON if the env isn't active)
bash scripts/run_baselines.sh            # 4 baselines x 3 seeds
bash scripts/run_experiments.sh          # our model, controls, ablations x 3 seeds

# 7-8. analysis, final tables, cost benchmark
bash scripts/finish.sh
```

One run on its own: `python -m src.train --model comm --seed 0 --exp main`.
Change any setting with `--set`, e.g. `--set train.lr=3e-4`. All settings are in
`configs/default.yaml`.

In Git Bash without the env active:
`PYTHON=~/anaconda3/envs/medvqa/python.exe bash scripts/run_baselines.sh`

## Files

| file | what it does |
|---|---|
| `src/data.py` | Step 1: keep English, image-based questions; build the answer list from train only. Also serves training batches. |
| `src/extract_features.py` | Step 2: run DINOv2 (224 and 448 px) and BiomedBERT once, save features. |
| `src/models.py` | All models. Shared parts + the "middle" module that differs between models. |
| `src/train.py` | Train one model, keep the epoch with the best val accuracy, test it, save it. |
| `src/evaluate.py` | Accuracy overall, open/closed, and per question category. |
| `src/analysis.py` | Message removal, region masking, error comparison, attention figures. |
| `src/h3.py` | H3 analysis: comm vs comm_noq (tables, paired tests, question swap, attention, figures). |
| `src/hypotheses.py` | H1 and H2 analyses (paired tests, H2 interaction, forward FLOPs, figures). |
| `scripts/` | Run all experiments, build tables (`make_tables.py`), time models (`benchmark.py`). |
| `results/` | Final tables (`final.md`), analysis (`analysis.md`), cost (`cost.md`), figures. |
| `tests/` | Small fake-data tests: `python -m pytest tests -q` |

## Models

All models share the same projections, question-guided pooling and answer head. Only the
module between the experts differs.

| name | what it is | used for |
|---|---|---|
| `question_only` | question alone, no image | baseline |
| `global_only`, `local_only` | one expert only | baselines |
| `concat` | both experts, no communication | baseline |
| `comm` | **ours**: experts exchange question-conditioned cross-attention messages | H1, H2, H3 |
| `comm_noq` | same cross-attention, but the question is removed from the queries (Eq. 1 without z) | **H3 control** |
| `concat_matched` | same number of parameters as `comm`, but no exchange | H1 control |
| `comm_qindep` | messages ignore the question AND attention (averaged tokens) | weaker H3 control |
| `joint_attn` | attention over both experts' tokens together | extra control |

Ablations: `comm_r2` (2 rounds) and `*_same_res` (both experts at 224 px, for H2).

Hypothesis numbering follows the milestone report: H1 comm vs parameter-matched concat,
H2 different vs same resolution, H3 question-conditioned vs question-independent messages.

### H3

```bash
PYTHON=~/anaconda3/envs/medvqa-xpu/python.exe bash scripts/run_h3.sh   # trains, then runs src.h3
python -m src.h3                                                        # analysis only
```

`comm` and `comm_noq` have identical parameters and identical initial weights for the same
seed; only z in the communication queries differs. 5 seeds, 1 and 2 rounds. `src/h3.py`
writes `results/h3.md` (accuracy, paired differences, bootstrap CIs, McNemar, message
removal, a test-time question swap inside the messages, attention question-specificity)
and `results/figures/h3_*.png`.

### H1 and H2

```bash
PYTHON=~/anaconda3/envs/medvqa-xpu/python.exe bash scripts/run_h1_h2.sh  # trains, then finish_all.sh
PYTHON=~/anaconda3/envs/medvqa-xpu/python.exe bash scripts/finish_all.sh # all tables and analyses
python -m src.hypotheses                                                 # H1/H2 analysis only
```

`src/hypotheses.py` writes `results/h1.md` (comm vs parameter-matched concat, plus cost in
forward GFLOPs) and `results/h2.md` (gain of comm over concat with different vs same
resolution, the interaction with a bootstrap CI) and `results/figures/h1_*`, `h2_*`.
See `REPORT_DRAFT.md` for a summary of all three hypotheses.

## Outputs

Each run saves to `C:\medvqa_data\runs\<exp>\<model>_seed<N>\`: `metrics.json`,
`test_predictions.jsonl`, `model.pt`, `config.json`. Test answers never seen in training
count as wrong.

## Optional: Intel GPU

Steps 5-8 were run on the laptop's Intel Arc GPU (about 4x faster). The code uses it
automatically if PyTorch's xpu build is installed; `MEDVQA_DEVICE=cpu` forces CPU.

```powershell
conda create -n medvqa-xpu python=3.11
conda activate medvqa-xpu
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/xpu
pip install "numpy<2" pyyaml tqdm pytest pillow matplotlib
```

Region masking re-encodes images with DINOv2 once (cached in
`C:\medvqa_data\features\masked_test.npz`), which needs the `medvqa` env.
