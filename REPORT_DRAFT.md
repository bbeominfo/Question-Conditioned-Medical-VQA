# Final-phase draft: what is built and where things stand

*Draft for the team (Sindhu, updated 2026-11-27). It explains the concept, what the code does for
H1-H3, how to run it, and the current status. All numbers are final (5 seeds, test set); full tables are in `results/h1.md`, `h2.md`,
`h3.md` and `final.md`.
This is not report text.*

## 1. The idea in one paragraph

We answer English questions about radiology images (SLAKE, vision-only questions) by
classifying over the 153 answers seen in training. Two "experts" look at the same image:
the **global expert** sees it at 224 px (16x16 DINOv2 tokens) and the **local expert** at
448 px (32x32 tokens). Before answering, the experts exchange messages through
**question-conditioned cross-attention**: the question vector z is added to the receiving
expert's tokens before they form queries, so the question decides what each expert reads
from the other. After the exchange, question-conditioned attention pooling summarizes each
expert, and an MLP predicts the answer from [r_global; r_local; z]. Encoders (DINOv2
ViT-S/14, BiomedBERT) are frozen and their features are cached, so everything trains on a
laptop.

## 2. The three hypotheses and the experiment for each

All comparisons use the same inputs, training protocol and answer head. Every model is
trained with **5 seeds (0-4)**, and comparisons are **paired by seed**.

| | Hypothesis | Ours | Control | Key statistic |
|---|---|---|---|---|
| **H1** | Communication beats concatenation **with the same number of parameters** | `comm` | `concat_matched` (each expert refines only its own tokens with a question-conditioned MLP of the same size; no exchange). Also `concat`. | comm − concat_matched |
| **H2** | The gain from communication is **larger with different-resolution** views than with same-resolution views | `comm` − `concat` (224/448) | `comm_same_res` − `concat_same_res` (224/224) | interaction = gain(different) − gain(same) |
| **H3** | **Question-conditioned** messages beat question-independent messages (pooling and head unchanged) | `comm`: Q = (H_i + z) W_Q | `comm_noq`: Q = H_i W_Q, everything else identical | comm − comm_noq, at 1 and 2 rounds |

Notes on the controls:
- `concat_matched` has 1,657,753 trainable params vs 1,658,265 for `comm` (0.03% fewer).
- `comm_noq` is **new** in this phase. It has exactly the same parameters as `comm`, and for
  the same seed it starts from exactly the same initial weights (checked by a test), so the
  only difference is whether z enters the communication queries. The older `comm_qindep`
  (no z **and** no attention, just averaged tokens) is kept as a weaker control. It changes
  two things at once, so it cannot isolate the question's effect.

## 3. What each analysis reports

For every hypothesis (`results/h1.md`, `h2.md`, `h3.md`):
- **Accuracy**: overall, open/closed, and per content type (mean ± std over seeds).
- **Paired difference** per seed (how many seeds ours wins), overall/open/closed/per category.
- **Significance**: errors corrected vs introduced with an exact McNemar test per seed and
  pooled; a **question-level bootstrap 95% CI** (10,000 draws) on the seed-averaged
  difference, which is the main evidence.
- **Figures** in `results/figures/`. Categories with fewer than 20 test questions (Shape,
  n = 7) are left out of the bar charts.

Extra analyses:
- **H1**: cost table (trainable params and forward GFLOPs per question, counted with
  `torch.utils.flop_counter`; frozen encoders excluded). `comm` 1.63 GFLOPs,
  `concat_matched` 1.09, `concat` 0.42.
- **H2**: interaction table plus a "crossover" plot (concat vs comm at same vs different resolution).
- **H3**: does the model actually use the question inside the messages?
  - *Message removal*: drop the message term at test time.
  - *Question swap*: at test time, give **only** the communication module the question of a
    different image; pooling and head keep the true question. `comm_noq` is unaffected by
    construction.
  - *Attention specificity*: for two different questions about the same image, how
    different are the communication attention maps (Jensen-Shannon divergence), split into
    same-category and different-category pairs?
  - *Qualitative figure*: one image, several questions, where the global expert reads the
    local expert, for `comm` and `comm_noq`.

General analyses (`results/analysis.md`, from the milestone code): message removal, region
masking (blank the organ named in the question and re-encode), corrected/introduced errors,
attention figure.

## 4. Training protocol (same for every model)

AdamW, lr 1e-3, weight decay 1e-2, batch 64, 40 epochs, 1 warm-up epoch then per-step
cosine decay, gradient clipping 1.0. The epoch with the best **validation** accuracy is kept
(no early stopping), then tested once. d = 256, answer-head hidden 512, dropout 0.1 on
projected tokens and z, 0.3 in the head. Communication weights are shared across rounds.
Unweighted cross-entropy; test answers never seen in training count as wrong.

Data: SLAKE English, `base_type == vqa`, official split: 4337 / 898 / 913 questions over
450 / 96 / 96 images. 153 answer classes from train; they cover 99.8% of test answers.

Hardware: baselines seeds 0-2 on CPU; everything else on the laptop's Intel Arc 140V GPU
(PyTorch 2.6 xpu). The device does not change the method, but times are only comparable
within `results/cost.md` (all models timed on one device).

## 5. Things to fix in the report text (code vs milestone report)

- **Answer classes: 153, not 154.** The filtered training set has 153 distinct answers
  (`vocab.json`).
- **No dropout on the attention weights.** The milestone says dropout is applied to the
  attention weights in Eq. 1; the code does not do this (dropout is on the projected tokens,
  z and the head). Either drop that sentence or we add it and retrain everything, which is
  not worth it now.
- **H3 control.** The milestone's H3 sentence matches `comm_noq` (Eq. 1 without z), not the
  older `comm_qindep`. Old code comments called it "H2"; the code now uses the report's
  numbering.

## 6. How to run

```bash
# from the repo root, Git Bash, Intel GPU env
PYTHON=~/anaconda3/envs/medvqa-xpu/python.exe bash scripts/run_h3.sh     # H3 runs + results/h3.md
PYTHON=~/anaconda3/envs/medvqa-xpu/python.exe bash scripts/run_h1_h2.sh  # H1/H2 runs + finish_all.sh
PYTHON=~/anaconda3/envs/medvqa-xpu/python.exe bash scripts/finish_all.sh # rebuild all tables/analyses
python -m pytest tests -q                                                # 69 tests, fake data
```

Scripts skip runs that already finished, so they can be restarted after an interruption.
Runs are saved in `C:\medvqa_data\runs\<exp>\<model><tag>_seed<N>\`.

New files in this phase:

| file | what |
|---|---|
| `src/models.py` | added `comm_noq` (mode `cross_noq`) |
| `src/h3.py` | H3 analysis |
| `src/hypotheses.py` | H1 and H2 analyses, FLOP counting |
| `scripts/run_h3.sh`, `scripts/run_h1_h2.sh`, `scripts/finish_all.sh` | experiment drivers |
| `scripts/benchmark.py` | now also times `comm_noq` and reports GFLOPs |
| `tests/test_h3.py`, `tests/test_hypotheses.py`, `tests/test_comm.py` | tests for all of the above |

## 7. Status (2026-11-27)

- Code: done, all tests pass.
- Training: **all done** (every model, 5 seeds). Results in `results/h1.md`, `h2.md`, `h3.md`,
  `final.md`, figures in `results/figures/`.

### H3 results (final, 5 seeds, test set)

| | comm (ours) | comm_noq (control) | difference, bootstrap 95% CI |
|---|---|---|---|
| 1 round, overall | 79.7 ± 0.7 | 79.5 ± 1.2 | +0.2 [−0.7, +1.2] |
| 1 round, open | 78.9 ± 0.5 | 77.6 ± 1.0 | **+1.3 [+0.3, +2.4]** |
| 1 round, closed | 80.8 ± 2.1 | 82.2 ± 1.8 | −1.4 [−3.0, +0.3] |
| 2 rounds, overall | 79.7 ± 0.5 | 80.2 ± 0.8 | −0.5 [−1.5, +0.5] |

What this says (for us to discuss, not final wording):
- **Overall, H3 is not supported**: putting the question into the message queries does not
  change overall accuracy (1 round: wins on 3 of 5 seeds, CI includes 0; 2 rounds: slightly
  worse, CI includes 0). The seed-0 gap reported earlier (+2.6) was one lucky seed.
- **Open questions are the exception**: +1.3 pp with a CI above 0 at 1 round. Closed (yes/no) questions go the other way (−1.4, CI touches 0). This open
  gain does not survive at 2 rounds.
- **The messages themselves matter** (removing them costs ~1.9 pp at 1 round, ~4.5 pp at 2
  rounds), but almost equally for comm and comm_noq, so the useful part of the exchange is
  not question-specific.
- **The attention is question-specific, but the answers barely use that.** comm's
  communication attention changes between questions about the same image, more for
  questions of different types (JS 0.30 vs 0.24 bits at 1 round; 0.60 vs 0.48 at 2 rounds),
  which comm_noq cannot do. Yet giving the messages another image's question costs comm only
  0.2 pp (0.5 at 2 rounds): the pooling and answer head, which still see the true question,
  do most of the question-dependent work.
- The weaker control `comm_qindep` (no z, no attention) gives the same picture: +0.5 overall
  [−0.5, +1.6], +1.7 on open questions.

### H1 results (final, 5 seeds, test set)

| | comm (ours) | concat_matched | concat |
|---|---|---|---|
| overall | 79.7 ± 0.7 | 79.1 ± 1.0 | 79.2 ± 0.4 |
| open | 78.9 ± 0.5 | 77.6 ± 0.9 | 77.6 ± 0.5 |
| closed | 80.8 ± 2.1 | 81.2 ± 1.3 | 81.6 ± 0.8 |

- comm − concat_matched: **+0.6 overall [−0.5, +1.6]** (4 of 5 seeds), **+1.3 on open
  questions [+0.0, +2.5]**, −0.4 on closed [−2.2, +1.4].
- Extra parameters alone do nothing: concat_matched − concat = −0.1 [−1.1, +0.9].
- So: **H1 is not supported overall (CI includes 0)**; communication helps open questions
  (CI just above 0), and the gain is not explained by parameter count.
- Cost: comm 1.63 forward GFLOPs per question vs 1.09 (concat_matched) and 0.42 (concat).
- `joint_attn` (extra control): 79.4 ± 0.6.

### H2 results (final, 5 seeds, test set)

| | gain = comm − concat, different res (224/448) | gain, same res (224/224) | interaction |
|---|---|---|---|
| overall | +0.5 [−0.6, +1.5] | −0.0 [−1.1, +1.1] | **+0.5 [−0.9, +1.9]** |
| open | +1.3 [+0.1, +2.6] | +0.5 [−0.7, +1.8] | +0.8 ± 1.1 (4/5 seeds) |
| closed | −0.8 | −0.8 | +0.1 |

- The direction is as predicted (communication gains more with different-resolution views,
  especially on open questions; Position and Organ questions show the largest interaction),
  but the effect is small and the **CI includes 0, so H2 is not supported** statistically.
- See `results/figures/h2_interaction.png`: on open questions comm pulls away from concat
  only when the experts see different resolutions.

### Common thread (for discussion)

Across H1-H3, communication and question conditioning help **open questions** by about
+1.3 pp (CIs at or just above 0) and do not help, or slightly hurt, closed (yes/no)
questions, so the overall gains (+0.2 to +0.6 pp) are within seed noise. With 913 test
questions, the overall CIs are about ±1 pp wide, so effects below ~1 pp cannot be resolved.
