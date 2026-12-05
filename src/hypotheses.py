"""H1 and H2 analyses (H3 is in src/h3.py). Same statistics as H3: paired differences per
seed, McNemar tests, question-level bootstrap CIs, per-category differences, figures.

    python -m src.hypotheses               # -> results/h1.md, results/h2.md, results/figures/h1_*, h2_*
    python -m src.hypotheses --only h1

H1: under the same inputs and training protocol, question-conditioned communication (comm)
    beats feature concatenation with the SAME number of trainable parameters
    (concat_matched: each expert refines its own tokens with a question-conditioned MLP of the
    same size, but nothing is exchanged). Plain concat is also reported.
H2: the gain of communication over concatenation is larger when the experts see different
    resolutions (global 224 px -> 16x16 tokens, local 448 px -> 32x32) than when both see
    224 px (comm_same_res vs concat_same_res). The test statistic is the interaction
        (comm - concat) - (comm_same_res - concat_same_res).
"""
import argparse
import os
import statistics

import numpy as np
import torch

from src.analysis import find_runs, pct, table
from src.h3 import (acc_of, accuracy_tables, bootstrap_ci, category_figure, correctness_matrix,
                    diff_pct, load_metrics, paired_tables, _plt)
from src.train import DEFAULT_CONFIG, REPO, load_config

CONCAT, MATCHED, COMM = ("baselines", "concat"), ("main", "concat_matched"), ("main", "comm")
JOINT, QINDEP = ("main", "joint_attn"), ("main", "comm_qindep")
CONCAT_SAME, COMM_SAME = ("ablations", "concat_same_res"), ("ablations", "comm_same_res")

H1_MODELS = [CONCAT, MATCHED, COMM, JOINT]
H1_PAIRS = [("H1: same parameters", COMM, MATCHED), ("vs plain concat", COMM, CONCAT),
            ("capacity only", MATCHED, CONCAT)]
H2_MODELS = [CONCAT, COMM, CONCAT_SAME, COMM_SAME]
H2_PAIRS = [("different resolution (224/448)", COMM, CONCAT),
            ("same resolution (224/224)", COMM_SAME, CONCAT_SAME)]

# name -> (model to build, rounds, local image size) for the cost table
COST_MODELS = [("concat", "concat", 1, 448), ("concat_matched", "concat_matched", 1, 448),
               ("comm", "comm", 1, 448), ("comm_noq", "comm_noq", 1, 448),
               ("comm_r2", "comm", 2, 448), ("concat_same_res", "concat", 1, 224),
               ("comm_same_res", "comm", 1, 224)]


# =============================================================================
# Cost
# =============================================================================

def forward_gflops(model_name, rounds=1, local_size=448, num_answers=153, model_cfg=None):
    """Forward FLOPs (GFLOPs) for ONE question, counted by torch's FlopCounterMode on the
    real token counts (global 16x16 = 256 tokens; local 32x32 = 1024 or 16x16 = 256).
    Frozen encoders are excluded (their features are cached and identical for every model)."""
    from torch.utils.flop_counter import FlopCounterMode
    from src.models import build_model
    cfg = dict(model_cfg or load_config(DEFAULT_CONFIG)["model"], rounds=rounds)
    model = build_model(model_name, num_answers, cfg, 384, 768).eval()
    n_local = (local_size // 14) ** 2
    batch = {"question": torch.randn(1, 768), "global": torch.randn(1, 256, 384),
             "local": torch.randn(1, n_local, 384)}
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(batch)
    return counter.get_total_flops() / 1e9


def cost_table(runs_dir):
    rows = []
    for label, name, rounds, local in COST_MODELS:
        exp = {"concat": "baselines", "comm_noq": "h3", "concat_matched": "main",
               "comm": "main"}.get(label, "ablations")
        m = load_metrics(runs_dir, exp, label)
        params = f"{next(iter(m.values()))['trainable_params']:,}" if m else "-"
        rows.append([label, params, f"{forward_gflops(name, rounds, local):.2f}"])
    return table(["model", "trainable params", "forward GFLOPs / question"], rows)


# =============================================================================
# H2 interaction
# =============================================================================

def interaction(runs_dir, keys=("overall", "OPEN", "CLOSED", "Abnormality", "Position", "Size",
                                "Organ")):
    """Per seed: gain_diff = comm - concat, gain_same = comm_same_res - concat_same_res, and
    their difference. Plus a question-level bootstrap CI of the seed-averaged interaction."""
    metrics = {m: load_metrics(runs_dir, *m) for m in H2_MODELS}
    seeds = sorted(set.intersection(*(set(v) for v in metrics.values())))
    if not seeds:
        return "No complete H2 seeds yet.\n", None

    def acc(model, s, key):
        return acc_of(metrics[model][s]["test"], key)

    rows = []
    for key in keys:
        g_diff = [acc(COMM, s, key) - acc(CONCAT, s, key) for s in seeds]
        g_same = [acc(COMM_SAME, s, key) - acc(CONCAT_SAME, s, key) for s in seeds]
        inter = [a - b for a, b in zip(g_diff, g_same)]
        n = metrics[COMM][seeds[0]]["test"]
        count = (n["overall"]["n"] if key == "overall" else
                 n["answer_type"][key]["n"] if key in ("OPEN", "CLOSED") else
                 n["content_type"][key]["n"])
        rows.append([f"{key} ({count})", diff_pct(g_diff), diff_pct(g_same), diff_pct(inter),
                     f"{sum(x > 0 for x in inter)}/{len(seeds)}"])
    out = (f"Seeds used: {seeds}. Gain = comm - concat at each resolution setting (pp, mean ± std "
           "over seeds). Interaction = gain(different) - gain(same); positive supports H2. "
           "Category rows are exploratory (small n).\n\n"
           + table(["subset (n)", "gain, different res", "gain, same res", "interaction",
                    "seeds with interaction > 0"], rows))

    # bootstrap over questions on seed-averaged correctness
    C = {m: correctness_matrix(runs_dir, *m, seeds)[0] for m in H2_MODELS}
    a = C[COMM] - C[CONCAT]               # [seeds, questions] gain, different resolution
    b = C[COMM_SAME] - C[CONCAT_SAME]     # gain, same resolution
    mean, lo, hi = bootstrap_ci(a, b)
    out += (f"\nInteraction, question-level bootstrap (10,000 draws, seed-averaged): "
            f"{100 * mean:+.1f} pp, 95% CI [{100 * lo:+.1f}, {100 * hi:+.1f}].\n")
    return out, {"seeds": seeds, "metrics": metrics}


def interaction_figure(runs_dir, out_dir):
    """Accuracy of concat and comm at same vs different resolution (mean ± std over seeds)."""
    metrics = {m: load_metrics(runs_dir, *m) for m in H2_MODELS}
    seeds = sorted(set.intersection(*(set(v) for v in metrics.values())))
    if not seeds:
        return None
    plt = _plt()
    keys = [("overall", "Overall"), ("OPEN", "Open"), ("CLOSED", "Closed")]
    fig, axes = plt.subplots(1, len(keys), figsize=(8, 2.8), sharey=False)
    x = np.array([0, 1])
    for ax, (key, title) in zip(axes, keys):
        for model_pair, label, color in (((CONCAT_SAME, CONCAT), "concat", "#eb6834"),
                                         ((COMM_SAME, COMM), "comm (ours)", "#2a78d6")):
            vals = np.array([[100 * acc_of(metrics[m][s]["test"], key) for m in model_pair]
                             for s in seeds])
            ax.errorbar(x, vals.mean(0), yerr=vals.std(0, ddof=1) if len(seeds) > 1 else None,
                        color=color, marker="o", markersize=5, linewidth=2, capsize=3,
                        label=label)
        ax.set_xticks(x, ["same res\n224/224", "different res\n224/448"])
        ax.set_xlim(-0.4, 1.4)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", color="#eee", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("test accuracy (%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"H2: does communication gain more when the experts see different resolutions? "
                 f"({len(seeds)} seeds)", fontsize=9.5)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "h2_interaction.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# =============================================================================
# Main
# =============================================================================

def figure_link(path, out):
    rel = os.path.relpath(path, os.path.dirname(out)).replace(os.sep, "/")
    return f"![{os.path.basename(path)}]({rel})\n"


def write(path, parts):
    text = "\n".join(parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


def main():
    cfg = load_config(DEFAULT_CONFIG)
    parser = argparse.ArgumentParser(description="H1 and H2 analyses")
    parser.add_argument("--runs_dir", default=cfg["paths"]["runs_dir"])
    parser.add_argument("--out_dir", default=os.path.join(REPO, "results"))
    parser.add_argument("--only", nargs="*", default=["h1", "h2"])
    args = parser.parse_args()
    runs, fig_dir = args.runs_dir, os.path.join(args.out_dir, "figures")

    if "h1" in args.only:
        out = os.path.join(args.out_dir, "h1.md")
        parts = ["# H1: communication vs parameter-matched concatenation (test set)\n",
                 "concat_matched has the same trainable parameters as comm (within 0.03%): each "
                 "expert refines its own tokens with a question-conditioned residual MLP, but the "
                 "experts never exchange information. n = 913 test questions (open 536, closed "
                 "377). joint_attn is an extra control (attention over both experts' tokens).\n",
                 "## Accuracy\n", accuracy_tables(runs, H1_MODELS, H1_PAIRS),
                 "## Paired tests\n", paired_tables(runs, H1_PAIRS),
                 "## Cost\n", cost_table(runs)]
        path = category_figure(runs, fig_dir, H1_PAIRS, "h1_category_diff.png",
                               "accuracy difference (pp)",
                               "H1: communication vs concatenation (test, mean ± std)")
        if path:
            parts += ["## Figure\n", figure_link(path, out)]
        write(out, parts)

    if "h2" in args.only:
        out = os.path.join(args.out_dir, "h2.md")
        text, _ = interaction(runs)
        parts = ["# H2: is communication more useful with different-resolution views? "
                 "(test set)\n",
                 "Different resolution: global 224 px (16x16 tokens) + local 448 px (32x32). "
                 "Same resolution: both experts 224 px (16x16), i.e. the two experts see "
                 "identical features and differ only in their own projections.\n",
                 "## Accuracy\n", accuracy_tables(runs, H2_MODELS, H2_PAIRS),
                 "## Interaction\n", text,
                 "## Paired tests\n", paired_tables(runs, H2_PAIRS)]
        figs = [interaction_figure(runs, fig_dir),
                category_figure(runs, fig_dir, H2_PAIRS, "h2_category_gain.png",
                                "comm − concat (pp)",
                                "H2: gain of communication over concat by resolution setting")]
        parts.append("## Figures\n")
        parts += [figure_link(p, out) for p in figs if p]
        write(out, parts)


if __name__ == "__main__":
    main()
