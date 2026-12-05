"""H3: does conditioning the communication on the question help?

    python -m src.h3                        # everything -> results/h3.md + results/figures/h3_*.png
    python -m src.h3 --only accuracy paired # just some parts

H3 (milestone report): under identical visual inputs and architecture, question-conditioned
communication ("comm", Eq. 1 with Q = (H_i + z) W_Q) beats question-independent
communication ("comm_noq", Q = H_i W_Q), with question-conditioned pooling and the answer
head unchanged. Both have exactly the same parameters and start from the same initial
weights for the same seed, so the only difference is whether z enters the messages.
comm_qindep (no z AND no attention) is reported as a weaker, older control.

Parts:
1. accuracy   test accuracy per model (overall / open / closed / per content type) and the
              paired difference ours - control per seed.
2. paired     per-seed and pooled McNemar tests, plus a question-level bootstrap 95% CI of
              the seed-averaged accuracy difference.
3. reliance   two test-time interventions on the trained models:
              - message removal: H_i <- LayerNorm(H_i)
              - question swap: the communication module gets the z of a random question about a
                DIFFERENT image (pooling and head keep the true z). Only a model whose messages
                use the question can be hurt; comm_noq is unaffected by construction.
4. attention  is the communication attention actually question-specific? For test images with
              several questions, compare the attention maps of pairs of questions on the same
              image (Jensen-Shannon divergence), split into same-category / different-category
              pairs.
5. figures    per-category accuracy difference plot and one image with several questions.
"""
import argparse
import itertools
import json
import math
import os
import statistics
import textwrap

import numpy as np
import torch

from src.analysis import (error_comparison, find_runs, mcnemar_p, message_removal, pct,
                          read_preds, table)
from src.evaluate import accuracy_report
from src.train import DEFAULT_CONFIG, REPO, load_config, load_run
from src.utils import to_device

OURS, CONTROL, WEAK = ("main", "comm"), ("h3", "comm_noq"), ("main", "comm_qindep")
OURS_R2, CONTROL_R2 = ("ablations", "comm_r2"), ("h3", "comm_noq_r2")
MODELS = [OURS, CONTROL, WEAK, OURS_R2, CONTROL_R2]
# (label, ours, control)
PAIRS = [("1 round", OURS, CONTROL), ("2 rounds", OURS_R2, CONTROL_R2),
         ("1 round, weak control", OURS, WEAK)]
COLORS = {"comm": "#2a78d6", "comm_noq": "#eb6834", "comm_qindep": "#1baf7a"}


def load_metrics(runs_dir, exp, name):
    """{seed: metrics.json contents}"""
    out = {}
    for seed, run_dir in find_runs(runs_dir, exp, name).items():
        with open(os.path.join(run_dir, "metrics.json")) as f:
            out[seed] = json.load(f)
    return out


def acc_of(report, key):
    if key == "overall":
        return report["overall"]["acc"]
    if key in ("OPEN", "CLOSED"):
        return report["answer_type"][key]["acc"]
    return report["content_type"][key]["acc"]


def diff_pct(values):
    """Signed "mean ± std" in percentage points."""
    values = [100 * v for v in values]
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:+.1f}"
    return f"{statistics.mean(values):+.1f} ± {statistics.stdev(values):.1f}"


# =============================================================================
# 1. Accuracy
# =============================================================================

def accuracy_tables(runs_dir, models=MODELS, pairs=PAIRS):
    keys = ["overall", "OPEN", "CLOSED"]
    rows = []
    for exp, name in models:
        m = load_metrics(runs_dir, exp, name)
        if not m:
            continue
        rows.append([name, len(m), f"{next(iter(m.values()))['trainable_params']:,}",
                     pct([r["val"]["overall"]["acc"] for r in m.values()])]
                    + [pct([acc_of(r["test"], k) for r in m.values()]) for k in keys])
    out = table(["model", "seeds", "params", "val overall", "test overall", "open", "closed"],
                rows)

    diff_rows, cat_rows = [], []
    for label, a, b in pairs:
        ma, mb = load_metrics(runs_dir, *a), load_metrics(runs_dir, *b)
        seeds = sorted(set(ma) & set(mb))
        if not seeds:
            continue
        categories = sorted(ma[seeds[0]]["test"]["content_type"])
        d = {k: [acc_of(ma[s]["test"], k) - acc_of(mb[s]["test"], k) for s in seeds]
             for k in keys + categories}
        wins = sum(x > 0 for x in d["overall"])
        diff_rows.append([f"{a[1]} - {b[1]}", label, len(seeds), f"{wins}/{len(seeds)}"]
                         + [diff_pct(d[k]) for k in keys])
        n = next(iter(ma.values()))["test"]["content_type"]
        cat_rows.append([f"{a[1]} - {b[1]}"] + [diff_pct(d[c]) for c in categories])
        cat_header = ["pair"] + [f"{c} ({n[c]['n']})" for c in categories]
    if diff_rows:
        out += ("\nPaired difference (percentage points), same seeds; wins = seeds where ours "
                "is higher.\n\n" + table(["pair", "setting", "seeds", "wins", "overall",
                                         "open", "closed"], diff_rows))
        out += "\nPaired difference by content type (pp, n in header).\n\n" + table(
            cat_header, cat_rows)
    return out


# =============================================================================
# 2. Paired statistics
# =============================================================================

def correctness_matrix(runs_dir, exp, name, seeds):
    """[seeds, questions] 0/1 array of test correctness, plus the prediction rows of seed 0."""
    runs = find_runs(runs_dir, exp, name)
    rows = [read_preds(runs[s]) for s in seeds]
    return np.array([[p["correct"] for p in r] for r in rows], dtype=float), rows[0]


def bootstrap_ci(a, b, n_boot=10000, seed=0):
    """95% CI of mean accuracy(a) - accuracy(b), averaged over seeds, resampling questions.
    a, b: [seeds, questions] correctness matrices."""
    per_question = a.mean(0) - b.mean(0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_question), size=(n_boot, len(per_question)))
    boots = per_question[idx].mean(1)
    return per_question.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def paired_tables(runs_dir, pairs=PAIRS):
    parts = []
    summary = []
    for label, a, b in pairs:
        results = error_comparison(runs_dir, a, b)
        if not results:
            continue
        seeds = [r["seed"] for r in results]
        per_seed = table(["seed", "corrected", "introduced", "net", "McNemar p"],
                         [[r["seed"], r["corrected"], r["introduced"],
                           f"{r['corrected'] - r['introduced']:+d}", f"{r['p']:.3f}"]
                          for r in results])
        corrected = sum(r["corrected"] for r in results)
        introduced = sum(r["introduced"] for r in results)
        A, rows = correctness_matrix(runs_dir, *a, seeds)
        B, _ = correctness_matrix(runs_dir, *b, seeds)
        mean, lo, hi = bootstrap_ci(A, B)
        subsets = {"OPEN": [r["answer_type"] == "OPEN" for r in rows],
                   "CLOSED": [r["answer_type"] == "CLOSED" for r in rows]}
        sub_ci = {k: bootstrap_ci(A[:, np.array(m)], B[:, np.array(m)])
                  for k, m in subsets.items()}
        summary.append([f"{a[1]} - {b[1]}", label, len(seeds), corrected, introduced,
                        f"{mcnemar_p(corrected, introduced):.3f}",
                        f"{100 * mean:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"]
                       + [f"{100 * m:+.1f} [{100 * l:+.1f}, {100 * h:+.1f}]"
                          for m, l, h in sub_ci.values()])
        parts.append(f"**{a[1]} vs {b[1]}** ({label}; corrected = {b[1]} wrong and {a[1]} "
                     f"right, introduced = the reverse)\n\n" + per_seed)
    if not summary:
        return "No paired runs yet.\n"
    head = ("Pooled over seeds. The pooled McNemar test treats every (seed, question) pair as "
            "independent, so it is optimistic; the bootstrap resamples questions (10,000 draws) "
            "on the seed-averaged correctness and is the main evidence.\n\n"
            + table(["pair", "setting", "seeds", "corrected", "introduced", "pooled McNemar p",
                     "diff overall [95% CI]", "open [95% CI]", "closed [95% CI]"], summary))
    return head + "\n" + "\n".join(parts)


# =============================================================================
# 3. Reliance on messages and on the question inside the messages
# =============================================================================

def other_image_questions(split, seed=0):
    """For each question, the index of a random question about a different image."""
    rng = np.random.default_rng(seed)
    img = np.array([r["img_id"] for r in split.records])
    out = np.empty(len(img), dtype=np.int64)
    for k in range(len(img)):
        candidates = np.flatnonzero(img != img[k])
        out[k] = rng.choice(candidates)
    return torch.from_numpy(out)


@torch.no_grad()
def predict_swapped(model, split, donor, batch_size=256):
    """Predictions when ONLY the communication module sees question donor[k] instead of k."""
    device = next(model.parameters()).device
    model.eval()
    middle = model.middle
    preds = []
    try:
        for start in range(0, len(split), batch_size):
            idx = torch.arange(start, min(start + batch_size, len(split)))
            batch = to_device(split.batch(idx, model.inputs), device)
            z_other = model.q_proj(split.question[donor[idx]].float().to(device))
            original = type(middle).forward
            middle.forward = lambda H, z, _f=original, _m=middle, _z=z_other: _f(_m, H, _z)
            logits, _ = model(batch)
            preds.append(logits.argmax(-1).cpu())
    finally:
        middle.__dict__.pop("forward", None)
    return torch.cat(preds)


def question_swap(runs_dir, models=(OURS, CONTROL, OURS_R2, CONTROL_R2), n_draws=3):
    rows = []
    for exp, name in models:
        runs = find_runs(runs_dir, exp, name)
        if not runs:
            continue
        full, swapped = [], []
        for run_dir in runs.values():
            model, splits, _ = load_run(run_dir)
            test = splits["test"]
            with torch.no_grad():
                full.append(accuracy_report(predict_swapped(
                    model, test, torch.arange(len(test))), test))
            swapped.append(statistics.mean(
                accuracy_report(predict_swapped(model, test, other_image_questions(test, d)),
                                test)["overall"]["acc"] for d in range(n_draws)))
        rows.append([name, len(runs), pct([r["overall"]["acc"] for r in full]), pct(swapped),
                     diff_pct([r["overall"]["acc"] - s for r, s in zip(full, swapped)])])
    if not rows:
        return "No runs yet.\n"
    return table(["model", "seeds", "test overall", "messages get another image's question",
                  "drop (pp)"], rows)


def removal_section(runs_dir):
    rows = message_removal(runs_dir, [OURS, CONTROL, WEAK, OURS_R2, CONTROL_R2])
    if not rows:
        return "No runs yet.\n"
    out = []
    for r in rows:
        full = [x["overall"]["acc"] for x in r["full"]]
        removed = [x["overall"]["acc"] for x in r["removed"]]
        out.append([r["model"], r["seeds"], pct(full), pct(removed),
                    diff_pct([a - b for a, b in zip(full, removed)])])
    return table(["model", "seeds", "test overall", "without messages", "drop (pp)"], out)


# =============================================================================
# 4. Is the communication attention question-specific?
# =============================================================================

def js_divergence(p, q, eps=1e-12):
    """Jensen-Shannon divergence (bits) along the last dim. p, q: [..., n] distributions."""
    m = 0.5 * (p + q)

    def kl(a, b):
        return (a * (torch.log2(a + eps) - torch.log2(b + eps))).sum(-1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


@torch.no_grad()
def attention_for(model, split, idx):
    """Last-round attention for the questions idx, on CPU:
        raw[e]    : [len(idx), n_recv, n_send] communication attention of receiving expert e
        looked[e] : [len(idx), n_send] pooling-weighted map  sum_t pool_attn[t] * comm_attn[t, :]
                    ("where expert e looked in the other expert's tokens")."""
    device = next(model.parameters()).device
    model.eval()
    model.middle.keep_attn = True
    try:
        _, info = model(to_device(split.batch(idx, model.inputs), device))
    finally:
        model.middle.keep_attn = False
    last = info["comm_attn"][-1]
    raw = {e: last[e].cpu() for e in last}
    looked = {e: (info["pool_attn"][e].unsqueeze(-1) * last[e]).sum(1).cpu() for e in last}
    return raw, looked


def attention_maps(model, split, batch_size=64):
    """Pooling-weighted maps looked[e] [N, n_send] for the whole split (small enough to keep;
    the raw maps are ~1 GB per expert on the real test set, so they are not stored)."""
    looked = {"global": [], "local": []}
    for start in range(0, len(split), batch_size):
        _, lk = attention_for(model, split, torch.arange(start, min(start + batch_size,
                                                                     len(split))))
        for e in looked:
            looked[e].append(lk[e])
    return {e: torch.cat(v) for e, v in looked.items()}


def image_groups(split):
    """img_id -> question indices, in test order."""
    by_img = {}
    for k, r in enumerate(split.records):
        by_img.setdefault(r["img_id"], []).append(k)
    return by_img


def same_image_pairs(split):
    """All pairs (k, l) of different question texts about the same image."""
    pairs = []
    for ks in image_groups(split).values():
        for k, l in itertools.combinations(ks, 2):
            q_k = split.records[k]["question"].strip().lower()
            q_l = split.records[l]["question"].strip().lower()
            if q_k != q_l:
                pairs.append((k, l))
    return pairs


def pair_divergences(model, split):
    """For every same-image question pair: (JS of raw message attention averaged over
    receiving tokens, JS of the pooled look), both averaged over the two receiving experts.
    Computed one image at a time to keep memory small."""
    pairs = same_image_pairs(split)
    wanted = {}
    for k, l in pairs:
        wanted.setdefault(split.records[k]["img_id"], []).append((k, l))
    js_raw, js_look, order = [], [], []
    for img, ks in image_groups(split).items():
        if img not in wanted:
            continue
        raw, looked = attention_for(model, split, torch.tensor(ks))
        pos = {k: p for p, k in enumerate(ks)}
        a = torch.tensor([pos[k] for k, _ in wanted[img]])
        b = torch.tensor([pos[l] for _, l in wanted[img]])
        js_raw.append(sum(js_divergence(raw[e][a], raw[e][b]).mean(-1) for e in raw) / 2)
        js_look.append(sum(js_divergence(looked[e][a], looked[e][b]) for e in looked) / 2)
        order += wanted[img]
    return order, torch.cat(js_raw), torch.cat(js_look)


def attention_specificity(runs_dir, models=(OURS, CONTROL, OURS_R2, CONTROL_R2)):
    """Mean JS divergence between attention maps of two questions about the same image."""
    rows, n_pairs, n_same = [], 0, 0
    for exp, name in models:
        runs = find_runs(runs_dir, exp, name)
        if not runs:
            continue
        stats = {key: [] for key in ("raw_same", "raw_diff", "look_same", "look_diff")}
        for run_dir in runs.values():
            model, splits, _ = load_run(run_dir)
            test = splits["test"]
            pairs, js_raw, js_look = pair_divergences(model, test)
            same = torch.tensor([test.content_type[a] == test.content_type[b] for a, b in pairs])
            n_pairs, n_same = len(pairs), int(same.sum())
            stats["raw_same"].append(js_raw[same].mean().item())
            stats["raw_diff"].append(js_raw[~same].mean().item())
            stats["look_same"].append(js_look[same].mean().item())
            stats["look_diff"].append(js_look[~same].mean().item())

        def fmt(v):
            if len(v) == 1:
                return f"{v[0]:.3f}"
            return f"{statistics.mean(v):.3f} ± {statistics.stdev(v):.3f}"
        rows.append([name, len(runs), fmt(stats["raw_same"]), fmt(stats["raw_diff"]),
                     fmt(stats["look_same"]), fmt(stats["look_diff"])])
    if not rows:
        return "No runs yet.\n"
    intro = (f"Pairs of different questions about the same test image: {n_pairs} "
             f"({n_same} same content type, {n_pairs - n_same} different). Jensen-Shannon "
             "divergence in bits (0 = identical, 1 = disjoint), last round, averaged over both "
             "receiving experts. *Message attention* = the cross-attention of every receiving "
             "token (averaged over tokens); *pooled look* = the cross-attention weighted by the "
             "receiving expert's question-conditioned pooling, i.e. where the expert effectively "
             "looked in the other expert. comm_noq's message attention cannot depend on the "
             "question (0 by construction); its pooled look can, through pooling only.\n\n")
    return intro + table(["model", "seeds", "message attn: same type", "message attn: diff type",
                          "pooled look: same type", "pooled look: diff type"], rows)


# =============================================================================
# 5. Figures
# =============================================================================

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888", "axes.labelcolor": "#333",
                         "xtick.color": "#555", "ytick.color": "#555"})
    return plt


def category_figure(runs_dir, out_dir, pairs=PAIRS[:2], filename="h3_category_diff.png",
                    ylabel="comm − comm_noq (pp)",
                    title="H3: gain from question-conditioned messages (test, mean ± std)",
                    min_n=20):
    """Paired accuracy difference ours - control per content type, one bar series per pair.
    Content types with fewer than min_n test questions (Shape, n = 7) are left out: one
    question there is 14 pp, which would set the axis for the whole figure."""
    plt = _plt()
    series = []
    for label, a, b in pairs:
        ma, mb = load_metrics(runs_dir, *a), load_metrics(runs_dir, *b)
        seeds = sorted(set(ma) & set(mb))
        if not seeds:
            continue
        categories = sorted(c for c, r in ma[seeds[0]]["test"]["content_type"].items()
                            if r["n"] >= min_n)
        dropped = sorted(c for c, r in ma[seeds[0]]["test"]["content_type"].items()
                         if r["n"] < min_n)
        groups = ["overall", "OPEN", "CLOSED"] + categories
        d = np.array([[100 * (acc_of(ma[s]["test"], g) - acc_of(mb[s]["test"], g))
                       for g in groups] for s in seeds])
        n = ma[seeds[0]]["test"]
        counts = [n["overall"]["n"]] + [n["answer_type"][g]["n"] for g in ("OPEN", "CLOSED")] \
            + [n["content_type"][c]["n"] for c in categories]
        series.append((f"{a[1]} − {b[1]}", d, len(seeds)))
    if not series:
        return None

    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(groups))
    width = 0.78 / len(series)
    shades = ["#2a78d6", "#86b6ef", "#eb6834"]
    for i, (label, d, n_seeds) in enumerate(series):
        offset = (i - (len(series) - 1) / 2) * width
        mean = d.mean(0)
        std = d.std(0, ddof=1) if len(d) > 1 else np.zeros_like(mean)
        ax.bar(x + offset, mean, width, color=shades[i], label=label,
               yerr=std, error_kw={"elinewidth": 1, "capsize": 2, "ecolor": "#555"})
    ax.axhline(0, color="#333", linewidth=0.8)
    ax.axvline(2.5, color="#ccc", linewidth=0.8, linestyle="--")
    ax.set_xticks(x, [f"{g.capitalize() if g.isupper() else g}\n(n={c})"
                      for g, c in zip(groups, counts)], fontsize=7.5)
    ax.set_ylabel(ylabel)
    seeds_used = sorted({n_seeds for _, _, n_seeds in series})
    ax.set_title(f"{title}, {'/'.join(map(str, seeds_used))} seeds", fontsize=9.5, pad=24)
    if dropped:
        ax.text(1.0, -0.28, f"not shown (n < {min_n}): {', '.join(dropped)}",
                transform=ax.transAxes, ha="right", fontsize=7, color="#777")
    ax.grid(axis="y", color="#eee", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, ncol=min(3, len(series)), loc="lower center",
              bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.2)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


@torch.no_grad()
def example_figure(runs_dir, slake_root, out_dir, seed=0, max_questions=3):
    """One test image, several questions: where the global expert looked in the local tokens
    (pooling-weighted message attention), for comm and comm_noq."""
    from PIL import Image
    plt = _plt()
    ours, ctrl = find_runs(runs_dir, *OURS), find_runs(runs_dir, *CONTROL)
    if seed not in ours or seed not in ctrl:
        return None
    m_ours, splits, _ = load_run(ours[seed])
    m_ctrl, _, _ = load_run(ctrl[seed])
    test = splits["test"]
    p_ours, p_ctrl = read_preds(ours[seed]), read_preds(ctrl[seed])
    look_ours = attention_maps(m_ours, test)
    look_ctrl = attention_maps(m_ctrl, test)

    # Image with the most distinct content types where comm is right on every chosen question,
    # comm_noq is wrong on at least one, and comm's maps differ the most between questions.
    by_img = image_groups(test)
    best, best_score = None, -1.0
    for ks in by_img.values():
        chosen, seen = [], set()
        for k in ks:
            if p_ours[k]["correct"] and test.content_type[k] not in seen:
                chosen.append(k)
                seen.add(test.content_type[k])
        chosen = chosen[:max_questions]
        if len(chosen) < 2 or all(p_ctrl[k]["correct"] for k in chosen):
            continue
        score = statistics.mean(js_divergence(look_ours["global"][a], look_ours["global"][b]).item()
                                for a, b in itertools.combinations(chosen, 2))
        if score > best_score:
            best, best_score = chosen, score
    if best is None:
        return None

    rec0 = test.records[best[0]]
    img = Image.open(os.path.join(slake_root, "imgs", rec0["img_name"])).convert("L")
    img = np.asarray(img.resize((448, 448)))

    def grid(w):
        return w.reshape(math.isqrt(w.numel()), -1).numpy()

    fig, axes = plt.subplots(2, len(best), figsize=(3.3 * len(best), 7.6))
    axes = np.array(axes).reshape(2, len(best))
    for col, k in enumerate(best):
        rec = test.records[k]
        for row, (name, look, preds) in enumerate((("comm (ours)", look_ours, p_ours),
                                                   ("comm_noq", look_ctrl, p_ctrl))):
            ax = axes[row, col]
            ax.imshow(img, cmap="gray")
            ax.imshow(grid(look["global"][k]), cmap="magma", alpha=0.5,
                      extent=(0, 448, 448, 0), interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            mark = "✓" if preds[k]["correct"] else "✗"
            ax.set_xlabel(f"{name}: {preds[k]['pred']} {mark}", fontsize=8)
            if row == 0:
                ax.set_title(f"[{rec['content_type']}] {rec['question'][:48]}\n"
                             f"answer: {rec['answer']}", fontsize=8)
    fig.suptitle("Where the global expert reads the local expert (pooling-weighted message "
                 "attention)", fontsize=9.5)
    fig.tight_layout(h_pad=1.5, w_pad=1.0)
    path = os.path.join(out_dir, f"h3_example_seed{seed}.png")
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


# =============================================================================
# Main
# =============================================================================

PARTS = ["accuracy", "paired", "reliance", "attention", "figures"]


def main():
    cfg = load_config(DEFAULT_CONFIG)
    parser = argparse.ArgumentParser(description="H3 analysis")
    parser.add_argument("--runs_dir", default=cfg["paths"]["runs_dir"])
    parser.add_argument("--slake_root", default=r"C:\medvqa_data\SLAKE")
    parser.add_argument("--out", default=os.path.join(REPO, "results", "h3.md"))
    parser.add_argument("--only", nargs="*", default=PARTS)
    args = parser.parse_args()
    runs, fig_dir = args.runs_dir, os.path.join(os.path.dirname(args.out), "figures")

    parts = ["# H3: question-conditioned vs question-independent communication (test set)\n",
             "comm: Q = (H_i + z) W_Q (ours). comm_noq: Q = H_i W_Q, everything else identical "
             "(same parameters, same initial weights per seed). comm_qindep: older, weaker "
             "control without z and without attention. n = 913 test questions (open 536, "
             "closed 377).\n"]
    if "accuracy" in args.only:
        parts += ["## Accuracy\n", accuracy_tables(runs)]
    if "paired" in args.only:
        parts += ["## Paired tests\n", paired_tables(runs)]
    if "reliance" in args.only:
        parts += ["## Do the messages matter?\n",
                  "Message removal at test time (H_i <- LayerNorm(H_i)).\n", removal_section(runs),
                  "\nQuestion swap at test time: the communication module receives the question "
                  "vector of a random question about a different image; pooling and the answer "
                  "head keep the true question (mean of 3 draws).\n", question_swap(runs)]
    if "attention" in args.only:
        parts += ["## Is the communication attention question-specific?\n",
                  attention_specificity(runs)]
    if "figures" in args.only:
        parts.append("## Figures\n")
        for path in (category_figure(runs, fig_dir),
                     example_figure(runs, args.slake_root, fig_dir)):
            if path:
                rel = os.path.relpath(path, os.path.dirname(args.out)).replace(os.sep, "/")
                parts.append(f"![{os.path.basename(path)}]({rel})\n")

    text = "\n".join(parts)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
