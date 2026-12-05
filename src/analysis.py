"""Step 7: does the model actually use the information the experts exchange?

    python -m src.analysis                         # everything -> results/analysis.md
    python -m src.analysis --only removal errors   # just some parts

Runs four analyses on the trained runs (whatever exists in runs_dir):

1. Message removal: test the trained communication models with the message term switched
   off (H_i <- LayerNorm(H_i)). A big accuracy drop means predictions depend on messages.
2. Region masking: on test questions that name an annotated organ, blank that organ's
   bounding box in the image and re-encode it with the frozen DINOv2. Compare with blanking
   a same-size box at a random place. A bigger drop for the organ box means the model
   relies on that region.
3. Error comparison: for two models trained with the same seed, count the questions the
   first fixes (other wrong, this right) and breaks (other right, this wrong), with an
   exact McNemar test per seed.
4. Attention figures: test questions that ours ("comm") gets right and concat gets wrong,
   with where each model looked in the image.
"""
import argparse
import glob
import json
import math
import os
import re
import statistics

import numpy as np
import torch

from src.evaluate import accuracy_report
from src.train import DEFAULT_CONFIG, REPO, load_config, load_run
from src.utils import to_device

# Which runs each analysis looks at, as (experiment folder, run name)
REMOVAL_RUNS = [("main", "comm"), ("main", "comm_qindep"), ("main", "joint_attn"),
                ("ablations", "comm_r2"), ("ablations", "comm_same_res")]
MASKING_RUNS = [("baselines", "concat"), ("main", "concat_matched"), ("main", "comm_qindep"),
                ("main", "joint_attn"), ("main", "comm")]
# (model A, model B): how many of B's errors does A fix, and how many new ones does it make
COMPARISONS = [(("main", "comm"), ("baselines", "concat")),
               (("main", "comm"), ("main", "concat_matched")),
               (("main", "comm"), ("main", "comm_qindep")),
               (("main", "comm"), ("main", "joint_attn"))]
MASKED_CACHE = r"C:\medvqa_data\features\masked_test.npz"


# =============================================================================
# Helpers
# =============================================================================

def find_runs(runs_dir, exp, name):
    """{seed: run folder} for finished runs named <exp>/<name>_seed<N>."""
    found = {}
    for path in glob.glob(os.path.join(runs_dir, exp, f"{name}_seed*")):
        match = re.fullmatch(rf"{re.escape(name)}_seed(\d+)", os.path.basename(path))
        if match and os.path.exists(os.path.join(path, "metrics.json")):
            found[int(match.group(1))] = path
    return dict(sorted(found.items()))


@torch.no_grad()
def predict_with(model, split, transform=None, batch_size=256):
    """Like evaluate.predict, but can change each batch first (e.g. swap in masked features)."""
    device = next(model.parameters()).device
    model.eval()
    preds = []
    for batch in split.batches(batch_size, model.inputs):
        if transform is not None:
            batch = transform(batch)
        logits, _ = model(to_device(batch, device))
        preds.append(logits.argmax(-1).cpu())
    return torch.cat(preds)


def pct(values):
    """Format accuracies as "mean ± std" in percent ("-" if empty)."""
    values = [100 * v for v in values]
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.1f}"
    return f"{statistics.mean(values):.1f} ± {statistics.stdev(values):.1f}"


def mcnemar_p(b, c):
    """Exact two-sided McNemar p-value from the two disagreement counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def table(header, rows):
    """Markdown table from a header list and a list of row lists."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


# =============================================================================
# 1. Message removal
# =============================================================================

def message_removal(runs_dir, models=REMOVAL_RUNS):
    """Test accuracy reports with and without messages, for every seed of every model."""
    rows = []
    for exp, name in models:
        runs = find_runs(runs_dir, exp, name)
        if not runs:
            continue
        full, removed = [], []
        for run_dir in runs.values():
            model, splits, _ = load_run(run_dir)
            test = splits["test"]
            full.append(accuracy_report(predict_with(model, test), test))
            model.middle.remove_messages = True
            removed.append(accuracy_report(predict_with(model, test), test))
        rows.append({"model": name, "seeds": len(runs), "full": full, "removed": removed})
    return rows


def accuracies(reports, key):
    """Accuracy per report for "overall" or an answer type ("OPEN" / "CLOSED")."""
    if key == "overall":
        return [r["overall"]["acc"] for r in reports]
    return [r["answer_type"][key]["acc"] for r in reports]


def removal_table(rows):
    if not rows:
        return "No communication runs found yet.\n"
    out = []
    for r in rows:
        drop = {key: [a - b for a, b in zip(accuracies(r["full"], key),
                                            accuracies(r["removed"], key))]
                for key in ("overall", "OPEN", "CLOSED")}
        out.append([r["model"], r["seeds"], pct(accuracies(r["full"], "overall")),
                    pct(accuracies(r["removed"], "overall")), pct(drop["overall"]),
                    pct(drop["OPEN"]), pct(drop["CLOSED"])])
    return table(["model", "seeds", "test overall", "without messages", "drop", "open drop",
                  "closed drop"], out)


# =============================================================================
# 2. Region masking
# =============================================================================

def load_objects(slake_root, records):
    """img_name -> [(organ name, box)] from SLAKE's detection.json files.
    Boxes are (x0, y0, x1, y1) as fractions of the image width and height."""
    from PIL import Image
    objects = {}
    for name in sorted({r["img_name"] for r in records}):
        folder = os.path.join(slake_root, "imgs", os.path.dirname(name))
        det_path = os.path.join(folder, "detection.json")
        if not os.path.exists(det_path):
            objects[name] = []
            continue
        with Image.open(os.path.join(slake_root, "imgs", name)) as im:
            width, height = im.size
        with open(det_path) as f:
            detections = json.load(f)
        objects[name] = [(organ, (x / width, y / height, (x + w) / width, (y + h) / height))
                         for det in detections for organ, (x, y, w, h) in det.items()]
    return objects


def matched_boxes(question, objects):
    """Boxes of the annotated organs the question mentions. Tries the full organ name
    first, then just its last word (so "kidney" matches both "left kidney" and "right kidney")."""
    q = " " + re.sub(r"[^a-z ]", " ", question.lower()) + " "
    full_name = [box for organ, box in objects if f" {organ.lower()} " in q]
    if full_name:
        return full_name
    return [box for organ, box in objects if f" {organ.lower().split()[-1]} " in q]


def random_like(box, rng):
    """A box with the same size at a random place in the image."""
    width, height = min(box[2] - box[0], 1.0), min(box[3] - box[1], 1.0)
    x0, y0 = rng.uniform(0, 1 - width), rng.uniform(0, 1 - height)
    return (x0, y0, x0 + width, y0 + height)


def masking_sets(split, objects, rng_seed=0, n_random=3):
    """Pick the questions that name an annotated organ.
    Returns (question indices, organ boxes per question, n_random lists of random boxes)."""
    rng = np.random.default_rng(rng_seed)
    keep, relevant, random_sets = [], [], [[] for _ in range(n_random)]
    for k, r in enumerate(split.records):
        boxes = matched_boxes(r["question"], objects.get(r["img_name"], []))
        if not boxes:
            continue
        keep.append(k)
        relevant.append(boxes)
        for random_set in random_sets:
            random_set.append([random_like(b, rng) for b in boxes])
    return keep, relevant, random_sets


class Subset:
    """A FeatureSplit restricted to the question indices `keep`.
    Each batch also carries "pos": the position of each question inside the subset."""

    def __init__(self, split, keep):
        self.split = split
        self.keep = torch.tensor(keep)
        self.labels = split.labels[self.keep]
        self.answer_type = [split.answer_type[k] for k in keep]
        self.content_type = [split.content_type[k] for k in keep]
        self.records = [split.records[k] for k in keep]

    def __len__(self):
        return len(self.keep)

    def batches(self, batch_size, inputs=("global", "local")):
        for start in range(0, len(self.keep), batch_size):
            batch = self.split.batch(self.keep[start:start + batch_size], inputs)
            batch["pos"] = torch.arange(start, min(start + batch_size, len(self.keep)))
            yield batch


def masked_pixels(path, size, boxes):
    """The normalized image with every box set to 0 (= the average ImageNet colour)."""
    from src.extract_features import load_image
    pixels = load_image(path, size)
    for x0, y0, x1, y1 in boxes:
        col0, row0 = int(max(0, x0) * size), int(max(0, y0) * size)
        col1, row1 = math.ceil(min(1, x1) * size), math.ceil(min(1, y1) * size)
        pixels[:, row0:max(row1, row0 + 1), col0:max(col1, col0 + 1)] = 0
    return pixels


@torch.inference_mode()
def build_masked_cache(path, slake_root, records, keep, conditions, sizes=(224, 448),
                       batch_size=8):
    """Re-encode the kept test images with boxes blanked, using the frozen DINOv2.

    conditions = {condition name: box list per kept question}. Masking has to happen on
    the pixels, not on the cached tokens: every DINOv2 token already contains information
    from the whole image, including the masked region.
    """
    from src.extract_features import load_image_encoder
    model = load_image_encoder()
    out = {"qid": np.array([records[k]["qid"] for k in keep])}
    for condition, box_lists in conditions.items():
        for size in sizes:
            feats = []
            for start in range(0, len(keep), batch_size):
                pixels = torch.stack([
                    masked_pixels(os.path.join(slake_root, "imgs", records[k]["img_name"]),
                                  size, boxes)
                    for k, boxes in zip(keep[start:start + batch_size],
                                        box_lists[start:start + batch_size])])
                tokens = model(pixel_values=pixels).last_hidden_state[:, 1:]   # drop CLS
                feats.append(tokens.numpy().astype(np.float16))
            out[f"{condition}_{size}"] = np.concatenate(feats)
            print(f"masked cache: {condition} {size}px done", flush=True)
    np.savez(path, **out)


def replace_transform(cache, condition):
    """Batch transform that swaps in the pre-encoded masked tokens for each expert.
    The number of tokens tells which resolution an expert uses (256 -> 224 px, 1024 -> 448 px)."""
    by_num_tokens = {cache[key].shape[1]: torch.from_numpy(cache[key])
                     for key in cache.files if key.startswith(condition + "_")}

    def transform(batch):
        for view in ("global", "local"):
            if view in batch:
                batch[view] = by_num_tokens[batch[view].shape[1]][batch["pos"]].float()
        return batch
    return transform


def region_masking(runs_dir, slake_root, models=MASKING_RUNS, n_random=3,
                   cache_path=MASKED_CACHE):
    """Accuracy with no mask, organ masked, and random box masked, per model and seed."""
    rows, info, cache, keep = [], {}, None, None
    for exp, name in models:
        runs = find_runs(runs_dir, exp, name)
        if not runs:
            continue
        results = {"none": [], "relevant": [], "random": []}
        for run_dir in runs.values():
            model, splits, _ = load_run(run_dir)
            test = splits["test"]

            if cache is None:      # first run: pick questions and build or load the cache
                objects = load_objects(slake_root, test.records)
                keep, relevant, random_sets = masking_sets(test, objects, n_random=n_random)
                conditions = {"relevant": relevant}
                for i, random_set in enumerate(random_sets):
                    conditions[f"random{i}"] = random_set
                if not os.path.exists(cache_path):
                    build_masked_cache(cache_path, slake_root, test.records, keep, conditions)
                cache = np.load(cache_path)
                assert cache["qid"].tolist() == [test.records[k]["qid"] for k in keep]
                info = {"n_questions": len(keep), "n_test": len(test)}

            subset = Subset(test, keep)

            def accuracy(transform):
                preds = predict_with(model, subset, transform)
                return accuracy_report(preds, subset)["overall"]["acc"]

            results["none"].append(accuracy(None))
            results["relevant"].append(accuracy(replace_transform(cache, "relevant")))
            results["random"].append(statistics.mean(
                accuracy(replace_transform(cache, f"random{i}")) for i in range(n_random)))
        rows.append({"model": name, "seeds": len(runs), **results})
    return rows, info


def masking_table(rows, info):
    if not rows:
        return "No runs found yet.\n"
    intro = (f"Test questions naming an annotated organ: n = {info['n_questions']} of "
             f"{info['n_test']}. Accuracy (%) with no masking, with the named organ's box "
             "blanked in the image (re-encoded by the frozen DINOv2), and with a same-size box "
             "at a random place (mean of 3 draws).\n\n")
    out = []
    for r in rows:
        gap = [a - b for a, b in zip(r["relevant"], r["random"])]
        out.append([r["model"], r["seeds"], pct(r["none"]), pct(r["relevant"]),
                    pct(r["random"]), pct(gap)])
    return intro + table(["model", "seeds", "no mask", "organ masked", "random box masked",
                          "organ - random"], out)


# =============================================================================
# 3. Error comparison
# =============================================================================

def read_preds(run_dir):
    with open(os.path.join(run_dir, "test_predictions.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def error_comparison(runs_dir, a, b):
    """Per shared seed: errors of model b that model a corrects, and new errors a introduces."""
    runs_a, runs_b = find_runs(runs_dir, *a), find_runs(runs_dir, *b)
    results = []
    for seed in sorted(set(runs_a) & set(runs_b)):
        preds_a, preds_b = read_preds(runs_a[seed]), read_preds(runs_b[seed])
        assert [p["qid"] for p in preds_a] == [p["qid"] for p in preds_b]
        corrected = [x for x, y in zip(preds_a, preds_b) if x["correct"] and not y["correct"]]
        introduced = [x for x, y in zip(preds_a, preds_b) if y["correct"] and not x["correct"]]

        by_category = {}             # category -> (corrected, introduced)
        for key in ("content_type", "answer_type"):
            for category in sorted({p[key] for p in preds_a}):
                by_category[category] = (sum(x[key] == category for x in corrected),
                                         sum(x[key] == category for x in introduced))
        results.append({"seed": seed, "corrected": len(corrected),
                        "introduced": len(introduced),
                        "p": mcnemar_p(len(corrected), len(introduced)), "by": by_category})
    return results


def error_table(a, b, results):
    name_a, name_b = a[1], b[1]
    if not results:
        return f"{name_a} vs {name_b}: no paired seeds yet.\n"
    intro = (f"**{name_a} vs {name_b}** (paired by seed; corrected = {name_b} wrong and "
             f"{name_a} right, introduced = the reverse)\n\n")
    per_seed = table(["seed", "corrected", "introduced", "net", "McNemar p"],
                     [[r["seed"], r["corrected"], r["introduced"],
                       f"{r['corrected'] - r['introduced']:+d}", f"{r['p']:.3f}"]
                      for r in results])
    categories = list(results[0]["by"])
    totals = [f"{sum(r['by'][c][0] for r in results)} / {sum(r['by'][c][1] for r in results)}"
              for c in categories]
    per_category = ("\nNet corrected per category, summed over seeds (corrected / introduced):"
                    "\n\n" + table(categories, [totals]))
    return intro + per_seed + per_category


# =============================================================================
# 4. Attention figures
# =============================================================================

@torch.no_grad()
def attention_figures(runs_dir, slake_root, out_dir, seed=0, n=6,
                      prefer=("Position", "Abnormality", "Size")):
    """Save a figure of up to n test questions that comm gets right and concat gets wrong."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    ours = find_runs(runs_dir, "main", "comm")
    base = find_runs(runs_dir, "baselines", "concat")
    if seed not in ours or seed not in base:
        return []

    # pick examples, preferring the categories where location matters most
    preds_ours, preds_base = read_preds(ours[seed]), read_preds(base[seed])
    picks = [k for k, (x, y) in enumerate(zip(preds_ours, preds_base))
             if x["correct"] and not y["correct"]]
    picks.sort(key=lambda k: (preds_ours[k]["content_type"] not in prefer, k))
    picks = picks[:n]
    if not picks:
        return []

    model_ours, splits, _ = load_run(ours[seed])
    model_base, _, _ = load_run(base[seed])
    test = splits["test"]
    model_ours.middle.keep_attn = True
    device = next(model_ours.parameters()).device
    batch = to_device(test.batch(torch.tensor(picks)), device)
    _, info_ours = model_ours(batch)
    _, info_base = model_base(batch)

    # Where the global expert looked in the local grid during the last round,
    # weighted by how much the global pooling used each global token.
    comm_attn = info_ours["comm_attn"][-1]
    global_from_local = (info_ours["pool_attn"]["global"].unsqueeze(-1)
                         * comm_attn["global"]).sum(1)

    def as_grid(weights):
        return weights.reshape(math.isqrt(weights.numel()), -1).cpu().numpy()

    os.makedirs(out_dir, exist_ok=True)
    titles = ["image", "concat: local pooling", "ours: local pooling",
              "ours: global <- local message"]
    fig, axes = plt.subplots(len(picks), 4, figsize=(13, 3.3 * len(picks)))
    axes = np.atleast_2d(axes)
    for row, k in enumerate(picks):
        rec = test.records[k]
        img = Image.open(os.path.join(slake_root, "imgs", rec["img_name"])).convert("L")
        img = np.asarray(img.resize((448, 448)))
        heatmaps = [None, info_base["pool_attn"]["local"][row],
                    info_ours["pool_attn"]["local"][row], global_from_local[row]]
        for col, heatmap in enumerate(heatmaps):
            ax = axes[row, col]
            ax.imshow(img, cmap="gray")
            if heatmap is not None:
                ax.imshow(as_grid(heatmap), cmap="jet", alpha=0.45, extent=(0, 448, 448, 0),
                          interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[col], fontsize=10)
        axes[row, 0].set_ylabel(rec["content_type"], fontsize=9)
        axes[row, 0].set_xlabel(f"Q: {rec['question'][:60]}\nA: {rec['answer']} | ours: "
                                f"{preds_ours[k]['pred']} | concat: {preds_base[k]['pred']}",
                                fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, f"attention_seed{seed}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return [path]


# =============================================================================
# Main
# =============================================================================

def main():
    cfg = load_config(DEFAULT_CONFIG)
    parser = argparse.ArgumentParser(description="Analyses on trained runs (step 7)")
    parser.add_argument("--runs_dir", default=cfg["paths"]["runs_dir"])
    parser.add_argument("--slake_root", default=r"C:\medvqa_data\SLAKE")
    parser.add_argument("--out", default=os.path.join(REPO, "results", "analysis.md"))
    parser.add_argument("--only", nargs="*", default=["removal", "masking", "errors", "figures"])
    args = parser.parse_args()

    parts = ["# Analysis (test set)\n"]
    if "removal" in args.only:
        parts += ["## Message removal\n",
                  "Accuracy (%) of trained communication models when the message term is "
                  "dropped at test time (H_i <- LayerNorm(H_i)).\n",
                  removal_table(message_removal(args.runs_dir))]
    if "masking" in args.only:
        rows, info = region_masking(args.runs_dir, args.slake_root)
        parts += ["## Region masking\n", masking_table(rows, info)]
    if "errors" in args.only:
        parts.append("## Corrected and introduced errors\n")
        for a, b in COMPARISONS:
            parts.append(error_table(a, b, error_comparison(args.runs_dir, a, b)))
    if "figures" in args.only:
        fig_dir = os.path.join(os.path.dirname(args.out), "figures")
        paths = attention_figures(args.runs_dir, args.slake_root, fig_dir)
        parts.append("## Attention maps\n")
        for path in paths:
            relative = os.path.relpath(path, os.path.dirname(args.out)).replace(os.sep, "/")
            parts.append(f"![attention]({relative})\n")

    text = "\n".join(parts)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
