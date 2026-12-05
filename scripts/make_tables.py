"""Step 8: collect the metrics.json of every run into results tables (mean ± std over seeds).

    python scripts/make_tables.py --exp baselines
    python scripts/make_tables.py --exp baselines main ablations --name final

Writes results/<name>.md (tables for the report) and results/<name>.csv (one row per run).
std is the sample standard deviation across seeds.
"""
import argparse
import csv
import glob
import json
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.train import DEFAULT_CONFIG, REPO, load_config  # noqa: E402

BASELINE_ORDER = ["question_only", "global_only", "local_only", "concat"]


def load_runs(runs_dir, exp):
    """metrics.json contents of every run in <runs_dir>/<exp>/."""
    runs = []
    for path in sorted(glob.glob(os.path.join(runs_dir, exp, "*", "metrics.json"))):
        with open(path) as f:
            runs.append(json.load(f))
    return runs


def train_minutes(metrics):
    """Median epoch time x number of epochs, in minutes.
    More reliable than wall-clock time, which jumps if the laptop sleeps or is busy."""
    median_epoch = statistics.median(h["epoch_train_sec"] for h in metrics["history"])
    return median_epoch * metrics["epochs_run"] / 60


def mean_std(values, scale=100.0, digits=1):
    """"mean ± std" (or the single value) after multiplying by `scale` (100 = percent)."""
    values = [v * scale for v in values]
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{statistics.mean(values):.{digits}f} ± {statistics.stdev(values):.{digits}f}"


def run_name(metrics):
    return f"{metrics['model']}{metrics['tag']}"


def flat_row(metrics, split="test"):
    """One CSV row for one run."""
    report = metrics[split]
    row = {"run": run_name(metrics), "seed": metrics["seed"],
           "params": metrics["trainable_params"],
           "train_time_sec": metrics["train_time_sec"],
           "train_min_median_based": round(train_minutes(metrics), 2),
           "epochs_run": metrics["epochs_run"], "best_epoch": metrics["best_epoch"],
           "val_overall": metrics["val"]["overall"]["acc"],
           "overall": report["overall"]["acc"]}
    for answer_type, r in report["answer_type"].items():
        row[answer_type.lower()] = r["acc"]
    for content_type, r in report["content_type"].items():
        row[content_type] = r["acc"]
    return row


def make_tables(runs, order=None):
    """Two markdown tables: main metrics per model, and accuracy per content type."""
    groups = defaultdict(list)                  # run name -> metrics of each seed
    for m in runs:
        groups[run_name(m)].append(m)

    def sort_key(name):
        return (order.index(name) if order and name in order else 99, name)
    names = sorted(groups, key=sort_key)

    test_counts = runs[0]["test"]
    open_n = test_counts["answer_type"].get("OPEN", {}).get("n", 0)
    closed_n = test_counts["answer_type"].get("CLOSED", {}).get("n", 0)

    # --- table 1: main metrics ---
    lines = [f"Test accuracy (%), mean ± std over seeds. n = {test_counts['overall']['n']} "
             f"(open {open_n}, closed {closed_n}). "
             "Train time = median epoch time x epochs on the device the runs used "
             "(not comparable across devices; see results/cost.md for all models on one "
             "device).", "",
             "| model | seeds | params | device | train time (min) | epochs | val overall "
             "| test overall | open | closed |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name in names:
        ms = groups[name]
        devices = "/".join(sorted({m.get("device", "?") for m in ms}))
        lines.append(
            f"| {name} | {len(ms)} | {ms[0]['trainable_params']:,} | {devices} "
            f"| {mean_std([train_minutes(m) for m in ms], 1)} "
            f"| {mean_std([m['epochs_run'] for m in ms], 1, 0)} "
            f"| {mean_std([m['val']['overall']['acc'] for m in ms])} "
            f"| **{mean_std([m['test']['overall']['acc'] for m in ms])}** "
            f"| {mean_std([m['test']['answer_type']['OPEN']['acc'] for m in ms])} "
            f"| {mean_std([m['test']['answer_type']['CLOSED']['acc'] for m in ms])} |")

    # --- table 2: accuracy by content type ---
    content_types = sorted({t for m in runs for t in m["test"]["content_type"]})
    counts = {t: test_counts["content_type"][t]["n"] for t in content_types}
    lines += ["", "Test accuracy (%) by content type (n in header).", "",
              "| model | " + " | ".join(f"{t} ({counts[t]})" for t in content_types) + " |",
              "|---|" + "---|" * len(content_types)]
    for name in names:
        ms = groups[name]
        cells = [mean_std([m["test"]["content_type"][t]["acc"] for m in ms])
                 for t in content_types]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Collect run results into tables (step 8)")
    parser.add_argument("--exp", nargs="+", default=["baselines"],
                        help="one or more experiment folders, combined into one table")
    parser.add_argument("--name", default=None, help="output file name (default: exps joined)")
    parser.add_argument("--runs_dir", default=None, help="default: paths.runs_dir in the config")
    parser.add_argument("--out_dir", default=os.path.join(REPO, "results"))
    parser.add_argument("--order", nargs="*", default=BASELINE_ORDER,
                        help="row order of the tables")
    args = parser.parse_args()

    runs_dir = args.runs_dir or load_config(DEFAULT_CONFIG)["paths"]["runs_dir"]
    runs = [m for exp in args.exp for m in load_runs(runs_dir, exp)]
    if not runs:
        raise SystemExit(f"no runs found for {args.exp} in {runs_dir}")
    tables = make_tables(runs, args.order)
    name = args.name or "_".join(args.exp)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write(f"# {name}\n\n{tables}\n")

    rows = [dict(exp=m["exp"], device=m.get("device", ""), **flat_row(m)) for m in runs]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(os.path.join(args.out_dir, f"{name}.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(tables)


if __name__ == "__main__":
    main()
