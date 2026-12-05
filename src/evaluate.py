"""Accuracy: overall, by answer type (OPEN / CLOSED) and by content type (Organ, Position, ...).

Test answers that never appear in train (label -100) always count as wrong.

Re-evaluate a saved run:
    python -m src.evaluate --run_dir C:\\medvqa_data\\runs\\baselines\\concat_seed0 --split test
"""
import argparse
import json

import torch

from src.utils import to_device


@torch.no_grad()
def predict(model, split, batch_size=256, device=None):
    """Predicted answer index for every question in `split`, in order."""
    device = device or next(model.parameters()).device
    model.eval()
    preds = []
    for batch in split.batches(batch_size, model.inputs):
        logits, _ = model(to_device(batch, device))
        preds.append(logits.argmax(-1).cpu())
    return torch.cat(preds)


def accuracy_report(preds, split):
    """{"overall": {acc, n}, "answer_type": {type: {acc, n}}, "content_type": {...}}"""
    correct = (preds == split.labels).tolist()

    def accuracy(keep):
        n = sum(keep)
        acc = sum(c for c, k in zip(correct, keep) if k) / n if n else float("nan")
        return {"acc": acc, "n": n}

    def by_group(groups):
        return {g: accuracy([x == g for x in groups]) for g in sorted(set(groups))}

    return {"overall": accuracy([True] * len(correct)),
            "answer_type": by_group(split.answer_type),
            "content_type": by_group(split.content_type)}


def prediction_records(preds, split, idx2answer):
    """One row per question (question, true answer, predicted answer), for error analysis."""
    rows = []
    for r, p in zip(split.records, preds.tolist()):
        rows.append({"qid": r["qid"], "img_id": r["img_id"], "question": r["question"],
                     "answer": r["answer"], "pred": idx2answer[p],
                     "correct": idx2answer[p] == r["answer"],
                     "answer_type": r["answer_type"], "content_type": r["content_type"]})
    return rows


def format_report(report):
    """One line: overall | open | closed accuracy."""
    types = report["answer_type"]
    open_acc = types.get("OPEN", {}).get("acc", float("nan"))
    closed_acc = types.get("CLOSED", {}).get("acc", float("nan"))
    return f"overall {report['overall']['acc']:.3f} | open {open_acc:.3f} | closed {closed_acc:.3f}"


def main():
    from src.train import load_run     # imported here to avoid a circular import

    parser = argparse.ArgumentParser(description="Re-evaluate a saved run")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    model, splits, _ = load_run(args.run_dir, splits=(args.split,))
    split = splits[args.split]
    report = accuracy_report(predict(model, split), split)
    print(format_report(report))
    print(json.dumps(report["content_type"], indent=1))


if __name__ == "__main__":
    main()
