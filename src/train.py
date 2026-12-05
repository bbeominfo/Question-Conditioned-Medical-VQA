"""Steps 4-6: train one model on the cached features, keep the best epoch, test it.

    python -m src.train --model concat --seed 0
    python -m src.train --model comm --seed 0 --exp main
    python -m src.train --model comm --seed 0 --exp ablations --tag _same_res --set data.local_size=224

What happens:
    1. load the config (configs/default.yaml), plus any --set overrides
    2. load the cached features and build the model
    3. train for max_epochs; after each epoch measure val accuracy and keep the best weights
    4. with the best weights, evaluate on val and test and save everything

Saved in <runs_dir>/<exp>/<model><tag>_seed<seed>/:
    metrics.json            params, training time, per-epoch history, val/test accuracy
    test_predictions.jsonl  one line per test question (used by analysis.py)
    model.pt                best weights
    config.json             the exact config used
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
import yaml

from src.data import FeatureSplit, load_image_bank, load_vocab
from src.evaluate import accuracy_report, format_report, predict, prediction_records
from src.models import MODEL_NAMES, build_model, count_trainable
from src.utils import get_device, set_seed, to_device

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(REPO, "configs", "default.yaml")


# =============================================================================
# Config
# =============================================================================

def load_config(path=DEFAULT_CONFIG, overrides=()):
    """Read the YAML config and apply overrides like "train.lr=3e-4"."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split("=", 1)
        *parents, leaf = key.split(".")
        section = cfg
        for p in parents:
            section = section[p]
        if leaf not in section:
            raise KeyError(f"unknown config key {key!r}")
        section[leaf] = parse_value(value)
    return cfg


def parse_value(text):
    """Turn "3e-4" into 0.0003, "2" into 2, "null" into None, and so on.
    (Numbers are tried first because YAML reads "3e-4" as a string.)"""
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return yaml.safe_load(text)


# =============================================================================
# Setup
# =============================================================================

def make_schedule(optimizer, train_cfg, steps_per_epoch):
    """Learning-rate multiplier per step: linear warmup, then cosine decay to 0 (or constant)."""
    warmup = int(train_cfg.get("warmup_epochs", 0) * steps_per_epoch)
    total = train_cfg["max_epochs"] * steps_per_epoch
    use_cosine = train_cfg.get("schedule", "constant") == "cosine"

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        if use_cosine:
            progress = (step - warmup) / max(1, total - warmup)
            return 0.5 * (1 + math.cos(math.pi * progress))
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def load_splits(cfg, splits=("train", "val", "test")):
    """Answer list plus a FeatureSplit for each requested split."""
    paths, data_cfg = cfg["paths"], cfg["data"]
    vocab = load_vocab(paths["processed_dir"])
    index, bank = load_image_bank(paths["feat_dir"],
                                  (data_cfg["global_size"], data_cfg["local_size"]))
    loaded = {}
    for split in splits:
        loaded[split] = FeatureSplit(paths["processed_dir"], paths["feat_dir"], split,
                                     vocab["answer2idx"], index, bank,
                                     data_cfg["global_size"], data_cfg["local_size"],
                                     data_cfg["question_feat"])
    return vocab, loaded


def make_model(cfg, model_name, vocab, split):
    """Build a model whose input sizes match the cached features."""
    image_dim = split.feats["global"].shape[-1]
    text_dim = split.question.shape[-1]
    return build_model(model_name, len(vocab["idx2answer"]), cfg["model"], image_dim, text_dim)


# =============================================================================
# Training
# =============================================================================

def train_one_epoch(model, split, optimizer, scheduler, train_cfg, device, generator):
    """One pass over the training set. Returns (mean loss, accuracy, seconds)."""
    model.train()
    t0 = time.time()
    loss_sum, correct, seen = 0.0, 0, 0
    for batch in split.batches(train_cfg["batch_size"], model.inputs, shuffle=True,
                               generator=generator):
        batch = to_device(batch, device)
        logits, _ = model(batch)
        loss = F.cross_entropy(logits, batch["labels"])   # label -100 (unknown answer) is ignored

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
        optimizer.step()
        scheduler.step()

        n = len(batch["labels"])
        loss_sum += loss.item() * n
        correct += (logits.argmax(-1) == batch["labels"]).sum().item()
        seen += n
    return loss_sum / seen, correct / seen, time.time() - t0


def train_run(cfg, model_name, seed, exp="baselines", tag="", verbose=True):
    """Train, select the best epoch on val, evaluate on val and test, save. Returns metrics."""
    set_seed(seed)
    device = get_device()
    train_cfg = cfg["train"]

    vocab, splits = load_splits(cfg)
    model = make_model(cfg, model_name, vocab, splits["train"]).to(device)
    n_params = count_trainable(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                                  weight_decay=train_cfg["weight_decay"])
    steps_per_epoch = math.ceil(len(splits["train"]) / train_cfg["batch_size"])
    scheduler = make_schedule(optimizer, train_cfg, steps_per_epoch)
    generator = torch.Generator().manual_seed(seed)          # controls the shuffling order

    run_dir = os.path.join(cfg["paths"]["runs_dir"], exp, f"{model_name}{tag}_seed{seed}")
    os.makedirs(run_dir, exist_ok=True)
    if verbose:
        print(f"{run_dir}\n{model_name}: {n_params:,} trainable params on {device}")

    # --- train, remembering the epoch with the best val accuracy ---
    history = []
    best_acc, best_epoch, best_state = -1.0, 0, None
    t_start = time.time()
    for epoch in range(1, train_cfg["max_epochs"] + 1):
        train_loss, train_acc, epoch_sec = train_one_epoch(
            model, splits["train"], optimizer, scheduler, train_cfg, device, generator)
        val_preds = predict(model, splits["val"], train_cfg["eval_batch_size"])
        val_acc = accuracy_report(val_preds, splits["val"])["overall"]["acc"]

        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_acc": val_acc, "epoch_train_sec": round(epoch_sec, 2)})
        if verbose:
            print(f"epoch {epoch:3d}  loss {train_loss:.3f}  train {train_acc:.3f}  "
                  f"val {val_acc:.3f}  ({epoch_sec:.1f}s)")

        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif train_cfg.get("patience") and epoch - best_epoch >= train_cfg["patience"]:
            break                                             # optional early stopping
    train_time = time.time() - t_start

    # --- evaluate the best weights on val and test ---
    model.load_state_dict(best_state)
    reports = {}
    for split in ("val", "test"):
        preds = predict(model, splits[split], train_cfg["eval_batch_size"])
        reports[split] = accuracy_report(preds, splits[split])
        if split == "test":
            rows = prediction_records(preds, splits[split], vocab["idx2answer"])
            write_jsonl_rows(os.path.join(run_dir, "test_predictions.jsonl"), rows)

    # --- save ---
    metrics = {"exp": exp, "model": model_name, "tag": tag, "seed": seed,
               "trainable_params": n_params, "device": str(device),
               "train_time_sec": round(train_time, 1), "epochs_run": len(history),
               "best_epoch": best_epoch,
               "mean_epoch_train_sec": round(
                   sum(h["epoch_train_sec"] for h in history) / len(history), 2),
               "val": reports["val"], "test": reports["test"], "history": history}
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        run_info = {"model": model_name, "seed": seed, "exp": exp, "tag": tag}
        json.dump({"run": run_info, **cfg}, f, indent=1)
    torch.save(best_state, os.path.join(run_dir, "model.pt"))

    if verbose:
        print(f"best epoch {best_epoch}, {train_time:.0f}s | val  {format_report(reports['val'])}")
        print(f"{'':>30}test {format_report(reports['test'])}")
    return metrics


def write_jsonl_rows(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_run(run_dir, splits=("test",)):
    """Rebuild a trained model from its run folder (used by evaluate.py and analysis.py).
    Returns (model in eval mode, {split: FeatureSplit}, vocab)."""
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    vocab, loaded = load_splits(cfg, splits)
    model = make_model(cfg, cfg["run"]["model"], vocab, loaded[splits[0]])
    weights = torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.to(get_device()).eval(), loaded, vocab


def main():
    parser = argparse.ArgumentParser(description="Train one model (steps 4-6)")
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--exp", default="baselines", help="experiment folder under runs_dir")
    parser.add_argument("--tag", default="", help="suffix for the run name, e.g. _same_res")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="config override, e.g. train.lr=3e-4 (repeatable)")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)   # print epoch lines live when logging to a file
    cfg = load_config(args.config, args.set)
    train_run(cfg, args.model, args.seed, args.exp, args.tag)


if __name__ == "__main__":
    main()
