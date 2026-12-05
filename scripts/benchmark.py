"""Training cost of every model, measured back to back on ONE device.

    python scripts/benchmark.py                   # default device (GPU if available)
    MEDVQA_DEVICE=cpu python scripts/benchmark.py

Why: the real runs were trained partly on CPU and partly on GPU, so their times can't be
compared directly. This times a few training steps of every model on the same device.

Writes results/cost.md: trainable parameters, forward GFLOPs per question (counted with
torch's FlopCounterMode; frozen encoders excluded) and seconds per training epoch
(median step time x steps per epoch, after a few warm-up steps).
"""
import argparse
import math
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.hypotheses import forward_gflops  # noqa: E402
from src.models import count_trainable  # noqa: E402
from src.train import DEFAULT_CONFIG, REPO, load_config, load_splits, make_model  # noqa: E402
from src.utils import get_device, to_device  # noqa: E402

# (name in the table, model to build, config overrides)
RUNS = [("question_only", "question_only", {}),
        ("global_only", "global_only", {}),
        ("local_only", "local_only", {}),
        ("concat", "concat", {}),
        ("concat_matched", "concat_matched", {}),
        ("comm_qindep", "comm_qindep", {}),
        ("comm_noq", "comm_noq", {}),
        ("joint_attn", "joint_attn", {}),
        ("comm", "comm", {}),
        ("comm_r2", "comm", {"model.rounds": 2}),
        ("comm_noq_r2", "comm_noq", {"model.rounds": 2}),
        ("concat_same_res", "concat", {"data.local_size": 224}),
        ("comm_same_res", "comm", {"data.local_size": 224})]


def wait_for_device(device):
    """GPU work runs asynchronously; wait for it to finish before reading the clock."""
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def time_model(model_name, overrides, device, warmup=3, steps=12):
    """Returns (trainable params, estimated seconds per training epoch)."""
    cfg = load_config(DEFAULT_CONFIG, [f"{k}={v}" for k, v in overrides.items()])
    vocab, splits = load_splits(cfg, ("train",))
    train = splits["train"]
    torch.manual_seed(0)
    model = make_model(cfg, model_name, vocab, train).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), cfg["train"]["lr"])
    batch_size = cfg["train"]["batch_size"]
    order = torch.randperm(len(train))

    step_times = []
    for step in range(warmup + steps):
        wait_for_device(device)
        t0 = time.time()
        idx = order[step * batch_size:(step + 1) * batch_size]
        batch = to_device(train.batch(idx, model.inputs), device)
        loss = F.cross_entropy(model(batch)[0], batch["labels"])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        wait_for_device(device)
        if step >= warmup:
            step_times.append(time.time() - t0)

    steps_per_epoch = math.ceil(len(train) / batch_size)
    return count_trainable(model), statistics.median(step_times) * steps_per_epoch


def main():
    parser = argparse.ArgumentParser(description="Time every model on one device")
    parser.add_argument("--out", default=os.path.join(REPO, "results", "cost.md"))
    args = parser.parse_args()
    device = get_device()

    device_name = torch.xpu.get_device_name(0) if device.type == "xpu" else device.type
    lines = [f"Training cost on `{device}` ({device_name}), batch 64, measured back to back.",
             "", "| model | params | forward GFLOPs / question | sec / epoch | x concat |",
             "|---|---|---|---|---|"]
    results = {}
    for name, model_name, overrides in RUNS:
        params, sec = time_model(model_name, overrides, device)
        gflops = forward_gflops(model_name, overrides.get("model.rounds", 1),
                                overrides.get("data.local_size", 448))
        results[name] = (params, gflops, sec)
        print(name, results[name], flush=True)
    concat_sec = results["concat"][2]
    for name, (params, gflops, sec) in results.items():
        lines.append(f"| {name} | {params:,} | {gflops:.2f} | {sec:.1f} | {sec / concat_sec:.2f} |")

    text = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
