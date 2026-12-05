"""Step 4 test: training, evaluation, run files and tables on fake features."""
import os
import sys

import pytest
import torch

from src.data import FeatureSplit
from src.evaluate import accuracy_report
from src.train import load_config, load_run, make_schedule, train_run

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))
from make_tables import load_runs, make_tables  # noqa: E402


@pytest.fixture
def cfg(fake_features, tmp_path):
    processed, feat = fake_features
    return load_config(overrides=[
        f"paths.processed_dir={processed}", f"paths.feat_dir={feat}",
        f"paths.runs_dir={tmp_path / 'runs'}",
        "model.d=16", "model.hidden=32", "train.batch_size=16", "train.max_epochs=40",
        "train.patience=10", "train.lr=3e-3"])


def test_config_override_rejects_unknown_key():
    with pytest.raises(KeyError):
        load_config(overrides=["train.lrr=1"])
    cfg = load_config(overrides=["data.local_size=224", "train.lr=3e-4", "data.question_feat=mean"])
    assert cfg["data"]["local_size"] == 224
    assert cfg["train"]["lr"] == 3e-4
    assert cfg["data"]["question_feat"] == "mean"


def test_cosine_schedule_with_warmup():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = make_schedule(opt, {"max_epochs": 4, "warmup_epochs": 1, "schedule": "cosine"}, 10)
    lrs = []
    for _ in range(40):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)   # warmup
    assert lrs[10] == pytest.approx(1.0) and lrs[-1] < 0.01                # cosine to ~0
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))


def test_accuracy_report_counts_uncovered_as_wrong():
    split = FeatureSplit.__new__(FeatureSplit)
    split.labels = torch.tensor([0, 1, -100, 2])
    split.answer_type = ["CLOSED", "CLOSED", "OPEN", "OPEN"]
    split.content_type = ["Organ", "Size", "Organ", "Size"]
    rep = accuracy_report(torch.tensor([0, 0, 2, 2]), split)
    assert rep["overall"] == {"acc": 0.5, "n": 4}
    assert rep["answer_type"]["OPEN"]["acc"] == 0.5
    assert rep["content_type"]["Organ"]["acc"] == 0.5


@pytest.mark.parametrize("model_name", ["question_only", "global_only", "local_only", "concat",
                                        "concat_matched", "comm_qindep", "joint_attn", "comm"])
def test_train_learns_and_writes_run(cfg, model_name):
    m = train_run(cfg, model_name, seed=0, verbose=False)
    run_dir = os.path.join(cfg["paths"]["runs_dir"], "baselines", f"{model_name}_seed0")
    for f in ("metrics.json", "config.json", "model.pt", "test_predictions.jsonl"):
        assert os.path.exists(os.path.join(run_dir, f))
    # answer is recoverable from the question: 20 of 21 test answers are learnable
    assert m["test"]["overall"]["acc"] >= 18 / 21
    assert m["test"]["overall"]["acc"] <= 20 / 21               # "spleen" is never right
    assert m["trainable_params"] > 0 and m["train_time_sec"] >= 0
    assert m["history"][m["best_epoch"] - 1]["val_acc"] == m["val"]["overall"]["acc"]

    # the saved weights reproduce the reported test accuracy
    model, splits, _ = load_run(run_dir)
    from src.evaluate import predict
    rep = accuracy_report(predict(model, splits["test"]), splits["test"])
    assert rep["overall"]["acc"] == m["test"]["overall"]["acc"]


def test_same_seed_is_deterministic(cfg):
    cfg["train"]["max_epochs"] = 3
    a = train_run(cfg, "concat", seed=1, exp="a", verbose=False)
    b = train_run(cfg, "concat", seed=1, exp="b", verbose=False)
    assert [h["train_loss"] for h in a["history"]] == [h["train_loss"] for h in b["history"]]


def test_make_tables(cfg):
    cfg["train"]["max_epochs"] = 2
    for model in ("question_only", "concat"):
        for seed in (0, 1):
            train_run(cfg, model, seed=seed, verbose=False)
    runs = load_runs(cfg["paths"]["runs_dir"], "baselines")
    table = make_tables(runs, ["question_only", "concat"])
    lines = table.splitlines()
    assert lines.index(next(l for l in lines if l.startswith("| question_only"))) < \
        lines.index(next(l for l in lines if l.startswith("| concat")))
    assert "±" in table and "Abnormality" in table
