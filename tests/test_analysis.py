"""Step 7 test: analysis helpers and the end-to-end analyses on tiny trained runs."""
import pytest
import torch

from src.analysis import (Subset, error_comparison, matched_boxes, mcnemar_p, message_removal,
                          predict_with)
from src.train import load_config, load_run, train_run


def test_matched_boxes():
    objs = [("Liver", (0, 0, .1, .1)), ("Left Kidney", (.2, .2, .3, .3)),
            ("Right Kidney", (.5, .5, .6, .6))]
    assert matched_boxes("Where is the liver?", objs) == [(0, 0, .1, .1)]
    assert matched_boxes("Is the left kidney abnormal?", objs) == [(.2, .2, .3, .3)]
    assert len(matched_boxes("How many kidneys? kidney", objs)) == 2
    assert matched_boxes("What modality is this?", objs) == []
    assert matched_boxes("Is this the delivery?", objs) == []      # no substring matches


def test_mcnemar():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(5, 5) == 1.0
    assert mcnemar_p(10, 0) == pytest.approx(2 / 2 ** 10)


@pytest.fixture
def runs(fake_features, tmp_path):
    processed, feat = fake_features
    cfg = load_config(overrides=[
        f"paths.processed_dir={processed}", f"paths.feat_dir={feat}",
        f"paths.runs_dir={tmp_path / 'runs'}", "model.d=16", "model.hidden=32",
        "train.batch_size=16", "train.max_epochs=3"])
    for seed in (0, 1):
        train_run(cfg, "comm", seed, exp="main", verbose=False)
        train_run(cfg, "concat", seed, exp="baselines", verbose=False)
    return cfg["paths"]["runs_dir"]


def test_message_removal_and_errors(runs):
    rows = message_removal(runs, [("main", "comm")])
    assert rows[0]["seeds"] == 2 and len(rows[0]["removed"]) == 2
    res = error_comparison(runs, ("main", "comm"), ("baselines", "concat"))
    assert [r["seed"] for r in res] == [0, 1]
    assert all(0 <= r["p"] <= 1 for r in res)


def test_subset_batches_and_transform(runs):
    model, splits, _ = load_run(f"{runs}/main/comm_seed0")
    s = splits["test"]
    sub = Subset(s, [0, 3, 5])
    b = next(sub.batches(8))
    assert b["index"].tolist() == [0, 3, 5] and b["pos"].tolist() == [0, 1, 2]
    assert torch.equal(b["local"], s.batch(torch.tensor([0, 3, 5]))["local"])

    def blank_local(batch):
        batch["local"] = torch.zeros_like(batch["local"])
        return batch
    assert len(predict_with(model, sub, blank_local)) == 3


def test_masked_pixels(tmp_path):
    import numpy as np
    from PIL import Image
    from src.analysis import masked_pixels
    p = tmp_path / "x.png"
    Image.fromarray(np.full((40, 40, 3), 255, np.uint8)).save(p)
    x = masked_pixels(str(p), 28, [(0.0, 0.0, 0.5, 0.25)])
    assert (x[:, :7, :14] == 0).all() and (x[:, 7:, :] != 0).all() and (x[:, :, 14:] != 0).all()


def test_replace_transform():
    import numpy as np
    from src.analysis import replace_transform
    cache = {"relevant_224": np.ones((3, 16, 8), np.float16),
             "relevant_448": np.full((3, 64, 8), 2, np.float16)}

    class C(dict):
        files = property(lambda self: list(self))
    tr = replace_transform(C(cache), "relevant")
    b = tr({"global": torch.zeros(2, 16, 8), "local": torch.zeros(2, 64, 8),
            "pos": torch.tensor([0, 2])})
    assert (b["global"] == 1).all() and (b["local"] == 2).all()
