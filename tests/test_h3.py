"""H3 analysis: the question swap, attention specificity and the report pieces on tiny runs."""
import numpy as np
import pytest
import torch

from src import h3
from src.evaluate import predict
from src.train import load_config, load_run, train_run


@pytest.fixture
def runs(fake_features, tmp_path):
    processed, feat = fake_features
    tmp = tmp_path
    cfg = load_config(overrides=[
        f"paths.processed_dir={processed}", f"paths.feat_dir={feat}",
        f"paths.runs_dir={tmp / 'runs'}", "model.d=16", "model.hidden=32",
        "train.batch_size=16", "train.max_epochs=2"])
    for seed in (0, 1):
        train_run(cfg, "comm", seed, exp="main", verbose=False)
        train_run(cfg, "comm_noq", seed, exp="h3", verbose=False)
        r2 = load_config(overrides=[f"{k}={v}" for k, v in (
            ("paths.processed_dir", processed), ("paths.feat_dir", feat),
            ("paths.runs_dir", tmp / "runs"), ("model.d", 16), ("model.hidden", 32),
            ("train.batch_size", 16), ("train.max_epochs", 2), ("model.rounds", 2))])
        train_run(r2, "comm", seed, exp="ablations", tag="_r2", verbose=False)
        train_run(r2, "comm_noq", seed, exp="h3", tag="_r2", verbose=False)
    return str(tmp / "runs")


def test_identity_swap_matches_normal_prediction(runs):
    model, splits, _ = load_run(f"{runs}/main/comm_seed0")
    test = splits["test"]
    same = h3.predict_swapped(model, test, torch.arange(len(test)))
    assert torch.equal(same, predict(model, test))
    assert "forward" not in model.middle.__dict__              # patch removed afterwards


def test_swap_changes_only_comm_and_not_noq(runs):
    test_donor = None
    for name, path, changes in (("comm", f"{runs}/main/comm_seed0", True),
                                ("comm_noq", f"{runs}/h3/comm_noq_seed0", False)):
        model, splits, _ = load_run(path)
        test = splits["test"]
        test_donor = h3.other_image_questions(test, 0)
        img = [r["img_id"] for r in test.records]
        assert all(img[k] != img[d] for k, d in enumerate(test_donor.tolist()))
        # compare logits directly: comm_noq must be bit-for-bit unaffected
        device = next(model.parameters()).device
        idx = torch.arange(len(test))
        batch = {k: v.to(device) for k, v in test.batch(idx, model.inputs).items()}
        with torch.no_grad():
            base, _ = model(batch)
            original = type(model.middle).forward
            z_other = model.q_proj(test.question[test_donor].float().to(device))
            model.middle.forward = lambda H, z: original(model.middle, H, z_other)
            swapped, _ = model(batch)
            del model.middle.forward
        assert (not torch.allclose(base, swapped)) == changes, name


def test_js_divergence():
    p = torch.tensor([[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]])
    q = torch.tensor([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0]])
    js = h3.js_divergence(p, q)
    assert js[0].item() == pytest.approx(0.0, abs=1e-6)
    assert js[1].item() == pytest.approx(1.0, abs=1e-4)


def test_attention_maps_are_distributions(runs):
    model, splits, _ = load_run(f"{runs}/ablations/comm_r2_seed0")
    test = splits["test"]
    n = len(test)
    raw, looked = h3.attention_for(model, test, torch.arange(n))
    assert raw["global"].shape[:2] == (n, 16) and raw["local"].shape[:2] == (n, 64)
    for e in raw:
        torch.testing.assert_close(raw[e].sum(-1), torch.ones(raw[e].shape[:2]))
        torch.testing.assert_close(looked[e].sum(-1), torch.ones(n))
    batched = h3.attention_maps(model, test, batch_size=5)
    torch.testing.assert_close(batched["local"], looked["local"])
    assert model.middle.keep_attn is False


def test_pair_divergences(runs):
    """comm_noq's message attention cannot depend on the question; comm's does."""
    for path, question_free in ((f"{runs}/h3/comm_noq_seed0", True),
                                (f"{runs}/main/comm_seed0", False)):
        model, splits, _ = load_run(path)
        pairs, js_raw, js_look = h3.pair_divergences(model, splits["test"])
        assert pairs and len(pairs) == len(js_raw) == len(js_look)
        assert sorted(pairs) == sorted(h3.same_image_pairs(splits["test"]))
        assert bool(js_raw.max() < 1e-5) == question_free


def test_bootstrap_ci():
    a = np.array([[1, 1, 0, 1], [1, 0, 0, 1]], float)
    b = np.array([[0, 1, 0, 1], [0, 0, 0, 1]], float)
    mean, lo, hi = h3.bootstrap_ci(a, b, n_boot=500)
    assert mean == pytest.approx(0.25) and lo <= mean <= hi


def test_report_sections(runs, tmp_path):
    for text in (h3.accuracy_tables(runs), h3.paired_tables(runs), h3.removal_section(runs),
                 h3.question_swap(runs, n_draws=1), h3.attention_specificity(runs)):
        assert "comm" in text and "No " not in text[:10]
    assert "comm - comm_noq" in h3.accuracy_tables(runs)
    assert h3.category_figure(runs, str(tmp_path)).endswith(".png")
