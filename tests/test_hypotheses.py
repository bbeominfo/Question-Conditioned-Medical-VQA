"""H1/H2 analyses on tiny fake runs: tables, interaction statistic, FLOPs."""
import pytest

from src import hypotheses as hy
from src.train import load_config, train_run


@pytest.fixture
def runs(fake_features, tmp_path):
    processed, feat = fake_features
    base = [f"paths.processed_dir={processed}", f"paths.feat_dir={feat}",
            f"paths.runs_dir={tmp_path / 'runs'}", "model.d=16", "model.hidden=32",
            "train.batch_size=16", "train.max_epochs=2"]
    cfg = load_config(overrides=base)
    same = load_config(overrides=base + ["data.local_size=224"])
    for seed in (0, 1):
        train_run(cfg, "concat", seed, exp="baselines", verbose=False)
        train_run(cfg, "concat_matched", seed, exp="main", verbose=False)
        train_run(cfg, "comm", seed, exp="main", verbose=False)
        train_run(same, "concat", seed, exp="ablations", tag="_same_res", verbose=False)
        train_run(same, "comm", seed, exp="ablations", tag="_same_res", verbose=False)
    return str(tmp_path / "runs")


def test_h1_tables(runs):
    text = hy.accuracy_tables(runs, hy.H1_MODELS, hy.H1_PAIRS)
    assert "comm - concat_matched" in text and "concat_matched - concat" in text
    assert "comm vs concat_matched" in hy.paired_tables(runs, hy.H1_PAIRS)


def test_h2_interaction(runs):
    text, info = hy.interaction(runs, keys=("overall", "OPEN", "CLOSED"))
    assert info["seeds"] == [0, 1]
    assert "Interaction, question-level bootstrap" in text
    # the interaction row equals gain(diff) - gain(same) computed by hand
    m = info["metrics"]
    acc = lambda k, s: m[k][s]["test"]["overall"]["acc"]          # noqa: E731
    inter = [(acc(hy.COMM, s) - acc(hy.CONCAT, s)) - (acc(hy.COMM_SAME, s)
                                                       - acc(hy.CONCAT_SAME, s)) for s in (0, 1)]
    assert hy.diff_pct(inter) in text


def test_h2_figures(runs, tmp_path):
    assert hy.interaction_figure(runs, str(tmp_path)).endswith("h2_interaction.png")


def test_forward_gflops_matches_hand_count():
    cfg = {"d": 256, "hidden": 512, "dropout": 0.1, "head_dropout": 0.3}
    concat = hy.forward_gflops("concat", 1, 448, model_cfg=cfg)
    comm = hy.forward_gflops("comm", 1, 448, model_cfg=cfg)
    d, ng, nl = 256, 256, 1024
    # per round: 4 projections per direction (Q, O on the receiver; K, V on the sender)
    linear = 2 * d * d * (2 * ng + 2 * nl + 2 * nl + 2 * ng)
    attention = 2 * 2 * (2 * ng * nl * d)                  # QK^T and AV, both directions
    assert comm - concat == pytest.approx((linear + attention) / 1e9, rel=0.01)
    assert hy.forward_gflops("comm_noq", 1, 448, model_cfg=cfg) == pytest.approx(comm, rel=0.01)
    assert hy.forward_gflops("comm", 2, 448, model_cfg=cfg) > comm
