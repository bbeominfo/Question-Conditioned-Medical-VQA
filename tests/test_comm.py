"""Step 5 test: communication modules (Eq. 1), their controls, and parameter matching."""
import pytest
import torch

from conftest import IMG_DIM, TXT_DIM
from src.models import Communication, MODELS, TokenRefine, build_model, count_trainable

D, B, NG, NL = 16, 4, 16, 64
CFG = {"d": D, "hidden": 32, "dropout": 0.0, "head_dropout": 0.0}


def _tokens(seed=0):
    g = torch.Generator().manual_seed(seed)
    return ({"global": torch.randn(B, NG, D, generator=g),
             "local": torch.randn(B, NL, D, generator=g)},
            torch.randn(B, D, generator=g))


def _build(name, rounds=1):
    return build_model(name, 3, dict(CFG, rounds=rounds), IMG_DIM, TXT_DIM)


def test_eq1_matches_manual_computation():
    torch.manual_seed(0)
    comm = Communication(D, rounds=1, mode="cross")
    H, z = _tokens()
    out, _ = comm(H, z)
    for i, j in (("global", "local"), ("local", "global")):
        Q = comm.wq[i](H[i] + z[:, None])
        K, V = comm.wk[j](H[j]), comm.wv[j](H[j])
        M = torch.softmax(Q @ K.transpose(1, 2) / D ** 0.5, dim=-1) @ V
        torch.testing.assert_close(out[i], comm.norm[i](H[i] + comm.wo[i](M)))


def test_h3_control_is_eq1_without_z():
    """comm_noq differs from comm ONLY in the query: Q = H_i W_Q instead of (H_i + z) W_Q."""
    torch.manual_seed(0)
    ours = Communication(D, rounds=2, mode="cross").eval()
    noq = Communication(D, rounds=2, mode="cross_noq").eval()
    noq.load_state_dict(ours.state_dict())                  # same weights, same names
    H, z = _tokens()
    one = Communication(D, 1, "cross_noq").eval()
    one.load_state_dict(ours.state_dict())
    out, _ = one(H, z)
    for i, j in (("global", "local"), ("local", "global")):
        Q = one.wq[i](H[i])
        K, V = one.wk[j](H[j]), one.wv[j](H[j])
        M = torch.softmax(Q @ K.transpose(1, 2) / D ** 0.5, dim=-1) @ V
        torch.testing.assert_close(out[i], one.norm[i](H[i] + one.wo[i](M)))
    zero = torch.zeros_like(z)                              # with z = 0 the two are identical
    for e in ("global", "local"):
        torch.testing.assert_close(ours(H, zero)[0][e], noq(H, z)[0][e])
    assert not torch.allclose(ours(H, z)[0]["local"], noq(H, z)[0]["local"])


def test_h3_full_models_differ_only_in_messages():
    """Same seed -> identical initial weights for comm and comm_noq (same parameter names)."""
    torch.manual_seed(3)
    a = _build("comm")
    torch.manual_seed(3)
    b = _build("comm_noq")
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        torch.testing.assert_close(sa[k], sb[k])
    assert a.middle.mode == "cross" and b.middle.mode == "cross_noq"


def test_simultaneous_update_and_shared_rounds():
    torch.manual_seed(0)
    one, two = Communication(D, 1), Communication(D, 2)
    two.load_state_dict(one.state_dict())                   # same weights, no per-round params
    H, z = _tokens()
    h1, _ = one(H, z)
    h2, _ = two(H, z)
    h11, _ = one(h1, z)
    torch.testing.assert_close(h2["global"], h11["global"])
    torch.testing.assert_close(h2["local"], h11["local"])


@pytest.mark.parametrize("mode,n_send", [("cross", {"global": NL, "local": NG}),
                                         ("cross_noq", {"global": NL, "local": NG}),
                                         ("joint", {"global": NG + NL, "local": NG + NL})])
def test_attention_maps(mode, n_send):
    comm = Communication(D, rounds=2, mode=mode)
    comm.keep_attn = True
    H, z = _tokens()
    _, info = comm(H, z)
    assert len(info["comm_attn"]) == 2
    for e, n_recv in (("global", NG), ("local", NL)):
        a = info["comm_attn"][0][e]
        assert a.shape == (B, n_recv, n_send[e])
        torch.testing.assert_close(a.sum(-1), torch.ones(B, n_recv))
    comm.keep_attn = False                                  # fused path gives the same output
    out_fast, _ = comm(H, z)
    comm.keep_attn = True
    out_slow, _ = comm(H, z)
    torch.testing.assert_close(out_fast["local"], out_slow["local"])


def test_question_conditioning():
    H, z = _tokens()
    z2 = torch.randn_like(z)
    for mode, depends in (("cross", True), ("cross_noq", False), ("joint", True),
                          ("uniform", False)):
        comm = Communication(D, 1, mode).eval()
        a, b = comm(H, z)[0], comm(H, z2)[0]
        assert (not torch.allclose(a["local"], b["local"])) == depends, mode


def test_uniform_mode_sees_only_pooled_sender():
    comm = Communication(D, 1, "uniform").eval()
    H, z = _tokens()
    perm = torch.randperm(NL)
    H2 = dict(H, local=H["local"][:, perm])                 # shuffle sender tokens
    torch.testing.assert_close(comm(H, z)[0]["global"], comm(H2, z)[0]["global"])


def test_messages_carry_the_other_expert():
    H, z = _tokens()
    H2 = dict(H, local=torch.randn_like(H["local"]))
    for mode in ("cross", "cross_noq", "joint", "uniform"):
        comm = Communication(D, 1, mode).eval()
        assert not torch.allclose(comm(H, z)[0]["global"], comm(H2, z)[0]["global"])
        comm.remove_messages = True                          # message removal cuts the link
        torch.testing.assert_close(comm(H, z)[0]["global"], comm(H2, z)[0]["global"])
        torch.testing.assert_close(comm(H, z)[0]["global"], comm.norm["global"](H["global"]))


def test_token_refine_has_no_exchange():
    ref = TokenRefine(D).eval()
    H, z = _tokens()
    H2 = dict(H, local=torch.randn_like(H["local"]))
    torch.testing.assert_close(ref(H, z)[0]["global"], ref(H2, z)[0]["global"])


def test_parameter_matching():
    n = {name: count_trainable(_build(name)) for name in MODELS}
    assert n["comm"] == n["joint_attn"] == n["comm_qindep"] == n["comm_noq"]
    assert n["comm"] > n["concat"]
    assert abs(n["concat_matched"] - n["comm"]) / n["comm"] < 0.01
    assert count_trainable(_build("comm", rounds=2)) == n["comm"]   # rounds share weights
    assert count_trainable(_build("comm", rounds=0)) == n["concat"]  # 0 rounds = concat


def test_real_size_parameter_counts():
    cfg = {"d": 256, "hidden": 512, "dropout": 0.1, "head_dropout": 0.3}
    n = {m: count_trainable(build_model(m, 153, cfg, 384, 768))
         for m in ("concat", "concat_matched", "comm")}
    assert n["concat"] == 1_130_905                          # matches the baseline runs
    assert n["comm"] - n["concat"] == 2 * (4 * (256 * 256 + 256) + 2 * 256)
    assert n["comm"] - n["concat_matched"] == 512


@pytest.mark.parametrize("name", ["concat_matched", "comm_qindep", "comm_noq", "joint_attn",
                                  "comm"])
def test_full_model_forward_backward(fake_features, name):
    from src.data import FeatureSplit, load_image_bank, load_vocab
    processed, feat = fake_features
    vocab = load_vocab(processed)
    index, bank = load_image_bank(feat, (224, 448))
    s = FeatureSplit(processed, feat, "train", vocab["answer2idx"], index, bank)
    model = _build(name)
    b = s.batch(torch.arange(8), model.inputs)
    logits, _ = model(b)
    assert logits.shape == (8, 3)
    torch.nn.functional.cross_entropy(logits, b["labels"]).backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.any()]
    assert no_grad == []
