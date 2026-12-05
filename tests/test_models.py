"""Step 3 test: cached-feature batches and the shared model parts."""
import pytest
import torch

from conftest import IMG_DIM, TXT_DIM
from src.data import IGNORE_INDEX, FeatureSplit, load_image_bank, load_vocab
from src.models import VQAModel, count_trainable, sincos_2d

D = 16


def _split(processed, feat, split, local_size=448):
    vocab = load_vocab(processed)
    index, bank = load_image_bank(feat, (224, local_size))
    return FeatureSplit(processed, feat, split, vocab["answer2idx"], index, bank,
                        global_size=224, local_size=local_size)


def _model(experts, num_answers=3):
    return VQAModel(num_answers, experts=experts, d=D, image_dim=IMG_DIM, text_dim=TXT_DIM,
                    hidden=32)


# ------------------------------------------------------------------ data loader

def test_batches_cover_split_once(fake_features):
    s = _split(*fake_features, "train")
    seen = torch.cat([b["index"] for b in s.batches(16, shuffle=True,
                                                    generator=torch.Generator().manual_seed(0))])
    assert sorted(seen.tolist()) == list(range(len(s)))


def test_batch_contents(fake_features):
    processed, feat = fake_features
    s = _split(processed, feat, "test")
    b = s.batch(torch.arange(len(s)))
    assert b["global"].shape == (len(s), 16, IMG_DIM) and b["global"].dtype == torch.float32
    assert b["local"].shape == (len(s), 64, IMG_DIM)
    assert b["question"].shape == (len(s), TXT_DIM)
    assert b["labels"][-1] == IGNORE_INDEX                    # "spleen" is not in train vocab
    assert (b["labels"][:-1] >= 0).all()
    # each question gets its own image's tokens
    index, bank = load_image_bank(feat, (224,))
    row = index[s.records[5]["img_id"]]
    assert torch.equal(b["global"][5], bank[224][row].float())

    assert "local" not in s.batch(torch.arange(3), inputs=("global",))
    assert "global" not in s.batch(torch.arange(3), inputs=())


def test_same_resolution_ablation_uses_224_for_local(fake_features):
    s = _split(*fake_features, "val", local_size=224)
    b = s.batch(torch.arange(4))
    assert torch.equal(b["global"], b["local"])


# ------------------------------------------------------------------ shared parts

def test_sincos_shared_frame():
    p16, p32 = sincos_2d(16, D), sincos_2d(32, D)
    assert p16.shape == (256, D) and p32.shape == (1024, D)
    assert len(torch.unique(p32, dim=0)) == 1024              # every position distinct
    # a coarse patch is closest to one of the 4 fine patches it covers
    coarse = 5 * 16 + 7                                       # row 5, col 7
    nearest = torch.cdist(p16[coarse:coarse + 1], p32).argmin().item()
    assert divmod(nearest, 32)[0] // 2 == 5 and divmod(nearest, 32)[1] // 2 == 7


@pytest.mark.parametrize("experts", [(), ("global",), ("local",), ("global", "local")])
def test_forward_shapes_and_pooling(fake_features, experts):
    s = _split(*fake_features, "train")
    model = _model(experts)
    assert model.inputs == experts
    logits, info = model(s.batch(torch.arange(8), model.inputs))
    assert logits.shape == (8, 3)
    for e in experts:
        a = info["pool_attn"][e]
        assert a.shape == (8, 16 if e == "global" else 64)
        torch.testing.assert_close(a.sum(-1), torch.ones(8))


@pytest.mark.parametrize("experts", [(), ("global",), ("local",), ("global", "local")])
def test_unused_inputs_do_not_matter_and_all_params_train(fake_features, experts):
    s = _split(*fake_features, "train")
    model = _model(experts).eval()
    b = s.batch(torch.arange(8))
    logits, _ = model(b)
    for e in {"global", "local"} - set(experts):           # changing unseen inputs: no effect
        b2 = dict(b, **{e: torch.randn_like(b[e])})
        torch.testing.assert_close(model(b2)[0], logits)

    model.train()
    torch.nn.functional.cross_entropy(model(b)[0], b["labels"]).backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.any()]
    assert no_grad == []


def test_param_counts_grow_with_experts():
    counts = [count_trainable(_model(e)) for e in [(), ("global",), ("global", "local")]]
    assert counts[0] < counts[1] < counts[2]
    assert count_trainable(_model(("global",))) == count_trainable(_model(("local",)))
