"""Step 2 test: feature caching with tiny randomly initialized encoders (no downloads)."""
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import BertConfig, BertModel, BertTokenizer, Dinov2Config, Dinov2Model

from src.data import write_jsonl
from src.extract_features import encode_questions, extract

DIM = 32
WORDS = ["is", "the", "liver", "normal", "where", "lung", "?"]


def _rec(qid, img_id, question):
    return {"qid": qid, "img_id": img_id, "img_name": f"xmlab{img_id}/source.jpg",
            "question": question, "answer": "yes", "answer_type": "CLOSED",
            "content_type": "Organ", "modality": "CT", "location": "Abdomen"}


@pytest.fixture
def tiny_encoders(tmp_path):
    torch.manual_seed(0)
    image_model = Dinov2Model(Dinov2Config(hidden_size=DIM, num_hidden_layers=1,
                                           num_attention_heads=2, image_size=224,
                                           patch_size=14)).eval()
    text_model = BertModel(BertConfig(vocab_size=len(WORDS) + 5, hidden_size=DIM,
                                      num_hidden_layers=1, num_attention_heads=2,
                                      intermediate_size=64)).eval()
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS))
    return image_model, text_model, BertTokenizer(str(vocab))


@pytest.fixture
def fake_processed(tmp_path):
    slake, processed = tmp_path / "SLAKE", tmp_path / "processed"
    processed.mkdir()
    rng = np.random.default_rng(0)
    for img_id, (w, h) in [(5, (300, 260)), (2, (512, 512)), (9, (180, 240))]:
        os.makedirs(slake / "imgs" / f"xmlab{img_id}")
        Image.fromarray(rng.integers(0, 255, (h, w), dtype=np.uint8)).save(
            slake / "imgs" / f"xmlab{img_id}" / "source.jpg")  # grayscale, like many scans
    write_jsonl(processed / "train.jsonl", [_rec(1, 5, "is the liver normal ?"),
                                            _rec(2, 2, "where is the lung ?")])
    write_jsonl(processed / "val.jsonl", [_rec(3, 9, "is the lung normal ?")])
    write_jsonl(processed / "test.jsonl", [_rec(4, 5, "where is the liver ?"),
                                           _rec(5, 9, "liver ?")])
    return slake, processed


def test_extract_shapes_and_index(tiny_encoders, fake_processed, tmp_path):
    image_model, text_model, tokenizer = tiny_encoders
    slake, processed = fake_processed
    feat = tmp_path / "features"
    meta = extract(str(processed), str(slake), str(feat), image_model, text_model, tokenizer,
                   sizes=(224, 448), device=torch.device("cpu"), image_batch=2, text_batch=2)

    index = json.loads((feat / "image_index.json").read_text())
    assert index == {"2": 0, "5": 1, "9": 2}                 # one row per unique image, sorted
    g, l = np.load(feat / "images_224.npy"), np.load(feat / "images_448.npy")
    assert g.shape == (3, 16 * 16, DIM) and l.shape == (3, 32 * 32, DIM)
    assert g.dtype == np.float16
    assert np.load(feat / "images_224_cls.npy").shape == (3, DIM)
    assert meta["grid"] == {"224": 16, "448": 32}

    q = np.load(feat / "questions_test.npz")
    assert q["qid"].tolist() == [4, 5]                        # rows follow test.jsonl order
    assert q["tokens"].shape == (2, meta["max_question_len"], DIM)
    assert q["mask"].sum(1).tolist() == [7, 4]                # [CLS] + words + "?" + [SEP]
    m = q["mask"][1]
    expected_mean = q["tokens"][1][m].astype(np.float32).mean(0)
    np.testing.assert_allclose(q["mean"][1], expected_mean, atol=1e-2)


def test_question_features_ignore_padding(tiny_encoders):
    """A question's features must not depend on how long its batch-mates are."""
    _, text_model, tokenizer = tiny_encoders
    dev = torch.device("cpu")
    alone = encode_questions(text_model, tokenizer, ["liver ?"], 10, dev)
    batched = encode_questions(text_model, tokenizer, ["liver ?", "where is the liver ?"], 10, dev)
    np.testing.assert_allclose(alone["mean"][0], batched["mean"][0], atol=1e-3)
    np.testing.assert_allclose(alone["cls"][0], batched["cls"][0], atol=1e-3)
