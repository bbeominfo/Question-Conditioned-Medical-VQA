"""Shared fake data: a processed SLAKE folder plus a cached-feature folder with small dims.

The answer is recoverable from the question feature (one-hot block + noise), so training
tests can check that models actually learn.
"""
import json

import numpy as np
import pytest

from src.data import build_vocab, write_jsonl

IMG_DIM, TXT_DIM = 8, 12
GRIDS = {224: 4, 448: 8}                     # 16 global tokens, 64 local tokens
ANSWERS = ["yes", "no", "liver"]
SPLIT_SIZES = {"train": (60, range(0, 6)), "val": (20, range(6, 8)), "test": (21, range(8, 10))}


@pytest.fixture
def fake_features(tmp_path):
    rng = np.random.default_rng(0)
    processed, feat = tmp_path / "processed", tmp_path / "features"
    processed.mkdir()
    feat.mkdir()

    img_ids = [i * 3 for i in range(10)]                     # non-contiguous ids
    (feat / "image_index.json").write_text(json.dumps({str(i): r for r, i in enumerate(img_ids)}))
    for size, g in GRIDS.items():
        np.save(feat / f"images_{size}.npy",
                rng.normal(size=(len(img_ids), g * g, IMG_DIM)).astype(np.float16))

    qid, splits = 0, {}
    for split, (n, img_rows) in SPLIT_SIZES.items():
        recs, q = [], []
        for k in range(n):
            ans = ANSWERS[k % len(ANSWERS)]
            if split == "test" and k == n - 1:
                ans = "spleen"                                   # outside the train vocab
            recs.append({"qid": qid, "img_id": img_ids[img_rows[k % len(img_rows)]],
                         "img_name": "x.jpg", "question": f"q{qid}", "answer": ans,
                         "answer_type": "CLOSED" if ans in ("yes", "no") else "OPEN",
                         "content_type": ["Organ", "Position", "Abnormality"][k % 3],
                         "modality": "CT", "location": "Chest"})
            v = rng.normal(scale=0.1, size=TXT_DIM)
            v[(ANSWERS.index(ans) if ans in ANSWERS else 3) * 3] += 3.0
            q.append(v)
            qid += 1
        write_jsonl(processed / f"{split}.jsonl", recs)
        q = np.array(q, dtype=np.float16)
        np.savez(feat / f"questions_{split}.npz", qid=np.array([r["qid"] for r in recs]),
                 cls=q, mean=q * 0.5)
        splits[split] = recs

    (processed / "vocab.json").write_text(json.dumps(build_vocab(splits["train"])))
    return processed, feat
