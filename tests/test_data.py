"""Step 1 test: SLAKE preprocessing on a tiny fake dataset (no downloads)."""
import json
import os

import pytest

from src.data import prepare, read_jsonl


def _rec(qid, img_id, answer, answer_type="OPEN", q_lang="en", base_type="vqa",
         content_type="Organ"):
    return {"qid": qid, "img_id": img_id, "img_name": f"xmlab{img_id}/source.jpg",
            "question": f"question {qid}?", "answer": answer, "answer_type": answer_type,
            "q_lang": q_lang, "base_type": base_type, "content_type": content_type,
            "modality": "CT", "location": "Abdomen"}


def _write_fake_slake(root, train, val, test, val_name="validation.json", images=True):
    for fname, recs in (("train.json", train), (val_name, val), ("test.json", test)):
        with open(os.path.join(root, fname), "w", encoding="utf-8") as f:
            json.dump(recs, f, ensure_ascii=False)
    if images:  # empty placeholder files at imgs/<img_name>, as after unzipping imgs.zip
        for r in train + val + test:
            path = os.path.join(root, "imgs", r["img_name"])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "wb").close()


@pytest.fixture
def fake_slake(tmp_path):
    train = [
        _rec(1, 0, "Liver"),
        _rec(2, 0, " Yes ", answer_type="closed", content_type="Abnormality"),
        _rec(3, 0, "肝脏", q_lang="zh"),           # dropped: Chinese
        _rec(4, 0, "spleen", base_type="kg"),      # dropped: knowledge question
        _rec(5, 0, "liver"),
    ]
    val = [_rec(10, 1, "yes", answer_type="CLOSED")]
    test = [
        _rec(20, 2, "liver"),
        _rec(21, 2, "no", answer_type="CLOSED"),   # not in train vocab
        _rec(22, 2, "YES", answer_type="CLOSED"),
    ]
    _write_fake_slake(tmp_path, train, val, test)
    return tmp_path


def test_filter_vocab_and_coverage(fake_slake, tmp_path):
    out = tmp_path / "processed"
    stats = prepare(str(fake_slake), str(out))

    train = read_jsonl(out / "train.jsonl")
    assert [r["qid"] for r in train] == [1, 2, 5]
    assert {r["answer"] for r in train} == {"liver", "yes"}
    assert train[1]["answer_type"] == "CLOSED"
    assert train[1]["content_type"] == "Abnormality"

    vocab = json.loads((out / "vocab.json").read_text(encoding="utf-8"))
    assert vocab["idx2answer"] == ["liver", "yes"]      # sorted by train frequency
    assert "spleen" not in vocab["answer2idx"]          # kg answers never enter the vocab

    cov = stats["test_coverage"]
    assert cov["overall"] == pytest.approx(2 / 3)
    assert cov["by_answer_type"] == {"CLOSED": 0.5, "OPEN": 1.0}
    assert cov["uncovered_answers"] == {"no": 1}
    assert stats["splits"]["test"]["num_images"] == 1


def test_shared_image_raises(tmp_path):
    _write_fake_slake(tmp_path, [_rec(1, 0, "liver")], [_rec(2, 1, "yes")],
                      [_rec(3, 0, "liver")])
    with pytest.raises(ValueError, match="train and test"):
        prepare(str(tmp_path), str(tmp_path / "out"))


def test_official_validate_json_name(tmp_path):
    """The Google Drive release calls the validation file validate.json."""
    _write_fake_slake(tmp_path, [_rec(1, 0, "liver")], [_rec(2, 1, "liver")],
                      [_rec(3, 2, "liver")], val_name="validate.json")
    stats = prepare(str(tmp_path), str(tmp_path / "out"))
    assert stats["splits"]["val"]["num_questions"] == 1
    assert stats["num_image_files_checked"] == 3


def test_missing_split_file_raises(tmp_path):
    _write_fake_slake(tmp_path, [_rec(1, 0, "liver")], [_rec(2, 1, "liver")],
                      [_rec(3, 2, "liver")])
    os.remove(tmp_path / "validation.json")
    with pytest.raises(FileNotFoundError, match="validate.json"):
        prepare(str(tmp_path), str(tmp_path / "out"))


def test_missing_images_raise(tmp_path):
    _write_fake_slake(tmp_path, [_rec(1, 0, "liver")], [_rec(2, 1, "liver")],
                      [_rec(3, 2, "liver")])
    os.remove(tmp_path / "imgs" / "xmlab2" / "source.jpg")
    with pytest.raises(FileNotFoundError, match="1 of 3 images missing"):
        prepare(str(tmp_path), str(tmp_path / "out"))
    # the check can be turned off
    prepare(str(tmp_path), str(tmp_path / "out"), check_images=False)


def test_no_imgs_folder_raises(tmp_path):
    _write_fake_slake(tmp_path, [_rec(1, 0, "liver")], [_rec(2, 1, "liver")],
                      [_rec(3, 2, "liver")], images=False)
    with pytest.raises(FileNotFoundError, match="Image folder not found"):
        prepare(str(tmp_path), str(tmp_path / "out"))
