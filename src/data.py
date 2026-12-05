"""Step 1: prepare the SLAKE questions, and serve training batches from cached features.

Part 1 (run once):
    python -m src.data --slake_root C:\\medvqa_data\\SLAKE --out_dir C:\\medvqa_data\\processed

    - keeps English (q_lang == "en"), vision-only (base_type == "vqa") questions
    - checks that no image appears in two splits, and that every image file exists
    - builds the answer list from TRAIN answers only (lowercased)
    - writes train/val/test.jsonl, vocab.json and data_stats.json to --out_dir

Part 2 (used by training): FeatureSplit holds one split's questions plus the cached
encoder features (from src/extract_features.py) and hands out batches.
"""
import argparse
import json
import os
from collections import Counter

import numpy as np
import torch

# The Hugging Face copy (BoKelvin/SLAKE) calls the validation file "validation.json";
# the official Slake1.0 release calls it "validate.json". The first one found is used.
SPLIT_FILES = {"train": ["train.json"],
               "val": ["validation.json", "validate.json"],
               "test": ["test.json"]}
IMG_DIR = "imgs"

# Label for val/test answers that never appear in train. Such questions always count as wrong.
IGNORE_INDEX = -100


# =============================================================================
# Part 1: preprocessing
# =============================================================================

def find_split_file(slake_root, split):
    """Path of the json file for `split`, accepting either validation file name."""
    candidates = SPLIT_FILES[split]
    for file_name in candidates:
        path = os.path.join(slake_root, file_name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"No {split} file in {slake_root}; looked for {candidates}")


def load_raw_split(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def normalize_answer(answer):
    """Lowercase and collapse spaces, so "Left Lung " and "left lung" are the same class."""
    return " ".join(str(answer).strip().lower().split())


def filter_records(raw_records):
    """Keep English, vision-only questions, with only the fields we use."""
    records = []
    for r in raw_records:
        if r.get("q_lang") != "en" or r.get("base_type") != "vqa":
            continue
        records.append({
            "qid": r["qid"],
            "img_id": r["img_id"],
            "img_name": r["img_name"],                   # e.g. "xmlab1/source.jpg"
            "question": r["question"].strip(),
            "answer": normalize_answer(r["answer"]),
            "answer_type": r["answer_type"].upper(),     # OPEN or CLOSED (yes/no)
            "content_type": r["content_type"],           # Organ, Position, Abnormality, ...
            "modality": r.get("modality", ""),
            "location": r.get("location", ""),
        })
    return records


def check_image_disjoint(splits):
    """Raise if any image appears in more than one split (that would leak test images)."""
    images = {name: {r["img_id"] for r in records} for name, records in splits.items()}
    names = list(images)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = images[a] & images[b]
            if shared:
                raise ValueError(f"{len(shared)} images shared between {a} and {b}: "
                                 f"{sorted(shared)[:10]}")


def check_images_exist(slake_root, splits):
    """Raise if any image file is missing under <slake_root>/imgs/ (usually a bad unzip).
    Returns how many image files were checked."""
    img_root = os.path.join(slake_root, IMG_DIR)
    if not os.path.isdir(img_root):
        raise FileNotFoundError(f"Image folder not found: {img_root}. Unzip imgs.zip into "
                                f"{slake_root} so that imgs/xmlab0/source.jpg exists there.")
    names = sorted({r["img_name"] for records in splits.values() for r in records})
    missing = [n for n in names if not os.path.isfile(os.path.join(img_root, n))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(names)} images missing under "
                                f"{img_root}, e.g. {missing[:5]}")
    return len(names)


def build_vocab(train_records):
    """Answer classes from train answers only, most frequent first (ties alphabetical)."""
    counts = Counter(r["answer"] for r in train_records)
    idx2answer = sorted(counts, key=lambda answer: (-counts[answer], answer))
    return {"answer2idx": {answer: i for i, answer in enumerate(idx2answer)},
            "idx2answer": idx2answer,
            "train_counts": dict(counts)}


def answer_coverage(records, answer2idx):
    """Share of questions whose answer is in the answer list, overall and by answer_type."""
    def covered_fraction(subset):
        if not subset:
            return 0.0
        return sum(r["answer"] in answer2idx for r in subset) / len(subset)

    answer_types = sorted({r["answer_type"] for r in records})
    by_type = {t: covered_fraction([r for r in records if r["answer_type"] == t])
               for t in answer_types}
    missing = Counter(r["answer"] for r in records if r["answer"] not in answer2idx)
    return {"overall": covered_fraction(records),
            "by_answer_type": by_type,
            "num_uncovered_questions": sum(missing.values()),
            "uncovered_answers": dict(missing.most_common())}


def split_stats(records):
    """Counts for the dataset section of the report."""
    return {"num_questions": len(records),
            "num_images": len({r["img_id"] for r in records}),
            "answer_type": dict(Counter(r["answer_type"] for r in records)),
            "content_type": dict(Counter(r["content_type"] for r in records)),
            "modality": dict(Counter(r["modality"] for r in records))}


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def prepare(slake_root, out_dir, check_images=True):
    """Run all of Part 1 and write the outputs. Returns the statistics dict."""
    splits = {}
    for name in SPLIT_FILES:
        raw = load_raw_split(find_split_file(slake_root, name))
        splits[name] = filter_records(raw)

    check_image_disjoint(splits)
    num_image_files = check_images_exist(slake_root, splits) if check_images else None

    vocab = build_vocab(splits["train"])
    stats = {
        "num_image_files_checked": num_image_files,
        "splits": {name: split_stats(records) for name, records in splits.items()},
        "num_answer_classes": len(vocab["idx2answer"]),
        "val_coverage": answer_coverage(splits["val"], vocab["answer2idx"]),
        "test_coverage": answer_coverage(splits["test"], vocab["answer2idx"]),
    }

    os.makedirs(out_dir, exist_ok=True)
    for name, records in splits.items():
        write_jsonl(os.path.join(out_dir, f"{name}.jsonl"), records)
    write_json(os.path.join(out_dir, "vocab.json"), vocab)
    write_json(os.path.join(out_dir, "data_stats.json"), stats)
    return stats


def print_summary(stats):
    """Print split sizes, answer coverage and question categories."""
    print(f"{'split':<6} {'images':>7} {'questions':>10} {'open':>6} {'closed':>7}")
    for name, s in stats["splits"].items():
        types = s["answer_type"]
        print(f"{name:<6} {s['num_images']:>7} {s['num_questions']:>10} "
              f"{types.get('OPEN', 0):>6} {types.get('CLOSED', 0):>7}")

    if stats.get("num_image_files_checked") is not None:
        print(f"\nimage files found: {stats['num_image_files_checked']}")

    print(f"\nanswer classes (train only): {stats['num_answer_classes']}")
    for name in ("val", "test"):
        cov = stats[f"{name}_coverage"]
        by_type = ", ".join(f"{t} {v:.1%}" for t, v in cov["by_answer_type"].items())
        print(f"{name} answer coverage: {cov['overall']:.1%} ({by_type}); "
              f"{cov['num_uncovered_questions']} questions uncovered")

    print("\ncontent_type counts:")
    content_types = sorted({t for s in stats["splits"].values() for t in s["content_type"]})
    for t in content_types:
        counts = "  ".join(f"{name}={stats['splits'][name]['content_type'].get(t, 0)}"
                           for name in stats["splits"])
        print(f"  {t:<12} {counts}")


# =============================================================================
# Part 2: batches from cached features
# =============================================================================

def load_vocab(processed_dir):
    with open(os.path.join(processed_dir, "vocab.json"), encoding="utf-8") as f:
        return json.load(f)


def load_image_bank(feat_dir, sizes):
    """Load the cached image features into memory.

    Returns:
        index: img_id -> row number in the feature arrays
        bank:  {image size: float16 tensor [num_images, num_tokens, feature_dim]}
    """
    with open(os.path.join(feat_dir, "image_index.json")) as f:
        index = {int(img_id): row for img_id, row in json.load(f).items()}
    bank = {size: torch.from_numpy(np.load(os.path.join(feat_dir, f"images_{size}.npy")))
            for size in sorted(set(sizes))}
    return index, bank


class FeatureSplit:
    """One split (train, val or test) ready for training.

    Everything is already in memory, so batches are built by indexing tensors directly
    (much faster on CPU than a PyTorch DataLoader).

    global_size / local_size choose which cached resolution each expert sees. The
    same-resolution ablation is simply local_size=224.
    """

    def __init__(self, processed_dir, feat_dir, split, answer2idx, image_index, image_bank,
                 global_size=224, local_size=448, question_feat="cls"):
        self.split = split
        self.records = read_jsonl(os.path.join(processed_dir, f"{split}.jsonl"))

        questions = np.load(os.path.join(feat_dir, f"questions_{split}.npz"))
        if questions["qid"].tolist() != [r["qid"] for r in self.records]:
            raise ValueError(f"questions_{split}.npz rows do not match {split}.jsonl")

        self.question = torch.from_numpy(questions[question_feat])       # [N, text_dim] fp16
        self.img_rows = torch.tensor([image_index[r["img_id"]] for r in self.records])
        self.labels = torch.tensor([answer2idx.get(r["answer"], IGNORE_INDEX)
                                    for r in self.records])
        self.feats = {"global": image_bank[global_size], "local": image_bank[local_size]}
        self.answer_type = [r["answer_type"] for r in self.records]
        self.content_type = [r["content_type"] for r in self.records]

    def __len__(self):
        return len(self.records)

    def batch(self, idx, inputs=("global", "local")):
        """Batch dict for the question indices `idx`, in float32.

        `inputs` lists the image views the model actually uses, so a question-only
        model does not pay for loading image features.
        """
        batch = {"question": self.question[idx].float(),
                 "labels": self.labels[idx],
                 "index": idx}
        rows = self.img_rows[idx]
        for view in inputs:
            batch[view] = self.feats[view][rows].float()
        return batch

    def batches(self, batch_size, inputs=("global", "local"), shuffle=False, generator=None):
        """Yield batches covering the whole split once (shuffled if asked)."""
        if shuffle:
            order = torch.randperm(len(self), generator=generator)
        else:
            order = torch.arange(len(self))
        for start in range(0, len(self), batch_size):
            yield self.batch(order[start:start + batch_size], inputs)


def main():
    parser = argparse.ArgumentParser(description="Prepare SLAKE questions (step 1)")
    parser.add_argument("--slake_root", default=r"C:\medvqa_data\SLAKE")
    parser.add_argument("--out_dir", default=r"C:\medvqa_data\processed")
    parser.add_argument("--skip_image_check", action="store_true",
                        help="don't verify that every image file exists")
    args = parser.parse_args()
    stats = prepare(args.slake_root, args.out_dir, check_images=not args.skip_image_check)
    print_summary(stats)


if __name__ == "__main__":
    main()
