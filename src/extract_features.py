"""Step 2: run the frozen encoders ONCE and save their outputs to disk.

    python -m src.extract_features --processed_dir C:\\medvqa_data\\processed \\
        --slake_root C:\\medvqa_data\\SLAKE --feat_dir C:\\medvqa_data\\features

The encoders are never trained, so their outputs never change. Saving them once means
every experiment afterwards trains only the small model on top, which is fast on a laptop.

Images    -> DINOv2 ViT-S/14. Each whole image is resized to a square (no crop):
             224 px -> 16x16 = 256 patch tokens  (global expert)
             448 px -> 32x32 = 1024 patch tokens (local expert)
Questions -> BiomedBERT (falls back to bert-base-uncased if it can't be downloaded).

Files written to --feat_dir (all float16):
    image_index.json                       img_id -> row in the image arrays
    images_224.npy, images_448.npy         [num_images, num_tokens, 384] patch tokens
    images_224_cls.npy, images_448_cls.npy [num_images, 384] CLS tokens
    questions_{split}.npz                  qid, cls, mean, tokens, mask (rows follow {split}.jsonl)
    meta.json                              which encoders were used, sizes, timings
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image

from src.data import read_jsonl
from src.utils import get_device

SPLITS = ("train", "val", "test")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PATCH_SIZE = 14                       # DINOv2 ViT-S/14 cuts the image into 14x14-pixel patches
IMAGE_MODEL = "facebook/dinov2-small"
TEXT_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
TEXT_FALLBACK = "bert-base-uncased"


# =============================================================================
# Loading the encoders
# =============================================================================

def load_image_encoder(name=IMAGE_MODEL):
    from transformers import AutoModel
    return AutoModel.from_pretrained(name).eval()


def load_text_encoder(name=TEXT_MODEL, fallback=TEXT_FALLBACK):
    """Returns (model, tokenizer, name of the model actually loaded)."""
    from transformers import AutoModel, AutoTokenizer
    try:
        return AutoModel.from_pretrained(name).eval(), AutoTokenizer.from_pretrained(name), name
    except OSError as error:
        print(f"Could not load {name} ({error}); falling back to {fallback}")
        model = AutoModel.from_pretrained(fallback).eval()
        return model, AutoTokenizer.from_pretrained(fallback), fallback


# =============================================================================
# Encoding
# =============================================================================

def load_image(path, size):
    """Read an image as RGB, resize to size x size, normalize. Returns [3, size, size]."""
    img = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    pixels = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (pixels - mean) / std


def to_float16(tensor):
    return tensor.float().cpu().numpy().astype(np.float16)


@torch.inference_mode()
def encode_images(model, paths, size, device, batch_size=8):
    """Returns (cls [N, D], patches [N, (size/14)^2, D]) as float16 numpy arrays."""
    cls_out, patch_out = [], []
    for start in range(0, len(paths), batch_size):
        pixels = torch.stack([load_image(p, size) for p in paths[start:start + batch_size]])
        # last_hidden_state: [B, 1 + num_patches, D]; token 0 is CLS, the rest are patches
        hidden = model(pixel_values=pixels.to(device)).last_hidden_state
        cls_out.append(to_float16(hidden[:, 0]))
        patch_out.append(to_float16(hidden[:, 1:]))
    return np.concatenate(cls_out), np.concatenate(patch_out)


@torch.inference_mode()
def encode_questions(model, tokenizer, questions, max_len, device, batch_size=64):
    """Encode questions with the text model.

    Returns:
        cls    [N, D]           float16, the [CLS] token (what our models use by default)
        mean   [N, D]           float16, average over real tokens (padding excluded)
        tokens [N, max_len, D]  float16, every token
        mask   [N, max_len]     bool, True for real tokens, False for padding
    """
    cls_out, mean_out, token_out, mask_out = [], [], [], []
    for start in range(0, len(questions), batch_size):
        enc = tokenizer(questions[start:start + batch_size], padding="max_length",
                        truncation=True, max_length=max_len, return_tensors="pt").to(device)
        hidden = model(input_ids=enc["input_ids"],
                       attention_mask=enc["attention_mask"]).last_hidden_state
        real = enc["attention_mask"].unsqueeze(-1).float()     # 1 for real tokens, 0 for padding
        cls_out.append(hidden[:, 0])
        mean_out.append((hidden * real).sum(1) / real.sum(1))   # includes [CLS] and [SEP]
        token_out.append(hidden)
        mask_out.append(enc["attention_mask"].bool())
    return {"cls": to_float16(torch.cat(cls_out)),
            "mean": to_float16(torch.cat(mean_out)),
            "tokens": to_float16(torch.cat(token_out)),
            "mask": torch.cat(mask_out).cpu().numpy()}


# =============================================================================
# Main extraction
# =============================================================================

def extract(processed_dir, slake_root, feat_dir, image_model, text_model, tokenizer,
            sizes=(224, 448), device=None, image_batch=8, text_batch=64, meta_extra=None):
    device = device or get_device()
    image_model.to(device)
    text_model.to(device)
    os.makedirs(feat_dir, exist_ok=True)
    splits = {s: read_jsonl(os.path.join(processed_dir, f"{s}.jsonl")) for s in SPLITS}
    timings = {}

    # --- Images: one row per unique image (many questions share an image) ---
    img_names = {}
    for records in splits.values():
        for r in records:
            img_names.setdefault(r["img_id"], r["img_name"])
    img_ids = sorted(img_names)
    paths = [os.path.join(slake_root, "imgs", img_names[i]) for i in img_ids]

    with open(os.path.join(feat_dir, "image_index.json"), "w") as f:
        json.dump({str(img_id): row for row, img_id in enumerate(img_ids)}, f)

    for size in sizes:
        t0 = time.time()
        cls, patches = encode_images(image_model, paths, size, device, image_batch)
        np.save(os.path.join(feat_dir, f"images_{size}.npy"), patches)
        np.save(os.path.join(feat_dir, f"images_{size}_cls.npy"), cls)
        timings[f"images_{size}_sec"] = round(time.time() - t0, 1)
        print(f"images {size}px: {patches.shape} in {timings[f'images_{size}_sec']}s")

    # --- Questions: pad every split to the longest question in the whole dataset ---
    all_questions = [r["question"] for records in splits.values() for r in records]
    max_len = max(len(ids) for ids in tokenizer(all_questions)["input_ids"])
    for split, records in splits.items():
        t0 = time.time()
        q = encode_questions(text_model, tokenizer, [r["question"] for r in records],
                             max_len, device, text_batch)
        np.savez(os.path.join(feat_dir, f"questions_{split}.npz"),
                 qid=np.array([r["qid"] for r in records]), **q)
        timings[f"questions_{split}_sec"] = round(time.time() - t0, 1)
        print(f"questions {split}: {q['tokens'].shape} in {timings[f'questions_{split}_sec']}s")

    meta = {"sizes": list(sizes), "patch_size": PATCH_SIZE,
            "grid": {str(s): s // PATCH_SIZE for s in sizes},
            "image_dim": int(patches.shape[-1]), "text_dim": int(q["cls"].shape[-1]),
            "max_question_len": max_len, "num_images": len(img_ids),
            "image_preprocess": "RGB, square resize (bicubic, no crop), ImageNet mean/std",
            "device": str(device), "timings": timings, **(meta_extra or {})}
    with open(os.path.join(feat_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    parser = argparse.ArgumentParser(description="Cache frozen encoder features (step 2)")
    parser.add_argument("--processed_dir", default=r"C:\medvqa_data\processed")
    parser.add_argument("--slake_root", default=r"C:\medvqa_data\SLAKE")
    parser.add_argument("--feat_dir", default=r"C:\medvqa_data\features")
    parser.add_argument("--sizes", type=int, nargs="+", default=[224, 448])
    parser.add_argument("--image_model", default=IMAGE_MODEL)
    parser.add_argument("--text_model", default=TEXT_MODEL)
    parser.add_argument("--image_batch", type=int, default=8)
    parser.add_argument("--text_batch", type=int, default=64)
    args = parser.parse_args()

    image_model = load_image_encoder(args.image_model)
    text_model, tokenizer, text_name = load_text_encoder(args.text_model)
    meta = extract(args.processed_dir, args.slake_root, args.feat_dir, image_model,
                   text_model, tokenizer, args.sizes, image_batch=args.image_batch,
                   text_batch=args.text_batch,
                   meta_extra={"image_model": args.image_model, "text_model": text_name})
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
