"""Download images from a Hugging Face dataset into REAL/ and FAKE/ folders for train.py.

Works on Kaggle or Colab (this needs internet). It streams, so it never downloads the whole
dataset; --max-per-class decides how many images you keep.

Example (a research-only dataset; check the licence before any commercial use):
    python tools/fetch_hf.py OwensLab/CommunityForensics-Small --split train \
        --label-col label --fake-values 1 --real-values 0 --image-col image_data \
        --max-per-class 20000 --out data/commfor

If the dataset is gated, accept its terms on the website first and log in with
`huggingface-cli login` (the token stays on that machine; never paste it into code).
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image


def as_image(value) -> Image.Image:
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict) and value.get("bytes"):
        return Image.open(io.BytesIO(value["bytes"]))
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value))
    raise ValueError("unsupported image value")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--image-col", default="image")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--fake-values", nargs="+", default=["1", "fake", "ai", "generated"])
    ap.add_argument("--real-values", nargs="+", default=["0", "real", "human"])
    ap.add_argument("--max-per-class", type=int, default=10000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset(args.dataset, args.config, split=args.split, streaming=True)
    out = Path(args.out)
    (out / "REAL").mkdir(parents=True, exist_ok=True)
    (out / "FAKE").mkdir(parents=True, exist_ok=True)
    fake = {v.casefold() for v in args.fake_values}
    real = {v.casefold() for v in args.real_values}
    counts = {"REAL": 0, "FAKE": 0}
    for i, row in enumerate(ds):
        value = str(row.get(args.label_col)).casefold()
        cls = "FAKE" if value in fake else "REAL" if value in real else None
        if cls is None or counts[cls] >= args.max_per_class:
            if all(c >= args.max_per_class for c in counts.values()):
                break
            continue
        try:
            image = as_image(row[args.image_col])
            fmt = (image.format or "PNG").upper()
            ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}.get(fmt, "png")
            image.save(out / cls / f"{i:08d}.{ext}", format="JPEG" if ext == "jpg" else ext.upper(),
                       **({"quality": 95} if ext == "jpg" else {}))
            counts[cls] += 1
        except Exception as e:  # skip broken rows
            print(f"skip {i}: {e}")
        if sum(counts.values()) % 1000 == 0:
            print(counts, flush=True)
    print("done", counts)


if __name__ == "__main__":
    main()
