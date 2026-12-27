"""Image datasets for VisionX AI.

A *source* is one dataset you add with --data NAME=PATH. PATH is either a folder or a .zip.
Inside it, every image must sit under a class folder somewhere in its path:

    real / human / nature / natural / camera / authentic        -> 0 (real)
    fake / ai / generated / synthetic / artificial              -> 1 (AI-generated)

Optional split folders (train/, val/ or validation/, test/) are respected: test images are never
used for training or for choosing the checkpoint. Without them, a seeded split is made per source
and per class, so every source is represented in validation and test.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image, ImageFile, ImageFilter

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
POSITIVE = {"fake", "ai", "generated", "synthetic", "artificial", "ai_generated"}
NEGATIVE = {"real", "human", "nature", "natural", "camera", "authentic", "real_human"}
SPLITS = {"train": "train", "val": "val", "validation": "val", "test": "test"}

# Refuse absurdly large images (decompression bombs) but allow big camera photos.
Image.MAX_IMAGE_PIXELS = 120_000_000
ImageFile.LOAD_TRUNCATED_IMAGES = False


@dataclass(frozen=True)
class Record:
    source: str
    location: str  # file path, or member name inside a zip
    label: int  # 0 real, 1 AI-generated
    split: str | None  # train / val / test if the dataset says so
    archive: str | None = None  # zip path when location is inside a zip


def _norm(part: str) -> str:
    return part.casefold().replace("-", "_").replace(" ", "_")


def _label_and_split(parts) -> tuple[int | None, str | None]:
    label = None
    split = None
    for part in parts:
        name = _norm(part)
        if name in SPLITS and split is None:
            split = SPLITS[name]
    for part in reversed(parts):
        name = _norm(part)
        if name in POSITIVE:
            label = 1
            break
        if name in NEGATIVE:
            label = 0
            break
    return label, split


def index_source(name: str, path: str | Path) -> list[Record]:
    """List every labelled image in one source. Images without a class folder are skipped."""
    path = Path(path)
    records: list[Record] = []
    if path.suffix.casefold() == ".zip":
        with ZipFile(path) as archive:
            for member in archive.namelist():
                if PurePosixPath(member).suffix.casefold() not in IMAGE_EXTENSIONS:
                    continue
                label, split = _label_and_split(PurePosixPath(member).parts[:-1])
                if label is not None:
                    records.append(Record(name, member, label, split, str(path)))
    elif path.is_dir():
        for file in sorted(path.rglob("*")):
            if file.is_file() and file.suffix.casefold() in IMAGE_EXTENSIONS:
                label, split = _label_and_split(file.relative_to(path).parts[:-1])
                if label is not None:
                    records.append(Record(name, str(file), label, split))
    else:
        raise FileNotFoundError(f"{name}: {path} is not a folder or a .zip file")
    if not records:
        raise ValueError(
            f"{name}: no labelled images found in {path}. Put images under REAL/ and FAKE/ "
            "(or HUMAN/ and AI/) folders."
        )
    return records


def split_records(
    records: list[Record],
    val_fraction: float,
    test_fraction: float,
    seed: int,
    max_per_class: int | None = None,
) -> dict[str, list[Record]]:
    """Split per source and class. Dataset-provided splits win; the rest is split by seed."""
    rng = random.Random(seed)
    out: dict[str, list[Record]] = {"train": [], "val": [], "test": []}
    groups: dict[tuple[str, int], list[Record]] = {}
    for record in records:
        groups.setdefault((record.source, record.label), []).append(record)
    for (_, _), group in sorted(groups.items()):
        rng.shuffle(group)
        if max_per_class:
            group = group[:max_per_class]
        given = [r for r in group if r.split]
        free = [r for r in group if not r.split]
        for r in given:
            out[r.split].append(r)
        has_test = any(r.split == "test" for r in given)
        has_val = any(r.split == "val" for r in given)
        n = len(free)
        n_test = 0 if has_test else int(round(n * test_fraction))
        n_val = 0 if has_val else int(round(n * val_fraction))
        out["test"].extend(free[:n_test])
        out["val"].extend(free[n_test : n_test + n_val])
        out["train"].extend(free[n_test + n_val :])
        # A dataset with only train/ and test/ folders: carve validation out of train.
        if has_test and not has_val and not free:
            train_given = [r for r in given if r.split == "train"]
            k = int(round(len(train_given) * val_fraction))
            moved = set(train_given[:k])
            out["train"] = [r for r in out["train"] if r not in moved]
            out["val"].extend(moved)
    for part in out.values():
        rng.shuffle(part)
    return out


def load_image(record: Record, archives: dict) -> Image.Image:
    if record.archive:
        archive = archives.get(record.archive)
        if archive is None:
            archive = archives[record.archive] = ZipFile(record.archive)
        source = io.BytesIO(archive.read(record.location))
    else:
        source = record.location
    with Image.open(source) as image:
        return image.convert("RGB")


# ---- Augmentations ------------------------------------------------------------------------
# Detectors often learn the "fingerprint" of resizing or compression instead of AI artefacts.
# Training on randomly compressed, resized and blurred copies of BOTH classes stops that, and
# makes the model hold up on WhatsApp-style photos, screenshots and re-saved files.


def jpeg(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as out:
        return out.convert("RGB")


def crop_or_pad(image: Image.Image, size: int, rng: random.Random | None) -> Image.Image:
    """Crop a size x size window without resampling (keeps fine detail). Small images are
    scaled up so their short side equals size."""
    w, h = image.size
    if min(w, h) < size:
        scale = size / min(w, h)
        image = image.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BICUBIC)
        w, h = image.size
    if rng is None:
        left, top = (w - size) // 2, (h - size) // 2
    else:
        left, top = rng.randint(0, w - size), rng.randint(0, h - size)
    return image.crop((left, top, left + size, top + size))


def augment(image: Image.Image, size: int, rng: random.Random) -> Image.Image:
    # Sometimes shrink a large image first, as phones and apps do.
    if rng.random() < 0.3 and min(image.size) > size * 1.5:
        f = rng.uniform(size / min(image.size), 1.0)
        image = image.resize((max(1, round(image.width * f)), max(1, round(image.height * f))), Image.BILINEAR)
    image = crop_or_pad(image, size, rng)
    if rng.random() < 0.5:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.1:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.2)))
    if rng.random() < 0.15:
        f = rng.uniform(0.5, 0.9)
        small = image.resize((round(size * f), round(size * f)), Image.BILINEAR)
        image = small.resize((size, size), Image.BILINEAR)
    if rng.random() < 0.5:
        image = jpeg(image, rng.randint(55, 98))
    return image
