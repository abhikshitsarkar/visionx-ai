"""Train and evaluate VisionX AI v1 on a class-folder image dataset.

Expected layout (CIFAKE's published layout works directly):
    DATA_ROOT/
      train/REAL/*    train/FAKE/*
      test/REAL/*     test/FAKE/*

If DATA_ROOT/val is absent, a seeded stratified validation split is carved
out of train. The test folder is never sampled into training or validation.
"""

import argparse
import io
import json
import random
import time
from pathlib import Path
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import VisionXCNN

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
POSITIVE_DIRS = {"fake", "ai", "generated", "synthetic", "artificial"}
NEGATIVE_DIRS = {"real", "human", "nature", "natural", "camera"}


def label_from_path(path: Path, root: Path) -> int:
    """Map class folder names to 0=human/real and 1=AI-generated."""
    relative = path.relative_to(root)
    return label_from_components(relative.parts[:-1], path)


def label_from_components(components, display_path):
    for component in reversed(components):
        name = component.casefold().replace("-", "_").replace(" ", "_")
        if name in POSITIVE_DIRS:
            return 1
        if name in NEGATIVE_DIRS:
            return 0
    raise ValueError(
        f"Could not infer a label from {display_path}. Put images under REAL/HUMAN "
        "or FAKE/AI class folders."
    )


def records_in(root: Path):
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset split directory does not exist: {root}")
    records = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS:
            records.append((path, label_from_path(path, root)))
    counts = [sum(label == i for _, label in records) for i in (0, 1)]
    if min(counts) == 0:
        raise ValueError(f"{root} must contain both real/human and fake/AI images; found {counts}.")
    return records


def records_in_archive(archive_path: Path, split: str):
    """Index a CIFAKE-style ZIP without expanding its many small image files."""
    records = []
    prefix = f"{split}/"
    with ZipFile(archive_path) as archive:
        for name in archive.namelist():
            if not name.startswith(prefix) or Path(name).suffix.casefold() not in IMAGE_EXTENSIONS:
                continue
            parts = PurePosixPath(name).parts
            records.append((name, label_from_components(parts[1:-1], name)))
    counts_by_label = [sum(label == i for _, label in records) for i in (0, 1)]
    if min(counts_by_label) == 0:
        raise ValueError(f"Archive split {split!r} must contain both REAL and FAKE images; found {counts_by_label}.")
    return records


def stratified_split(records, validation_fraction, seed):
    rng = random.Random(seed)
    train, validation = [], []
    for label in (0, 1):
        group = [record for record in records if record[1] == label]
        rng.shuffle(group)
        n_validation = max(1, int(round(len(group) * validation_fraction)))
        validation.extend(group[:n_validation])
        train.extend(group[n_validation:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


class ImageRecords(Dataset):
    def __init__(self, records, image_size, augment=False, archive_path=None):
        self.records = records
        self.image_size = image_size
        self.augment = augment
        self.archive_path = Path(archive_path) if archive_path else None
        self._archive = None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, label = self.records[index]
        if self.archive_path is not None:
            if self._archive is None:
                self._archive = ZipFile(self.archive_path)
            image_source = io.BytesIO(self._archive.read(path))
        else:
            image_source = path
        with Image.open(image_source) as source:
            image = source.convert("RGB")
        if image.size != (self.image_size, self.image_size):
            image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        if self.augment and random.random() < 0.5:
            image = ImageOps.mirror(image)
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = (array - 0.5) / 0.5
        array = np.ascontiguousarray(array.transpose(2, 0, 1))
        return torch.from_numpy(array), torch.tensor(label, dtype=torch.float32)


def counts(records):
    return {"real_human": sum(y == 0 for _, y in records), "ai_generated": sum(y == 1 for _, y in records)}


def binary_metrics(labels, scores, threshold=0.5):
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    predicted = scores >= threshold
    positives = labels == 1
    negatives = ~positives
    tp = int(np.sum(predicted & positives))
    tn = int(np.sum((~predicted) & negatives))
    fp = int(np.sum(predicted & negatives))
    fn = int(np.sum((~predicted) & positives))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    n_pos, n_neg = int(positives.sum()), int(negatives.sum())
    auc = None
    if n_pos and n_neg:
        order = np.argsort(scores, kind="mergesort")
        sorted_scores = scores[order]
        ranks = np.empty(len(scores), dtype=np.float64)
        start = 0
        while start < len(scores):
            end = start + 1
            while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
                end += 1
            ranks[order[start:end]] = (start + 1 + end) / 2.0
            start = end
        auc = float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

    return {
        "threshold_ai_score": float(threshold),
        "accuracy": (tp + tn) / len(labels) if len(labels) else 0.0,
        "precision_ai_generated": precision,
        "recall_ai_generated": recall,
        "specificity_real_human": specificity,
        "f1_ai_generated": f1,
        "roc_auc": auc,
        "confusion_matrix": {"true_real_pred_real": tn, "true_real_pred_ai": fp,
                             "true_ai_pred_real": fn, "true_ai_pred_ai": tp},
        "sample_count": int(len(labels)),
    }


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses, labels, scores = [], [], []
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            losses.append(float(loss.detach().cpu()))
            labels.extend(targets.detach().cpu().numpy().astype(np.int64).tolist())
            scores.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
    metrics = binary_metrics(labels, scores)
    metrics["loss"] = float(np.mean(losses)) if losses else None
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data_source = parser.add_mutually_exclusive_group(required=True)
    data_source.add_argument("--data-root", type=Path, help="Extracted root containing train/ and test/ class folders")
    data_source.add_argument("--data-zip", type=Path, help="CIFAKE ZIP archive; read directly without extracting")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0, help="Use 0 for the simplest Windows setup")
    args = parser.parse_args()
    if not 0 < args.validation_fraction < 0.5:
        parser.error("--validation-fraction must be between 0 and 0.5")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.data_zip:
        train_records = records_in_archive(args.data_zip, "train")
        test_records = records_in_archive(args.data_zip, "test")
        with ZipFile(args.data_zip) as archive:
            has_validation = any(name.startswith("val/") for name in archive.namelist())
        validation_records = records_in_archive(args.data_zip, "val") if has_validation else None
        source_archive = args.data_zip
        dataset_source = args.data_zip.name
    else:
        train_root = args.data_root / "train"
        test_root = args.data_root / "test"
        train_records = records_in(train_root)
        test_records = records_in(test_root)
        val_root = args.data_root / "val"
        validation_records = records_in(val_root) if val_root.is_dir() else None
        source_archive = None
        dataset_source = "extracted class-folder dataset"
    if validation_records is None:
        train_records, validation_records = stratified_split(
            train_records, args.validation_fraction, args.seed
        )

    loader_options = {"batch_size": args.batch_size, "num_workers": args.num_workers,
                      "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(ImageRecords(train_records, args.image_size, augment=True, archive_path=source_archive),
                              shuffle=True, **loader_options)
    validation_loader = DataLoader(ImageRecords(validation_records, args.image_size, archive_path=source_archive),
                                   shuffle=False, **loader_options)
    test_loader = DataLoader(ImageRecords(test_records, args.image_size, archive_path=source_archive),
                             shuffle=False, **loader_options)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = VisionXCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    history = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_val_metrics = None
    checkpoint_path = args.output_dir / "visionx_ai_v1.pt"
    start_time = time.time()

    print(f"Device: {device}; train={len(train_records)} val={len(validation_records)} test={len(test_records)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        val_metrics = run_epoch(model, validation_loader, criterion, device)
        history.append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
        print(
            f"Epoch {epoch}/{args.epochs}  train_loss={train_metrics['loss']:.4f}  "
            f"val_loss={val_metrics['loss']:.4f}  val_acc={val_metrics['accuracy']:.4f}  "
            f"val_auc={val_metrics['roc_auc']:.4f}", flush=True
        )
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_val_metrics = val_metrics
            torch.save({
                "model_name": "VisionX AI v1 baseline",
                "architecture": "VisionXCNN",
                "state_dict": model.state_dict(),
                "image_size": args.image_size,
                "normalization": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
                "class_order": ["real_human", "ai_generated"],
                "seed": args.seed,
            }, checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    test_metrics = run_epoch(model, test_loader, criterion, device)
    elapsed = round(time.time() - start_time, 2)
    report = {
        "model_name": "VisionX AI v1 baseline",
        "status": "trained_baseline",
        "dataset": "CIFAKE: Stable Diffusion 1.4 images vs CIFAR-10 images",
        "dataset_source": dataset_source,
        "image_size": args.image_size,
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "split_counts": {"train": counts(train_records), "validation": counts(validation_records), "test": counts(test_records)},
        "test_metrics": test_metrics,
        "best_validation_loss": best_val_loss,
        "best_epoch": best_epoch,
        "best_validation_metrics": best_val_metrics,
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "validation_fraction": args.validation_fraction,
        "training_seconds": elapsed,
        "limitations": [
            "The benchmark contains 32x32 images and only one synthetic source model (Stable Diffusion 1.4).",
            "These metrics describe the held-out CIFAKE test split, not performance on current web images or unseen generators.",
            "A score is a model estimate, not proof of image origin or authenticity.",
        ],
    }
    (args.output_dir / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print("Held-out test metrics:")
    print(json.dumps(test_metrics, indent=2))
    print(f"Saved weights and evaluation report to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
