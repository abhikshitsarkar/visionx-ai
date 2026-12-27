"""Train VisionX AI v2: an AI-generated image detector.

Example (Kaggle / Colab GPU):
    python train.py \
        --data cifake=/kaggle/input/cifake-real-and-ai-generated-synthetic-images \
        --data myfakes=/kaggle/working/data/myfakes \
        --epochs 6 --output-dir artifacts

Each --data adds one source (a folder or .zip with REAL/ and FAKE/ class folders; see
visionx_ai/data.py). Add as many as you have. Use --holdout NAME to keep a whole source out of
training and test on it, which shows how well the model copes with a generator it has never seen.

Steps: index sources -> split per source -> train the head on a frozen backbone -> unfreeze the
last blocks and fine-tune -> keep the checkpoint with the lowest validation loss -> calibrate
(temperature + two thresholds) on validation -> test once per source, plus robustness tests.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from visionx_ai import __version__
from visionx_ai.data import augment, crop_or_pad, index_source, jpeg, load_image, split_records
from visionx_ai.metrics import summary, threshold_for_false_alarm, threshold_for_miss
from visionx_ai.model import DEFAULT_BACKBONE, VisionXNet
from visionx_ai.predictor import to_tensor


class Images(Dataset):
    def __init__(self, records, size, mean, std, train: bool, seed: int, distort=None):
        self.records, self.size, self.mean, self.std = records, size, mean, std
        self.train, self.seed, self.distort = train, seed, distort
        self.archives: dict = {}
        self.epoch = 0

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        rng = random.Random((self.seed, self.epoch, i).__hash__()) if self.train else None
        try:
            image = load_image(r, self.archives)
        except Exception:  # unreadable file: use a neighbour instead of crashing a long run
            return self[(i + 1) % len(self)]
        if self.train:
            image = augment(image, self.size, rng)
        else:
            if self.distort:
                image = self.distort(image)
            image = crop_or_pad(image, self.size, None)
        return to_tensor(image, self.mean, self.std), torch.tensor(r.label, dtype=torch.float32), i


DISTORTIONS = {
    "jpeg_q70": lambda im: jpeg(im, 70),
    "half_size": lambda im: im.resize((max(1, im.width // 2), max(1, im.height // 2)), Image.BILINEAR),
    "half_size_jpeg_q75": lambda im: jpeg(im.resize((max(1, im.width // 2), max(1, im.height // 2)), Image.BILINEAR), 75),
}


def parse_sources(items):
    out = []
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--data needs NAME=PATH, got {item!r}")
        name, path = item.split("=", 1)
        out.append((name.strip(), path.strip()))
    return out


@torch.no_grad()
def collect(model, loader, device, amp):
    model.eval()
    logits, labels, idx = [], [], []
    for x, y, i in loader:
        with torch.autocast(device.type, enabled=amp):
            out = model(x.to(device, non_blocking=True))
        logits.append(out.float().cpu())
        labels.append(y)
        idx.append(i)
    return torch.cat(logits), torch.cat(labels), torch.cat(idx)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    t = torch.zeros(1, requires_grad=True)  # log temperature
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=100)
    bce = nn.BCEWithLogitsLoss()

    def step():
        opt.zero_grad()
        loss = bce(logits / t.exp(), labels)
        loss.backward()
        return loss

    opt.step(step)
    return float(t.exp().clamp(0.05, 20))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", action="append", required=True, help="NAME=PATH, repeat for more sources")
    ap.add_argument("--holdout", action="append", default=[], help="source NAME used only for testing")
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE)
    ap.add_argument("--no-pretrained", action="store_true", help="random start (testing only)")
    ap.add_argument("--image-size", type=int, default=0, help="0 = the backbone's own size")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--head-epochs", type=int, default=1, help="epochs with the backbone frozen")
    ap.add_argument("--trainable-blocks", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--test-fraction", type=float, default=0.1)
    ap.add_argument("--max-per-class", type=int, default=0, help="cap images per source and class")
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="0 = one pass over training data")
    ap.add_argument("--false-alarm-rate", type=float, default=0.03,
                    help="max share of REAL validation images allowed to reach 'likely AI'")
    ap.add_argument("--miss-rate", type=float, default=0.05,
                    help="max share of AI validation images allowed to fall to 'likely real'")
    ap.add_argument("--robustness-max", type=int, default=2000, help="test images per robustness check")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default="artifacts")
    ap.add_argument("--resume", default="", help="start from an earlier visionx_ai.pt")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data -------------------------------------------------------------------------------
    sources = parse_sources(args.data)
    records = []
    for name, path in sources:
        found = index_source(name, path)
        print(f"[data] {name}: {sum(r.label == 0 for r in found)} real, {sum(r.label == 1 for r in found)} AI")
        records.extend(found)
    held = [r for r in records if r.source in set(args.holdout)]
    records = [r for r in records if r.source not in set(args.holdout)]
    parts = split_records(records, args.val_fraction, args.test_fraction, args.seed, args.max_per_class or None)
    parts["test"].extend(held)
    for k, v in parts.items():
        print(f"[split] {k}: {len(v)} images ({sum(r.label for r in v)} AI)")
    if not parts["train"] or not parts["val"]:
        raise SystemExit("Not enough images for training and validation.")

    # ---- model ------------------------------------------------------------------------------
    model = VisionXNet(args.backbone, pretrained=not args.no_pretrained)
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"[model] resumed from {args.resume}")
    cfg = model.data_config()
    size = args.image_size or cfg["size"]
    model.to(device)
    print(f"[model] {args.backbone} on {device}, input {size}px, {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")

    def loader(recs, train, distort=None, sampler=None):
        ds = Images(recs, size, cfg["mean"], cfg["std"], train, args.seed, distort)
        return ds, DataLoader(ds, batch_size=args.batch_size, shuffle=False, sampler=sampler,
                              num_workers=args.workers, pin_memory=amp, drop_last=train,
                              persistent_workers=train and args.workers > 0)

    # Every (source, class) pair gets the same weight, so a huge dataset cannot drown a small one.
    groups: dict = {}
    for r in parts["train"]:
        groups[(r.source, r.label)] = groups.get((r.source, r.label), 0) + 1
    weights = [1.0 / groups[(r.source, r.label)] for r in parts["train"]]
    steps = args.steps_per_epoch or math.ceil(len(parts["train"]) / args.batch_size)
    sampler = WeightedRandomSampler(weights, num_samples=steps * args.batch_size, replacement=True)
    train_ds, train_dl = loader(parts["train"], True, sampler=sampler)
    _, val_dl = loader(parts["val"], False)

    bce = nn.BCEWithLogitsLoss()
    history, best = [], (float("inf"), None)
    started = time.time()
    scaler = torch.amp.GradScaler(enabled=amp)

    for epoch in range(1, args.epochs + 1):
        head_only = epoch <= args.head_epochs
        model.freeze_backbone(0 if head_only else args.trainable_blocks)
        groups_ = [{"params": [p for p in model.head.parameters()], "lr": args.lr_head}]
        bb = [p for p in model.backbone.parameters() if p.requires_grad]
        if bb:
            groups_.append({"params": bb, "lr": args.lr_backbone})
        opt = torch.optim.AdamW(groups_, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[g["lr"] for g in groups_], total_steps=steps, pct_start=0.1)
        model.train()
        # Known issue, kept as it was when version 4 was trained: with persistent workers the new
        # epoch number does not reach the workers, so each image gets the same random changes in
        # every epoch. To fix it, set persistent_workers=False in loader() above.
        train_ds.epoch = epoch
        running, n = 0.0, 0
        for step, (x, y, _) in enumerate(train_dl, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp):
                loss = bce(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item() * len(y)
            n += len(y)
            if step % 50 == 0 or step == steps:
                print(f"  epoch {epoch} step {step}/{steps} loss {running / n:.4f}", flush=True)
        logits, labels, _ = collect(model, val_dl, device, amp)
        val = summary(labels.int().tolist(), torch.sigmoid(logits).tolist())
        val_loss = float(bce(logits, labels))
        history.append({"epoch": epoch, "head_only": head_only, "train_loss": running / max(n, 1),
                        "val_loss": val_loss, "val_auc": val["roc_auc"], "val_accuracy": val["accuracy"]})
        print(f"[epoch {epoch}] train {running / max(n,1):.4f}  val loss {val_loss:.4f}  "
              f"val AUC {val['roc_auc']:.4f}  val acc {val['accuracy']:.4f}", flush=True)
        if val_loss < best[0]:
            best = (val_loss, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            print("  saved as best so far")
    model.load_state_dict(best[1])

    # ---- calibration on validation ----------------------------------------------------------
    logits, labels, _ = collect(model, val_dl, device, amp)
    temperature = fit_temperature(logits, labels)
    model.temperature.fill_(temperature)
    val_scores = torch.sigmoid(logits / temperature).tolist()
    y_val = labels.int().tolist()
    likely_ai = threshold_for_false_alarm(y_val, val_scores, args.false_alarm_rate)
    likely_real = threshold_for_miss(y_val, val_scores, args.miss_rate)
    if likely_real > likely_ai:  # a strong model: the bands meet in the middle
        likely_real = likely_ai = (likely_real + likely_ai) / 2
    thresholds = {"likely_ai": round(likely_ai, 4), "likely_real": round(likely_real, 4)}
    print(f"[calibrate] temperature {temperature:.3f}, thresholds {thresholds}")

    # ---- test: per source, and under distortions ---------------------------------------------
    report = {"model": f"VisionX AI {__version__}", "backbone": args.backbone, "image_size": size,
              "sources": [n for n, _ in sources], "holdout_sources": args.holdout,
              "split_counts": {k: len(v) for k, v in parts.items()},
              "calibration": {"temperature": temperature, **thresholds}, "test": {}}
    if parts["test"]:
        _, test_dl = loader(parts["test"], False)
        logits, labels, idx = collect(model, test_dl, device, amp)
        scores = torch.sigmoid(logits / temperature).tolist()
        y = labels.int().tolist()
        recs = [parts["test"][i] for i in idx.tolist()]
        report["test"]["all"] = summary(y, scores, likely_ai)
        for name in sorted({r.source for r in recs}):
            pick = [k for k, r in enumerate(recs) if r.source == name]
            report["test"][name] = summary([y[k] for k in pick], [scores[k] for k in pick], likely_ai)
            if name in args.holdout:
                report["test"][name]["note"] = "never seen in training"
        rng = random.Random(args.seed)
        sample = rng.sample(parts["test"], min(args.robustness_max, len(parts["test"])))
        report["robustness"] = {}
        for dname, fn in DISTORTIONS.items():
            _, dl = loader(sample, False, distort=fn)
            lg, lb, _ = collect(model, dl, device, amp)
            report["robustness"][dname] = summary(lb.int().tolist(), torch.sigmoid(lg / temperature).tolist(), likely_ai)
        a = report["test"]["all"]
        print(f"[test] AUC {a['roc_auc']:.4f}  accuracy {a['accuracy']:.4f}  "
              f"false alarms on real {a['false_alarm_rate_on_real']:.4f}")

    report["training_seconds"] = round(time.time() - started, 1)
    report["history"] = history
    torch.save({"state_dict": model.state_dict(), "backbone": args.backbone, "image_size": size,
                "mean": cfg["mean"], "std": cfg["std"], "thresholds": thresholds,
                "temperature": temperature, "version": __version__,
                "sources": [n for n, _ in sources]}, out_dir / "visionx_ai.pt")
    (out_dir / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(f"[done] wrote {out_dir / 'visionx_ai.pt'} and {out_dir / 'evaluation.json'}")


if __name__ == "__main__":
    main()
