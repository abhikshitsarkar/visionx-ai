"""Load a trained VisionX AI checkpoint and score images. Used by predict.py, the API and the demo."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from . import __version__
from .model import VisionXNet

Image.MAX_IMAGE_PIXELS = 120_000_000

try:  # Phone photos are often HEIC (iPhone, many Samsungs). Optional: works without it, minus HEIC.
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover
    pass


def to_tensor(image: Image.Image, mean, std) -> torch.Tensor:
    a = np.asarray(image, dtype=np.float32) / 255.0
    a = (a - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))


def crops(image: Image.Image, size: int) -> list[Image.Image]:
    """Five windows at the image's own resolution (centre and corners), so fine detail is kept.
    Very large photos are first reduced so the windows still cover a fair part of the picture."""
    w, h = image.size
    if min(w, h) > size * 4:
        f = size * 4 / min(w, h)
        image = image.resize((round(w * f), round(h * f)), Image.BICUBIC)
        w, h = image.size
    if min(w, h) < size:
        f = size / min(w, h)
        image = image.resize((max(size, round(w * f)), max(size, round(h * f))), Image.BICUBIC)
        w, h = image.size
    boxes = [((w - size) // 2, (h - size) // 2), (0, 0), (w - size, 0), (0, h - size), (w - size, h - size)]
    seen, out = set(), []
    for left, top in boxes:
        if (left, top) not in seen:
            seen.add((left, top))
            out.append(image.crop((left, top, left + size, top + size)))
    return out


def load_checkpoint(source: str | Path) -> dict:
    """Read a .pt file made by train.py, a folder with config.json and model.safetensors, or a model name
    on Hugging Face such as "name/visionx-ai" (downloaded once, then kept on this computer)."""
    path = Path(source)
    if path.is_file():
        return torch.load(path, map_location="cpu", weights_only=True)
    if path.suffix == ".pt":
        raise FileNotFoundError(f"No model file at {path}")
    if not path.is_dir():
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(str(source), allow_patterns=["config.json", "model.safetensors"]))
    from safetensors.torch import load_file

    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    return {**config, "state_dict": load_file(path / "model.safetensors")}


class Predictor:
    def __init__(self, checkpoint: str | Path, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model_name = f"VisionX AI {__version__}"
        ckpt = load_checkpoint(checkpoint)
        self.meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
        self.model = VisionXNet(ckpt["backbone"], pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.size = int(ckpt["image_size"])
        self.mean, self.std = ckpt["mean"], ckpt["std"]
        self.temperature = float(self.model.temperature)
        th = ckpt.get("thresholds", {})
        self.likely_ai = float(th.get("likely_ai", 0.5))
        self.likely_real = float(th.get("likely_real", 0.5))

    @torch.inference_mode()
    def score_image(self, image: Image.Image) -> dict:
        image = ImageOps.exif_transpose(image).convert("RGB")
        batch = torch.stack([to_tensor(c, self.mean, self.std) for c in crops(image, self.size)]).to(self.device)
        logits = self.model(batch).float() / self.temperature
        score = float(torch.sigmoid(logits.mean()))
        if score >= self.likely_ai:
            verdict = "likely_ai_generated"
        elif score <= self.likely_real:
            verdict = "likely_real"
        else:
            verdict = "uncertain"
        return {
            "model": self.model_name,
            "ai_generated_score": round(score, 4),
            "verdict": verdict,
            "thresholds": {"likely_ai": self.likely_ai, "likely_real": self.likely_real},
            "crops_checked": int(batch.shape[0]),
            "note": "An estimate from patterns in the pixels, not proof. Results can be wrong.",
        }

    def score_bytes(self, data: bytes) -> dict:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            return self.score_image(image)

    def score_path(self, path: str | Path) -> dict:
        with Image.open(path) as image:
            image.load()
            return self.score_image(image)
