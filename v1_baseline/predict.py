"""Score an image with a trained VisionX AI v1 checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import VisionXCNN


def load_model(checkpoint_path, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = VisionXCNN().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint, device


def predict_image(image_path, checkpoint_path, device=None):
    model, checkpoint, device = load_model(checkpoint_path, device)
    size = int(checkpoint.get("image_size", 32))
    with Image.open(image_path) as source:
        image = source.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).unsqueeze(0).to(device)
    with torch.inference_mode():
        score = float(torch.sigmoid(model(tensor))[0].cpu())
    return {
        "model": "VisionX AI v1 baseline",
        "ai_generated_score": score,
        "predicted_class": "ai_generated" if score >= 0.5 else "real_human",
        "threshold": 0.5,
        "input_size_used": [size, size],
        "interpretation": "Benchmark-specific estimate; not proof of origin or authenticity.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/visionx_ai_v1.pt"))
    parser.add_argument("--device", default=None, help="Optional: cpu or cuda")
    args = parser.parse_args()
    print(json.dumps(predict_image(args.image, args.checkpoint, args.device), indent=2))


if __name__ == "__main__":
    main()
