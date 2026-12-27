"""Export a trained checkpoint to ONNX (for fast CPU serving or other runtimes).

    python export_onnx.py --checkpoint artifacts/visionx_ai.pt --out artifacts/visionx_ai.onnx

The ONNX model takes a batch of normalised crops (N, 3, S, S) and returns calibrated logits.
Mean, std, size and thresholds are written next to it in a .json file.
"""

import argparse
import json
from pathlib import Path

import torch

from visionx_ai.model import VisionXNet


class Calibrated(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x) / self.net.temperature


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="artifacts/visionx_ai.pt")
    ap.add_argument("--out", default="artifacts/visionx_ai.onnx")
    args = ap.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    net = VisionXNet(ckpt["backbone"], pretrained=False)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    size = int(ckpt["image_size"])
    torch.onnx.export(Calibrated(net), torch.zeros(1, 3, size, size), args.out, input_names=["crops"],
                      output_names=["logits"], dynamic_axes={"crops": {0: "n"}, "logits": {0: "n"}}, opset_version=17)
    meta = {k: ckpt[k] for k in ("backbone", "image_size", "mean", "std", "thresholds", "temperature", "version")}
    Path(args.out).with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
