"""Score images with a trained VisionX AI checkpoint.

    python predict.py photo.jpg --checkpoint abhikshitsarkar007/visionx-ai
    python predict.py photos --checkpoint artifacts/visionx_ai.pt
    python predict.py photo.jpg another.png --checkpoint artifacts/visionx_ai.pt

Give files, folders (every image inside is checked) or patterns like *.jpg. Windows does not
expand patterns by itself, so this script does.
"""

import argparse
import glob
import json
from pathlib import Path

from visionx_ai.predictor import Predictor

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def expand(items):
    out = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.suffix.casefold() in IMAGE_EXTENSIONS)
        elif any(ch in item for ch in "*?["):
            out += [Path(f) for f in sorted(glob.glob(item))]
        else:
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="image files, folders or patterns")
    ap.add_argument("--checkpoint", default="artifacts/visionx_ai.pt")
    ap.add_argument("--device", default=None, help="cpu or cuda")
    ap.add_argument("--json", action="store_true", help="print full JSON for each image")
    args = ap.parse_args()
    paths = expand(args.images)
    if not paths:
        raise SystemExit("No images found. Check the folder or file names.")
    predictor = Predictor(args.checkpoint, args.device)
    for path in paths:
        try:
            result = predictor.score_path(path)
        except Exception as e:
            print(f"{path.name:40s}  could not read: {e}")
            continue
        if args.json:
            print(json.dumps({"file": str(path), **result}, indent=2))
        else:
            print(f"{path.name:40s}  score {result['ai_generated_score']:.3f}  {result['verdict']}")


if __name__ == "__main__":
    main()
