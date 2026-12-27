"""Make your own AI-generated training images on a free Kaggle/Colab GPU.

Why: you own images you generate yourself, so this part of the training data is clean for
commercial use (check the generator's licence; the default, SDXL base 1.0, uses the
CreativeML Open RAIL++-M licence, which allows commercial use with use-based restrictions).
It also lets you add new generators later, which is how the model keeps up.

    python tools/make_fakes.py --count 2000 --out data/myfakes/FAKE
    python tools/make_fakes.py --model stabilityai/stable-diffusion-xl-base-1.0 --count 500 --out data/sdxl/FAKE

Pair these with REAL photos you are allowed to use (your own photos, or a licensed set) in a
sibling REAL/ folder, e.g. data/myfakes/REAL.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

SUBJECTS = [
    "a street market in the evening", "a family having dinner at home", "a cat sleeping on a sofa",
    "a student studying at a desk", "a mountain lake at sunrise", "a crowded railway platform",
    "a bowl of noodles on a wooden table", "an old man reading a newspaper", "a bicycle leaning on a wall",
    "a child playing football in a park", "a classroom with a blackboard", "a rainy city street at night",
    "a woman portrait near a window", "a plate of fruit on a kitchen counter", "a dog running on a beach",
    "a temple courtyard", "a small shop selling vegetables", "a laptop and coffee on a desk",
    "a group of friends taking a selfie", "a car parked outside a house", "a sunset over paddy fields",
    "a cricket match in a village", "a bookshelf in a living room", "a man cooking in a kitchen",
]
STYLES = [
    "photo taken with a phone camera", "DSLR photo, 50mm lens", "candid photo, natural light",
    "photo, slightly blurry, indoor lighting", "documentary photograph", "close-up photo, shallow depth of field",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="stabilityai/stable-diffusion-xl-base-1.0")
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--prompts-file", default="", help="optional: one prompt per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from diffusers import AutoPipelineForText2Image

    pipe = AutoPipelineForText2Image.from_pretrained(args.model, torch_dtype=torch.float16, variant="fp16")
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    prompts = [p.strip() for p in Path(args.prompts_file).read_text().splitlines() if p.strip()] if args.prompts_file else []
    tag = args.model.split("/")[-1]
    for i in range(args.count):
        prompt = rng.choice(prompts) if prompts else f"{rng.choice(SUBJECTS)}, {rng.choice(STYLES)}"
        g = torch.Generator("cuda").manual_seed(args.seed * 100000 + i)
        image = pipe(prompt, num_inference_steps=args.steps, height=args.size, width=args.size, generator=g).images[0]
        # Saved as PNG: no JPEG step, so the model cannot learn "AI = not JPEG". train.py adds
        # random JPEG compression to both classes.
        image.save(out / f"{tag}_{i:06d}.png")
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{args.count}", flush=True)


if __name__ == "__main__":
    main()
