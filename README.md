# VisionX AI

VisionX AI estimates whether a picture was made by an AI image generator. It looks only at the pixels and
gives a score from 0 to 1 with one of three answers: *likely AI-generated*, *uncertain* or *likely real*.

This repository holds the code for the paper **"Uncertain by Design: VisionX AI, a Three-Way Detector for
AI-Generated Images"** by Abhikshit Sarkar. The trained model is on Hugging Face:
**[abhikshitsarkar007/visionx-ai](https://huggingface.co/abhikshitsarkar007/visionx-ai)**.

## What is here

| Path | What it does |
|---|---|
| `visionx_ai/model.py` | The network: a pretrained SigLIP ViT-B/16 image backbone with a small one-output head |
| `visionx_ai/data.py` | Reads the images, splits them, and makes the random training changes |
| `visionx_ai/predictor.py` | Cuts five windows, averages them and gives the final answer |
| `visionx_ai/metrics.py` | AUC, accuracy, false alarms and the choice of the two thresholds |
| `train.py` | Training, calibration and testing |
| `predict.py` | Scores images from the command line |
| `api/` | A small web service with access keys and daily limits |
| `notebooks/train_version4.ipynb` | The Kaggle notebook for version 4, without its output |
| `tools/` | Downloads public images and makes AI images with SDXL |
| `v1_baseline/` | Version 1, a small network trained from scratch on CIFAKE |
| `tests/` | Automatic tests that run on made-up images |

## What is not here, and why

- **The author's photographs.** They are private. The people in them allowed their use for this work and
  asked that they not be shared publicly.
- **The trained model.** It is on [Hugging Face](https://huggingface.co/abhikshitsarkar007/visionx-ai), under CC BY-NC 4.0,
  because part of its training data is offered for research only.
- **The public images.** Download them from their own pages, listed in [DATA_SOURCES.md](DATA_SOURCES.md).

Without the private photographs, a new training run will give similar but not identical results.

## How to use it

```bash
pip install torch torchvision timm pillow pillow-heif huggingface_hub safetensors

# Score images with the trained model (the first run downloads 186 MB)
python predict.py photo.jpg --checkpoint abhikshitsarkar007/visionx-ai
```

This runs on a normal computer without a GPU. To train your own model:

```bash
pip install -r requirements.txt

# Train: every source is a folder with REAL/ and FAKE/ inside
python train.py --data older=data/aigc --data newest=data/mllm --data myphotos=data/myphotos \
    --epochs 5 --batch-size 48 --max-per-class 15000 --output-dir artifacts

# Score images with your own model
python predict.py photo.jpg --checkpoint artifacts/visionx_ai.pt
```

Training needs a GPU. Version 4 was trained on Kaggle in about 10 minutes, after the downloads.

## Results

| Version | Test images | AUC | Accuracy | False alarms | AI caught |
|---|---|---|---|---|---|
| 1 | 20,000 | 0.986 | 93.9% | 4.9% | 92.6% |
| 2 | 10,114 | 0.997 | 97.4% | 2.2% | 97.1% |
| 3 | 1,752 | 0.993 | 95.6% | 3.7% | 94.8% |
| 4 | 2,049 | 0.986 | 92.9% | 2.9% | 88.8% |

Each version was tested on images from its own training sources, so **these rows cannot be ranked against
each other**. Version 2 has the best scores but wrongly flagged real phone photos. When the version 4 test
images were halved in size and compressed, the share of AI images caught fell to 47.1%. The paper explains why.

In a separate small test on 44 pictures collected by the author, version 4 caught 12 of 16 AI images and raised no
false alarm on 28 real photos. The sample is too small to give a reliable rate.

## Known issue

The random training changes were meant to be new in every epoch, but in version 4 they stayed the same. With
persistent data workers, the new epoch number does not reach the workers. The code is kept as it was used for
the paper, and `tests/test_visionx.py` shows the effect. To fix it, set `persistent_workers=False` in
`train.py`.

## Limits

- A score is an estimate, not proof. Do not use it alone to accuse someone, or for legal, hiring or school
  decisions.
- It is weaker on images that were shrunk, compressed or screenshotted, and on generators newer than its
  training data.
- It does not read metadata or Content Credentials.

## Use of AI tools

While developing this software, help from AI was taken.

## Licence

The code is under the [MIT licence](LICENSE). The trained model on Hugging Face is under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), for non-commercial use. The SigLIP weights and the public images have their own licences.
