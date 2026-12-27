# Training data

None of the images are in this repository. Check the licence on each page before you use the data.

| Source | Used in | Real | AI | Where |
|---|---|---|---|---|
| CIFAKE | Versions 1 and 2 | 60,000 | 60,000 | [Paper](https://arxiv.org/abs/2303.14126) and its Kaggle page |
| Images made with SDXL | Version 2 | none | 2,000 | Made with `tools/make_fakes.py` |
| AIGC Detection Benchmark | Version 3 (8,000 + 8,000) and version 4 (5,000 + 5,000) | see left | see left | [Hugging Face](https://huggingface.co/datasets/TheKernel01/AIGC-Detection-Benchmark) |
| MLLM-Generated Image Detection Dataset | Version 4 | 3,498 | 5,400 | [Hugging Face](https://huggingface.co/datasets/zr-zhang/MLLM-Generated-Image-Detection-Dataset) |
| The author's photographs | Versions 3 and 4 | 1,525 and 1,591 | none | Private, not shared |

Version 2 used at most 30,000 images of each class from CIFAKE.

## Rules that keep the model honest

- Treat both classes the same way. If real photos are JPEG files and AI images are PNG files, the model can
  learn the file type and ignore the picture.
- Keep sources separate (`--data name=path`), so the report shows a score for each one.
- Use `--holdout name` to test on a generator the model has never seen. The four versions in the paper did not
  do this.
- Never put test images into training.
