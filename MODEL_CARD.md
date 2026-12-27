# Model card: VisionX AI version 4

**What it does.** Gives a score from 0 to 1 for how likely an image is to be AI-generated, and one of three
answers: *likely AI-generated* (0.7845 or higher), *uncertain*, or *likely real* (0.497 or lower).

**How it works.** A SigLIP ViT-B/16 image backbone (pretrained by Google, Apache-2.0 weights) with a small
classification head. It checks five windows of the image and averages them. The score is calibrated on
validation images with temperature scaling. The two limits are chosen so that at most 3% of real validation
images reach "likely AI-generated" and at most 5% of AI validation images fall to "likely real".

**Results.** See the table in [README.md](README.md). The numbers describe only the test images used.

**Limits.**
- It can be wrong, above all on shrunk, compressed, edited or very small images and on new generators.
- Never use it alone to accuse someone, or for legal, hiring, school or other serious decisions.
- It looks at pixels only and does not read metadata or Content Credentials.

**Availability.** The trained model is on [Hugging Face](https://huggingface.co/abhikshitsarkar007/visionx-ai) under
CC BY-NC 4.0, for research and other non-commercial use.
