"""Tests on made-up images. No real photos and no downloads are used."""

import importlib
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from visionx_ai.data import Record, augment, split_records  # noqa: E402
from visionx_ai.metrics import roc_auc, summary, threshold_for_false_alarm, threshold_for_miss  # noqa: E402
from visionx_ai.model import VisionXNet  # noqa: E402
from visionx_ai.predictor import crops  # noqa: E402


def picture(rng, ai, w=300, h=260):
    if ai:  # smooth colour ramp
        x = np.linspace(0, 255, w)[None, :, None] * rng.random((1, 1, 3))
        a = np.repeat(x, h, axis=0)
    else:  # noise
        a = rng.integers(0, 256, (h, w, 3))
    return Image.fromarray(a.astype(np.uint8))


def make_source(folder, n, size=(300, 260)):
    rng = np.random.default_rng(0)
    for cls, ai in (("REAL", False), ("FAKE", True)):
        (folder / cls).mkdir(parents=True)
        for i in range(n):
            picture(rng, ai, *size).save(folder / cls / f"{i}.png")


def run(args, cwd=ROOT):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_metrics():
    y, s = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]
    assert roc_auc(y, s) == 0.75
    m = summary(y, s, 0.5)
    assert m["accuracy"] == 0.75 and m["false_alarm_rate_on_real"] == 0 and m["recall_ai"] == 0.5


def test_thresholds_keep_their_promise():
    rng = random.Random(0)
    y = [0] * 1000 + [1] * 1000
    s = [rng.betavariate(2, 5) for _ in range(1000)] + [rng.betavariate(5, 2) for _ in range(1000)]
    hi, lo = threshold_for_false_alarm(y, s, 0.03), threshold_for_miss(y, s, 0.05)
    assert sum(v >= hi for v in s[:1000]) <= 30
    assert sum(v <= lo for v in s[1000:]) <= 50


def test_split_has_no_overlap():
    records = [Record("a", f"{c}{i}", c, None) for c in (0, 1) for i in range(100)]
    parts = split_records(records, 0.1, 0.1, 42)
    names = [r.location for p in parts.values() for r in p]
    assert len(names) == len(set(names)) == 200
    assert [len(parts[k]) for k in ("train", "val", "test")] == [160, 20, 20]


def test_windows():
    assert len(crops(Image.new("RGB", (1000, 800)), 224)) == 5
    assert len(crops(Image.new("RGB", (4000, 3000)), 224)) == 5
    assert len(crops(Image.new("RGB", (100, 100)), 224)) == 1
    assert all(c.size == (224, 224) for c in crops(Image.new("RGB", (900, 230)), 224))
    assert augment(Image.new("RGB", (900, 700)), 224, random.Random(1)).size == (224, 224)


def test_network_size():
    net = VisionXNet(pretrained=False)
    millions = sum(p.numel() for p in net.parameters()) / 1e6
    print(f"\nnetwork: {millions:.1f} million weights, {len(net.backbone.blocks)} blocks")
    assert round(millions, 1) == 92.9 and len(net.backbone.blocks) == 12


@pytest.mark.parametrize("persistent", [False, True])
def test_random_changes_between_epochs(tmp_path, persistent):
    """With persistent workers, as train.py uses them, the workers keep their own copy of the
    dataset, so the new epoch number never reaches them."""
    from torch.utils.data import DataLoader

    from train import Images

    make_source(tmp_path / "s", 4)
    records = [Record("s", str(p), 0, None) for p in sorted((tmp_path / "s").rglob("*.png"))]
    ds = Images(records, 224, [0.5] * 3, [0.5] * 3, True, 42)
    dl = DataLoader(ds, batch_size=4, num_workers=2, persistent_workers=persistent)
    seen = []
    for epoch in (1, 2, 3):
        ds.epoch = epoch
        seen.append(torch.cat([x for x, _, _ in dl]))
    same = torch.equal(seen[0], seen[1]) and torch.equal(seen[1], seen[2])
    print(f"\npersistent_workers={persistent}: same changes in every epoch = {same}")
    assert same is persistent


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    base = tmp_path_factory.mktemp("run")
    make_source(base / "one", 30)
    make_source(base / "two", 30)
    print(run(["train.py", "--data", f"one={base / 'one'}", "--data", f"two={base / 'two'}", "--no-pretrained",
               "--backbone", "vit_tiny_patch16_224", "--epochs", "2", "--batch-size", "8", "--workers", "2",
               "--output-dir", base / "artifacts"])[-900:])
    return base


def test_train_and_predict(trained):
    report = json.loads((trained / "artifacts" / "evaluation.json").read_text())
    assert report["split_counts"] == {"train": 96, "val": 12, "test": 12}
    assert set(report["robustness"]) == {"jpeg_q70", "half_size", "half_size_jpeg_q75"}
    out = run(["predict.py", trained / "one" / "REAL", "--checkpoint", trained / "artifacts" / "visionx_ai.pt"])
    assert out.count("score") == 30


def test_api(trained, tmp_path, monkeypatch):
    monkeypatch.setenv("VISIONX_KEYS_FILE", str(tmp_path / "keys.json"))
    monkeypatch.setenv("VISIONX_USAGE_DB", str(tmp_path / "usage.sqlite"))
    monkeypatch.setenv("VISIONX_CHECKPOINT", str(trained / "artifacts" / "visionx_ai.pt"))
    from fastapi.testclient import TestClient

    keys = importlib.reload(importlib.import_module("api.keys"))
    server = importlib.reload(importlib.import_module("api.server"))
    key = keys.create("test", 1)
    assert key not in (tmp_path / "keys.json").read_text()  # only a hash is stored
    data = (trained / "one" / "REAL" / "0.png").read_bytes()
    with TestClient(server.app) as client:
        send = lambda k, d=data: client.post("/v1/detect", files={"image": ("a.png", d)},  # noqa: E731
                                             headers={"Authorization": f"Bearer {k}"})
        assert client.get("/health").json()["ready"] is True
        assert send("wrong").status_code == 401
        assert send(key, b"not an image").status_code == 400  # refunded, so the next call still works
        good = send(key)
        assert good.status_code == 200 and good.json()["crops_checked"] == 5
        assert send(key).status_code == 429


def test_version_1(tmp_path):
    for split in ("train", "test"):
        make_source(tmp_path / "d" / split, 20, (32, 32))
    v1 = ROOT / "v1_baseline"
    run(["train.py", "--data-root", tmp_path / "d", "--epochs", "1", "--output-dir", tmp_path / "out"], v1)
    out = run(["predict.py", tmp_path / "d" / "test" / "REAL" / "0.png", "--checkpoint",
               tmp_path / "out" / "visionx_ai_v1.pt"], v1)
    assert 0 <= json.loads(out)["ai_generated_score"] <= 1


def test_published_folder_gives_the_same_answer(trained, tmp_path):
    """A folder in the Hugging Face layout must score exactly like the .pt file it came from."""
    from safetensors.torch import save_file

    from visionx_ai.predictor import Predictor, load_checkpoint

    pt = trained / "artifacts" / "visionx_ai.pt"
    ckpt = load_checkpoint(pt)
    save_file({k: v.contiguous().clone() for k, v in ckpt.pop("state_dict").items()}, tmp_path / "model.safetensors")
    keep = ("backbone", "image_size", "mean", "std", "thresholds")
    (tmp_path / "config.json").write_text(json.dumps({k: ckpt[k] for k in keep}), encoding="utf-8")
    image = trained / "one" / "REAL" / "0.png"
    assert Predictor(pt, "cpu").score_path(image) == Predictor(tmp_path, "cpu").score_path(image)
    with pytest.raises(FileNotFoundError):
        load_checkpoint("missing/visionx_ai.pt")
