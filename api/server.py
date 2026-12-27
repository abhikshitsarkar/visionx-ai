"""VisionX AI HTTP API.

Run:   VISIONX_CHECKPOINT=artifacts/visionx_ai.pt uvicorn api.server:app --host 127.0.0.1 --port 8000
Call:  curl -H "Authorization: Bearer vx_..." -F "image=@photo.jpg" https://api.example.com/v1/detect

Each key has a daily limit (UTC days). Images are checked in memory and never written to disk.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from api import keys as key_store
from visionx_ai import __version__
from visionx_ai.predictor import Predictor

MAX_BYTES = int(os.environ.get("VISIONX_MAX_BYTES", 10 * 1024 * 1024))
CHECKPOINT = os.environ.get("VISIONX_CHECKPOINT", "artifacts/visionx_ai.pt")
USAGE_DB = os.environ.get("VISIONX_USAGE_DB", "api_usage.sqlite")
# How many images are checked at the same time. A small server has 2 CPU cores: more in parallel
# only makes each one slower and uses more memory, so extra requests wait their turn instead.
MAX_PARALLEL = max(1, int(os.environ.get("VISIONX_MAX_PARALLEL", "1")))
# Interactive API docs are off in production (set VISIONX_DOCS=1 to see them while testing).
SHOW_DOCS = os.environ.get("VISIONX_DOCS", "") == "1"

_predictor: Predictor | None = None
_load_lock = threading.Lock()
_usage_lock = threading.Lock()
_slots = threading.BoundedSemaphore(MAX_PARALLEL)


def predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        with _load_lock:
            if _predictor is None:
                threads = int(os.environ.get("VISIONX_THREADS", "0"))
                if threads > 0:
                    import torch

                    torch.set_num_threads(threads)
                _predictor = Predictor(CHECKPOINT, "cpu" if os.environ.get("VISIONX_CPU") == "1" else None)
    return _predictor


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load the model when the server starts, so the first user does not wait for it.
    if os.environ.get("VISIONX_SKIP_WARMUP") != "1":
        await run_in_threadpool(predictor)
    yield


app = FastAPI(
    title="VisionX AI",
    version=__version__,
    docs_url="/docs" if SHOW_DOCS else None,
    redoc_url=None,
    openapi_url="/openapi.json" if SHOW_DOCS else None,
    lifespan=lifespan,
)


def _db():
    con = sqlite3.connect(USAGE_DB)
    con.execute("CREATE TABLE IF NOT EXISTS usage (key_hash TEXT, day TEXT, count INTEGER, PRIMARY KEY (key_hash, day))")
    return con


def _authorise(authorization: str | None) -> tuple[str, dict]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Missing API key. Send 'Authorization: Bearer <key>'.")
    key = authorization[7:].strip()
    info = key_store.load().get(key_store.digest(key))
    if not info or not info.get("active"):
        raise HTTPException(401, "Invalid or revoked API key.")
    return key_store.digest(key), info


def _reserve(key_hash: str, limit: int) -> int:
    """Count one call for today; refuse when the daily limit is reached. Returns calls left."""
    day = time.strftime("%Y-%m-%d", time.gmtime())
    with _usage_lock, _db() as con:
        row = con.execute("SELECT count FROM usage WHERE key_hash=? AND day=?", (key_hash, day)).fetchone()
        used = row[0] if row else 0
        if used >= limit:
            raise HTTPException(429, "Daily limit reached for this API key.")
        con.execute("INSERT INTO usage VALUES (?,?,1) ON CONFLICT(key_hash, day) DO UPDATE SET count=count+1",
                    (key_hash, day))
        return limit - used - 1


def _refund(key_hash: str) -> None:
    day = time.strftime("%Y-%m-%d", time.gmtime())
    with _usage_lock, _db() as con:
        con.execute("UPDATE usage SET count=MAX(count-1,0) WHERE key_hash=? AND day=?", (key_hash, day))


def _score(data: bytes) -> dict:
    # Waits up to 25 s for a free slot; the caller's own time limit is a little longer.
    if not _slots.acquire(timeout=25):
        raise HTTPException(503, "VisionX AI is busy. Please try again shortly.")
    try:
        return predictor().score_bytes(data)
    finally:
        _slots.release()


@app.get("/health")
def health():
    return {"ok": True, "model": f"VisionX AI {__version__}", "ready": _predictor is not None}


@app.post("/v1/detect")
async def detect(image: UploadFile = File(...), authorization: str | None = Header(default=None)):
    key_hash, info = _authorise(authorization)
    data = await image.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"Image too large (max {MAX_BYTES // (1024 * 1024)} MB).")
    if not data:
        raise HTTPException(400, "Empty file.")
    left = _reserve(key_hash, int(info["daily_limit"]))
    try:
        result = await run_in_threadpool(_score, data)
    except HTTPException:
        _refund(key_hash)
        raise
    except Exception:
        _refund(key_hash)
        raise HTTPException(400, "Could not read that file as an image.")
    return JSONResponse({**result, "calls_left_today": left})
