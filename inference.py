"""Local neural stages. Inputs and outputs are ordinary NumPy arrays."""

from functools import lru_cache
import os
from pathlib import Path
import hashlib
import cv2 as cv
import numpy as np
import onnxruntime as ort
from scipy.special import expit
from pipeline import gray

ROOT = Path(__file__).resolve().parent / "weights"


@lru_cache(maxsize=2)
def session(name):
    path = ROOT / (name + ".onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    # Include weight shards for GitHub, never fetch on startup.
    parts = sorted(ROOT.glob(name + ".part*"))
    if parts:
        data = b"".join(p.read_bytes() for p in parts)
    elif path.exists():
        data = path.read_bytes()
    else:
        raise FileNotFoundError(
            "Missing weights. Extract the complete ZIP including weights/."
        )
    checksum = ROOT / (name + ".sha256")
    if (
        checksum.exists()
        and hashlib.sha256(data).hexdigest() != checksum.read_text().strip()
    ):
        raise ValueError("Model checksum failed. Extract all weight files again.")
    return ort.InferenceSession(
        data, sess_options=options, providers=["CPUExecutionProvider"]
    )


def probability(a, short=256):
    y = gray(a)
    h, w = y.shape
    factor = min(short / min(h, w), 544 / max(h, w))
    # UNet downsamples three times. Multiples of 16 avoid rounding at skip joins.
    dims = tuple(max(32, round(v * factor / 16) * 16) for v in (w, h))
    x = cv.resize(y, dims, interpolation=cv.INTER_AREA).astype("float32") / 127.5 - 1
    logits = session("scratch").run(None, {"gray": x[None, None]})[0][0, 0]
    return cv.resize(expit(logits), (w, h), interpolation=cv.INTER_LINEAR)


def predict(a, mask):
    """LaMa needs a 512 square. Reflect the image, then undo the padding."""
    h, w = a.shape[:2]
    ratio = 512 / max(h, w)
    x, y = max(1, round(w * ratio)), max(1, round(h * ratio))
    l, t = (512 - x) // 2, (512 - y) // 2

    def pad(img):
        return cv.copyMakeBorder(
            img, t, 512 - y - t, l, 512 - x - l, cv.BORDER_REFLECT_101
        )

    photo = pad(cv.resize(a, (x, y), interpolation=cv.INTER_AREA))
    # Preserve subpixel scratches when downsampling.
    binary = pad(cv.resize(mask, (x, y), interpolation=cv.INTER_AREA))
    binary = cv.dilate(
        (binary > 8).astype("uint8"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    )
    result = session("lama").run(
        None,
        dict(
            image=photo.transpose(2, 0, 1)[None].astype("float32") / 255.0,
            mask=binary[None, None].astype("float32"),
        ),
    )[0]
    filled = (
        result[0].transpose(1, 2, 0)[t : t + y, l : l + x].clip(0, 255).astype("uint8")
    )
    return cv.resize(filled, (w, h), interpolation=cv.INTER_CUBIC)
