"""Patina | RGB uint8 throughout. Masks are 0 or 255."""

from time import perf_counter
from dataclasses import dataclass
import cv2 as cv
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import convolve
from skimage.metrics import structural_similarity


@dataclass(frozen=True)
class Settings:
    width: int = 9
    threshold: int = 42
    mode: str = "Adaptive"
    space: str = "Gray"
    grow: int = 0
    radius: int = 3
    denoise: str = "Bilateral"
    contrast: float = 1.19
    clahe: float = 0.16
    gamma: float = 1.0
    sharpen: float = 0.18


def read(file, size=768):
    with Image.open(file) as im:
        if min(im.size) < 16 or im.width * im.height > 40000000:
            raise ValueError("Use 16 px minimum per side and at most 40 MP.")
        im = ImageOps.exif_transpose(im).convert("RGB")
        ratio = size / max(im.size)
        if max(im.size) > 8 * min(im.size):
            raise ValueError("Use a photograph with aspect ratio up to 8 to 1.")
        return np.asarray(
            im.resize(
                tuple(max(1, round(x * ratio)) for x in im.size),
                Image.Resampling.LANCZOS,
            )
        ).copy()


def gray(a, space="Gray"):
    if space == "Gray":
        return cv.cvtColor(a, cv.COLOR_RGB2GRAY)
    return cv.cvtColor(a, cv.COLOR_RGB2LAB if space == "Lab" else cv.COLOR_RGB2HSV)[
        :, :, 0 if space == "Lab" else 2
    ].copy()


def line(n, angle):
    # Rasterize a centered line across a square at the requested orientation.
    k = np.zeros((n, n), np.uint8)
    r = n // 2
    d = np.array([np.cos(angle), np.sin(angle)])
    v = np.rint(r * d / max(abs(d))).astype(int)
    cv.line(k, tuple(map(int, r - v)), tuple(map(int, r + v)), 1)
    return k


def detect(a, s):
    y = gray(a, s.space)
    # Median absolute response to a mixed second difference, L2 norm = 2.
    z = y.astype(np.float32)
    noise = float(np.median(abs(convolve(z, [[1, -1], [-1, 1]]))) / 1.349)
    top = np.zeros_like(y)
    black = top.copy()
    for angle in np.arange(4) * np.pi / 4:
        k = line(s.width, angle)
        top = np.maximum(top, cv.morphologyEx(y, cv.MORPH_TOPHAT, k))
        black = np.maximum(black, cv.morphologyEx(y, cv.MORPH_BLACKHAT, k))
    response = np.maximum(top, black)
    if s.mode == "Adaptive":
        # A textured neighbourhood needs stronger evidence than a flat sky.
        mu = cv.blur(z, (15, 15))
        std = np.sqrt(np.maximum(0, cv.blur(z * z, (15, 15)) - mu * mu))
        cut = s.threshold + 0.65 * std + min(noise, 20)
    elif s.mode == "Otsu":
        cut = cv.threshold(response, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)[0]
    else:
        cut = s.threshold
    # A large response can also occur beside a scratch. Require the correct
    # polarity relative to the median and discount midtones (often texture).
    residual = z - cv.medianBlur(y, 9)
    penalty = 0.58 * np.minimum(z, 255 - z)
    active = ((top > cut + penalty) & (residual > 12)) | (
        (black > cut + penalty) & (residual < -12)
    )
    raw = active.astype(np.uint8) * 255
    count, labels, stats, _ = cv.connectedComponentsWithStats(raw, connectivity=8)
    x, y0, w, h, area = stats.T
    # Thin diagonals have a large bounding box but few pixels per unit length.
    length = np.maximum(w, h)
    dust = (length <= 7) & (area >= 3) & (area >= 0.32 * w * h)
    scratch = (length >= 8) & (area <= 10 * length) & (area >= length)
    keep = dust | scratch
    keep[0] = False
    mask = keep[labels].astype(np.uint8) * 255
    if s.grow:
        mask = cv.dilate(
            mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)), iterations=s.grow
        )
    return dict(
        intensity=y,
        edges=cv.Canny(y, 60, 150),
        bright=top,
        dark=black,
        response=response,
        candidates=raw,
        mask=mask,
    ), dict(
        noise=noise,
        mean=float(z.mean()),
        std=float(z.std()),
        regions=int(keep.sum()),
        cut=float(np.mean(cut)),
    )


def finish(a, m, s):
    # Protection against a bad threshold or an entirely painted mask.
    if np.mean(m > 0) > 0.35:
        raise ValueError("Mask exceeds 35%. Increase threshold or reduce growth.")
    b = cv.inpaint(a, m, s.radius, cv.INPAINT_TELEA) if m.any() else a.copy()
    if s.denoise == "Bilateral":
        d = cv.bilateralFilter(b, 5, 19, 3)
    elif s.denoise == "Median":
        d = cv.medianBlur(b, 3)
    else:
        d = b.copy()
    # A common offset to all RGB channels preserves channel differences until clipping.
    y = gray(d)
    local = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(y)
    f = cv.addWeighted(y, 1 - s.clahe, local, s.clahe, 0).astype(np.float32)
    f = np.clip((f - 128) * s.contrast + 128, 0, 255)
    f = 255 * (f / 255) ** s.gamma
    f += s.sharpen * (f - cv.GaussianBlur(f, (5, 5), 1))
    out = np.clip(np.rint(d + (f - y)[:, :, None]), 0, 255).astype(np.uint8)
    return dict(repaired=b, denoised=d, restored=out)


def baseline(a):
    return cv.GaussianBlur(cv.medianBlur(a, 3), (3, 3), 0.8)


def degrade(a, seed, sigma=6):
    rng = np.random.default_rng(seed)
    h, w = a.shape[:2]
    b = np.clip(
        128 + 0.77 * (a.astype(float) - 128) + rng.normal(0, sigma, a.shape), 0, 255
    ).astype(np.uint8)
    m = np.zeros((h, w), np.uint8)

    def point():
        return int(rng.integers(w)), int(rng.integers(h))

    for i in range(55):
        p = point()
        v = (248 if i % 2 else 7,) * 3
        if i < 7:
            q = point()
            thick = int(rng.integers(1, 3))
            cv.line(m, p, q, 255, thick)
            cv.line(b, p, q, v, thick)
        else:
            r = int(rng.integers(1, 3))
            cv.circle(m, p, r, 255, -1)
            cv.circle(b, p, r, v, -1)
    return b, m


def quality(a, b):
    mse = float(np.mean((a.astype(float) - b) ** 2))
    return dict(
        MSE=mse,
        PSNR=10 * np.log10(65025 / mse) if mse else np.inf,
        SSIM=structural_similarity(a, b, channel_axis=2, data_range=255),
    )


def scores(truth, m):
    hit = int(np.count_nonzero(truth & m))
    p, q = np.count_nonzero(m), np.count_nonzero(truth)
    return dict(
        precision=hit / max(p, 1),
        recall=hit / max(q, 1),
        F1=2 * hit / max(p + q, 1),
        IoU=hit / max(p + q - hit, 1),
    )
