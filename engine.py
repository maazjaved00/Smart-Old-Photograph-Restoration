"""One restoration path for every source. Never pass a reference into restore."""

import time
import numpy as np
import cv2 as cv
from pipeline import Settings, detect, finish, gray
from inference import probability, predict
from editor import apply_strokes

DEFAULT = Settings(contrast=1.07, clahe=0.12, sharpen=0.17)
cv.setNumThreads(1)


def grow(m, r):
    if not r:
        return m
    return cv.dilate(m, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1,) * 2))


def paper_loss(y):
    # Isolated torn paper is close to white with an unusually bright core.
    blank = np.zeros_like(y)
    if (y > 231).mean() > 0.023:
        return blank
    _, lab, stats, _ = cv.connectedComponentsWithStats((y > 232).astype("uint8"))
    for i in np.where((stats[:, 4] > 0.001 * y.size) & (stats[:, 4] < 0.018 * y.size))[
        0
    ]:
        if not i:
            continue
        region = lab == i
        if (y[region] > 246).mean() < 0.09:
            continue
        halo = grow(region.astype("uint8"), 9).astype(bool) & ~region
        if halo.any() and y[halo].mean() < 205:
            blank[region] = 255
    return grow(cv.morphologyEx(blank, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8)), 4)


def locate(a, s=DEFAULT, cut=0.38):
    r, info = detect(a, s)
    normal = probability(a)
    inverse = probability(255 - a)
    evidence = np.maximum(normal, 0.89 * inverse)
    core = (evidence > cut).astype("uint8") * 255
    # Use localisation from morphology to keep high-contrast lines thin.
    line = r["mask"]
    strong = (line > 0) & (np.minimum(r["intensity"], 255 - r["intensity"]) < 21)
    # Narrow, high-contrast marks on a low-noise background are also
    # recoverable when the coarse detector cannot see a tiny isolated speck.
    precise = strong.astype("uint8") * 255
    support = grow(precise, 4)
    neural = grow(
        cv.morphologyEx(core, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8)), 2 + s.grow
    )
    if (
        strong.mean() > 0.004
        and np.count_nonzero((core > 0) & (support > 0)) > 0.72 * np.count_nonzero(core)
        and info["noise"] >= 4
    ):
        neural = np.where(support > 0, precise, neural).astype("uint8")
    extra = paper_loss(gray(a))
    if strong.mean() > 0.055:
        precise &= grow(core, 4)
    fused = neural | precise | (line & grow(core, 4)) | extra
    limited = (fused > 0).mean() > 0.34
    if limited:
        fused = (evidence > max(cut, 0.72)).astype("uint8") * 255
    if (fused > 0).mean() > 0.35:
        raise ValueError("Uncertain mask. Raise detection confidence.")
    r.update(
        classical=line,
        probability=(255 * evidence).astype("uint8"),
        paper=extra,
        mask=fused,
    )
    info.update(limited=bool(limited))
    return r, info


def restore(a, s=DEFAULT, cut=0.38, strokes=(), cached=None):
    t = time.perf_counter()
    stages, details = locate(a, s, cut) if cached is None else cached
    r, info = stages.copy(), details.copy()
    m = apply_strokes(r["mask"], strokes)
    if (m > 0).mean() > 0.35:
        raise ValueError("Over 35% selected. Protect details or raise confidence.")
    _, lab, stats, _ = cv.connectedComponentsWithStats(m)
    tiny = stats[:, 4] <= 20
    tiny[0] = False
    dust = tiny[lab]
    large = m.copy()
    large[dust] = 0
    # Fill specks at native resolution before passing larger gaps to LaMa.
    b = (
        cv.inpaint(a, 255 * dust.astype("uint8"), s.radius, cv.INPAINT_TELEA)
        if dust.any()
        else a.copy()
    )
    if large.any():
        filled = predict(b, large)
        if np.max(np.ptp(a, axis=2)) <= 2:
            filled = cv.cvtColor(gray(filled), cv.COLOR_GRAY2RGB)
        b[large > 0] = filled[large > 0]
    r.update(finish(b, np.zeros_like(m), s))
    r.update(auto=stages["mask"], mask=m)
    info.update(
        seconds=round(time.perf_counter() - t, 3),
        coverage=round(float((m > 0).mean() * 100), 4),
        components=len(stats) - 1,
        large_pixels=int(np.count_nonzero(large)),
        dust_pixels=int(dust.sum()),
    )
    return r, info
