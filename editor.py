import cv2 as cv
import numpy as np


def apply_strokes(base, strokes):
    result = base.copy()
    h, w = result.shape
    for stroke in strokes:
        pts = np.asarray(stroke["points"], dtype=np.int32)
        width = int(stroke["width"])
        value = int(stroke["value"])
        if not (
            1 <= width <= 50
            and value in (0, 255)
            and pts.ndim == 2
            and pts.shape[1] == 2
            and len(pts)
            and np.all(pts >= 0)
            and np.all(pts < [w, h])
        ):
            raise ValueError("Invalid brush coordinates")
        cv.circle(result, tuple(map(int, pts[0])), width // 2, value, -1)
        cv.polylines(result, [pts], False, value, width)
    return result
