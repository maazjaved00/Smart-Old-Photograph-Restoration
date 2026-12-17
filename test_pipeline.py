"""Offline unit tests. Run python -m unittest -v from this folder."""

import unittest
from unittest.mock import patch
from pathlib import Path
import csv, hashlib
from engine import restore, DEFAULT, apply_strokes
from pipeline import *


class Test(unittest.TestCase):
    def setUp(self):
        self.a = read("data/clean/100007.jpg", 512)

    def test_sources(self):
        with open("sources.csv") as f:
            for row in csv.DictReader(f):
                self.assertEqual(
                    hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest(),
                    row["sha256"],
                )

    def test_weights(self):
        for k in ["scratch", "lama"]:
            digest = hashlib.sha256()
            for p in sorted(Path("weights").glob(k + ".part*")):
                digest.update(p.read_bytes())
            self.assertEqual(
                digest.hexdigest(), Path("weights", k + ".sha256").read_text().strip()
            )

    def test_shape(self):
        for i in range(4):
            k = line(9, i * np.pi / 4)
            self.assertEqual(k.sum(), 9)
            self.assertEqual(k[4, 4], 1)

    def test_quality(self):
        self.assertEqual(quality(self.a, self.a)["SSIM"], 1)
        b, m = degrade(self.a, 444)
        self.assertEqual(scores(m, m)["F1"], 1)
        self.assertTrue(np.array_equal(degrade(self.a, 444)[0], b))

    def test_protect(self):
        m = np.zeros((100, 100), np.uint8)
        s = dict(points=[[10, 10], [60, 60]], width=9, value=255)
        z = apply_strokes(m, [s, dict(s, points=[[25, 25]], value=0)])
        self.assertEqual(z[25, 25], 0)
        self.assertEqual(z[50, 50], 255)
        with self.assertRaises(ValueError):
            apply_strokes(m, [dict(s, points=[[-1, 60]])])

    def test_limit(self):
        with self.assertRaises(ValueError):
            restore(
                self.a, cached=({"mask": np.full(self.a.shape[:2], 255, np.uint8)}, {})
            )

    def test_composite(self):
        m = np.zeros(self.a.shape[:2], np.uint8)
        m[10:60, 80:84] = 255
        m[33, 20] = 255
        with patch("engine.predict", return_value=np.zeros_like(self.a)):
            r, info = restore(self.a, cached=({"mask": m}, {}))
        np.testing.assert_array_equal(r["repaired"][m == 0], self.a[m == 0])
        self.assertEqual(info["dust_pixels"], 1)
        self.assertEqual(info["large_pixels"], 200)

    def test_reference_free(self):
        a = np.full((96, 128, 3), 120, np.uint8)
        r, info = restore(a)
        self.assertEqual(info["coverage"], 0)


if __name__ == "__main__":
    unittest.main()
