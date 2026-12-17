"""Reproducible evaluation. Run from project root."""

from pathlib import Path
from dataclasses import replace
import pandas as pd
from engine import restore, DEFAULT
from pipeline import *

ROOT = Path("results")


def save(key, images):
    folder = ROOT / key
    folder.mkdir(exist_ok=True, parents=True)
    for k, v in images.items():
        Image.fromarray(v).save(folder / (k + ".png"))


def main():
    ROOT.mkdir(exist_ok=True)
    rows = []
    for j, path in enumerate(sorted(Path("data/clean").glob("*.jpg"))):
        a = read(path, 512)
        b, m = degrade(a, 444 + j)
        r, info = restore(b)
        nofill = finish(b, np.zeros_like(m), DEFAULT)["restored"]
        for method, v in [
            ("Input", b),
            ("Fixed", baseline(b)),
            ("Tone only", nofill),
            ("Patina", r["restored"]),
        ]:
            rows.append(
                dict(
                    file=path.name,
                    seed=444 + j,
                    method=method,
                    **quality(a, v),
                    **({**info, **scores(m, r["mask"])} if method == "Patina" else {})
                )
            )
        if j in [0, 1, 2, 3] or path.stem == "14085":
            save(path.stem, dict(input=b, truth=m, reference=a, fixed=baseline(b), **r))
        print(j, rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(ROOT / "controlled.csv", index=False)


if __name__ == "__main__":
    main()
