from pathlib import Path
import sys, hashlib
import pandas as pd
from PIL import Image
from engine import restore
from pipeline import read


def audit(files, destination):
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for j, path in enumerate(files, 1):
        p = Path(path)
        a = read(p, 768)
        r, info = restore(a)
        assert (a[r["mask"] == 0] == r["repaired"][r["mask"] == 0]).all()
        for key in ("mask", "restored", "repaired", "input"):
            Image.fromarray(a if key == "input" else r[key]).save(
                root / f"{j:02}_{key}.png"
            )
        print(j, p.name, info, flush=True)
        rows.append(
            dict(
                id=j,
                file=p.name,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                **info,
            )
        )
        pd.DataFrame(rows).to_csv(root / "audit.csv", index=False)


if __name__ == "__main__":
    audit(
        sorted(
            p
            for p in Path(sys.argv[1]).iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".webp", ".png", ".tif", ".tiff")
        ),
        sys.argv[2],
    )
