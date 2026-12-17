"""Test only the directional segmentation stage to isolate parameter changes."""

from evaluate import *


def variants(a, seed):
    b, m = degrade(a, seed)
    yield "Default", b, m, DEFAULT
    for key, values in [
        ("threshold", [20, 70]),
        ("width", [5, 15]),
        ("space", ["Lab", "HSV"]),
        ("mode", ["Global", "Otsu"]),
    ]:
        for v in values:
            yield f"{key} {v}", b, m, replace(DEFAULT, **{key: v})
    yield "Low light", (b * 0.55).astype("uint8"), m, DEFAULT
    yield "Noise 24", *degrade(a, seed, 24), DEFAULT
    yield "Motion 9", cv.blur(b, (9, 1)), m, DEFAULT
    occ = b.copy()
    h, w = m.shape
    occ[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3] = 110
    yield "Occlusion", occ, m, DEFAULT
    yield "Rotate 90", np.rot90(b).copy(), np.rot90(m).copy(), DEFAULT
    yield "Scale 1.5", cv.resize(b, None, fx=1.5, fy=1.5), cv.resize(
        m, None, fx=1.5, fy=1.5, interpolation=cv.INTER_NEAREST
    ), DEFAULT


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    rows = []
    for j, path in enumerate(sorted(Path("data/clean").glob("*.jpg"))):
        a = read(path, 512)
        edge = float((cv.Canny(gray(a), 60, 150) > 0).mean())
        for name, b, m, s in variants(a, 444 + j):
            if j >= 8 and name != "Default":
                break
            r, info = detect(b, s)
            rows.append(
                dict(file=path.name, variant=name, edge=edge, **scores(m, r["mask"]))
            )
            if not j and name == "Motion 9":
                save("stress", dict(motion=b, mask=r["mask"]))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "sensitivity.csv", index=False)
    print(
        df[df.file.isin(df.file.unique()[:8])]
        .groupby("variant")[["precision", "recall", "F1"]]
        .mean()
        .round(3)
    )
    print(
        df[df.variant == "Default"]
        .sort_values("edge")
        .groupby(np.arange(45) // 15)
        .F1.mean()
    )
