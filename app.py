from pathlib import Path
import io, hashlib, json, zipfile, base64
from dataclasses import asdict, replace
import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
from PIL import Image
from engine import DEFAULT, restore
from pipeline import read, quality, scores, degrade, baseline

st.set_page_config(page_title="Patina • Photograph restoration", layout="wide")
st.markdown(
    """<style>
.block-container{max-width:1210px;padding-top:3.5rem}
h1,h2,h3{font-family:Georgia,serif!important;font-weight:400!important}
div[data-testid=stImage] img{border-radius:5px}
div[data-testid=stMetricValue]{font-size:1.5rem}
.kicker{letter-spacing:.19em;color:#994325;font:600 12px system-ui}
</style><div class=kicker>PATINA &nbsp; / &nbsp; RESTORATION STUDIO &nbsp; • &nbsp; 04</div>""",
    unsafe_allow_html=True,
)
st.title("Photograph restoration")
root = Path(__file__).resolve().parent
ss = st.session_state


def png(x):
    buf = io.BytesIO()
    Image.fromarray(x).save(buf, "PNG")
    return buf.getvalue()


def enc(x):
    return base64.b64encode(png(x)).decode()


with st.sidebar:
    st.header("Source")
    source = st.radio(
        "Photograph source",
        ["Upload", "Historical scan", "Controlled test"],
        label_visibility="collapsed",
    )
    test = source == "Controlled test"
    if source == "Upload":
        f = st.file_uploader(
            "Choose a photograph", type=["jpg", "jpeg", "png", "webp", "tiff", "tif"]
        )
        raw = f.getvalue() if f else None
        name = f.name if f else ""
    else:
        paths = sorted((root / "data" / ("clean" if test else "real")).glob("*.jpg"))
        if not test:
            paths = sorted((root / "data" / "examples").glob("*.png")) + paths
        name = st.selectbox("Photograph", [p.name for p in paths])
        j = [p.name for p in paths].index(name)
        raw = paths[j].read_bytes()
    size = st.select_slider(
        "Long edge (px)",
        [512, 768, 1024, 1280],
        value=512 if test else 768,
        key="size" + source,
    )
    with st.form("controls"):
        with st.expander("Detection & tone"):
            cut = st.slider("Detection confidence", 0.15, 0.95, 0.38, 0.01)
            s = replace(
                DEFAULT,
                mode=st.selectbox("Threshold rule", ["Adaptive", "Global", "Otsu"]),
                space=st.selectbox("Intensity channel", ["Gray", "HSV", "Lab"]),
                width=st.slider("Line kernel", 3, 17, 9, 2),
                threshold=st.slider("Threshold", 10, 120, 42),
                grow=st.slider("Mask growth", 0, 3, 0),
                radius=st.slider("Dust repair radius", 1, 7, 3),
                denoise=st.selectbox("Denoising", ["Bilateral", "Median", "Off"]),
                contrast=st.slider("Contrast", 0.8, 1.4, 1.07, 0.01),
                clahe=st.slider("CLAHE blend", 0.0, 0.6, 0.12, 0.01),
                gamma=st.slider("Gamma", 0.65, 1.35, 1.0, 0.01),
                sharpen=st.slider("Unsharp amount", 0.0, 0.7, 0.17, 0.01),
            )
        st.form_submit_button("Apply settings", use_container_width=True)
    st.caption(
        "Local processing  •  CPU\n\nYour original file stays untouched. Save a copy before leaving."
    )
if raw is None:
    st.write("Upload a scan in the sidebar. Restoration starts automatically.")
    st.image(
        str(root / "guide.jpg"),
        caption="Microsoft example d   /   Input and final photograph",
    )
    st.stop()
try:
    a = read(io.BytesIO(raw), size)
    b, truth = degrade(a, 444 + j) if test else (a, None)
except Exception as e:
    st.error(str(e))
    st.stop()
key = hashlib.sha256(b.tobytes() + str(b.shape).encode()).hexdigest()
if ss.get("key") != key:
    ss.update(key=key, strokes=[], rev=None, answer=None, signature=None)
st.caption(
    f"{name}   /   {b.shape[1]} × {b.shape[0]} px   •   "
    + (
        "Simulated damage with a reference"
        if test
        else "No clean reference   •   Inspect faces and fine details before saving"
    )
)


def compute(strokes):
    with st.spinner("Finding scratches and rebuilding selected areas…"):
        r, info = restore(b, s, cut, strokes)
    ss.update(answer=(r, info), signature=(key, s, cut), strokes=strokes)


if ss.signature != (key, s, cut):
    try:
        compute(ss.strokes)
    except Exception as e:
        st.error(str(e))
        if st.button("Clear edits and retry"):
            ss.strokes = []
            st.rerun()
        st.stop()
r, info = ss.answer
n = len(ss.strokes)
if info["limited"] or info["coverage"] > 18:
    st.warning(
        "Large repair area. Check eyes, hair and clothing with Show mask. Protect details if needed."
    )
if not info["coverage"]:
    st.info(
        "No local damage detected. Only tone and filtering were applied. Use the brush to mark a repair."
    )
t1, t2, t3, t4 = st.tabs(
    ["Comparison", "Brush & compare", "Pipeline stages", "Measurements"]
)
with t1:
    l, h = st.columns(2)
    l.image(b, caption="Damaged input", width="stretch")
    h.image(r["restored"], caption="Restored photograph", width="stretch")
    for col, label, val in zip(
        st.columns(4),
        ["Mask area", "Regions", "Noise estimate", "Processing"],
        [
            f"{info['coverage']:.2f}%",
            info["components"],
            f"{info['noise']:.1f}",
            f"{info['seconds']:.1f} s",
        ],
    ):
        col.metric(label, val)
with t2:
    st.write(
        "Drag across a missed scratch with Repair. Use Protect on genuine details. Click Apply repair before saving."
    )
    brush = components.declare_component("patina_editor", path=str(root / "brush"))
    m = r["mask"]
    data = brush(
        before=enc(b),
        after=enc(r["restored"]),
        overlay=enc(
            np.dstack(
                [np.full_like(m, 240), np.full_like(m, 60), np.zeros_like(m), m // 2]
            )
        ),
        strokes=ss.strokes,
        id=key,
        key=key,
        default=None,
    )
    if data and data["id"] == key and data["revision"] != ss.rev:
        ss.rev = data["revision"]
        try:
            compute(data["strokes"])
        except ValueError as e:
            st.error(
                str(e) + " Previous result retained. Undo or clear and apply again."
            )
            st.stop()
        st.rerun()
with t3:
    labels = [
        "intensity",
        "edges",
        "bright",
        "dark",
        "response",
        "candidates",
        "classical",
        "probability",
        "paper",
        "auto",
        "mask",
        "repaired",
        "denoised",
        "restored",
    ]
    for i in range(0, len(labels), 3):
        for col, k in zip(st.columns(3), labels[i : i + 3]):
            col.image(r[k], caption=k.title(), width="stretch")
with t4:
    if test:
        st.dataframe(
            pd.DataFrame(
                {
                    k: quality(a, v)
                    for k, v in [
                        ("Input", b),
                        ("Fixed filter", baseline(b)),
                        ("Restored", r["restored"]),
                    ]
                }
            ).T
        )
        st.dataframe(pd.DataFrame([scores(truth, m)]))
        l, h = st.columns(2)
        l.image(a, caption="Reference for scoring only")
        h.image(truth, caption="Known damage")
    else:
        st.write(
            "No matched original. The diagnostics below describe the processing and do not measure accuracy."
        )
    st.json(info)
st.caption(f"Export ready • {name} • {n} strokes")
archive = io.BytesIO()
with zipfile.ZipFile(archive, "w") as z:
    for k, v in dict(input=b, **r).items():
        z.writestr(k + ".png", png(v))
    z.writestr(
        "settings.json",
        json.dumps(
            dict(
                **info,
                settings=asdict(s),
                confidence=cut,
                strokes=ss.strokes,
                source=source,
                long_edge=size,
            ),
            indent=2,
        ),
    )
for col, label, obj, filename, mime in zip(
    st.columns(3),
    ["Save photograph", "Save mask", "Export all stages"],
    [png(r["restored"]), png(m), archive.getvalue()],
    ["restored.png", "mask.png", "stages.zip"],
    ["image/png", "image/png", "application/zip"],
):
    col.download_button(
        label,
        obj,
        filename,
        mime,
        on_click="ignore",
        use_container_width=True,
        key=label + str(ss.rev) + key,
    )
