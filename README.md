# Smart Old Photograph Restoration Using Digital Image Processing Techniques

**Patina V4** · Maaz Javed · 09-134242-019 · CEN 444 · Fall 2026

![Automatic restoration of Microsoft example d](guide.jpg)

## Start on Windows

1. Install 64-bit Python 3.12 with the Windows py launcher if needed. Extract the entire archive to a writable short path such as C:\DIP\PatinaV4. Keep every weight part together.
2. Double-click Run.bat. The first run downloads Python packages to a dedicated local .venv. No GPU, separate model download or account is needed. If a DLL fails to load, check the Microsoft Visual C++ x64 runtime. To retry package installation remove .venv/installed.ok and run again.
3. Keep the terminal open. Visit http://127.0.0.1:8504 if necessary. Close with Ctrl+C. For a different port change 8504 in Run.bat. On other platforms use Python 3.12, a virtual environment, pip install -r requirements.txt and python -m streamlit run app.py from this folder.
4. Upload a scan, or select Historical scan then b.png or d.png. The source changes the photograph only. Processing starts automatically. Check the eyes, hair and any printed text. White on the mask allows a repair regardless of the original mark colour. Global enhancement also affects unselected pixels. The original file is never overwritten.
5. Use Brush & compare to drag Repair over a missed crack. Protect a genuine edge, Undo, or Clear strokes. Click Apply repair. Wait for the updated stroke count and inspect the image before saving. Clear strokes and apply to return to automatic. Brush edits reset when the input pixels or size change. A new browser session clears state.
6. If true detail is lost, raise Detection confidence or protect it. Lowering it may catch faint lines. Threshold, kernel and intensity affect the directional stage. Apply settings to update. A higher resolution costs memory. 768 px is a practical starting point. Downloads use the selected scale. Files must be at least 16 pixels per side, at most 40 MP and within an 8 to 1 aspect ratio.
7. Save photograph creates a PNG. Export all stages includes input, intermediate maps, restored image, strokes and settings. For a live quantitative example choose Controlled test at 512 px and open Measurements. Only this source has known reference pixels. See PatinaV4_Report.pdf for the results.

## Reproduce from the project directory

Use the virtual environment interpreter. On Windows replace python below with .venv\Scripts\python.exe. The scripts rebuild the matching results and may take several minutes.

~~~text
python -m unittest -v
python evaluate.py
python field.py
python sensitivity.py
python -m pip install -r plot-requirements.txt
python plot.py
python audit.py "C:\my_scans" "C:\private_results"
~~~

The last command is optional. Use a separate empty output folder. Batch outputs are numbered in sorted filename order. audit.csv maps the numbers to file hashes. Never publish private photographs or stages without permission.

- pipeline.py implements colour conversion, directional kernels, thresholding, regions, filtering, synthetic test generation and metrics.
- engine.py creates the single mask and combines local dust repair and contextual filling. inference.py loads both frozen networks on CPU. No local model training. editor.py and brush/index.html apply ordered strokes. app.py provides the interface.
- results/controlled.csv contains four rows for each of the 45 images. Reference data is passed only to the simulation and scoring functions. Selected numbered folders hold full stage images. results/sensitivity.csv isolates directional segmentation. results/archive and results/examples contain unpaired outputs. Root-level guide.jpg is a static illustration shown only before file selection.
- The 9 externally supplied photos are excluded from this repository. They were viewed during development. Their visual grades are subjective. Do not infer a success rate for new photographs. Severe decay and missing faces remain unreliable. Never use a reconstructed feature as proof of identity.
- [GitHub](https://github.com/maazjaved00/Smart-Old-Photograph-Restoration) · See SOURCES.md and sources.csv for provenance. Preserve all weight parts and licenses. Do not upload .venv or personal scans.
