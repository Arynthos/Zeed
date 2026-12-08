# Zeed — Lightning-Fast Image Sorter

Zeed is a desktop utility for rapid photo culling and organization. Built with Python and PyQt6, it uses a multi-threaded design to keep image-to-image latency near zero, even with high-resolution photos.

## ⚙️ Engineering Highlights

- **Lookahead Queue** — a background thread pre-loads and scales up to **15** images with `QImageReader`, bypassing full-resolution decoding to save RAM and CPU.
- **Pending Commit Queue** — decisions sit in a **30**-item buffer, so Undo is instant and the disk is only touched once a decision falls out of the buffer.
- **Input Throttling** — an adjustable cooldown (slider: **1–30 hits/sec**, default **10**) keeps rapid sorting controllable.
- **Safe Shutdown** — `closeEvent` flushes pending file moves, and in-flight moves finish before the process exits.
- **AI Smart Sort** — optional zero-shot sorting into category folders using CLIP via ONNX Runtime (CPU). Moves can be undone from the summary screen.

## 🚀 Getting Started

1. Download `zeed.exe` from the Releases page.
2. Open a folder containing your images.
3. Use **Left Arrow** to sort, **Right Arrow** to skip, **Up Arrow** to undo.

Sorted images are moved to a `Sorted by zeed` subfolder.

## 🤖 AI Smart Sort

Needs the exported CLIP models in `models/clip/` (not stored in git):

```
pip install -r requirements.txt
.\build.ps1        # exports the models once, then builds dist\zeed.exe
```

Or only export them: `python scripts/export_clip_onnx.py` (needs `open-clip-torch`).

The default confidence threshold is **0.18**: CLIP image–text similarity is typically 0.20–0.35 (about 0.21–0.23 for modest photos), so values much higher send most images to "Others".

## 🛠️ Tech Stack

- Python 3.x
- PyQt6
- ONNX Runtime + NumPy + Pillow (AI Smart Sort)
- PyInstaller (build)

## 🧪 Tests

`python tests/test_ai_sorter.py`
