# Zeed — Lightning-Fast Image Sorter

Zeed is a desktop utility for rapid photo culling and organization. Built with Python and PyQt6, it uses a multi-threaded design to keep image-to-image latency near zero, even with high-resolution photos.

## ⚙️ Engineering Highlights

- **Lookahead Queue** — a background thread pre-loads and scales up to **15** images with `QImageReader`, bypassing full-resolution decoding to save RAM and CPU.
- **Pending Commit Queue** — decisions sit in a **30**-item buffer, so Undo is instant and the disk is only touched once a decision falls out of the buffer.
- **Input Throttling** — an adjustable cooldown (slider: **1–30 hits/sec**, default **10**) keeps rapid sorting controllable.
- **Safe Shutdown** — `closeEvent` flushes pending file moves, and in-flight moves finish before the process exits.
- **AI Smart Sort** — optional zero-shot sorting into category folders using CLIP via ONNX Runtime (CPU). Moves can be undone from the summary screen.

## 📊 Performance

Measured on an Intel Core i9-14900HX, 16 GB RAM, Windows 11, **CPU only** (no GPU). Test set: 60 synthetic 12 MP (4000×3000) JPEGs, about 1.3 MB each.

| Metric | Result |
| --- | --- |
| Viewer: decode a 12 MP photo for display | **23.6 ms** (scaled decode) vs 53.7 ms (full decode + resize), **2.3× faster** |
| Viewer: keypress to next image on screen | **0.08 ms** mean, 0.10 ms max (UI thread, lookahead queue warm) |
| Viewer: lookahead queue | 15 images pre-decoded in the background; one decoder thread can sustain about 42 images/s, above the 30 hits/s throttle ceiling |
| AI Smart Sort: throughput, 12 MP photos | **8.5 images/s** end to end (classify and move), CPU only |
| AI Smart Sort: per-image cost | 108 ms = 81 ms JPEG decode and preprocess + 26 ms CLIP inference |
| AI Smart Sort: 60 images | 7.1 s total |
| AI Smart Sort: model load | 0.7–1.2 s, once per run |
| Extrapolated | about 1,000 photos in roughly 2 minutes (1,000 ÷ 8.5/s), not measured directly |
| Footprint | ~1,600 lines of Python (app + AI sorter + dialogs); 585 MiB (614 MB) single-file exe, which bundles the ~580 MiB CLIP ViT-B/32 weights |

Notes:

- The AI sorter runs fully offline: CLIP ViT-B/32 exported to ONNX, zero-shot, no network calls.
- Most of the AI time is JPEG decoding, not the model.
- The test images are upscaled copies of 8 small sample photos, so this measures speed only. Classification accuracy has not been benchmarked: on 8 sample photos, 7 of 8 got a sensible top category.
- Numbers are from single runs on one machine; expect variation.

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
