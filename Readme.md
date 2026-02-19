# Zeed — Lightning-Fast Image Sorter

Zeed is a high-performance desktop utility designed for rapid photo culling and organization. Built with Python and PyQt6, it utilizes a custom multi-threaded architecture to achieve near-zero latency even with high-resolution imagery.

## ⚙️ Engineering Highlights

 Lookahead Queue A background thread pre-loads and scales images using `QImageReader`, bypassing full-resolution decoding to save RAM and CPU cycles.
 Pending Commit Queue Decisions are stored in a 30-item buffer, allowing for Instant Undo without hitting the disk until necessary.
 Input Throttling Adjustable cooldown timer (calibrated for up to 30 hitssec) ensures human-readable flow during rapid sorting.
 Safe Shutdown Implements `closeEvent` overrides to flush pending file moves to the disk even if the app is closed unexpectedly.

## 🚀 Getting Started

1. Download `zeed.exe` from the Releases page.
2. Open a folder containing your images.
3. Use Left Arrow to Sort, Right Arrow to Skip, and Up Arrow to Undo.

## 🛠️ Tech Stack
 Language Python 3.x
 GUI Framework PyQt6
 Build Tool PyInstaller