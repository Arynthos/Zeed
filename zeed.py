"""
Zeed — Lightning-fast image sorter
Architecture:
  • Lookahead Queue  (max 6): background thread pre-loads scaled QPixmaps
  • Pending Commit Queue (max 5): records decisions without touching the disk;
    oldest item is flushed to a background executor when the queue overflows
"""

import os
import shutil
import sys
import threading
import time
from collections import deque
from pathlib import Path

from PyQt6.QtCore import (
    QMutex, QMutexLocker, QObject, QSize, Qt, QThread, QTimer,
    pyqtSignal, pyqtSlot,
)
from PyQt6.QtGui import QKeyEvent, QPixmap, QImageReader
from PyQt6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QSlider, QVBoxLayout, QWidget,
)

def resource_path(relative_path: str) -> str:
    """Get absolute path to resource, works for dev and for PyInstaller."""
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
LOOKAHEAD_MAX   = 15
COMMIT_MAX      = 30
SORT_FOLDER     = "Sorted by zeed"
SUPPORTED_EXT   = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}
DISPLAY_SIZE    = QSize(1200, 900)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def load_pixmap(filepath: str) -> QPixmap:
    """Load and scale efficiently without full-res RAM allocation."""
    reader = QImageReader(filepath)

    # Automatically rotates smartphone photos correctly using EXIF data
    reader.setAutoTransform(True)

    # Get the original size to calculate the correct aspect ratio
    orig_size = reader.size()
    if orig_size.isValid():
        # Tell the JPEG decoder to only read the smaller size from the disk
        scaled_size = orig_size.scaled(DISPLAY_SIZE, Qt.AspectRatioMode.KeepAspectRatio)
        reader.setScaledSize(scaled_size)

    img = reader.read()
    if img.isNull():
        return QPixmap()

    return QPixmap.fromImage(img)


def is_image(path: str) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXT


# ──────────────────────────────────────────────────────────────────────────────
# Lookahead Loader — runs in its own QThread
# ──────────────────────────────────────────────────────────────────────────────
class LookaheadLoader(QObject):
    """
    Keeps a deque of pre-loaded (filepath, QPixmap) tuples.
    Thread-safe: all public methods are guarded by a QMutex.
    """

    # Emitted when a new pixmap finishes loading (so the UI can refresh if idle)
    pixmap_ready = pyqtSignal()

    def __init__(self, file_list: list[str], start_index: int = 0) -> None:
        super().__init__()
        self._files      = file_list          # full, ordered list of images
        self._next_idx   = start_index        # next file index to load
        self._queue: deque[tuple[str, QPixmap]] = deque()
        self._mutex      = QMutex()
        self._wake       = threading.Event()  # signal the worker to keep loading
        self._stop       = False

    # ── public API (called from UI thread) ────────────────────────────────────

    def pop_front(self) -> tuple[str, QPixmap] | None:
        """Remove and return the frontmost pre-loaded item (or None)."""
        with QMutexLocker(self._mutex):
            if self._queue:
                item = self._queue.popleft()
                self._wake.set()   # we freed a slot — worker can load more
                return item
        return None

    def push_front(self, filepath: str, pixmap: QPixmap) -> None:
        """Push an item to the FRONT (used by Undo)."""
        with QMutexLocker(self._mutex):
            self._queue.appendleft((filepath, pixmap))

    def peek_front_filepath(self) -> str | None:
        with QMutexLocker(self._mutex):
            return self._queue[0][0] if self._queue else None

    def queue_size(self) -> int:
        with QMutexLocker(self._mutex):
            return len(self._queue)

    def is_empty(self) -> bool:
        with QMutexLocker(self._mutex):
            return len(self._queue) == 0

    def is_finished(self) -> bool:
        with QMutexLocker(self._mutex):
            return len(self._queue) == 0 and self._next_idx >= len(self._files)

    def stop(self) -> None:
        self._stop = True
        self._wake.set()

    # ── worker loop (runs inside the QThread) ─────────────────────────────────

    @pyqtSlot()
    def run(self) -> None:
        while not self._stop:
            self._wake.clear()
            self._fill()
            self._wake.wait(timeout=0.5)

    def _fill(self) -> None:
        """Load images until the queue is full or we run out of files."""
        while True:
            with QMutexLocker(self._mutex):
                size     = len(self._queue)
                idx      = self._next_idx
                can_load = size < LOOKAHEAD_MAX and idx < len(self._files)

            if not can_load or self._stop:
                break

            filepath = self._files[idx]
            pixmap   = load_pixmap(filepath)

            with QMutexLocker(self._mutex):
                # Re-check size in case undo pushed something in
                if len(self._queue) < LOOKAHEAD_MAX:
                    self._queue.append((filepath, pixmap))
                    self._next_idx += 1
                    self.pixmap_ready.emit()


# ──────────────────────────────────────────────────────────────────────────────
# Commit Executor — fire-and-forget file moves
# ──────────────────────────────────────────────────────────────────────────────
class CommitExecutor(QObject):
    """Executes queued 'move' operations in a background thread pool."""

    error = pyqtSignal(str)

    def __init__(self, sort_folder: str) -> None:
        super().__init__()
        self._sort_folder = sort_folder
        self._mutex       = QMutex()
        self._pending: list[dict] = []

    def submit(self, item: dict) -> None:
        """Submit a commit item; starts a daemon thread for moves."""
        if item["action"] == "move":
            t = threading.Thread(target=self._do_move,
                                 args=(item["filepath"],), daemon=True)
            t.start()
        # 'skip' items need no disk work

    def flush(self, items: list[dict]) -> None:
        """Flush remaining commit items synchronously (called at end-of-folder)."""
        for item in items:
            if item["action"] == "move":
                self._do_move(item["filepath"])

    def _do_move(self, filepath: str) -> None:
        try:
            dest_dir = os.path.join(os.path.dirname(filepath), self._sort_folder)
            os.makedirs(dest_dir, exist_ok=True)
            dest = os.path.join(dest_dir, os.path.basename(filepath))
            # Avoid clobbering duplicates
            if os.path.exists(dest):
                base, ext = os.path.splitext(os.path.basename(filepath))
                dest = os.path.join(dest_dir, f"{base}_zeed{ext}")
            shutil.move(filepath, dest)
        except Exception as exc:
            self.error.emit(str(exc))


# ──────────────────────────────────────────────────────────────────────────────
# Main Window
# ──────────────────────────────────────────────────────────────────────────────

# Shared button stylesheet fragments
_BTN_BASE = (
    "QPushButton{color:#fff;font-size:15px;border:none;"
    "border-radius:4px;padding:10px 28px;}"
)
_BTN_PRIMARY  = _BTN_BASE + "QPushButton{background:#2a7ae2;}QPushButton:hover{background:#1a5cbf;}"
_BTN_DANGER   = _BTN_BASE + "QPushButton{background:#c0392b;}QPushButton:hover{background:#96281b;}"
_BTN_NEUTRAL  = _BTN_BASE + "QPushButton{background:#444;}QPushButton:hover{background:#333;}"


class ZeedWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Zeed")
        self.setMinimumSize(900, 700)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # ── session state ──────────────────────────────────────────────────────
        self._loader:        LookaheadLoader | None = None
        self._loader_thread: QThread | None         = None
        self._executor:      CommitExecutor | None  = None
        self._commit_queue:  deque[dict]            = deque()
        self._current_filepath: str | None          = None
        self._current_pixmap:   QPixmap | None      = None
        self._done          = False
        self._current_index = 0   # 1-based counter of images shown so far
        self._total_images  = 0   # set when a session starts
        # pending folder chosen in the confirmation screen
        self._pending_folder: str | None = None
        self._last_action_time = 0
        self._cooldown_ms = int(1000 / 10)  # matches slider default of 10 hits/sec

        self._setup_ui()
        self._show_start_screen()

    # ══════════════════════════════════════════════════════════════════════════
    # UI Construction
    # ══════════════════════════════════════════════════════════════════════════

    def _setup_ui(self) -> None:
        """Build the fixed chrome (image label + status bar) and all overlay panels."""
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── main image area ───────────────────────────────────────────────────
        self._image_label = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self._image_label.setStyleSheet("background:#111;")
        self._image_label.setMinimumSize(800, 600)
        root.addWidget(self._image_label, stretch=1)

        # ── bottom container: settings row + status bar ───────────────────────
        bottom_container = QWidget()
        bottom_container.setStyleSheet("background:#1a1a1a;")
        bottom_vbox = QVBoxLayout(bottom_container)
        bottom_vbox.setContentsMargins(0, 0, 0, 0)
        bottom_vbox.setSpacing(0)

        # Settings row (Hold Speed slider)
        _settings_row = QWidget()
        _settings_row.setStyleSheet(
            "background:#141414;border-top:1px solid #2a2a2a;")
        _settings_layout = QHBoxLayout(_settings_row)
        _settings_layout.setContentsMargins(12, 5, 12, 5)
        _settings_layout.setSpacing(10)

        _speed_label = QLabel("Hold Speed (img/sec):")
        _speed_label.setStyleSheet("color:#888;font-size:12px;")
        _settings_layout.addWidget(_speed_label)

        self._speed_slider = QSlider(Qt.Orientation.Horizontal)
        self._speed_slider.setRange(1, 30)
        self._speed_slider.setValue(10)
        self._speed_slider.setFixedWidth(160)
        self._speed_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # never steal keyboard focus
        self._speed_slider.setStyleSheet("""
            QSlider::groove:horizontal {
                height:4px; background:#333; border-radius:2px;
            }
            QSlider::handle:horizontal {
                width:14px; height:14px; margin:-5px 0;
                background:#2a7ae2; border-radius:7px;
            }
            QSlider::sub-page:horizontal {
                background:#2a7ae2; border-radius:2px;
            }
        """)
        self._speed_slider.valueChanged.connect(self._update_speed_from_slider)
        _settings_layout.addWidget(self._speed_slider)

        self._speed_value_label = QLabel("10.0")
        self._speed_value_label.setStyleSheet("color:#ccc;font-size:12px;min-width:36px;")
        _settings_layout.addWidget(self._speed_value_label)

        _settings_layout.addStretch()
        bottom_vbox.addWidget(_settings_row)

        # Status bar row (status label + End Here button)
        _status_bar_container = QWidget()
        _status_bar_container.setStyleSheet("background:#1a1a1a;")
        _status_bar_layout = QHBoxLayout(_status_bar_container)
        _status_bar_layout.setContentsMargins(0, 0, 0, 0)
        _status_bar_layout.setSpacing(0)

        self._status = QLabel()
        self._status.setStyleSheet("color:#ccc;padding:6px 12px;font-size:13px;")
        self._status.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        _status_bar_layout.addWidget(self._status, stretch=1)

        self._end_here_btn = QPushButton("End Here")
        self._end_here_btn.setStyleSheet(
            "QPushButton{background:#5a3a1a;color:#e8a96e;font-size:12px;"
            "border:none;border-left:1px solid #333;padding:6px 16px;}"
            "QPushButton:hover{background:#7a4e24;color:#fff;}")
        self._end_here_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._end_here_btn.clicked.connect(self._finish)
        self._end_here_btn.hide()
        _status_bar_layout.addWidget(self._end_here_btn)

        bottom_vbox.addWidget(_status_bar_container)
        root.addWidget(bottom_container)

        # ── overlay panel: start screen ───────────────────────────────────────
        self._start_panel = self._make_panel(root)

        # Logo
        _logo_label = QLabel()
        _logo_pixmap = QPixmap(resource_path("icon.png"))
        _logo_pixmap = _logo_pixmap.scaled(
            128, 128,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        _logo_label.setPixmap(_logo_pixmap)
        _logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Welcome Title
        _title = QLabel("Welcome to Zeed")
        _title.setStyleSheet("font-size:42px;font-weight:bold;color:#fff;")
        _title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        _sub = QLabel("A lightning-fast image sorter")
        _sub.setStyleSheet("font-size:16px;color:#888;margin-bottom:15px;")
        _sub.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Detailed Controls Card
        _start_instructions = QLabel(
            "<b>How to use Zeed:</b><br><br>"
            "<b>←</b> (Left Arrow) : Move image to the 'Sorted by zeed' folder<br>"
            "<b>→</b> (Right Arrow) : Skip image and leave it untouched<br>"
            "<b>↑</b> (Up Arrow) : Instantly undo your last decision"
        )
        _start_instructions.setStyleSheet("""
            font-size:14px; color:#bbb; background:#1a1a1a;
            padding:18px 24px; border-radius:8px; margin-bottom:24px;
        """)
        _start_instructions.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._open_btn = QPushButton("Open Folder…")
        self._open_btn.setStyleSheet(_BTN_PRIMARY)
        self._open_btn.setFixedWidth(220)
        self._open_btn.clicked.connect(self._open_folder)

        for w in (_logo_label, _title, _sub, _start_instructions, self._open_btn):
            self._start_panel.layout().addWidget(w, alignment=Qt.AlignmentFlag.AlignCenter)

        # ── overlay panel: pre-session confirmation ───────────────────────────
        self._confirm_panel = self._make_panel(root)
        _confirm_heading = QLabel("Ready to sort?")
        _confirm_heading.setStyleSheet("font-size:28px;font-weight:bold;color:#fff;")
        _confirm_heading.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._confirm_path_label = QLabel()
        # FIX: Removed the buggy CSS padding, increased font size slightly, added min-height
        self._confirm_path_label.setStyleSheet("font-size:15px;color:#aaa;")
        self._confirm_path_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._confirm_path_label.setWordWrap(True)
        self._confirm_path_label.setMinimumHeight(60)

        self._confirm_count_label = QLabel()
        self._confirm_count_label.setStyleSheet(
            "font-size:18px;color:#ccc;margin-bottom:20px;")
        self._confirm_count_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        _btn_row_confirm = QWidget()
        _btn_row_confirm_layout = QVBoxLayout(_btn_row_confirm)
        _btn_row_confirm_layout.setSpacing(10)

        self._begin_btn = QPushButton("Begin Session  →")
        self._begin_btn.setStyleSheet(_BTN_PRIMARY)
        self._begin_btn.setFixedWidth(220)
        self._begin_btn.clicked.connect(self._confirm_begin)

        # FIX: Renamed button for clear UX
        _cancel_btn = QPushButton("Change Folder")
        _cancel_btn.setStyleSheet(_BTN_NEUTRAL)
        _cancel_btn.setFixedWidth(220)
        _cancel_btn.clicked.connect(self._show_start_screen)

        for w in (self._begin_btn, _cancel_btn):
            _btn_row_confirm_layout.addWidget(w, alignment=Qt.AlignmentFlag.AlignCenter)

        # Detailed Confirm Screen Instructions
        _confirm_instructions = QLabel(
            "<b>Controls Reminder:</b><br><br>"
            "<b>←</b> : Sort (Move)   |   <b>→</b> : Skip (Ignore)   |   <b>↑</b> : Undo"
        )
        _confirm_instructions.setStyleSheet("""
            font-size:14px; color:#999; background:#1a1a1a;
            padding:15px 20px; border-radius:8px; margin-top:25px;
        """)
        _confirm_instructions.setAlignment(Qt.AlignmentFlag.AlignCenter)

        for w in (_confirm_heading, self._confirm_path_label,
                  self._confirm_count_label, _btn_row_confirm, _confirm_instructions):
            self._confirm_panel.layout().addWidget(
                w, alignment=Qt.AlignmentFlag.AlignCenter)

        # ── overlay panel: done screen ────────────────────────────────────────
        self._done_panel = self._make_panel(root)
        _done_icon = QLabel("✓")
        _done_icon.setStyleSheet("font-size:72px;color:#27ae60;")
        _done_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        _done_heading = QLabel("Session Complete")
        _done_heading.setStyleSheet("font-size:32px;font-weight:bold;color:#fff;")
        _done_heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._done_summary = QLabel()
        self._done_summary.setStyleSheet(
            "font-size:15px;color:#aaa;margin-bottom:28px;")
        self._done_summary.setAlignment(Qt.AlignmentFlag.AlignCenter)
        _another_btn = QPushButton("Process Another Folder")
        _another_btn.setStyleSheet(_BTN_PRIMARY)
        _another_btn.setFixedWidth(240)
        _another_btn.clicked.connect(self._open_folder)
        _sort_sorted_btn = QPushButton('Sort the "Sorted" Folder')
        _sort_sorted_btn.setStyleSheet(_BTN_NEUTRAL)
        _sort_sorted_btn.setFixedWidth(240)
        _sort_sorted_btn.clicked.connect(self._sort_sorted_folder)
        _exit_btn = QPushButton("Exit Application")
        _exit_btn.setStyleSheet(_BTN_DANGER)
        _exit_btn.setFixedWidth(240)
        _exit_btn.clicked.connect(self.close)
        for w in (_done_icon, _done_heading, self._done_summary,
                  _another_btn, _sort_sorted_btn, _exit_btn):
            self._done_panel.layout().addWidget(
                w, alignment=Qt.AlignmentFlag.AlignCenter)

    @staticmethod
    def _make_panel(parent_layout: QVBoxLayout) -> QWidget:
        """Create a hidden overlay panel widget and add it to the layout."""
        panel = QWidget()
        panel.setStyleSheet("background:#111;")
        vbox = QVBoxLayout(panel)
        vbox.setAlignment(Qt.AlignmentFlag.AlignCenter)
        vbox.setSpacing(8)
        parent_layout.addWidget(panel, stretch=1)
        panel.hide()
        return panel

    # ══════════════════════════════════════════════════════════════════════════
    # Screen / Panel Transitions
    # ══════════════════════════════════════════════════════════════════════════

    def _show_start_screen(self) -> None:
        self._image_label.hide()
        self._confirm_panel.hide()
        self._done_panel.hide()
        self._start_panel.show()
        self._status.setText("Select a folder to begin sorting.")

    def _show_confirm_screen(self, folder: str, file_count: int) -> None:
        self._image_label.hide()
        self._start_panel.hide()
        self._done_panel.hide()
        self._confirm_path_label.setText(folder)
        self._confirm_count_label.setText(f"{file_count} images found")
        self._confirm_panel.show()
        self._status.setText("Review your selection, then press 'Begin Session'.")

    def _show_sorting_ui(self) -> None:
        self._start_panel.hide()
        self._confirm_panel.hide()
        self._done_panel.hide()
        self._image_label.show()
        self._end_here_btn.show()

    def _show_done_screen(self, sorted_count: int) -> None:
        self._image_label.hide()
        self._start_panel.hide()
        self._confirm_panel.hide()
        self._end_here_btn.hide()
        plural = "s" if sorted_count != 1 else ""
        self._done_summary.setText(
            f"Sorted {sorted_count} image{plural} out of {self._total_images}.\n"
            f'Files moved to "{SORT_FOLDER}".')
        self._done_panel.show()
        self._status.setText("All done!")

    # ══════════════════════════════════════════════════════════════════════════
    # Folder Selection & Session Lifecycle
    # ══════════════════════════════════════════════════════════════════════════

    def _open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Image Folder")
        if not folder:
            return
        self._prepare_confirmation(folder)

    def _prepare_confirmation(self, folder: str) -> None:
        """Scan the folder and show the confirmation screen (Feature 1)."""
        sort_dir = os.path.join(folder, SORT_FOLDER)
        files = sorted(
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if is_image(os.path.join(folder, f))
            and os.path.join(folder, f) != sort_dir
        )
        if not files:
            self._status.setText(
                f"No supported images found in: {folder}")
            return
        self._pending_folder = folder
        self._pending_files  = files          # stash so _confirm_begin() reuses
        self._show_confirm_screen(folder, len(files))

    def _confirm_begin(self) -> None:
        """User clicked 'Begin Session' — hand off to the real session starter."""
        if self._pending_folder:
            self._start_session(self._pending_folder, self._pending_files)

    def _sort_sorted_folder(self) -> None:
        """Feature 2: Dive straight into the 'Sorted by zeed' subfolder."""
        if not self._pending_folder:
            self._status.setText("No session folder on record — please open a folder.")
            return
        sorted_path = os.path.join(self._pending_folder, SORT_FOLDER)
        if not os.path.isdir(sorted_path):
            self._status.setText(f'No "{SORT_FOLDER}" folder found in {self._pending_folder}')
            return
        self._prepare_confirmation(sorted_path)

    def _start_session(self, folder: str, files: list[str]) -> None:
        """Initialise queues, spin up background workers, show sorting UI."""
        self._done           = False
        self._commit_queue   = deque()
        self._current_index  = 0
        self._total_images   = len(files)
        self._sorted_count   = 0              # track 'move' decisions

        self._show_sorting_ui()

        # Create executor
        self._executor = CommitExecutor(SORT_FOLDER)
        self._executor.error.connect(
            lambda msg: self._status.setText(f"[Error] {msg}"))

        # Tear down any previous loader thread
        if self._loader_thread and self._loader_thread.isRunning():
            self._loader.stop()
            self._loader_thread.quit()
            self._loader_thread.wait()

        self._loader = LookaheadLoader(files, start_index=0)
        self._loader_thread = QThread()
        self._loader.moveToThread(self._loader_thread)
        self._loader_thread.started.connect(self._loader.run)
        self._loader.pixmap_ready.connect(
            self._on_pixmap_ready, Qt.ConnectionType.QueuedConnection)
        self._loader_thread.start()

        # Give the loader a moment, then pull the first image
        QTimer.singleShot(120, self._display_next_from_lookahead)
        self.setFocus()

    # ══════════════════════════════════════════════════════════════════════════
    # Display
    # ══════════════════════════════════════════════════════════════════════════

    def _display_next_from_lookahead(self) -> None:
        if self._loader is None:
            return
        item = self._loader.pop_front()
        if item is None:
            if not self._done:
                QTimer.singleShot(50, self._display_next_from_lookahead)
            return
        self._current_index += 1
        self._show(*item)

    def _show(self, filepath: str, pixmap: QPixmap) -> None:
        self._current_filepath = filepath
        self._current_pixmap   = pixmap
        if pixmap.isNull():
            self._image_label.setText(
                f"[Cannot load: {os.path.basename(filepath)}]")
        else:
            self._image_label.setPixmap(pixmap)
        commit_len = len(self._commit_queue)
        lookahead  = self._loader.queue_size() if self._loader else 0
        # Feature 2: image counter
        self._status.setText(
            f"Image {self._current_index} of {self._total_images}   ·   "
            f"{os.path.basename(filepath)}   |   "
            f"commit buffer: {commit_len}/{COMMIT_MAX}   "
            f"lookahead: {lookahead}/{LOOKAHEAD_MAX}   |   "
            f"← Sort   → Skip   ↑ Undo")

    @pyqtSlot()
    def _on_pixmap_ready(self) -> None:
        """Loader signals a new pixmap is ready — display is key-driven, so no-op."""
        pass

    # ══════════════════════════════════════════════════════════════════════════
    # Commit Queue
    # ══════════════════════════════════════════════════════════════════════════

    def _enqueue_decision(self, filepath: str, action: str) -> None:
        self._commit_queue.append({"filepath": filepath, "action": action})
        if action == "move":
            self._sorted_count += 1
        if len(self._commit_queue) > COMMIT_MAX:
            oldest = self._commit_queue.popleft()
            self._executor.submit(oldest)

    def _update_speed_from_slider(self, value: int) -> None:
        """Recalculate cooldown from slider and return focus to the window."""
        self._cooldown_ms = int(1000 / value)
        self._speed_value_label.setText(f"{value}.0")
        self.setFocus()  # safety: ensure arrow keys still work after slider interaction

    # ══════════════════════════════════════════════════════════════════════════
    # Key Handling
    # ══════════════════════════════════════════════════════════════════════════

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self._done or self._current_filepath is None:
            return

        # Use precise monotonic time for consistent throttling
        current_time = int(time.perf_counter() * 1000)
        if current_time - self._last_action_time < self._cooldown_ms:
            return

        key = event.key()
        if key in (Qt.Key.Key_Right, Qt.Key.Key_Left):
            self._last_action_time = current_time  # stamp before action

            if key == Qt.Key.Key_Right:
                self._action_skip()
            else:
                self._action_sort()

        elif key == Qt.Key.Key_Up:
            # Undo is intentionally not throttled — one press, one undo
            self._action_undo()

    def _action_skip(self) -> None:
        self._enqueue_decision(self._current_filepath, "skip")
        self._advance()

    def _action_sort(self) -> None:
        self._enqueue_decision(self._current_filepath, "move")
        self._advance()

    def _advance(self) -> None:
        if self._loader and self._loader.is_finished():
            self._finish()
            return
        item = self._loader.pop_front() if self._loader else None
        if item:
            self._current_index += 1
            self._show(*item)
        else:
            QTimer.singleShot(40, self._display_next_from_lookahead)

    def _action_undo(self) -> None:
        if not self._commit_queue:
            self._status.setText("Nothing to undo.")
            return
        # Undo the index step taken when this image was originally advanced to
        self._current_index = max(0, self._current_index - 1)
        # Push current image back to front of lookahead
        if self._current_filepath and self._current_pixmap:
            self._loader.push_front(self._current_filepath, self._current_pixmap)
        # Pop the newest decision and reverse its sorted-count contribution
        restored = self._commit_queue.pop()
        if restored["action"] == "move":
            self._sorted_count = max(0, self._sorted_count - 1)
        # Re-display the restored image (recently cached, near-instant reload)
        pixmap = load_pixmap(restored["filepath"])
        self._show(restored["filepath"], pixmap)

    # ══════════════════════════════════════════════════════════════════════════
    # End of Folder
    # ══════════════════════════════════════════════════════════════════════════

    def _finish(self) -> None:
        self._done = True
        remaining = list(self._commit_queue)
        self._commit_queue.clear()
        t = threading.Thread(
            target=self._executor.flush, args=(remaining,), daemon=True)
        t.start()
        # Feature 3: proper Done screen
        self._show_done_screen(self._sorted_count)

    # ══════════════════════════════════════════════════════════════════════════
    # Cleanup
    # ══════════════════════════════════════════════════════════════════════════

    def closeEvent(self, event) -> None:
        """Ensures pending decisions are saved even if Alt+F4 is pressed."""
        if hasattr(self, '_commit_queue') and self._commit_queue:
            print(f"Zeed: Flushing {len(self._commit_queue)} pending decisions before exit...")
            remaining = list(self._commit_queue)
            self._commit_queue.clear()

            # Synchronous flush — must complete before the OS kills the process
            if self._executor:
                self._executor.flush(remaining)

        # Standard cleanup for threads
        if self._loader:
            self._loader.stop()
        if self._loader_thread:
            self._loader_thread.quit()
            self._loader_thread.wait(2000)

        super().closeEvent(event)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QMainWindow { background: #111; }
        QLabel      { color: #eee; }
    """)
    win = ZeedWindow()
    win.resize(1280, 960)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()