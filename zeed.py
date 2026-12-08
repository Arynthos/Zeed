import os
import shutil
import sys
import threading
import time
from collections import deque
from pathlib import Path

try:  # must load before Qt: on Windows the reverse order breaks onnxruntime's DLL init
    import onnxruntime  # noqa: F401
except ImportError:
    pass

from PyQt6.QtCore import (
    QMutex, QMutexLocker, QObject, QSize, Qt, QThread, QTimer,
    pyqtSignal, pyqtSlot,
)
from PyQt6.QtGui import QColor, QImageReader, QKeyEvent, QPalette, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QSlider, QVBoxLayout, QWidget,
)

# AI Smart Sort is optional: if its imports fail, the button is disabled.
try:
    from ai_sorter_dialog import AISortSetupDialog, AISortProgressDialog
    _AI_SORT_AVAILABLE = True
except ImportError:
    _AI_SORT_AVAILABLE = False

def resource_path(relative_path: str) -> str:
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# ------------------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------------------
LOOKAHEAD_MAX   = 15
COMMIT_MAX      = 30
SORT_FOLDER      = "Sorted by zeed"
SUPPORTED_EXT   = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}
DISPLAY_SIZE    = QSize(1200, 900)

# ------------------------------------------------------------------------------
# Core Logic
# ------------------------------------------------------------------------------
def load_pixmap(filepath: str) -> QPixmap:
    reader = QImageReader(filepath)
    reader.setAutoTransform(True)

    orig_size = reader.size()
    if orig_size.isValid():
        scaled_size = orig_size.scaled(DISPLAY_SIZE, Qt.AspectRatioMode.KeepAspectRatio)
        reader.setScaledSize(scaled_size)

    img = reader.read()
    if img.isNull():
        return QPixmap()

    return QPixmap.fromImage(img)

def is_image(path: str) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXT

class LookaheadLoader(QObject):
    pixmap_ready = pyqtSignal()

    def __init__(self, file_list: list[str], start_index: int = 0) -> None:
        super().__init__()
        self._files      = file_list
        self._next_idx   = start_index
        self._queue: deque[tuple[str, QPixmap]] = deque()
        self._mutex      = QMutex()
        self._wake       = threading.Event()
        self._stop       = False

    def pop_front(self) -> tuple[str, QPixmap] | None:
        with QMutexLocker(self._mutex):
            if self._queue:
                item = self._queue.popleft()
                self._wake.set()
                return item
        return None

    def push_front(self, filepath: str, pixmap: QPixmap) -> None:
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

    @pyqtSlot()
    def run(self) -> None:
        while not self._stop:
            self._wake.clear()
            self._fill()
            self._wake.wait(timeout=0.5)

    def _fill(self) -> None:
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
                if len(self._queue) < LOOKAHEAD_MAX:
                    self._queue.append((filepath, pixmap))
                    self._next_idx += 1
                    self.pixmap_ready.emit()

class CommitExecutor(QObject):
    error = pyqtSignal(str)

    def __init__(self, sort_folder: str) -> None:
        super().__init__()
        self._sort_folder = sort_folder
        self._mutex       = QMutex()
        self._pending: list[dict] = []

    def submit(self, item: dict) -> None:
        if item["action"] == "move":
            t = threading.Thread(target=self._do_move,
                                 args=(item["filepath"],))  # non-daemon: exit waits for moves
            t.start()

    def flush(self, items: list[dict]) -> None:
        for item in items:
            if item["action"] == "move":
                self._do_move(item["filepath"])

    def _do_move(self, filepath: str) -> None:
        try:
            dest_dir = os.path.join(os.path.dirname(filepath), self._sort_folder)
            os.makedirs(dest_dir, exist_ok=True)
            dest = os.path.join(dest_dir, os.path.basename(filepath))
            if os.path.exists(dest):
                base, ext = os.path.splitext(os.path.basename(filepath))
                dest = os.path.join(dest_dir, f"{base}_zeed{ext}")
            shutil.move(filepath, dest)
        except Exception as exc:
            self.error.emit(str(exc))

# ------------------------------------------------------------------------------
# UI Components
# ------------------------------------------------------------------------------
_BTN_BASE = (
    "QPushButton{color:#fff;font-size:13px;border:1px solid transparent;"
    "border-radius:3px;padding:7px 18px;}"
)
_BTN_PRIMARY  = _BTN_BASE + "QPushButton{background:#4a78c2;}QPushButton:hover{background:#3d65a6;}"
_BTN_DANGER   = _BTN_BASE + "QPushButton{background:#c0392b;}QPushButton:hover{background:#96281b;}"
_BTN_NEUTRAL  = _BTN_BASE + "QPushButton{background:#242424;border-color:#3a3a3a;}QPushButton:hover{background:#2e2e2e;}"

def _btn(text: str, style: str, width: int) -> QPushButton:
    b = QPushButton(text)
    b.setStyleSheet(style)
    b.setFixedWidth(width)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b

class ZeedWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Zeed")
        self.setMinimumSize(900, 700)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._loader: LookaheadLoader | None = None
        self._loader_thread: QThread | None = None
        self._executor: CommitExecutor | None = None
        self._commit_queue: deque[dict] = deque()
        self._current_filepath: str | None = None
        self._current_pixmap: QPixmap | None = None
        self._done = False
        self._current_index = 0
        self._total_images = 0
        self._pending_folder: str | None = None
        self._last_action_time = 0
        self._cooldown_ms = 100

        self._setup_ui()
        self._show_start_screen()

    def _setup_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._image_label = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self._image_label.setStyleSheet("background:#111;")
        self._image_label.setMinimumSize(800, 600)
        root.addWidget(self._image_label, stretch=1)

        bottom_container = QWidget()
        bottom_container.setStyleSheet("background:#1b1b1b;")
        bottom_vbox = QVBoxLayout(bottom_container)
        bottom_vbox.setContentsMargins(0, 0, 0, 0)
        bottom_vbox.setSpacing(0)

        _settings_row = QWidget()
        _settings_row.setObjectName("settingsRow")
        _settings_row.setStyleSheet("QWidget#settingsRow{background:#1b1b1b;border-top:1px solid #333;}")
        _settings_layout = QHBoxLayout(_settings_row)
        _settings_layout.setContentsMargins(12, 5, 12, 5)

        _settings_layout.addWidget(QLabel("Speed (images/sec)", styleSheet="color:#888;font-size:12px;"))

        self._speed_slider = QSlider(Qt.Orientation.Horizontal)
        self._speed_slider.setRange(1, 30)
        self._speed_slider.setValue(10)
        self._speed_slider.setFixedWidth(160)
        self._speed_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._speed_slider.setStyleSheet("""
            QSlider::groove:horizontal { height:4px; background:#333; border-radius:2px; }
            QSlider::handle:horizontal { width:14px; height:14px; margin:-5px 0; background:#dcdcdc; border-radius:7px; }
            QSlider::sub-page:horizontal { background:#4a78c2; border-radius:2px; }
        """)
        self._speed_slider.valueChanged.connect(self._update_speed_from_slider)
        _settings_layout.addWidget(self._speed_slider)

        self._speed_value_label = QLabel("10.0", styleSheet="color:#ccc;font-size:12px;min-width:36px;")
        _settings_layout.addWidget(self._speed_value_label)
        _settings_layout.addStretch()
        bottom_vbox.addWidget(_settings_row)

        _status_bar_container = QWidget()
        _status_bar_layout = QHBoxLayout(_status_bar_container)
        _status_bar_layout.setContentsMargins(0, 0, 0, 0)

        self._status = QLabel(styleSheet="color:#ccc;padding:6px 12px;font-size:13px;")
        _status_bar_layout.addWidget(self._status, stretch=1)

        self._end_here_btn = QPushButton("End here")
        self._end_here_btn.setStyleSheet(
            "QPushButton{background:#242424;color:#bbb;font-size:12px;"
            "border:none;border-left:1px solid #3a3a3a;padding:6px 16px;}"
            "QPushButton:hover{background:#2e2e2e;color:#fff;}")
        self._end_here_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._end_here_btn.clicked.connect(self._finish)
        self._end_here_btn.hide()
        _status_bar_layout.addWidget(self._end_here_btn)

        bottom_vbox.addWidget(_status_bar_container)
        root.addWidget(bottom_container)

        self._start_panel = self._make_panel(root)
        _logo_label = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        _logo_pixmap = QPixmap(resource_path("icon.png")).scaled(96, 96, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        _logo_label.setPixmap(_logo_pixmap)

        _title = QLabel("Zeed", styleSheet="font-size:26px;font-weight:600;color:#e6e6e6;")
        _sub = QLabel("Image sorter", styleSheet="font-size:13px;color:#8c8c8c;margin-bottom:12px;")
        _instr = QLabel("Left arrow: sort      Right arrow: skip      Up arrow: undo")
        _instr.setStyleSheet("font-size:13px; color:#8c8c8c; margin-bottom:20px;")
        
        self._open_btn = _btn("Open folder…", _BTN_PRIMARY, 200)
        self._open_btn.clicked.connect(self._open_folder)

        # ── AI Smart Sort button ───────────────────────────────────────────
        self._ai_sort_btn = _btn("AI Smart Sort…", _BTN_NEUTRAL, 200)
        self._ai_sort_btn.clicked.connect(self._launch_ai_sort_setup)
        if not _AI_SORT_AVAILABLE:
            self._ai_sort_btn.setEnabled(False)
            self._ai_sort_btn.setToolTip(
                "ai_sorter_dialog.py could not be imported. "
                "Make sure onnxruntime is installed."
            )

        for w in (_logo_label, _title, _sub, _instr,
                  self._open_btn, self._ai_sort_btn):
            self._start_panel.layout().addWidget(w, alignment=Qt.AlignmentFlag.AlignCenter)

        self._confirm_panel = self._make_panel(root)
        self._confirm_path_label = QLabel(alignment=Qt.AlignmentFlag.AlignCenter, wordWrap=True, styleSheet="font-size:13px;color:#8c8c8c;")
        self._confirm_count_label = QLabel(alignment=Qt.AlignmentFlag.AlignCenter, styleSheet="font-size:15px;color:#dcdcdc;margin-bottom:16px;")
        
        self._begin_btn = _btn("Begin", _BTN_PRIMARY, 200)
        self._begin_btn.clicked.connect(self._confirm_begin)
        
        _cancel_btn = _btn("Change folder", _BTN_NEUTRAL, 200)
        _cancel_btn.clicked.connect(self._show_start_screen)

        for w in (self._confirm_path_label, self._confirm_count_label, self._begin_btn, _cancel_btn):
            self._confirm_panel.layout().addWidget(w, alignment=Qt.AlignmentFlag.AlignCenter)

        self._done_panel = self._make_panel(root)
        self._done_summary = QLabel(alignment=Qt.AlignmentFlag.AlignCenter, styleSheet="font-size:14px;color:#aaa;margin-bottom:20px;")
        _another_btn = _btn("Open another folder", _BTN_PRIMARY, 200)
        _another_btn.clicked.connect(self._open_folder)
        
        for w in (self._done_summary, _another_btn):
            self._done_panel.layout().addWidget(w, alignment=Qt.AlignmentFlag.AlignCenter)

    @staticmethod
    def _make_panel(parent_layout: QVBoxLayout) -> QWidget:
        panel = QWidget()
        panel.setStyleSheet("background:#1b1b1b;")
        vbox = QVBoxLayout(panel)
        vbox.setAlignment(Qt.AlignmentFlag.AlignCenter)
        vbox.setSpacing(8)
        parent_layout.insertWidget(parent_layout.count() - 1, panel, stretch=1)  # above the bottom bar
        panel.hide()
        return panel

    def _show_start_screen(self) -> None:
        self._image_label.hide()
        self._confirm_panel.hide()
        self._done_panel.hide()
        self._start_panel.show()
        self._status.setText("Select a folder to begin.")

    def _show_confirm_screen(self, folder: str, file_count: int) -> None:
        self._image_label.hide()
        self._start_panel.hide()
        self._done_panel.hide()
        self._confirm_path_label.setText(folder)
        self._confirm_count_label.setText(f"{file_count} images found")
        self._confirm_panel.show()

    def _show_sorting_ui(self) -> None:
        self._start_panel.hide()
        self._confirm_panel.hide()
        self._done_panel.hide()
        self._image_label.show()
        self._end_here_btn.show()

    def _show_done_screen(self, sorted_count: int) -> None:
        self._image_label.hide()
        self._end_here_btn.hide()
        self._done_summary.setText(f"Sorted {sorted_count} / {self._total_images} images.")
        self._done_panel.show()

    def _open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Image Folder")
        if folder:
            self._prepare_confirmation(folder)

    def _launch_ai_sort_setup(self) -> None:
        """Open the AI Smart Sort setup dialog, then launch the progress dialog."""
        if not _AI_SORT_AVAILABLE:
            self._status.setText(
                "AI Smart Sort is unavailable. Check that onnxruntime is installed."
            )
            return

        setup = AISortSetupDialog(self)
        if setup.exec() != AISortSetupDialog.DialogCode.Accepted:
            return

        config = setup.get_config()

        # Ask for the source folder
        folder = QFileDialog.getExistingDirectory(
            self, "Select Folder to AI-Sort"
        )
        if not folder:
            return

        image_paths = sorted(
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if is_image(f) and os.path.isfile(os.path.join(folder, f))
        )

        if not image_paths:
            self._status.setText(f"No supported images found in: {folder}")
            return

        if QMessageBox.question(
            self, "AI Smart Sort",
            f"Move {len(image_paths)} images into AI_Sorted/ subfolders. "
            "You can undo from the summary screen.",
        ) != QMessageBox.StandardButton.Yes:
            return

        config["source_folder"] = folder
        config["image_paths"]   = image_paths

        self._status.setText(
            f"AI Sort: {len(image_paths)} images queued from {folder}"
        )

        progress_dlg = AISortProgressDialog(config, self)
        progress_dlg.exec()  # modal — blocks until done/cancelled

        self._status.setText(
            f"AI Sort complete. Output in: {os.path.join(folder, 'AI_Sorted')}"
        )

    def _prepare_confirmation(self, folder: str) -> None:
        sort_dir = os.path.join(folder, SORT_FOLDER)
        files = sorted(
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if is_image(os.path.join(folder, f))
            and os.path.join(folder, f) != sort_dir
        )
        if not files:
            self._status.setText("No images found.")
            return
        self._pending_folder = folder
        self._pending_files = files
        self._show_confirm_screen(folder, len(files))

    def _confirm_begin(self) -> None:
        if self._pending_folder:
            self._start_session(self._pending_folder, self._pending_files)

    def _start_session(self, folder: str, files: list[str]) -> None:
        self._done = False
        self._commit_queue = deque()
        self._current_index = 0
        self._total_images = len(files)
        self._sorted_count = 0

        self._show_sorting_ui()
        self._executor = CommitExecutor(SORT_FOLDER)
        self._executor.error.connect(lambda msg: self._status.setText(f"Error: {msg}"))

        if self._loader_thread and self._loader_thread.isRunning():
            self._loader.stop()
            self._loader_thread.quit()
            self._loader_thread.wait()

        self._loader = LookaheadLoader(files, 0)
        self._loader_thread = QThread()
        self._loader.moveToThread(self._loader_thread)
        self._loader_thread.started.connect(self._loader.run)
        self._loader_thread.start()

        QTimer.singleShot(120, self._display_next_from_lookahead)
        self.setFocus()

    def _display_next_from_lookahead(self) -> None:
        if not self._loader: return
        item = self._loader.pop_front()
        if item:
            self._current_index += 1
            self._show(*item)
        elif not self._done:
            QTimer.singleShot(50, self._display_next_from_lookahead)

    def _show(self, filepath: str, pixmap: QPixmap) -> None:
        self._current_filepath = filepath
        self._current_pixmap = pixmap
        if pixmap.isNull():
            self._image_label.setText(f"[Error loading {os.path.basename(filepath)}]")
        else:
            self._image_label.setPixmap(pixmap)
        
        self._status.setText(
            f"Image {self._current_index} / {self._total_images}  ·  "
            f"{os.path.basename(filepath)}  |  "
            f"Buffer: {len(self._commit_queue)}  |  ← Sort  → Skip  ↑ Undo"
        )


    def _enqueue_decision(self, filepath: str, action: str) -> None:
        self._commit_queue.append({"filepath": filepath, "action": action})
        if action == "move":
            self._sorted_count += 1
        if len(self._commit_queue) > COMMIT_MAX:
            self._executor.submit(self._commit_queue.popleft())

    def _update_speed_from_slider(self, value: int) -> None:
        self._cooldown_ms = int(1000 / value)
        self._speed_value_label.setText(f"{value}.0")
        self.setFocus()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self._done or not self._current_filepath:
            return

        current_time = int(time.perf_counter() * 1000)
        if current_time - self._last_action_time < self._cooldown_ms:
            return

        key = event.key()
        if key in (Qt.Key.Key_Right, Qt.Key.Key_Left):
            self._last_action_time = current_time
            if key == Qt.Key.Key_Right:
                self._enqueue_decision(self._current_filepath, "skip")
            else:
                self._enqueue_decision(self._current_filepath, "move")
            self._advance()
        elif key == Qt.Key.Key_Up:
            self._action_undo()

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
            return
        self._current_index = max(0, self._current_index - 1)
        if self._current_filepath and self._current_pixmap:
            self._loader.push_front(self._current_filepath, self._current_pixmap)
        restored = self._commit_queue.pop()
        if restored["action"] == "move":
            self._sorted_count = max(0, self._sorted_count - 1)
        self._show(restored["filepath"], load_pixmap(restored["filepath"]))

    def _finish(self) -> None:
        self._done = True
        remaining = list(self._commit_queue)
        self._commit_queue.clear()
        threading.Thread(target=self._executor.flush, args=(remaining,)).start()
        self._show_done_screen(self._sorted_count)

    def closeEvent(self, event) -> None:
        if hasattr(self, '_commit_queue') and self._commit_queue:
            remaining = list(self._commit_queue)
            self._commit_queue.clear()
            if self._executor:
                self._executor.flush(remaining)
        if self._loader: self._loader.stop()
        if self._loader_thread:
            self._loader_thread.quit()
            self._loader_thread.wait(2000)
        super().closeEvent(event)

def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    pal = app.palette()
    pal.setColor(QPalette.ColorRole.Highlight, QColor("#4a78c2"))
    app.setPalette(pal)
    app.setStyleSheet("QMainWindow { background: #111; } QLabel { color: #eee; }")
    win = ZeedWindow()
    win.resize(1280, 960)
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
