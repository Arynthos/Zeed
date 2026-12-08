"""
ai_sorter_dialog.py — UI dialogs for the AI Smart Sort feature.

AISortSetupDialog    — Pre-scan configuration (labels, threshold, sub-bucket N)
AISortProgressDialog — Live progress bar, pause/cancel, completion summary
"""

from __future__ import annotations

import os
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSlot
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
    QInputDialog,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
)

from ai_sorter import (
    AI_SORT_FOLDER, DEFAULT_THRESHOLD, OTHERS_LABEL, PEOPLE_LABEL,
    ClassifierWorker, models_available, undo_moves,
)

# ──────────────────────────────────────────────────────────────────────────────
# Shared style tokens
# ──────────────────────────────────────────────────────────────────────────────
_DARK_BG      = "#111111"
_CARD_BG      = "#1a1a1a"
_BORDER       = "#2a2a2a"
_TEXT         = "#eeeeee"
_MUTED        = "#888888"
_ACCENT       = "#2a7ae2"
_ACCENT_HOVER = "#1a5cbf"
_SUCCESS      = "#27ae60"
_DANGER       = "#c0392b"
_DANGER_HOVER = "#96281b"
_WARN         = "#e67e22"

_DIALOG_STYLE = f"""
    QDialog {{
        background: {_DARK_BG};
        color: {_TEXT};
    }}
    QLabel {{
        color: {_TEXT};
    }}
    QListWidget {{
        background: {_CARD_BG};
        border: 1px solid {_BORDER};
        border-radius: 6px;
        color: {_TEXT};
        font-size: 14px;
        padding: 4px;
    }}
    QListWidget::item {{
        padding: 6px 8px;
        border-radius: 4px;
    }}
    QListWidget::item:selected {{
        background: {_ACCENT};
        color: #fff;
    }}
    QListWidget::item:hover:!selected {{
        background: #222;
    }}
    QSlider::groove:horizontal {{
        height: 4px; background: #333; border-radius: 2px;
    }}
    QSlider::handle:horizontal {{
        width: 16px; height: 16px; margin: -6px 0;
        background: {_ACCENT}; border-radius: 8px;
    }}
    QSlider::sub-page:horizontal {{
        background: {_ACCENT}; border-radius: 2px;
    }}
    QCheckBox {{
        color: {_TEXT}; font-size: 13px; spacing: 8px;
    }}
    QCheckBox::indicator {{
        width: 18px; height: 18px; border-radius: 4px;
        border: 2px solid {_BORDER}; background: {_CARD_BG};
    }}
    QCheckBox::indicator:checked {{
        background: {_ACCENT}; border-color: {_ACCENT};
    }}
    QSpinBox {{
        background: {_CARD_BG}; color: {_TEXT};
        border: 1px solid {_BORDER}; border-radius: 4px;
        padding: 4px 8px; font-size: 13px;
    }}
    QProgressBar {{
        background: {_CARD_BG}; border: 1px solid {_BORDER};
        border-radius: 6px; text-align: center;
        color: {_TEXT}; font-size: 12px;
    }}
    QProgressBar::chunk {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
            stop:0 {_ACCENT}, stop:1 #4aa3f5);
        border-radius: 5px;
    }}
    QTableWidget {{
        background: {_CARD_BG}; color: {_TEXT};
        border: 1px solid {_BORDER}; border-radius: 6px;
        gridline-color: {_BORDER};
    }}
    QHeaderView::section {{
        background: #222; color: {_MUTED};
        border: none; padding: 6px 10px; font-size: 12px;
    }}
    QScrollBar:vertical {{
        background: {_CARD_BG}; width: 8px;
    }}
    QScrollBar::handle:vertical {{
        background: #444; border-radius: 4px; min-height: 20px;
    }}
"""


def _btn(text: str, color: str, hover: str, parent=None) -> QPushButton:
    b = QPushButton(text, parent)
    b.setStyleSheet(
        f"QPushButton{{background:{color};color:#fff;border:none;"
        f"border-radius:5px;padding:9px 22px;font-size:13px;font-weight:600;}}"
        f"QPushButton:hover{{background:{hover};}}"
        f"QPushButton:disabled{{background:#333;color:#666;}}"
    )
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


def _section_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(
        f"color:{_MUTED};font-size:11px;font-weight:700;"
        f"text-transform:uppercase;letter-spacing:1px;margin-top:10px;"
    )
    return lbl


def _card(layout_cls=QVBoxLayout) -> tuple[QFrame, QVBoxLayout | QHBoxLayout]:
    frame = QFrame()
    frame.setStyleSheet(
        f"QFrame{{background:{_CARD_BG};border:1px solid {_BORDER};"
        f"border-radius:8px;padding:12px;}}"
    )
    lay = layout_cls(frame)
    lay.setContentsMargins(14, 12, 14, 12)
    lay.setSpacing(8)
    return frame, lay


# ══════════════════════════════════════════════════════════════════════════════
# AISortSetupDialog
# ══════════════════════════════════════════════════════════════════════════════

_DEFAULT_LABELS = [
    "People",
    "Pets & Animals",
    "Documents & Receipts",
    "Screenshots",
    "Landscapes & Nature",
    "Food & Drinks",
    "Architecture & Buildings",
    "Events & Celebrations",
]


class AISortSetupDialog(QDialog):
    """
    Pre-scan configuration dialog for AI Smart Sort.

    Call .get_config() after exec() to retrieve the user's choices.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AI Smart Sort — Setup")
        self.setMinimumSize(560, 680)
        self.setStyleSheet(_DIALOG_STYLE)
        self._build_ui()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(12)

        # Header
        hdr = QLabel("🤖  AI Smart Sort")
        hdr.setStyleSheet("font-size:22px;font-weight:700;color:#fff;margin-bottom:4px;")
        root.addWidget(hdr)

        sub = QLabel(
            "Configure categories and thresholds. Images will be moved to "
            f"<b>{AI_SORT_FOLDER}/&lt;Label&gt;/</b> inside your chosen folder."
        )
        sub.setStyleSheet(f"color:{_MUTED};font-size:13px;")
        sub.setWordWrap(True)
        root.addWidget(sub)

        # Model status banner
        if not models_available():
            warn_frame, warn_lay = _card(QHBoxLayout)
            warn_ico = QLabel("⚠️")
            warn_ico.setStyleSheet("font-size:18px;")
            warn_txt = QLabel(
                "<b>ONNX model files not found.</b><br>"
                "Run <code>python scripts/export_clip_onnx.py</code> once to generate them."
            )
            warn_txt.setStyleSheet(f"color:{_WARN};font-size:12px;")
            warn_txt.setWordWrap(True)
            warn_lay.addWidget(warn_ico)
            warn_lay.addWidget(warn_txt, stretch=1)
            root.addWidget(warn_frame)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"color:{_BORDER};")
        root.addWidget(sep)

        # ── Labels section ────────────────────────────────────────────────────
        root.addWidget(_section_label("Target Categories"))

        label_card, label_lay = _card()
        self._label_list = QListWidget()
        self._label_list.setMaximumHeight(220)
        for lbl in _DEFAULT_LABELS:
            self._label_list.addItem(lbl)
        label_lay.addWidget(self._label_list)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        add_btn  = _btn("＋ Add",    _ACCENT,  _ACCENT_HOVER)
        edit_btn = _btn("✏ Edit",   "#444",   "#555")
        del_btn  = _btn("✕ Remove", _DANGER,  _DANGER_HOVER)
        add_btn.clicked.connect(self._add_label)
        edit_btn.clicked.connect(self._edit_label)
        del_btn.clicked.connect(self._remove_label)
        btn_row.addWidget(add_btn)
        btn_row.addWidget(edit_btn)
        btn_row.addWidget(del_btn)
        btn_row.addStretch()
        label_lay.addLayout(btn_row)
        root.addWidget(label_card)

        # ── Confidence threshold ──────────────────────────────────────────────
        root.addWidget(_section_label("Confidence Threshold"))

        thresh_card, thresh_lay = _card(QHBoxLayout)
        thresh_card.setMaximumHeight(70)
        thresh_lbl = QLabel("Low")
        thresh_lbl.setStyleSheet(f"color:{_MUTED};font-size:12px;")
        self._thresh_slider = QSlider(Qt.Orientation.Horizontal)
        self._thresh_slider.setRange(10, 90)
        self._thresh_slider.setValue(round(DEFAULT_THRESHOLD * 100))
        self._thresh_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._thresh_val_lbl = QLabel(f"{DEFAULT_THRESHOLD:.2f}")
        self._thresh_val_lbl.setStyleSheet(
            f"color:{_ACCENT};font-size:15px;font-weight:700;min-width:42px;"
        )
        thresh_hi = QLabel("High")
        thresh_hi.setStyleSheet(f"color:{_MUTED};font-size:12px;")
        self._thresh_slider.valueChanged.connect(self._on_thresh_changed)
        thresh_lay.addWidget(thresh_lbl)
        thresh_lay.addWidget(self._thresh_slider, stretch=1)
        thresh_lay.addWidget(thresh_hi)
        thresh_lay.addSpacing(12)
        thresh_lay.addWidget(self._thresh_val_lbl)
        root.addWidget(thresh_card)

        # ── Others bucket ─────────────────────────────────────────────────────
        root.addWidget(_section_label("Unclassified Images"))

        others_card, others_lay = _card()
        self._others_check = QCheckBox(
            f'Enable "{OTHERS_LABEL}" fallback bucket for low-confidence images'
        )
        self._others_check.setChecked(True)
        others_lay.addWidget(self._others_check)
        root.addWidget(others_card)

        # ── People sub-bucket ─────────────────────────────────────────────────
        root.addWidget(_section_label(f'"{PEOPLE_LABEL}" Sub-Bucket'))

        people_card, people_lay = _card(QHBoxLayout)
        people_card.setMaximumHeight(70)
        people_desc = QLabel(
            f"Move all <b>{PEOPLE_LABEL}</b> images to "
            f"<b>Rare_or_Single_Person/</b> subfolder if total count ≤"
        )
        people_desc.setStyleSheet(f"color:{_TEXT};font-size:13px;")
        people_desc.setWordWrap(False)
        self._people_spin = QSpinBox()
        self._people_spin.setRange(1, 9999)
        self._people_spin.setValue(5)
        self._people_spin.setFixedWidth(70)
        people_lay.addWidget(people_desc)
        people_lay.addWidget(self._people_spin)
        people_lay.addStretch()
        root.addWidget(people_card)

        root.addStretch()

        # ── Action buttons ────────────────────────────────────────────────────
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.Shape.HLine)
        sep2.setStyleSheet(f"color:{_BORDER};")
        root.addWidget(sep2)

        action_row = QHBoxLayout()
        action_row.setSpacing(10)
        cancel_btn = _btn("Cancel", "#333", "#444")
        cancel_btn.clicked.connect(self.reject)
        self._begin_btn = _btn("Begin AI Sort  →", _ACCENT, _ACCENT_HOVER)
        self._begin_btn.clicked.connect(self._on_begin)
        if not models_available():
            self._begin_btn.setEnabled(False)
            self._begin_btn.setToolTip("ONNX models not found. Run the export script first.")
        action_row.addStretch()
        action_row.addWidget(cancel_btn)
        action_row.addWidget(self._begin_btn)
        root.addLayout(action_row)

    # ── Label list operations ─────────────────────────────────────────────────

    def _add_label(self):
        text, ok = QInputDialog.getText(self, "Add Category", "Category name:")
        if ok and self._label_ok(text):
            self._label_list.addItem(text.strip())

    def _label_ok(self, text: str, skip_row: int = -1) -> bool:
        """Reject empty, reserved ('Others') and duplicate names."""
        text = text.strip()
        taken = {
            self._label_list.item(i).text().lower()
            for i in range(self._label_list.count()) if i != skip_row
        }
        if not text:
            return False
        if text.lower() == OTHERS_LABEL.lower() or text.lower() in taken:
            QMessageBox.warning(
                self, "Invalid Category",
                f'"{text}" is reserved or already in the list.')
            return False
        return True

    def _edit_label(self):
        item = self._label_list.currentItem()
        if not item:
            return
        text, ok = QInputDialog.getText(
            self, "Edit Category", "Category name:", text=item.text()
        )
        if ok and self._label_ok(text, self._label_list.row(item)):
            item.setText(text.strip())

    def _remove_label(self):
        row = self._label_list.currentRow()
        if row >= 0:
            self._label_list.takeItem(row)

    # ── Threshold slider ──────────────────────────────────────────────────────

    def _on_thresh_changed(self, value: int):
        self._thresh_val_lbl.setText(f"{value / 100:.2f}")

    # ── Validation & accept ───────────────────────────────────────────────────

    def _on_begin(self):
        if self._label_list.count() == 0:
            QMessageBox.warning(self, "No Categories",
                                "Please add at least one category label.")
            return
        self.accept()

    # ── Config accessor ───────────────────────────────────────────────────────

    def get_config(self) -> dict:
        """Return the configuration dict to pass to ClassifierWorker."""
        labels = [
            self._label_list.item(i).text()
            for i in range(self._label_list.count())
        ]
        return {
            "labels":         labels,
            "threshold":      self._thresh_slider.value() / 100.0,
            "enable_others":  self._others_check.isChecked(),
            "people_n":       self._people_spin.value(),
        }


# ══════════════════════════════════════════════════════════════════════════════
# AISortProgressDialog
# ══════════════════════════════════════════════════════════════════════════════

class AISortProgressDialog(QDialog):
    """
    Live progress dialog for the AI Smart Sort batch job.

    Pass a fully-populated config dict (from AISortSetupDialog.get_config()
    merged with source_folder + image_paths) to the constructor.
    """

    def __init__(self, config: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AI Smart Sort — Running")
        self.setMinimumSize(580, 460)
        self.setStyleSheet(_DIALOG_STYLE)
        self.setWindowFlags(
            self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint
        )

        self._config   = config
        self._total    = len(config.get("image_paths", []))
        self._done     = 0
        self._summary  = {}
        self._worker   = None
        self._thread   = None
        self._is_paused = False
        self._cancelled = False

        self._build_ui()
        self._start_worker()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        hdr = QLabel("🤖  AI Smart Sort — Processing")
        hdr.setStyleSheet("font-size:18px;font-weight:700;color:#fff;")
        root.addWidget(hdr)

        # Progress bar
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, self._total)
        self._progress_bar.setValue(0)
        self._progress_bar.setFixedHeight(22)
        root.addWidget(self._progress_bar)

        # Counter label
        self._counter_lbl = QLabel(f"0 / {self._total}")
        self._counter_lbl.setStyleSheet(f"color:{_MUTED};font-size:12px;")
        root.addWidget(self._counter_lbl)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"color:{_BORDER};")
        root.addWidget(sep)

        # Current image info
        info_card, info_lay = _card()
        fi_row = QHBoxLayout()
        fi_lbl = QLabel("File:")
        fi_lbl.setStyleSheet(f"color:{_MUTED};font-size:12px;min-width:50px;")
        self._file_lbl = QLabel("—")
        self._file_lbl.setStyleSheet(f"color:{_TEXT};font-size:12px;")
        self._file_lbl.setWordWrap(True)
        fi_row.addWidget(fi_lbl)
        fi_row.addWidget(self._file_lbl, stretch=1)
        info_lay.addLayout(fi_row)

        lbl_row = QHBoxLayout()
        lbl_head = QLabel("Label:")
        lbl_head.setStyleSheet(f"color:{_MUTED};font-size:12px;min-width:50px;")
        self._label_badge = QLabel("—")
        self._label_badge.setStyleSheet(
            f"color:#fff;background:{_ACCENT};border-radius:4px;"
            f"padding:2px 10px;font-size:12px;font-weight:600;"
        )
        lbl_row.addWidget(lbl_head)
        lbl_row.addWidget(self._label_badge)
        lbl_row.addStretch()
        info_lay.addLayout(lbl_row)
        root.addWidget(info_card)

        # Log area (recent N predictions)
        root.addWidget(_section_label("Recent Classifications"))
        self._log_list = QListWidget()
        self._log_list.setMaximumHeight(140)
        self._log_list.setStyleSheet(
            f"QListWidget{{background:{_CARD_BG};border:1px solid {_BORDER};"
            f"border-radius:6px;color:{_TEXT};font-size:12px;}}"
            f"QListWidget::item{{padding:3px 8px;}}"
        )
        root.addWidget(self._log_list)

        root.addStretch()

        # Status / error label
        self._status_lbl = QLabel("Initialising model…")
        self._status_lbl.setStyleSheet(f"color:{_MUTED};font-size:12px;")
        self._status_lbl.setWordWrap(True)
        root.addWidget(self._status_lbl)

        # Control buttons
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(10)
        self._pause_btn = _btn("⏸  Pause", "#444", "#555")
        self._pause_btn.clicked.connect(self._toggle_pause)
        self._cancel_btn = _btn("✕  Cancel", _DANGER, _DANGER_HOVER)
        self._cancel_btn.clicked.connect(self._on_cancel)
        ctrl_row.addStretch()
        ctrl_row.addWidget(self._pause_btn)
        ctrl_row.addWidget(self._cancel_btn)
        root.addLayout(ctrl_row)

    # ── Worker lifecycle ──────────────────────────────────────────────────────

    def _start_worker(self):
        self._worker = ClassifierWorker(self._config)
        self._thread = QThread()
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.paused.connect(lambda: self._status_lbl.setText("Paused."))

        self._thread.start()

    # ── Slots ─────────────────────────────────────────────────────────────────

    @pyqtSlot(int, int, str, str)
    def _on_progress(self, done: int, total: int, path: str, label: str):
        self._done = done
        self._progress_bar.setValue(done)
        self._counter_lbl.setText(f"{done} / {total}")
        self._file_lbl.setText(os.path.basename(path))

        # Update label badge colour
        if label.lower().startswith("error"):
            badge_color = _DANGER
        elif label == OTHERS_LABEL or label.startswith("Skipped"):
            badge_color = "#555"
        else:
            badge_color = _SUCCESS
        self._label_badge.setText(label)
        self._label_badge.setStyleSheet(
            f"color:#fff;background:{badge_color};border-radius:4px;"
            f"padding:2px 10px;font-size:12px;font-weight:600;"
        )

        # Append to log
        log_text = f"{os.path.basename(path)}  →  {label}"
        self._log_list.insertItem(0, log_text)
        if self._log_list.count() > 50:
            self._log_list.takeItem(self._log_list.count() - 1)

        self._status_lbl.setText(f"Processing… ({done}/{total})")

    @pyqtSlot(dict)
    def _on_finished(self, summary: dict):
        self._summary = summary
        self._thread.quit()
        self._thread.wait()
        if not self._cancelled:
            self._show_summary(summary)

    @pyqtSlot(str)
    def _on_error(self, message: str):
        self._status_lbl.setText(f"⚠ {message}")
        self._status_lbl.setStyleSheet(f"color:{_WARN};font-size:12px;")

    # ── Controls ──────────────────────────────────────────────────────────────

    def _toggle_pause(self):
        if not self._worker:
            return
        if self._is_paused:
            self._worker.resume()
            self._pause_btn.setText("⏸  Pause")
            self._is_paused = False
            self._status_lbl.setText("Resumed.")
        else:
            self._worker.pause()
            self._pause_btn.setText("▶  Resume")
            self._is_paused = True
            self._status_lbl.setText("Pausing after current image…")

    def _stop_worker(self):
        """Cancel and join the worker; it stops after at most one image."""
        self._cancelled = True
        if self._worker and self._thread and self._thread.isRunning():
            self._worker.cancel()
            self._thread.quit()
            self._thread.wait()

    def _on_cancel(self):
        reply = QMessageBox.question(
            self, "Cancel AI Sort",
            "Cancel the sort job?\n\nImages already moved will remain in their destination folders.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.reject()

    def reject(self):
        self._stop_worker()
        super().reject()

    def closeEvent(self, event):
        """Gracefully stop the worker if the dialog is closed."""
        self._stop_worker()
        super().closeEvent(event)

    def _undo(self):
        n = undo_moves(self._worker.moves)
        self._worker.moves.clear()
        self._undo_btn.setEnabled(False)
        self._status_lbl.setText(f"Undone: {n} images moved back.")
        self._status_lbl.setStyleSheet(f"color:{_WARN};font-size:13px;font-weight:600;")

    # ── Summary screen ────────────────────────────────────────────────────────

    def _show_summary(self, summary: dict):
        """Replace progress UI with a completion summary."""
        self.setWindowTitle("AI Smart Sort — Complete")

        # Clear and rebuild layout
        # We rebuild by hiding progress widgets and appending summary
        self._pause_btn.hide()
        self._cancel_btn.hide()
        self._status_lbl.setText(
            f"✓ Done! {sum(summary.values())} images sorted into "
            f"{len(summary)} categories."
        )
        self._status_lbl.setStyleSheet(f"color:{_SUCCESS};font-size:13px;font-weight:600;")

        # Build summary table
        table = QTableWidget(len(summary), 2)
        table.setHorizontalHeaderLabels(["Category", "Images Moved"])
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        table.setStyleSheet(
            f"QTableWidget{{background:{_CARD_BG};color:{_TEXT};"
            f"border:1px solid {_BORDER};border-radius:6px;gridline-color:{_BORDER};}}"
            f"QHeaderView::section{{background:#222;color:{_MUTED};"
            f"border:none;padding:6px 10px;font-size:12px;}}"
        )

        for row, (label, count) in enumerate(sorted(summary.items(), key=lambda x: -x[1])):
            table.setItem(row, 0, QTableWidgetItem(label))
            cnt_item = QTableWidgetItem(str(count))
            cnt_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            table.setItem(row, 1, cnt_item)

        # Insert table above the status label
        layout = self.layout()
        layout.insertWidget(layout.count() - 2, table)

        # Replace controls row with a single Close button
        row = QHBoxLayout()
        row.addStretch()
        self._undo_btn = _btn("↶  Undo Sort", "#444", "#555")
        self._undo_btn.setEnabled(bool(self._worker.moves))
        self._undo_btn.clicked.connect(self._undo)
        close_btn = _btn("Close", _ACCENT, _ACCENT_HOVER)
        close_btn.clicked.connect(self.accept)
        row.addWidget(self._undo_btn)
        row.addWidget(close_btn)
        layout.addLayout(row)
