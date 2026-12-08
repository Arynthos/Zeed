"""
ai_sorter.py — Zero-shot image classification via CLIP ONNX + file sorting worker.

Dependencies (runtime):  onnxruntime, numpy, Pillow
Dependencies (export):   open-clip-torch (one-time, see scripts/export_clip_onnx.py)

Public API
----------
ClassifierWorker  — QObject designed to run inside a QThread
    Signals:
        progress(images_done: int, total: int, current_path: str, predicted_label: str)
        finished(summary: dict)   # {"label": count, ...}
        error(message: str)
        paused()
    Slots / methods (call from main thread):
        start_sort(config: dict)  — called once to hand off config, then move to thread
        pause()                   — freezes after current image
        resume()                  — unfreezes
        cancel()                  — abort, no further moves
"""

from __future__ import annotations

import os
import re
import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
import sys
def resource_path(relative_path: str) -> Path:
    try:
        base_path = Path(sys._MEIPASS)
    except AttributeError:
        base_path = Path(__file__).resolve().parent
    return base_path / relative_path

MODELS_DIR   = resource_path("models/clip")
VISUAL_ONNX  = MODELS_DIR / "visual.onnx"
TEXT_ONNX    = MODELS_DIR / "text.onnx"

AI_SORT_FOLDER   = "AI_Sorted"
OTHERS_LABEL     = "Others"
PEOPLE_LABEL     = "People"
RARE_SUBFOLDER   = "Rare_or_Single_Person"
IMAGE_EXT        = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}
# CLIP image-text cosine similarity typically lands around 0.20-0.35.
DEFAULT_THRESHOLD = 0.22


def folder_name(label: str) -> str:
    """Make a label safe as a Windows folder name."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", label).strip(" .")
    return name or "_"

# ──────────────────────────────────────────────────────────────────────────────
# Simple CLIP BPE Tokeniser (pure-Python, no external deps)
# Based on the original OpenAI CLIP tokeniser — reproduced under MIT licence.
# ──────────────────────────────────────────────────────────────────────────────

import gzip
import html
import unicodedata

# The minimal BPE vocab is bundled inside open_clip; we replicate the essential
# logic here so we never need open_clip at runtime.

def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _get_pairs(word):
    pairs = set()
    prev = word[0]
    for ch in word[1:]:
        pairs.add((prev, ch))
        prev = ch
    return pairs


class _SimpleTokenizer:
    """Minimal CLIP BPE tokeniser; vocab loaded from the bundled gzip file
    shipped with open_clip (copied to models/clip/bpe_simple_vocab_16e6.txt.gz)."""

    SOT = 49406  # <|startoftext|>
    EOT = 49407  # <|endoftext|>
    CTX = 77

    def __init__(self, vocab_path: Path | None = None):
        # Try to load from bundled open_clip data first, then our models dir
        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}

        # Locate bpe vocab file
        bpe_path = vocab_path or (MODELS_DIR / "bpe_simple_vocab_16e6.txt.gz")
        if not bpe_path.exists():
            # Try open_clip's own bundled file
            try:
                import importlib.resources as _ir
                import open_clip
                pkg_dir = Path(open_clip.__file__).parent
                bpe_path = pkg_dir / "bpe_simple_vocab_16e6.txt.gz"
            except Exception:
                pass

        if not bpe_path.exists():
            raise FileNotFoundError(
                f"BPE vocab not found at {bpe_path}.\n"
                "Run: python scripts/export_clip_onnx.py  (requires open-clip-torch)"
            )

        with gzip.open(str(bpe_path)) as f:
            merges = f.read().decode("utf-8").split("\n")
        merges = merges[1 : 49152 - 256 - 2 + 1]
        merges = [tuple(m.split()) for m in merges]

        vocab = list(self.byte_encoder.values())
        vocab += [v + "</w>" for v in vocab]
        for merge in merges:
            vocab.append("".join(merge))
        vocab += ["<|startoftext|>", "<|endoftext|>"]

        self.encoder = {v: i for i, v in enumerate(vocab)}
        self.decoder = {i: v for v, i in self.encoder.items()}
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        self.cache = {"<|startoftext|>": "<|startoftext|>", "<|endoftext|>": "<|endoftext|>"}
        # Standard Python re pattern (no PCRE \p{} classes)
        self.pat = re.compile(
            r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|"""
            r"""[^\W\d_]+|\d|(?:[^\s\w]|_)+""",
            re.IGNORECASE,
        )

    def _bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = _get_pairs(word)
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word, i = [], 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)
        word_str = " ".join(word)
        self.cache[token] = word_str
        return word_str

    def encode(self, text: str) -> list[int]:
        # Basic Unicode normalisation (NFC) — no ftfy dependency needed
        text = unicodedata.normalize("NFC", text)
        text = re.sub(r"\s+", " ", text).strip().lower()
        tokens: list[int] = [self.SOT]
        # Simple word tokenisation compatible with standard Python re
        for token in self.pat.findall(text):
            token = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            tokens.extend(self.encoder[bpe] for bpe in self._bpe(token).split(" "))
        tokens.append(self.EOT)
        # Pad / truncate to CTX
        if len(tokens) > self.CTX:
            tokens = tokens[: self.CTX - 1] + [self.EOT]
        else:
            tokens += [0] * (self.CTX - len(tokens))
        return tokens


# ──────────────────────────────────────────────────────────────────────────────
# ONNX session cache (loaded once per process)
# ──────────────────────────────────────────────────────────────────────────────
_visual_sess = None
_text_sess   = None
_tokenizer: _SimpleTokenizer | None = None
_sess_lock = threading.Lock()


def _ensure_sessions():
    """Load ONNX sessions lazily; thread-safe."""
    global _visual_sess, _text_sess, _tokenizer
    with _sess_lock:
        if _visual_sess is not None:
            return
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 2
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _visual_sess = ort.InferenceSession(str(VISUAL_ONNX), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        _text_sess   = ort.InferenceSession(str(TEXT_ONNX),   sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        _tokenizer   = _SimpleTokenizer()


def models_available() -> bool:
    """Return True if ONNX model files are present on disk."""
    return VISUAL_ONNX.exists() and TEXT_ONNX.exists()


# ──────────────────────────────────────────────────────────────────────────────
# Image pre-processing (matches CLIP ViT-B/32 training)
# ──────────────────────────────────────────────────────────────────────────────
_CLIP_MEAN = np.array([0.48145466, 0.4578275,  0.40821073], dtype=np.float32)
_CLIP_STD  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def _preprocess_image(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    # Resize shortest edge to 224 first, then centre-crop to 224×224
    w, h = img.size
    scale = 224 / min(w, h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    img = img.resize((new_w, new_h), Image.BICUBIC)
    left = (new_w - 224) // 2
    top  = (new_h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - _CLIP_MEAN) / _CLIP_STD
    return arr.transpose(2, 0, 1)[np.newaxis]   # (1, 3, 224, 224)


# ──────────────────────────────────────────────────────────────────────────────
# Core inference
# ──────────────────────────────────────────────────────────────────────────────

def get_text_features(labels: list[str]) -> np.ndarray:
    """Encode a list of label strings → normalised feature matrix (L, D)."""
    _ensure_sessions()
    features = []
    for label in labels:
        prompt = f"a photo of {label}"
        tokens = np.array([_tokenizer.encode(prompt)], dtype=np.int32)
        feat = _text_sess.run(None, {"tokens": tokens})[0]   # (1, D)
        features.append(feat[0])
    mat = np.stack(features)                                 # (L, D)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-8)


def classify_image(
    image_path: str,
    labels: list[str],
    text_features: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
    others_label: str = OTHERS_LABEL,
) -> tuple[str, float]:
    """
    Classify a single image against `labels`.

    Returns
    -------
    (predicted_label, confidence_score)
    If the maximum cosine similarity < threshold, returns (others_label, max_score).
    """
    _ensure_sessions()
    img = _preprocess_image(image_path)
    img_feat = _visual_sess.run(None, {"image": img})[0][0]   # (D,)
    img_feat = img_feat / max(np.linalg.norm(img_feat), 1e-8)

    sims = text_features @ img_feat                            # (L,)
    idx  = int(np.argmax(sims))
    score = float(sims[idx])

    if score < threshold:
        return others_label, score
    return labels[idx], score


# ──────────────────────────────────────────────────────────────────────────────
# Safe file move (collision-safe)
# ──────────────────────────────────────────────────────────────────────────────

def _safe_dest(dest_dir: Path, filename: str) -> Path:
    """Return a collision-free destination path, appending _1, _2… as needed."""
    dest = dest_dir / filename
    if not dest.exists():
        return dest
    stem, suffix = Path(filename).stem, Path(filename).suffix
    counter = 1
    while True:
        candidate = dest_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


# ──────────────────────────────────────────────────────────────────────────────
# ClassifierWorker
# ──────────────────────────────────────────────────────────────────────────────

class ClassifierWorker(QObject):
    """
    Background worker: classifies images and moves them to sorted subfolders.

    Config dict keys
    ----------------
    source_folder   : str                  — folder containing images
    image_paths     : list[str]            — ordered list of absolute image paths
    labels          : list[str]            — category labels (e.g. ["People", "Pets"])
    threshold       : float                — cosine similarity cutoff (default 0.22)
    enable_others   : bool                 — if False, below-threshold images are skipped
    people_n        : int                  — sub-bucket threshold (default 5)
    output_folder   : str | None           — override output root (default: AI_Sorted)
    """

    # ── Signals ───────────────────────────────────────────────────────────────
    progress = pyqtSignal(int, int, str, str)   # done, total, path, label
    finished = pyqtSignal(dict)                 # label → count summary
    error    = pyqtSignal(str)
    paused   = pyqtSignal()

    def __init__(self, config: dict, parent: QObject | None = None):
        super().__init__(parent)
        self._config      = config
        self._pause_event = threading.Event()
        self._pause_event.set()          # initially running (not paused)
        self._cancelled   = False
        self._paused_flag = False
        self.moves: list[list[str]] = []   # [src, dest] pairs, for undo

    # ── Public control methods (called from main thread) ──────────────────────

    def pause(self) -> None:
        self._paused_flag = True
        self._pause_event.clear()

    def resume(self) -> None:
        self._paused_flag = False
        self._pause_event.set()

    def cancel(self) -> None:
        self._cancelled = True
        self._pause_event.set()   # unblock if paused

    # ── Main run slot ─────────────────────────────────────────────────────────

    @pyqtSlot()
    def run(self) -> None:
        cfg            = self._config
        image_paths    = cfg["image_paths"]
        labels         = cfg["labels"]
        threshold      = cfg.get("threshold", DEFAULT_THRESHOLD)
        enable_others  = cfg.get("enable_others", True)
        people_n       = cfg.get("people_n", 5)
        source_folder  = cfg["source_folder"]

        out_root = Path(cfg.get("output_folder") or
                        os.path.join(source_folder, AI_SORT_FOLDER))
        out_root.mkdir(parents=True, exist_ok=True)

        total   = len(image_paths)
        summary: dict[str, int] = {}

        # Pre-encode label text features once
        try:
            text_features = get_text_features(labels)
        except Exception as exc:
            self.error.emit(f"Model loading failed: {exc}")
            self.finished.emit(summary)
            return

        # ── Main batch loop ────────────────────────────────────────────────
        for idx, img_path in enumerate(image_paths):
            # Pause point
            if self._paused_flag:
                self.paused.emit()
            self._pause_event.wait()

            if self._cancelled:
                break

            try:
                label, score = classify_image(
                    img_path, labels, text_features, threshold
                )
            except Exception as exc:
                self.error.emit(f"Classify error [{os.path.basename(img_path)}]: {exc}")
                self.progress.emit(idx + 1, total, img_path, "Error")
                continue

            # Skip if others disabled and this image would go to Others
            if label == OTHERS_LABEL and not enable_others:
                self.progress.emit(idx + 1, total, img_path, f"Skipped ({score:.2f})")
                continue

            # Move file
            try:
                dest_dir = out_root / folder_name(label)
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = _safe_dest(dest_dir, os.path.basename(img_path))
                shutil.move(img_path, dest)
                self.moves.append([img_path, str(dest)])
                summary[label] = summary.get(label, 0) + 1
            except Exception as exc:
                self.error.emit(f"Move error [{os.path.basename(img_path)}]: {exc}")

            self.progress.emit(idx + 1, total, img_path, label)

        # ── People sub-bucket post-processing ─────────────────────────────
        if not self._cancelled:
            people_dir = out_root / folder_name(PEOPLE_LABEL)
            # Only count files moved in this run, not leftovers from earlier runs.
            mine = [m for m in self.moves if Path(m[1]).parent == people_dir]
            if 0 < len(mine) <= people_n:
                rare_dir = people_dir / RARE_SUBFOLDER
                try:
                    rare_dir.mkdir(exist_ok=True)
                    for m in mine:
                        new = _safe_dest(rare_dir, Path(m[1]).name)
                        shutil.move(m[1], new)
                        m[1] = str(new)
                except Exception as exc:
                    self.error.emit(f"Sub-bucket error: {exc}")

        self.finished.emit(summary)


def undo_moves(moves: list[list[str]]) -> int:
    """Move files back to their original paths (newest first); returns count restored."""
    restored = 0
    for src, dest in reversed(moves):
        try:
            if os.path.exists(dest) and not os.path.exists(src):
                shutil.move(dest, src)
                restored += 1
                for d in (Path(dest).parent, Path(dest).parent.parent):
                    if d.name in (AI_SORT_FOLDER,):
                        break
                    try:
                        d.rmdir()   # only succeeds when empty
                    except OSError:
                        pass
        except Exception:
            pass
    return restored
