"""
One-time CLIP ONNX export script.

Usage:
    pip install open-clip-torch
    python scripts/export_clip_onnx.py

Outputs:
    models/clip/visual.onnx  — image encoder (input: float32 [1,3,224,224])
    models/clip/text.onnx    — text encoder  (input: int32  [1,77])

After running this once, the main application only needs `onnxruntime` at runtime.
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "models" / "clip"

def export():
    try:
        import open_clip
        import torch
    except ImportError:
        print("ERROR: open_clip_torch is required for export.\n"
              "Install it with: pip install open-clip-torch", file=sys.stderr)
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading CLIP ViT-B/32 weights from HuggingFace (one-time download ~350 MB)…")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="openai"
    )
    model.eval()

    # ── Image encoder ────────────────────────────────────────────────────────
    visual_path = OUTPUT_DIR / "visual.onnx"
    dummy_image = torch.zeros(1, 3, 224, 224, dtype=torch.float32)

    class VisualWrapper(torch.nn.Module):
        def forward(self, x):
            feats = model.encode_image(x)
            # Normalise to unit sphere (cosine similarity friendly)
            return feats / feats.norm(dim=-1, keepdim=True)

    print(f"Exporting image encoder → {visual_path}")
    torch.onnx.export(
        VisualWrapper(),
        dummy_image,
        str(visual_path),
        input_names=["image"],
        output_names=["image_features"],
        dynamic_axes={"image": {0: "batch"}, "image_features": {0: "batch"}},
        opset_version=17,
    )

    # ── Text encoder ─────────────────────────────────────────────────────────
    text_path = OUTPUT_DIR / "text.onnx"
    dummy_tokens = torch.zeros(1, 77, dtype=torch.int32)

    class TextWrapper(torch.nn.Module):
        def forward(self, tokens):
            feats = model.encode_text(tokens.long())
            return feats / feats.norm(dim=-1, keepdim=True)

    print(f"Exporting text encoder → {text_path}")
    torch.onnx.export(
        TextWrapper(),
        dummy_tokens,
        str(text_path),
        input_names=["tokens"],
        output_names=["text_features"],
        dynamic_axes={"tokens": {0: "batch"}, "text_features": {0: "batch"}},
        opset_version=17,
    )

    # ── Ship the BPE vocab file that ai_sorter.py reads at runtime ───────────
    import shutil, open_clip
    vocab_path = OUTPUT_DIR / "bpe_simple_vocab_16e6.txt.gz"
    shutil.copy(Path(open_clip.__file__).parent / "bpe_simple_vocab_16e6.txt.gz", vocab_path)

    print("\n✓ Export complete!")
    print(f"  {visual_path} (+ .data weights)")
    print(f"  {text_path}   (+ .data weights)")
    print(f"  {vocab_path}  ({vocab_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    export()
