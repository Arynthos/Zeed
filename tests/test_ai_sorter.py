import sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ai_sorter import folder_name, _safe_dest, undo_moves  # noqa: E402

assert folder_name('a/b?c:') == "a_b_c_"
assert folder_name("...") == "_"
assert folder_name("Pets & Animals") == "Pets & Animals"

with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    (d / "x.jpg").write_text("1")
    assert _safe_dest(d, "x.jpg").name == "x_1.jpg"

    src, dest = d / "a.jpg", d / "Out" / "a.jpg"
    dest.parent.mkdir()
    dest.write_text("1")
    assert undo_moves([[str(src), str(dest)]]) == 1
    assert src.exists() and not dest.exists()

print("ok")
