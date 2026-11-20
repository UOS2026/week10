"""Shared helpers: read the instructor notebook and splice in the custom imputer."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "AILAB_w10.ipynb"
SRC_MD5 = "a3155e336b797f1061b3b8334c36e31d"
IMPUTE_CODE = Path(__file__).resolve().parent / "impute_code.py"

IMPUTE_MARKER = "# PROVIDED ZERO / MEAN IMPUTATION; EDIT custom_impute() ONLY"
STARTER_START = "@torch.no_grad()\ndef custom_impute("
STARTER_END = "FEATURE_CACHE = {}"


def load_notebook():
    raw = SRC.read_bytes()
    assert hashlib.md5(raw).hexdigest() == SRC_MD5, "instructor notebook changed"
    return json.loads(raw.decode("utf-8"))


def src(cell):
    return "".join(cell["source"])


def code_cells(nb):
    return [src(c) for c in nb["cells"] if c["cell_type"] == "code"]


def find_cell(cells, marker):
    hits = [c for c in cells if marker in c]
    assert len(hits) == 1, marker
    return hits[0]


def impute_cell(original, code=None):
    """Replace only the starter custom_impute() of the provided imputation cell."""
    code = IMPUTE_CODE.read_text(encoding="utf-8").rstrip() if code is None else code.rstrip()
    a = original.index(STARTER_START)
    b = original.index(STARTER_END)
    return original[:a] + code + "\n\n" + original[b:]
