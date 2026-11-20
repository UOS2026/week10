"""Week-10 lab core: exec the official notebook's protocol cells verbatim.

Setup, Cora/LCC loader, fixed splits + nested masks, the imputation cell (with only
custom_impute() replaced by scripts/impute_code.py, exactly as in the submitted
notebook), the provided GCN + fit_one_gcn, and the fixed baseline settings.
Sweeps call the notebook's own get_input_features() and fit_one_gcn(), so they use
the same features, initialisation, training loop and Validation-based checkpoint
selection as the final notebook. Test labels are never read here.
"""
import contextlib
import io
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nbcells  # noqa: E402

MARKERS = [
    "# PROVIDED SETUP AND REPRODUCIBILITY",
    "# PROVIDED CORA DATA LOADER",
    "# FIXED SPLITS AND MISSINGNESS",
    nbcells.IMPUTE_MARKER,
    "# PROVIDED GCN LAYER DESIGN AND TRAINING HELPERS",
    "# FIXED BASELINE SETTINGS",
]


def _load():
    import matplotlib
    matplotlib.use("Agg")
    os.chdir(nbcells.ROOT)  # notebook uses relative dataset/ and results/ paths
    cells = nbcells.code_cells(nbcells.load_notebook())
    ns = {"__name__": "w10_protocol"}
    with contextlib.redirect_stdout(io.StringIO()) as out:
        for marker in MARKERS:
            code = nbcells.find_cell(cells, marker)
            if marker == nbcells.IMPUTE_MARKER:
                code = nbcells.impute_cell(code)
            exec(compile(code, f"<notebook:{marker}>", "exec"), ns)
    ns["_load_log"] = out.getvalue()
    return ns


P = _load()
torch = P["torch"]
SEEDS = P["SEEDS"]
MISSING_RATES = P["MISSING_RATES"]
BASELINE_GCN = P["BASELINE_GCN"]
DEVICE = P["DEVICE"]


def fit(cfg, seed, rate):
    """One condition: impute -> fit_one_gcn (Validation-selected checkpoint). Validation only."""
    t0 = time.time()
    x = P["get_input_features"](seed, rate, cfg)
    t1 = time.time()
    _, best_epoch, best_val, history = P["fit_one_gcn"](x, seed, cfg)
    return dict(val=best_val, best_epoch=best_epoch, epochs_run=len(history),
                val_loss=min(h["val_loss"] for h in history),
                impute_s=round(t1 - t0, 3), fit_s=round(time.time() - t1, 3))


if __name__ == "__main__":
    print(P["_load_log"])
    for method in ("zero", "mean"):
        r = fit({"method": method, **BASELINE_GCN}, 42, 0.5)
        print(method, r)
    r = fit({"method": "custom", **BASELINE_GCN, "impute": "fp"}, 42, 0.5)
    print("fp", r)
