"""Insert the Results Report into the executed final notebook -> submission notebook.

Only the "## 6. Results Report" markdown cell changes (asserted); all executed code cells,
outputs and the FINAL TEST output stay exactly as run. The kernelspec is set back to the
instructor notebook's.
usage: python scripts/finalize.py final/AILAB_w10_final_executed.ipynb submission/AILAB_w10_2021440014_김명준.ipynb
"""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nbcells  # noqa: E402
from build_notebook import set_src  # noqa: E402


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    nb = json.loads(src.read_text(encoding="utf-8"))
    orig = copy.deepcopy(nb)
    report = (HERE / "report.md").read_text(encoding="utf-8").rstrip()
    idx = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown"
           and nbcells.src(c).startswith("## 6. Results Report")]
    assert len(idx) == 1
    set_src(nb["cells"][idx[0]], report)
    for i, (a, b) in enumerate(zip(nb["cells"], orig["cells"])):
        if i != idx[0]:
            assert a == b, f"cell {i} changed"
    instr = nbcells.load_notebook()
    nb["metadata"]["kernelspec"] = instr["metadata"]["kernelspec"]
    final_out = "".join("".join(o.get("text", "")) for c in nb["cells"] for o in c.get("outputs", []))
    assert "FINAL AVERAGE TEST ACCURACY IMPROVEMENT" in final_out
    assert not any(o.get("output_type") == "error" for c in nb["cells"] for o in c.get("outputs", []))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
