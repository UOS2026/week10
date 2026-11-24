"""Insert the Results Report and our explanation cells into the executed final notebook -> submission notebook.

report.md is rebuilt here from report_theory.md + report_exp.md. Only markdown cells written by us
change: "## 6. Results Report" and the four explanation cells from nb_cells/*.md (3.1.1, 4.0, 4.2,
5.1). Every code cell (source and outputs, including the FINAL TEST output) and every instructor
markdown cell stays exactly as run (asserted). The kernelspec is set back to the instructor notebook's.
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

# heading prefix of the cell in the executed notebook -> new text
OWN_MARKDOWN = {
    "#### 3.1.1 ": "method.md",
    "### 4.0 ": "ladder.md",
    "### 4.2 ": "analysis.md",
    "### 5.1 ": "final_extra.md",
}


def build_report():
    parts = [(HERE / n).read_text(encoding="utf-8").strip() for n in ("report_theory.md", "report_exp.md")]
    report = "## 6. Results Report\n\n" + "\n\n".join(parts) + "\n"
    (HERE / "report.md").write_text(report, encoding="utf-8")
    return report.rstrip()


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    nb = json.loads(src.read_text(encoding="utf-8"))
    orig = copy.deepcopy(nb)
    targets = {"## 6. Results Report": build_report()}
    targets.update({h: (HERE / "nb_cells" / f).read_text(encoding="utf-8").rstrip() for h, f in OWN_MARKDOWN.items()})
    changed = set()
    for head, text in targets.items():
        idx = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown"
               and nbcells.src(c).startswith(head)]
        assert len(idx) == 1, (head, idx)
        set_src(nb["cells"][idx[0]], text)
        changed.add(idx[0])
    assert len(nb["cells"]) == len(orig["cells"])
    for i, (a, b) in enumerate(zip(nb["cells"], orig["cells"])):
        if i not in changed:
            assert a == b, f"cell {i} changed"
    instr = nbcells.load_notebook()
    nb["metadata"]["kernelspec"] = instr["metadata"]["kernelspec"]
    final_out = "".join("".join(o.get("text", "")) for c in nb["cells"] for o in c.get("outputs", []))
    assert "FINAL AVERAGE TEST ACCURACY IMPROVEMENT" in final_out
    assert not any(o.get("output_type") == "error" for c in nb["cells"] for o in c.get("outputs", []))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", out, "| replaced markdown cells:", sorted(changed))


if __name__ == "__main__":
    main()
