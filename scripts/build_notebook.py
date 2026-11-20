"""Build the Lab #10 notebook from the instructor's AILAB_w10.ipynb.

Changed cells: team members; the provided imputation cell (only custom_impute() replaced,
see nbcells.impute_cell); OPTIMIZED_CONFIGS (per-rate final settings); the Results Report;
References (two papers appended). Added: §3.1.1 method description, §4.0 Validation-only
experiment ladder, §4.2 Validation-only analysis, §5.1 final-result bar chart.
Everything else — including FINAL TEST EVALUATION — stays byte-identical (asserted).

usage: python scripts/build_notebook.py <final_configs.json> <out.ipynb> [--prefinal]
  --prefinal: stop before §5 (Validation only: baselines + Your Imputation, never Test)
"""
import copy
import json
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nbcells  # noqa: E402

CELLS = HERE / "nb_cells"
TEAM = """### Team Members

**Please write your student ID and name below.**

<h2><span style="color:blue">
[2021440014] [김명준] (팀장)<br> [2020440016] [김동윤]<br> [2022440126] [조명희]<br> [2024440057] [박소연]
</span></h2>"""
EXTRA_REFS = """4. E. Rossi, H. Kenlay, M. I. Gorinova, B. P. Chamberlain, X. Dong, M. Bronstein, [*On the Unreasonable Effectiveness of Feature Propagation in Learning on Graphs with Missing Node Features*](https://arxiv.org/abs/2111.12128), LoG 2022.
5. D. Um, J. Park, S. Park, J. Y. Choi, [*Confidence-Based Feature Imputation for Graphs with Partially Known Features*](https://arxiv.org/abs/2305.16618), ICLR 2023."""


def set_src(cell, text):
    lines = text.split("\n")
    cell["source"] = [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def new_cell(kind, text):
    c = {"cell_type": kind, "id": uuid.uuid4().hex[:8], "metadata": {}, "source": []}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    set_src(c, text.rstrip())
    return c


def read(name):
    return (CELLS / name).read_text(encoding="utf-8")


def configs_literal(configs):
    lines = ["OPTIMIZED_CONFIGS = {"]
    for rate, cfg in configs.items():
        body = ", ".join(f"{k}={v!r}" for k, v in cfg.items())
        lines.append(f"    {float(rate)!r}: dict({body}),")
    lines.append("}")
    return "\n".join(lines)


def main():
    cfg_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    prefinal = "--prefinal" in sys.argv
    nb = nbcells.load_notebook()
    cells = nb["cells"]
    orig = copy.deepcopy(cells)
    find = lambda marker: [i for i, c in enumerate(cells) if marker in nbcells.src(c)]

    (i_team,) = find("### Team Members")
    set_src(cells[i_team], TEAM)

    (i_imp,) = find(nbcells.IMPUTE_MARKER)
    set_src(cells[i_imp], nbcells.impute_cell(nbcells.src(orig[i_imp])))

    (i_cfg,) = find("OPTIMIZED_CONFIGS = {")
    configs = json.loads(cfg_path.read_text(encoding="utf-8"))
    s = nbcells.src(orig[i_cfg])
    a = s.index("OPTIMIZED_CONFIGS = {")
    b = s.index("assert set(OPTIMIZED_CONFIGS)")
    header = s[:a].replace(
        "# Each missing rate may use a different Validation-selected configuration.\n",
        "# Each missing rate may use a different Validation-selected configuration.\n"
        "# FINAL (Validation-selected, see §4.0): imputation keys are explained in §3.1.1.\n")
    set_src(cells[i_cfg], header + configs_literal(configs) + "\n" + s[b:])

    (i_rep,) = find("## 6. Results Report")
    report = HERE / "report.md"
    if report.exists():
        set_src(cells[i_rep], report.read_text(encoding="utf-8").rstrip())

    (i_ref,) = find("### References")
    set_src(cells[i_ref], nbcells.src(orig[i_ref]).rstrip() + "\n" + EXTRA_REFS)

    changed = {i_team, i_imp, i_cfg, i_rep, i_ref}
    for i, c in enumerate(orig):
        if i not in changed:
            assert cells[i]["source"] == c["source"], f"cell {i} changed"
    final_src = nbcells.src(orig[find("# FINAL TEST EVALUATION — DO NOT MODIFY")[0]])
    assert "Run ONCE after fixing all settings" in final_src

    # insertions (from the bottom up so indices stay valid)
    (i_final,) = find("# FINAL TEST EVALUATION — DO NOT MODIFY")
    cells.insert(i_final + 1, new_cell("markdown", read("final_extra.md")))
    cells.insert(i_final + 2, new_cell("code", read("final_extra.py")))
    (i_sec5,) = find("## 5. Final Test Evaluation")
    cells[i_sec5:i_sec5] = [new_cell("markdown", read("analysis.md")), new_cell("code", read("analysis.py"))]
    (i_cfg2,) = find("OPTIMIZED_CONFIGS = {")
    cells[i_cfg2:i_cfg2] = [new_cell("markdown", read("ladder.md")), new_cell("code", read("ladder.py"))]
    (i_imp2,) = find(nbcells.IMPUTE_MARKER)
    cells.insert(i_imp2 + 1, new_cell("markdown", read("method.md")))

    # the FINAL TEST cell is untouched
    (i_final2,) = find("# FINAL TEST EVALUATION — DO NOT MODIFY")
    assert cells[i_final2]["source"] == orig[i_final]["source"]

    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    if prefinal:
        (i_sec5,) = find("## 5. Final Test Evaluation")
        nb["cells"] = cells[:i_sec5]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", out_path, "cells", len(nb["cells"]), "prefinal" if prefinal else "full")


if __name__ == "__main__":
    main()
