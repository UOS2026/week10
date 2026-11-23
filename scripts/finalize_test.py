"""Restore a frozen checkpoint selection and run the original Test cell once."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import nbformat
from nbclient import NotebookClient

from run_notebook import report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--version", default="v9")
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    target = args.notebook
    version = args.version
    source = Path(f"AILAB_w10_{version}.ipynb")
    notebook = nbformat.read(source, as_version=4)
    assert notebook.metadata["w10"]["version"] == version
    assert not notebook.metadata["w10"]["test_evaluated"]
    folder = Path(notebook.metadata["w10"].get("artifact_root", "results/gcn_w10")) / version
    status = folder / "final_status.json"
    if status.exists():
        raise RuntimeError("Final evaluation already started. Inspect the saved notebook and final_status.json.")
    if target.exists():
        raise FileExistsError(f"Final destination already exists: {target}")
    if args.manifest:
        expected = json.loads(args.manifest.read_text(encoding="utf-8"))
        frozen_files = sorted(folder.glob("*.pt")) + [folder / "selected_configs.json"]
        actual = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in frozen_files}
        assert len(actual) == 37 and actual == expected, "Frozen checkpoint or configuration bytes differ"
    original = nbformat.read("AILAB_w10.ipynb", as_version=4)
    test_index = next(i for i,c in enumerate(notebook.cells)
                      if c.source.startswith("# FINAL TEST EVALUATION"))
    assert notebook.cells[test_index].source == original.cells[28].source
    assert notebook.cells[test_index].execution_count is None and not notebook.cells[test_index].outputs
    client = NotebookClient(notebook, timeout=600, kernel_name="python3")
    with client.setup_kernel():
        title = notebook.cells[0]
        # Restore only definitions and immutable protocol, preserving archived CV outputs.
        setup_starts = ("# PROVIDED SETUP", "# PROVIDED CORA DATA LOADER",
                        "# FIXED SPLITS", "# VERSION CONTEXT", "# PROVIDED ZERO",
                        "# PROVIDED GCN LAYER DESIGN", "# FIXED BASELINE SETTINGS",
                        "# TRAIN BOTH BASELINES")
        for cell in notebook.cells[:test_index]:
            if cell.cell_type != "code" or not cell.source.startswith(setup_starts):
                continue
            src = cell.source
            if src.startswith("# PROVIDED GCN LAYER DESIGN"):
                src = src.split("# Fast smoke tests",1)[0]
            elif src.startswith("# TRAIN BOTH BASELINES"):
                src = src.split("\nfor label, config in BASELINES.items():",1)[0]
            client.execute_cell(nbformat.v4.new_code_cell(src), 0)
            notebook.cells[0] = title
        frozen = '''
import json
OPTIMIZED_CONFIGS = {float(r): cfg for r,cfg in json.loads((OUTPUT_ROOT / "selected_configs.json").read_text()).items()}
checkpoint_files = [checkpoint_name(label, rate, seed)
                    for label in list(BASELINES) + ["Your Imputation"]
                    for seed, rate in CONDITIONS]
assert len(set(checkpoint_files)) == 36
for path in checkpoint_files:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    label, rate, seed = saved["label"], float(saved["missing_rate"]), int(saved["seed"])
    config = BASELINES[label] if label in BASELINES else OPTIMIZED_CONFIGS[rate]
    assert path == checkpoint_name(label, rate, seed)
    assert config == saved["config"]
    assert saved["mask_sha256"] == mask_signature(seed, rate)
    assert saved["features_sha256"] == feature_signature(get_input_features(seed, rate, config))
    make_gcn(config).load_state_dict(saved["state_dict"])
print("Preflight verified 36 configurations, masks, imputation features and model states.")
'''
        client.execute_cell(nbformat.v4.new_code_cell(frozen), 0)
        notebook.cells[0] = title
        print("All 36 checkpoint signatures verified. Starting original Test cell.", flush=True)
        with status.open("x", encoding="utf-8") as f:
            json.dump({"phase":"test_started","notebook":target.name,"version":version}, f)
        try:
            later_count = max(c.get("execution_count") or 0 for c in notebook.cells)
            client.execute_cell(notebook.cells[test_index], test_index, execution_count=later_count+1)
            notebook.metadata["w10"]["test_evaluated"] = True
            nbformat.write(notebook, target)
            export_cell = notebook.cells[test_index+1]
            assert export_cell.source.startswith("# Export already computed final results")
            client.execute_cell(export_cell, test_index+1, execution_count=later_count+2)
            report(notebook, folder, True)
            nbformat.write(notebook, target)
        except Exception:
            nbformat.write(notebook, target)
            raise
    archive_name = "final_artifacts.zip" if version == "v9" else f"{version}_final_artifacts.zip"
    archive = folder.parent / archive_name
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
        bundle.write(target, target.name)
        for p in sorted(folder.glob("*")):
            if p.is_file() and p.name not in ("runner_status.json","progress.json","final_status.json"):
                bundle.write(p, f"{version}_final/{p.name}")
    status.write_text(json.dumps({"phase":"complete","notebook":target.name,"version":version,
                                 "archive":str(archive)}),encoding="utf-8")
    print((folder / "final_score.json").read_text())


if __name__ == "__main__":
    main()
