"""Run every (variant, missing rate, seed) of a stage — Validation only — in a process pool.

usage: python scripts/run_stage.py <stage> [--workers 8] [--only v1,v2] [--rates 0.9,0.995]
Results: results/stages/<stage>.jsonl (one line per fit). Resumable: finished fits are skipped.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stages import STAGES, variant_config  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "stages"
_lab = None


def _init():
    global _lab
    import lab
    _lab = lab


def _run(task):
    stage, name, rate, seed, cfg = task
    try:
        res = _lab.fit(cfg, seed, rate)
    except Exception as e:  # keep the stage going; record the failure
        res = dict(val=float("nan"), error=f"{type(e).__name__}: {e}")
    return dict(stage=stage, variant=name, rate=rate, seed=seed, **res, cfg=cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--rates", default="")
    args = ap.parse_args()
    spec = STAGES[args.stage]
    only = set(filter(None, args.only.split(",")))
    rates_filter = [float(r) for r in args.rates.split(",") if r]
    OUT.mkdir(parents=True, exist_ok=True)
    # one file per job (parallel jobs of a stage never share a file); all parts count as done
    path = OUT / f"{args.stage}__{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    done = set()
    for part in [OUT / f"{args.stage}.jsonl", *OUT.glob(f"{args.stage}__*.jsonl")]:
        if part.exists():
            for line in part.read_text().splitlines():
                r = json.loads(line)
                if "error" not in r:
                    done.add((r["variant"], r["rate"], r["seed"]))
    tasks = []
    for name, overrides, rates in spec["variants"]:
        if only and name not in only:
            continue
        for rate in rates:
            if rates_filter and rate not in rates_filter:
                continue
            cfg = variant_config(spec["base"], overrides, rate)
            for seed in (42, 43, 44):
                if (name, rate, seed) not in done:
                    tasks.append((args.stage, name, rate, seed, cfg))
    print(f"{args.stage}: {len(tasks)} fits ({len(done)} already done)", flush=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init) as pool, open(path, "a") as f:
        for i, r in enumerate(pool.imap_unordered(_run, tasks), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
            if "error" in r:
                print("  ERROR", r["variant"], r["rate"], r["seed"], r["error"], flush=True)


if __name__ == "__main__":
    main()
