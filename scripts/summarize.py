"""Summarize stage results (Validation only): mean Best Validation Accuracy (%) over the
three seeds, per missing rate, and the gain over the stronger baseline (pp, Validation).

usage: python scripts/summarize.py <stage> [<stage> ...] [--sort avg|0.995|...] [--top 30]
"""
import argparse
import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results" / "stages"


def load(stage):
    parts = [OUT / f"{stage}.jsonl", *sorted(OUT.glob(f"{stage}__*.jsonl"))]
    rows = [json.loads(l) for p in parts if p.exists() for l in p.read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["stage"] = stage
    return df


def baseline_ref():
    df = load("s1_impute")
    b = df[df.variant.isin(["zero_baseline", "mean_baseline"])]
    piv = b.groupby(["variant", "rate"]).val.mean().unstack() * 100
    return piv.max(axis=0), piv


def table(df):
    g = df.groupby(["stage", "variant", "rate"]).agg(val=("val", "mean"), sd=("val", "std"),
                                                    n=("val", "count"), ep=("best_epoch", "mean"))
    piv = (g.val * 100).unstack("rate")
    piv.columns = [f"{c:g}" for c in piv.columns]
    best, _ = baseline_ref()
    for r in best.index:
        c = f"{r:g}"
        if c in piv:
            piv[f"d{c}"] = piv[c] - best[r]
    rate_cols = [c for c in piv.columns if not c.startswith("d")]
    piv["avg"] = piv[rate_cols].mean(axis=1)
    dcols = [c for c in piv.columns if c.startswith("d")]
    if len(dcols) == 4:
        piv["avg_gain"] = piv[dcols].mean(axis=1)
    piv["n"] = g.n.unstack("rate").min(axis=1)
    return piv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--sort", default="")
    ap.add_argument("--top", type=int, default=60)
    args = ap.parse_args()
    df = pd.concat([load(s) for s in args.stages])
    if "error" in df:
        err = df[df.error.notna()]
        if len(err):
            print("ERRORS:", err[["variant", "rate", "seed", "error"]].to_string())
    df = df[df.val.notna()]
    piv = table(df)
    if args.sort:
        piv = piv.sort_values(args.sort, ascending=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(piv.head(args.top).round(2).to_string())
    best, pivb = baseline_ref()
    print("\nbaselines (val %):\n", pivb.round(2).to_string())


if __name__ == "__main__":
    main()
