"""Build results/ladder/*.csv (Validation only) and pick the final per-rate configs.

usage: python scripts/make_ladder.py [--write-final final/configs_final.json]
- ladder_all_variants.csv: every (stage, variant, missing rate): mean/sd Best Validation Accuracy over
  seeds 42/43/44, mean best epoch, device, config.
- ladder_steps.csv: best Validation Accuracy so far after each stage, per missing rate, and the gain
  over the stronger CPU baseline (Validation).
Final configs = argmax of the 3-seed mean Validation Accuracy per missing rate over the CPU stages
(deterministic; the notebook is run on the same CPU setup, so it reproduces these numbers).
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAGES_DIR = ROOT / "results" / "stages"
OUT = ROOT / "results" / "ladder"
RATES = [0.10, 0.50, 0.90, 0.995]
GPU_STAGES = {"s1_impute", "s1b_impute", "s2_train"}
NO_STRUCT = lambda cfg: cfg.get("struct", "none") == "none"
STEPS = [  # (label, device, stages added at this step, filter on the config)
    ("1 FP / PCFI imputation (baseline training)", "GPU", ["s1_impute", "s1b_impute"], NO_STRUCT),
    ("2 + spectral encoding in unused columns", "GPU", ["s1_impute", "s1b_impute"], None),
    ("3 + training grid: layers, wd, dropout, lr", "GPU", ["s2_train"], None),
    ("4 encoding x training; strong reg. (10/50%)", "CPU", ["s3_struct", "s3_lowrate"], None),
    ("5 wider reg.; encoding dims 16-48", "CPU", ["s4_struct", "s4_lowrate"], None),
    ("6 depth 5-6 (99.5%); wd/dropout (90%)", "CPU", ["s5_high"], None),
]
IMPUTE_KEYS = ["impute", "prop_norm", "self_loops", "prop_steps", "alpha", "beta", "init", "scale",
               "struct", "struct_dim", "struct_gamma", "struct_cols"]


def load_all():
    rows = []
    for p in sorted(STAGES_DIR.glob("*.jsonl")):
        stage = p.stem.split("__")[0]
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" in r and r["error"]:
                    continue
                r["stage"] = stage
                rows.append(r)
    df = pd.DataFrame(rows)
    df["device"] = df.stage.map(lambda s: "GPU" if s in GPU_STAGES else "CPU")
    return df


def summarize(df):
    g = df.groupby(["stage", "variant", "rate"])
    out = g.agg(val=("val", "mean"), sd=("val", "std"), n=("val", "count"), ep=("best_epoch", "mean"),
                device=("device", "first"), cfg=("cfg", "first")).reset_index()
    out = out[out.n == 3]
    out["val"] *= 100
    out["sd"] *= 100
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-final", default="")
    args = ap.parse_args()
    s = summarize(load_all())
    base = s[(s.stage == "s0_baseline_cpu")].pivot(index="variant", columns="rate", values="val")
    best_base = base.max(axis=0)

    allv = s.rename(columns={"stage": "Stage", "variant": "Variant", "rate": "Missing rate", "val": "Val mean (%)",
                             "sd": "Val sd (%)", "ep": "Best epoch (mean)", "device": "Device"})
    allv["Gain vs stronger baseline (pp)"] = allv["Val mean (%)"] - allv["Missing rate"].map(best_base)
    allv["Config"] = allv.cfg.map(lambda c: json.dumps(c, sort_keys=True))
    allv = allv.drop(columns=["cfg", "n"]).sort_values(["Missing rate", "Val mean (%)"], ascending=[True, False])
    # the same config re-run in a later stage on the same device gives the same numbers: keep the first
    allv = (allv.assign(_o=allv.Stage.map(lambda x: x.replace("s0", "s00")))
            .sort_values("_o", kind="stable").drop_duplicates(["Missing rate", "Config", "Device"])
            .drop(columns="_o").sort_values(["Missing rate", "Val mean (%)"], ascending=[True, False]))
    OUT.mkdir(parents=True, exist_ok=True)
    allv.to_csv(OUT / "ladder_all_variants.csv", index=False)

    rows = []
    for name, label in (("zero_baseline", "0 Zero baseline (fixed)"), ("mean_baseline", "0 Mean baseline (fixed)")):
        rows.append({"Step": label, "Device": "CPU", **{f"Val {r:.1%}": base.loc[name, r] for r in RATES}})
    pool = s.iloc[0:0]
    cand = s[~s.variant.str.endswith("_baseline") & (s.variant != "custom_mean")]
    for label, device, stages, keep in STEPS:
        add = cand[cand.stage.isin(stages)]
        if keep is not None:
            add = add[add.cfg.map(keep)]
        pool = pd.concat([pool, add])
        sub = pool
        row = {"Step": label, "Device": device}
        for r in RATES:
            row[f"Val {r:.1%}"] = sub[sub.rate == r].val.max()
        rows.append(row)
    steps = pd.DataFrame(rows)
    for r in RATES:
        steps[f"Gain {r:.1%}"] = steps[f"Val {r:.1%}"] - best_base[r]
    steps["Avg gain (pp)"] = steps[[f"Gain {r:.1%}" for r in RATES]].mean(axis=1)
    steps.to_csv(OUT / "ladder_steps.csv", index=False)
    pd.set_option("display.width", 250)
    print(steps.round(2).to_string())

    cpu = s[(s.device == "CPU") & (s.stage != "s0_baseline_cpu")]
    final = {}
    print("\nFinal pick per rate (CPU stages, argmax of 3-seed mean Validation Accuracy):")
    for r in RATES:
        sub = cpu[cpu.rate == r].sort_values("val", ascending=False)
        top = sub.iloc[0]
        print(f"  {r:.1%}: {top.stage}/{top.variant}  val {top.val:.2f} (sd {top.sd:.2f}, ep {top.ep:.0f})"
              f"  gain {top.val - best_base[r]:+.2f}; runner-up {sub.iloc[1].variant} {sub.iloc[1].val:.2f}")
        cfg = dict(top.cfg)
        final[str(r)] = cfg
    gains = [cpu[cpu.rate == r].val.max() - best_base[r] for r in RATES]
    print(f"  average Validation gain over the stronger baseline: {sum(gains) / 4:+.2f} pp")
    if args.write_final:
        order = ["method", "num_layers", "dropout", "lr", "weight_decay", "optimizer", "epochs", "patience"]
        out = {}
        for r, cfg in final.items():
            keys = order + [k for k in IMPUTE_KEYS if k in cfg] + sorted(set(cfg) - set(order) - set(IMPUTE_KEYS))
            out[r] = {k: cfg[k] for k in keys if k in cfg}
        Path(args.write_final).parent.mkdir(parents=True, exist_ok=True)
        Path(args.write_final).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print("wrote", args.write_final)


if __name__ == "__main__":
    main()
