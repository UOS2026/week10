"""Improvement ladder (Validation only). Each stage changes one kind of setting on top of
the previous winner. Score = mean Best Validation Accuracy over seeds 42/43/44, per missing
rate (the notebook allows a separate configuration per rate). Values given as {rate: value}
are per-rate settings."""

RATES = [0.10, 0.50, 0.90, 0.995]
# Fixed baseline training settings (notebook cell "FIXED BASELINE SETTINGS", implicit 3 layers).
BASELINE_GCN = dict(dropout=0.5, lr=0.005, weight_decay=0.0, optimizer="adam", epochs=250, patience=50)
CUSTOM = dict(method="custom", num_layers=3, **BASELINE_GCN)


def variant_config(base, overrides, rate):
    cfg = {}
    for k, v in {**base, **overrides}.items():
        if isinstance(v, dict) and v and all(isinstance(x, float) for x in v):
            v = v[rate]
        if v is not None:  # None removes a key (baselines carry no num_layers)
            cfg[k] = v
    return cfg


def V(name, overrides=None, rates=None):
    return (name, overrides or {}, list(rates or RATES))


STAGES = {}

# Stage 1 — imputation method only (GCN + training identical to the baselines).
STAGES["s1_impute"] = dict(base=CUSTOM, variants=[
    V("zero_baseline", {"method": "zero", "num_layers": None}),
    V("mean_baseline", {"method": "mean", "num_layers": None}),
    V("custom_mean", {"impute": "mean"}),
    *[V(f"fp_rw_k{k}", {"impute": "fp", "prop_steps": k}) for k in (5, 10, 20, 40, 100, 200)],
    V("fp_rw_k40_loops", {"impute": "fp", "prop_steps": 40, "self_loops": True}),
    *[V(f"fp_sym_k{k}", {"impute": "fp", "prop_norm": "sym", "prop_steps": k}) for k in (40, 100)],
    V("fp_sym_k40_loops", {"impute": "fp", "prop_norm": "sym", "prop_steps": 40, "self_loops": True}),
    V("fp_rw_k10_meaninit", {"impute": "fp", "prop_steps": 10, "init": "mean"}),
    V("fp_rw_k40_l1", {"impute": "fp", "prop_steps": 40, "scale": "l1"}),
    *[V(f"pcfi_a{a}", {"impute": "pcfi", "prop_steps": 100, "alpha": a}) for a in (0.3, 0.5, 0.7, 0.9)],
    *[V(f"pcfi_a0.9_b{b}", {"impute": "pcfi", "prop_steps": 100, "alpha": 0.9, "beta": b})
      for b in (0.25, 0.5, 1.0)],
    *[V(f"fp40_lap{k}_{c}", {"impute": "fp", "prop_steps": 40, "struct": "lap", "struct_dim": k,
                             "struct_cols": c}) for k in (16, 64) for c in ("dead", "proj")],
])
# s1 result (val, baseline training): FP family +36..38 pp at 99.5%, +8 at 90%, +1.5 at 50%, ~0 at 10%.
# More diffusion steps help at 99.5% (k100 > k40 > k20); l1 rescaling helps 99.5% (76.05 vs 72.97);
# lap16_proj best at 99.5% (76.69) but hurts 10/50%. "dead" variants crashed (torch.flatnonzero) -> fixed.
# GPU run-to-run noise: custom_mean vs mean_baseline (identical features) differ by 0.3/1.6 pp at 90/99.5%.

# Stage 1b — imputation combinations (baseline training), and the fixed "dead"-column encoding.
PCFI = {"impute": "pcfi", "prop_steps": 100, "alpha": 0.9}
STAGES["s1b_impute"] = dict(base=CUSTOM, variants=[
    V("pcfi_b1_l1", {**PCFI, "beta": 1.0, "scale": "l1"}),
    V("pcfi_l1", {**PCFI, "scale": "l1"}),
    V("pcfi_k200_b1_l1", {**PCFI, "prop_steps": 200, "beta": 1.0, "scale": "l1"}),
    V("fp_sym_k100_l1", {"impute": "fp", "prop_norm": "sym", "prop_steps": 100, "scale": "l1"}),
    V("fp_rw_k100_l1", {"impute": "fp", "prop_steps": 100, "scale": "l1"}),
    V("fp_rw_k200_l1", {"impute": "fp", "prop_steps": 200, "scale": "l1"}),
    *[V(f"pcfi_a{a}_b1_l1", {**PCFI, "alpha": a, "beta": 1.0, "scale": "l1"}) for a in (0.7, 0.95)],
    *[V(f"pcfi_b{b}_l1", {**PCFI, "beta": b, "scale": "l1"}) for b in (2.0, 4.0)],
    *[V(f"fp100l1_lap{k}_{c}_g{g}", {"impute": "fp", "prop_steps": 100, "scale": "l1", "struct": "lap",
                                     "struct_dim": k, "struct_cols": c, "struct_gamma": g},
        rates=[0.90, 0.995])
      for k in (8, 16, 32) for c in ("dead", "proj") for g in (0.5, 1.0)],
])

# Stage 2 — training settings (the baselines' are fixed; ours may change), on two imputations.
IMP_A = {"impute": "fp", "prop_norm": "sym", "prop_steps": 100}               # plain FP
IMP_B = {**PCFI, "beta": 1.0, "scale": "l1"}                                  # PCFI-style + l1
STAGES["s2_train"] = dict(base=CUSTOM, variants=[
    V(f"{iname}_L{L}_wd{wd}_do{do}_lr{lr}",
      {**imp, "num_layers": L, "weight_decay": wd, "dropout": do, "lr": lr, "epochs": 1000, "patience": 200})
    for iname, imp in (("fp", IMP_A), ("pcfi", IMP_B))
    for L in (1, 2, 3, 4) for wd in (0.0, 5e-4, 5e-3) for do in (0.5, 0.8) for lr in (0.005, 0.01)
])
# s1b result: l1 rescaling helps every FP variant at 99.5% (fp_rw_k100_l1 75.76, pcfi_b1_l1 75.22).
# Spectral encoding in dead columns: 99.5% 78.48 (lap32, g0.5) vs 75.76 without; 90% ~ +0.2 (noise).
# Projection ("proj") into all columns hurts 90%.
# s2 result (GPU): 3 layers > 2 or 4 at every rate. Gains over s1 are small: 10% best 83.36
# (fp L4 wd5e-3 do.8 lr.01), 50% 82.40 (pcfi L3 wd5e-3 do.5 lr.005), 90% 80.07, 99.5% 76.91
# (pcfi L3 wd0). Spread of the top configs (~0.3-0.5 pp) ~ GPU run-to-run noise.
# From s3 on: CPU (deterministic, single thread) so that the final notebook can reproduce the numbers.


def TR(L, wd, do, lr, epochs=1000, patience=200):
    return dict(num_layers=L, weight_decay=wd, dropout=do, lr=lr, epochs=epochs, patience=patience)


IMP_FP = {"impute": "fp", "prop_steps": 100, "scale": "l1"}                   # fp_rw_k100_l1
S3_TRAIN = {"L3wd0": TR(3, 0.0, 0.5, 0.005), "L3wd5e-4": TR(3, 5e-4, 0.5, 0.005),
            "L2wd5e-4lr.01": TR(2, 5e-4, 0.5, 0.01), "L4wd0": TR(4, 0.0, 0.5, 0.005)}
STAGES["s3_struct"] = dict(base=CUSTOM, variants=[
    V(f"{iname}_lap{k}_g{g}_{tname}",
      {**imp, **tr, **({"struct": "lap", "struct_dim": k, "struct_gamma": g, "struct_cols": "dead"} if k else {})},
      rates=[0.90, 0.995])
    for iname, imp in (("pcfi", IMP_B), ("fp", IMP_FP))
    for k, g in [(0, 0)] + [(k, g) for k in (32, 64, 128, 256) for g in (0.25, 0.5, 1.0)]
    for tname, tr in S3_TRAIN.items()
])
STAGES["s3_lowrate"] = dict(base=CUSTOM, variants=[
    *[V(f"pcfi_L3_wd{wd}_do{do}_lr{lr}", {**IMP_B, **TR(3, wd, do, lr)}, rates=[0.10, 0.50])
      for wd in (1e-3, 2e-3, 5e-3, 1e-2) for do in (0.6, 0.7, 0.8, 0.9) for lr in (0.005, 0.01, 0.02)],
    *[V(f"pcfi_L{L}_wd5e-3_do0.8_lr0.01", {**IMP_B, **TR(L, 5e-3, 0.8, 0.01)}, rates=[0.10, 0.50])
      for L in (2, 4, 5)],
    V("pcfi_L3_wd5e-4_do0.5_lr0.005_cpu", {**IMP_B, **TR(3, 5e-4, 0.5, 0.005)}, rates=[0.10, 0.50]),
])
