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
# s3 result (CPU): struct lap32 (dead columns) best at both high rates; lap256 hurts 99.5% (75-76).
#   99.5%: pcfi_lap32_g0.25_L4wd0 79.14 (no struct: best 77.28 fp L4); 90%: fp_lap32_g0.5_L3wd5e-4 80.49
#   (no struct 79.73). Dead columns: ~6/20/400/1260 at 10/50/90/99.5%.
#   Low rates want strong regularization: 10% 83.63 (wd .01 do .9 lr .005), 50% 82.70 (wd .01 do .9 lr .02)
#   -> both at the edge of the grid.


def LAP(k, g):
    return {"struct": "lap", "struct_dim": k, "struct_gamma": g, "struct_cols": "dead"}


STAGES["s4_lowrate"] = dict(base=CUSTOM, variants=[
    *[V(f"pcfi_L3_wd{wd}_do{do}_lr{lr}", {**IMP_B, **TR(3, wd, do, lr)}, rates=[0.10, 0.50])
      for wd in (0.01, 0.02, 0.03, 0.05) for do in (0.85, 0.9, 0.95) for lr in (0.005, 0.01, 0.02)],
    *[V(f"pcfi_L{L}_wd{wd}_do0.9_lr0.01", {**IMP_B, **TR(L, wd, 0.9, 0.01)}, rates=[0.10, 0.50])
      for L in (2, 4) for wd in (0.01, 0.02)],
    *[V(f"{n}_L3_wd0.01_do0.9_lr0.02", {**imp, **TR(3, 0.01, 0.9, 0.02)}, rates=[0.50])
      for n, imp in (("fp_rw_k100_l1", IMP_FP), ("fp_sym_k100", IMP_A), ("pcfi_b0_l1", {**IMP_B, "beta": 0.0}),
                     ("pcfi_a0.95_b1_l1", {**IMP_B, "alpha": 0.95}), ("pcfi_lap16_g0.25", {**IMP_B, **LAP(16, 0.25)}))],
])
S4_TRAIN = {"L3wd5e-4do.5": TR(3, 5e-4, 0.5, 0.005), "L4wd0do.5": TR(4, 0.0, 0.5, 0.005),
            "L3wd5e-3do.7": TR(3, 5e-3, 0.7, 0.005), "L4wd5e-4do.7": TR(4, 5e-4, 0.7, 0.005),
            "L3wd1e-2do.9": TR(3, 1e-2, 0.9, 0.01)}
STAGES["s4_struct"] = dict(base=CUSTOM, variants=[
    V(f"{iname}_lap{k}_g{g}_{tname}", {**imp, **LAP(k, g), **tr}, rates=[0.90, 0.995])
    for iname, imp in (("pcfi", IMP_B), ("fp", IMP_FP))
    for k in (16, 24, 32, 48) for g in (0.25, 0.5)
    for tname, tr in S4_TRAIN.items()
])
# s4 result (CPU): plateau. 10% 83.75 (pcfi L3 wd.01 do.85 lr.01), 50% 82.79 (fp_rw_k100_l1 wd.01 do.9
#   lr.02), 90% 80.49 (fp_lap32_g0.5 L3 wd5e-4 do.5, unchanged), 99.5% 79.75 (fp_lap32_g0.5 L4 wd5e-4 do.7).
#   lap16/24/48 do not beat 32. Top configs differ by 0.1-0.5 pp. At 99.5% L4 > L3 -> check L5/L6.

STAGES["s5_high"] = dict(base=CUSTOM, variants=[
    *[V(f"fp_lap{k}_g{g}_L{L}_wd{wd}_do{do}", {**IMP_FP, **LAP(k, g), **TR(L, wd, do, 0.005)}, rates=[0.995])
      for k in (24, 32) for g in (0.5, 0.75) for L in (4, 5, 6) for do in (0.6, 0.7, 0.8) for wd in (5e-4, 2e-3)],
    *[V(f"{n}_lap32_g0.5_L3_wd{wd}_do{do}_lr{lr}", {**imp, **LAP(32, 0.5), **TR(3, wd, do, lr)}, rates=[0.90])
      for n, imp in (("fp", IMP_FP), ("pcfi", IMP_B))
      for wd in (2e-4, 5e-4, 1e-3, 2e-3) for do in (0.4, 0.5, 0.6) for lr in (0.005, 0.01)],
    *[V(f"fp_lap32_g0.5_L{L}_wd5e-4_do{do}", {**IMP_FP, **LAP(32, 0.5), **TR(L, 5e-4, do, 0.005)}, rates=[0.90])
      for L in (4, 5) for do in (0.6, 0.7)],
])

# CPU re-run of the two fixed baselines (reference for the Validation gains of the CPU stages).
STAGES["s0_baseline_cpu"] = dict(base=CUSTOM, variants=[
    V("zero_baseline", {"method": "zero", "num_layers": None}),
    V("mean_baseline", {"method": "mean", "num_layers": None}),
])
