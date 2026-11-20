# VALIDATION-ONLY EXPERIMENT LOG (sweeps run before this notebook; Test never used)
LADDER_DIR = Path("results/ladder")
ladder = pd.read_csv(LADDER_DIR / "ladder_steps.csv")
rate_cols = [c for c in ladder.columns if c.startswith("Val ")]
print("Improvement ladder — Validation Accuracy (%), mean over seeds 42/43/44")
display(ladder.round(2))

variants = pd.read_csv(LADDER_DIR / "ladder_all_variants.csv")
print(f"{len(variants)} validation-only (variant × missing rate) results; best 5 per missing rate:")
top5 = (variants.sort_values(["Missing rate", "Val mean (%)"], ascending=[True, False])
        .groupby("Missing rate").head(5).reset_index(drop=True))
top5["Missing rate"] = top5["Missing rate"].map(lambda x: f"{x:.1%}")
display(top5[["Missing rate", "Stage", "Device", "Variant", "Val mean (%)", "Val sd (%)",
              "Best epoch (mean)", "Gain vs stronger baseline (pp)"]].round(2))

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
steps = np.arange(len(ladder))
for col in rate_cols:
    axes[0].plot(steps, ladder[col], marker="o", label=col.replace("Val ", "missing "))
axes[0].set_xticks(steps, ladder["Step"], rotation=30, ha="right", fontsize=8)
axes[0].set_ylabel("Validation Accuracy (%)")
axes[0].set_title("Validation accuracy along the ladder")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)
gain_cols = [c for c in ladder.columns if c.startswith("Gain ")]
for col in gain_cols:
    axes[1].plot(steps, ladder[col], marker="o", label=col.replace("Gain ", "missing "))
axes[1].plot(steps, ladder["Avg gain (pp)"], "k--", marker="s", label="average")
axes[1].set_xticks(steps, ladder["Step"], rotation=30, ha="right", fontsize=8)
axes[1].set_ylabel("Val gain over stronger baseline (pp)")
axes[1].set_title("Validation gain over max(Zero, Mean) along the ladder")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
