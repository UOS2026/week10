# PRESENTATION OF THE FINAL TEST RESULTS ABOVE — NO SELECTION, NO RE-TRAINING
per_seed = final_df.pivot_table(index=["Missing rate", "Seed"], columns="Method",
                                values="Test Accuracy (%)").reset_index()
per_seed["Missing rate"] = per_seed["Missing rate"].map(lambda x: f"{x:.1%}")
print("Test Accuracy (%) per seed")
display(per_seed.round(2))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
order = ["Zero Imputation", "Mean Imputation", "Your Imputation"]
xs = np.arange(len(MISSING_RATES))
for k, method in enumerate(order):
    sub = final_summary[final_summary["Method"] == method].sort_values("Missing rate")
    axes[0].bar(xs + (k - 1) * 0.27, sub["mean"], yerr=sub["std"], width=0.27, capsize=3, label=method)
axes[0].set_xticks(xs, [f"{r:.1%}" for r in MISSING_RATES])
axes[0].set_xlabel("Missing rate")
axes[0].set_ylabel("Test Accuracy (%)")
axes[0].set_title("Final Test Accuracy (mean ± sample std, 3 seeds)")
axes[0].grid(alpha=0.3, axis="y")
axes[0].legend(fontsize=8)
gain = wide["Improvement (pp)"]
bars = axes[1].bar([f"{r:.1%}" for r in gain.index], gain.values, color="tab:green")
axes[1].axhline(score, color="k", ls="--", lw=1, label=f"average = {score:+.2f} pp")
for b_, v in zip(bars, gain.values):
    axes[1].text(b_.get_x() + b_.get_width() / 2, v, f"{v:+.2f}", ha="center", va="bottom")
axes[1].set_xlabel("Missing rate")
axes[1].set_ylabel("Your − stronger baseline (pp)")
axes[1].set_title("Test Accuracy improvement over the stronger baseline")
axes[1].grid(alpha=0.3, axis="y")
axes[1].legend()
plt.tight_layout()
plt.show()
