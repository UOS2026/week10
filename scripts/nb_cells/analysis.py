# VALIDATION-ONLY ANALYSIS OF THE 36 SAVED CHECKPOINTS — NO TEST LABELS
# (a) learning curves at every missing rate, (b) Validation accuracy by hop distance
# from each Validation node to its nearest observed node.
method_order = ["Zero Imputation", "Mean Imputation", "Your Imputation"]
method_color = dict(zip(method_order, ["tab:blue", "tab:orange", "tab:green"]))
fig, axes = plt.subplots(2, 4, figsize=(19, 7.5))
for col, rate in enumerate(MISSING_RATES):
    for method in method_order:
        run = history_df[(history_df["Method"] == method) & (history_df["Missing rate"] == rate)
                         & (history_df["Seed"] == SEEDS[0])]
        color = method_color[method]
        axes[0, col].plot(run["epoch"], run["val_acc"] * 100, color=color, label=method)
        axes[1, col].plot(run["epoch"], run["train_loss"], color=color, label=f"{method} (train)")
        axes[1, col].plot(run["epoch"], run["val_loss"], color=color, ls="--", label=f"{method} (val)")
    axes[0, col].set_title(f"Validation accuracy — {rate:.1%} missing, seed {SEEDS[0]}")
    axes[1, col].set_title(f"Loss (solid: train, dashed: val) — {rate:.1%}")
    axes[0, col].set_xlabel("Epoch"); axes[1, col].set_xlabel("Epoch")
    axes[0, col].set_ylabel("Validation Accuracy (%)"); axes[1, col].set_ylabel("Cross-entropy")
    axes[1, col].set_yscale("log")
    for ax in axes[:, col]:
        ax.grid(alpha=0.3)
axes[0, 0].legend(fontsize=8)
axes[1, 0].legend(fontsize=7)
plt.tight_layout()
plt.show()

hop_rows = []
for rec in validation_records:
    saved = torch.load(rec["Checkpoint"], map_location="cpu", weights_only=True)
    seed, rate, cfg = int(saved["seed"]), float(saved["missing_rate"]), saved["config"]
    x_input = get_input_features(seed, rate, cfg)
    model = make_gcn(cfg)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    with torch.no_grad():
        pred = model(x_input, A_SYM).argmax(dim=1)
    hop = hop_distance(OBSERVED_MASKS[(seed, rate)])
    val_idx = SPLITS[seed]["val"]
    correct = (pred[val_idx] == Y_ALL[val_idx]).cpu().numpy().astype(float)
    for h, c in zip(hop[val_idx].long().cpu().numpy(), correct):
        hop_rows.append({"Method": saved["label"], "Missing rate": rate, "Seed": seed,
                         "Hop to observed": "0 (observed)" if h == 0 else (str(h) if h < 4 else "4+"),
                         "Correct": c})
hop_df = pd.DataFrame(hop_rows)
hop_table = (hop_df.groupby(["Missing rate", "Hop to observed", "Method"])["Correct"]
             .agg(["mean", "count"]).unstack("Method"))
hop_acc = hop_table["mean"][method_order] * 100
hop_acc["Val nodes (3 seeds)"] = hop_table["count"][method_order[0]]
print("Validation accuracy (%) by hop distance to the nearest observed node (3 seeds pooled)")
display(hop_acc.round(2))

fig, axes = plt.subplots(1, 4, figsize=(19, 3.8))
for ax, rate in zip(axes, MISSING_RATES):
    sub = hop_acc.loc[rate]
    xs = np.arange(len(sub))
    for k, method in enumerate(method_order):
        ax.bar(xs + (k - 1) * 0.27, sub[method], width=0.27, color=method_color[method], label=method)
    ax.set_xticks(xs, [f"{h}\n(n={n})" for h, n in zip(sub.index, sub["Val nodes (3 seeds)"])])
    ax.set_title(f"{rate:.1%} missing")
    ax.set_xlabel("Hops to nearest observed node")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.grid(alpha=0.3, axis="y")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
