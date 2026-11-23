"""Validation-only experiments; reuse exactly matching original GCN fits."""
import inspect
import json
import math
import time
import gc
import shutil

_ORIGINAL_FIT_ONE_GCN = fit_one_gcn
_FIT_IMPLEMENTATION = FIXED_TRAINING_SHA256
_TASK_T0 = time.monotonic()
FIT_EVENTS = []
CURRENT_PHASE = "baselines"
CUSTOM_TRAINING_KEYS = (
    "train_schedule", "ema_decay", "stochastic_passes", "input_dropout",
    "dropout_final", "swa_start", "gradient_clip", "optimizer_variant",
)


def fit_scheduled_gcn(x_input, seed, config):
    """Tune optimization using the same GCN, labels and loss."""
    set_seed(seed + 20000)
    model = make_gcn(config)
    lr = float(config["lr"])
    optimizer_name = config.get("optimizer_variant", config["optimizer"])
    optimizer_types = {
        "adam": torch.optim.Adam, "adamw": torch.optim.AdamW,
        "adamax": torch.optim.Adamax, "nadam": torch.optim.NAdam,
        "radam": torch.optim.RAdam, "rmsprop": torch.optim.RMSprop,
        "adagrad": torch.optim.Adagrad,
    }
    kwargs = {"lr":lr, "weight_decay":float(config["weight_decay"])}
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), momentum=float(config.get("momentum", .9)), **kwargs)
    else:
        optimizer = optimizer_types[optimizer_name](model.parameters(), **kwargs)
    train = SPLITS[seed]["train"]
    val = SPLITS[seed]["val"]
    epochs = int(config["epochs"])
    warmup = int(config.get("warmup", 0))
    schedule = config.get("train_schedule","constant")
    decay = float(config.get("ema_decay",0))
    stochastic_passes = int(config.get("stochastic_passes",1))
    input_dropout = float(config.get("input_dropout",0))
    dropout_end = float(config.get("dropout_final", config["dropout"]))
    dropout_transition = int(config.get("dropout_transition", epochs))
    swa_start = int(config.get("swa_start", 0))
    gradient_clip = float(config.get("gradient_clip", 0))
    assert stochastic_passes > 0 and 0 <= dropout_end < 1 and not (decay and swa_start)
    averaged = copy.deepcopy(model) if decay or swa_start else None
    best_score = (-1.0,-float("inf"))
    history = []
    for epoch in range(1,epochs+1):
        factor = 1.
        if warmup and epoch <= warmup:
            factor = epoch / warmup
        elif schedule == "cosine":
            progress = (epoch-warmup) / max(1,epochs-warmup)
            factor = .1 + .9 * (1. + math.cos(math.pi * progress)) / 2.
        elif schedule == "step":
            steps = sum(epoch > milestone for milestone in config["lr_milestones"])
            factor = float(config.get("lr_step_decay", .5)) ** steps
        for group in optimizer.param_groups:
            group["lr"] = lr * factor
        model.train()
        if dropout_end != config["dropout"]:
            progress = min(epoch / dropout_transition, 1.)
            model.dropout = (1 - progress) * config["dropout"] + progress * dropout_end
        optimizer.zero_grad()
        train_loss = 0.
        for _ in range(stochastic_passes):
            training_input = F.dropout(x_input,p=input_dropout,training=True) if input_dropout else x_input
            loss = F.cross_entropy(model(training_input,A_SYM)[train], Y_ALL[train])
            if not torch.isfinite(loss):
                raise FloatingPointError("Training loss is not finite")
            (loss/stochastic_passes).backward()
            train_loss += float(loss.item())/stochastic_passes
        if gradient_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        with torch.no_grad():
            evaluated = model
            if decay:
                actual_decay = min(decay,(1.+epoch)/(10.+epoch))
                for old, new in zip(averaged.parameters(),model.parameters()):
                    old.lerp_(new,1.-actual_decay)
                evaluated = averaged
            elif swa_start and epoch >= swa_start:
                for old, new in zip(averaged.parameters(), model.parameters()):
                    old.lerp_(new, 1. / (epoch - swa_start + 1))
                evaluated = averaged
            evaluated.eval()
            logits = evaluated(x_input,A_SYM)
            val_loss = F.cross_entropy(logits[val],Y_ALL[val]).item()
            val_acc = subset_accuracy(logits,Y_ALL,val)
        history.append({"epoch":epoch,"train_loss":train_loss,"val_loss":val_loss,
                        "val_acc":val_acc,"lr":lr*factor})
        score = (val_acc,-val_loss)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {key:tensor.detach().cpu().clone() for key,tensor in evaluated.state_dict().items()}
        if epoch-best_epoch >= int(config["patience"]):
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, best_score[0], history


def write_progress(**updates):
    progress = {"version": VERSION, "phase": CURRENT_PHASE,
                "finished_fit_calls": len(FIT_EVENTS),
                "new_fits": sum(not x["cached"] for x in FIT_EVENTS),
                "elapsed_seconds": round(time.monotonic() - _TASK_T0, 2), **updates}
    path = OUTPUT_ROOT / "progress.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(progress, indent=2), encoding="utf-8")
    temporary.replace(path)


def effective_config(config):
    return {k: v for k, v in config.items() if k not in ("tag", "experiment", "version")}


def cached_fit_one_gcn(x_input, seed, config):
    split = SPLITS[seed]
    signature = hashlib.sha256()
    signature.update(_FIT_IMPLEMENTATION.encode())
    variant = any(key in config for key in CUSTOM_TRAINING_KEYS)
    if variant:
        if config["method"] != "custom":
            raise ValueError("Scheduled optimization is only available for custom imputation")
        signature.update(inspect.getsource(fit_scheduled_gcn).encode())
    signature.update(str(torch.__version__).encode())
    signature.update(str(DEVICE).encode())
    signature.update(json.dumps(effective_config(config), sort_keys=True).encode())
    signature.update(str(seed).encode())
    signature.update(EDGE_INDEX.cpu().contiguous().numpy().tobytes())
    signature.update(A_SYM.coalesce().values().cpu().numpy().tobytes())
    for subset in ("train", "val"):
        ids = split[subset]
        signature.update(ids.cpu().numpy().tobytes())
        signature.update(Y_ALL[ids].cpu().numpy().tobytes())
    signature.update(x_input.detach().cpu().contiguous().numpy().tobytes())
    key = signature.hexdigest()
    directory = CACHE_ROOT / "fits"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (key + ".pt")
    started = time.monotonic()
    cached = path.exists()
    if cached:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["cache_key"] == key
        model = make_gcn(config)
        model.load_state_dict(saved["state_dict"])
        model.eval()
        best_epoch, best_val, history = saved["best_epoch"], saved["best_val"], saved["history"]
    else:
        write_progress(active_seed=int(seed), active_config=effective_config(config), active_fit="training")
        trainer = fit_scheduled_gcn if variant else _ORIGINAL_FIT_ONE_GCN
        model, best_epoch, best_val, history = trainer(x_input, seed, config)
        saved = {"cache_key": key, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                 "best_epoch": int(best_epoch), "best_val": float(best_val), "history": history,
                 "config": effective_config(config), "seed": int(seed),
                 "wall_seconds": time.monotonic() - started}
        torch.save(saved, path)
    FIT_EVENTS.append({"seed": int(seed), "cached": cached, "key": key,
                       "seconds": round(time.monotonic() - started, 4),
                       "best_epoch": int(best_epoch), "best_val": float(best_val)})
    write_progress(last_fit=FIT_EVENTS[-1])
    return model, best_epoch, best_val, history


# The original loop and classifier above remain unchanged. Cache keys include
# actual input features, allowed labels/splits, graph, config and implementation.
fit_one_gcn = cached_fit_one_gcn
write_progress()


def search_candidates(plan):
    global CURRENT_PHASE
    CURRENT_PHASE = "validation_search"
    candidates = []
    previous = plan.get("previous")
    if previous:
        predecessor = plan.get("previous_configs")
        if predecessor is None:
            predecessor = json.loads((ARTIFACT_ROOT / previous / "selected_configs.json").read_text())
        for rate in MISSING_RATES:
            candidates.append({"tag": "previous_selected", "rate": rate,
                               "config": predecessor[str(rate)]})
    for candidate in plan["experiments"]:
        for rate in candidate.get("rates", MISSING_RATES):
            candidates.append({"tag": candidate["tag"], "rate": float(rate),
                               "config": candidate["config"]})
    rows, summaries = [], []
    seen = set()
    for item in candidates:
        rate, config = item["rate"], copy.deepcopy(item["config"])
        config["method"] = "custom"
        fingerprint = json.dumps(effective_config(config), sort_keys=True)
        group_key = (rate, fingerprint)
        if group_key in seen:
            continue
        seen.add(group_key)
        local_rows = []
        for seed in SEEDS:
            x_input = get_input_features(seed, rate, config)
            before = time.monotonic()
            model, epoch, accuracy, history = fit_one_gcn(x_input, seed, config)
            val_loss = next(h["val_loss"] for h in history if h["epoch"] == epoch)
            row = {"Version": VERSION, "Experiment": item["tag"], "Missing rate": rate,
                   "Seed": seed, "Validation Accuracy (%)": accuracy * 100,
                   "Validation loss": val_loss, "Best epoch": epoch, "Epochs run": len(history),
                   "Cached": FIT_EVENTS[-1]["cached"], "Seconds": time.monotonic() - before,
                   "Fit key": FIT_EVENTS[-1]["key"], "Config": fingerprint}
            rows.append(row)
            local_rows.append(row)
            pd.DataFrame(rows).to_csv(OUTPUT_ROOT / "experiment_fold_results.csv", index=False)
            print(f"{VERSION} {item['tag']:<24} missing={rate:5.1%} seed={seed} "
                  f"val={accuracy*100:6.2f}% epoch={epoch} "
                  f"{'cached' if row['Cached'] else 'new'} {row['Seconds']:.1f}s", flush=True)
            del model
        summary = {"Experiment": item["tag"], "Missing rate": rate,
                   "Validation mean (%)": float(np.mean([r["Validation Accuracy (%)"] for r in local_rows])),
                   "Validation SD (%)": float(np.std([r["Validation Accuracy (%)"] for r in local_rows], ddof=1)),
                   "Validation loss mean": float(np.mean([r["Validation loss"] for r in local_rows])),
                   "Config": fingerprint}
        summaries.append(summary)
        pd.DataFrame(summaries).to_csv(OUTPUT_ROOT / "experiment_summary.csv", index=False)
        write_progress(completed_candidate_rates=len(summaries), total_candidate_rates=len(set(
            (c["rate"], json.dumps(effective_config({**c["config"], "method": "custom"}), sort_keys=True))
            for c in candidates)))
    summary_frame = pd.DataFrame(summaries)
    chosen, choices = {}, []
    for rate in MISSING_RATES:
        local = summary_frame[summary_frame["Missing rate"] == rate]
        best = local.sort_values(["Validation mean (%)", "Validation loss mean"],
                                 ascending=[False, True], kind="stable").iloc[0]
        chosen[rate] = json.loads(best["Config"])
        choices.append(best.to_dict())
    (OUTPUT_ROOT / "selected_configs.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    pd.DataFrame(choices).to_csv(OUTPUT_ROOT / "selected_summary.csv", index=False)
    print("Validation-selected settings (three seeds per rate; no Test access)")
    display(pd.DataFrame(choices).drop(columns="Config").round(4))
    return chosen


def export_validation_artifacts():
    global CURRENT_PHASE
    CURRENT_PHASE = "validation_complete"
    pd.DataFrame(validation_records).to_csv(OUTPUT_ROOT / "validation_results.csv", index=False)
    pd.DataFrame(learning_records).to_csv(OUTPUT_ROOT / "learning_history.csv", index=False)
    pd.DataFrame(FIT_EVENTS).to_csv(OUTPUT_ROOT / "fit_events.csv", index=False)
    combined = []
    for path in sorted(ARTIFACT_ROOT.glob("v*/selected_summary.csv")):
        data = pd.read_csv(path)
        data.insert(0, "Version", path.parent.name)
        combined.append(data)
    comparisons = pd.concat(combined, ignore_index=True)
    comparisons.to_csv(ARTIFACT_ROOT / "version_comparison.csv", index=False)
    print("Version-by-rate Validation Accuracy (%); no independent Test scores")
    display(comparisons.pivot(index="Version", columns="Missing rate", values="Validation mean (%)").round(3))
    write_progress(selected_validation_mean=float(pd.read_csv(OUTPUT_ROOT / "selected_summary.csv")
                   ["Validation mean (%)"].mean()), checkpoints=len(checkpoint_files))
