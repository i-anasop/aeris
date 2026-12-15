"""Train and evaluate the movement classifiers.
  python -m aeris.train --data ../data --model ensemble      (MLP + 1D-CNN + CNN-LSTM vote)
  python -m aeris.train --data ../data --model cnn1d         (single CNN, take-level cross-validation)
  python -m aeris.train --data ../data --model mlp            (NumPy, no GPU/torch needed)
  python -m aeris.train --data ../data --model cnnlstm        (PyTorch)
  python -m aeris.train --data ../data --model all
Data files: <person>_<room>_<label>_<anything>.csv   e.g. P01_roomA_person_walking_001.csv
Split: by PERSON when there are 2+ people (the last person is the test set), otherwise by file."""
import argparse, glob, json, os
import numpy as np
from .config import BASELINE_CLASSES, CLASSES, SLUGS, STARTER_CLASSES, FS, WIN, STEP, FALL, USE, MIN_CONFIDENCE
from .profile import noise_floor
from .preprocess import select, hampel, windows, features, deep_input, FEATURE_NAMES


def parse_class_selection(value):
    classes = tuple(label.strip() for label in value.split(",") if label.strip())
    invalid = [label for label in classes if label not in STARTER_CLASSES]
    if invalid:
        raise ValueError("Unsupported starter class(es): " + ", ".join(invalid))
    if len(set(classes)) != len(classes):
        raise ValueError("Choose each class only once.")
    if len(classes) < 2:
        raise ValueError("Choose at least two classes.")
    if "Quiet" not in classes:
        raise ValueError("Class selection must include Quiet for room-noise normalization.")
    return classes


def load(d, return_room_noise_floors=False, classes=None):
    selected_classes = set(classes or STARTER_CLASSES)
    raw = []
    for fi, f in enumerate(sorted(glob.glob(os.path.join(d, "*.csv")))):
        parts = os.path.basename(f)[:-4].split("_")
        slug = "_".join(parts[2:-1])
        if len(parts) < 4 or slug not in SLUGS:
            print("  skip (name not understood):", os.path.basename(f)); continue
        label = CLASSES[SLUGS.index(slug)]
        if label not in selected_classes:
            continue
        data = np.loadtxt(f, delimiter=",", skiprows=1)
        if data.ndim != 2 or data.shape[1] != 66:
            print("  skip (expected timestamp, RSSI, and 64 CSI bins):", os.path.basename(f)); continue
        if not np.isfinite(data).all():
            print("  skip (non-finite values):", os.path.basename(f)); continue
        if len(data) < WIN:
            print("  skip (shorter than one window):", os.path.basename(f)); continue
        x = hampel(select(data[:, 2:]))
        raw.append((parts[0], parts[1], fi, CLASSES.index(label), x, "synthetic" in f))
    nfs = {}
    for room in {r[1] for r in raw}:                                   # each room's own noise floor from its Quiet recordings
        q = [r[4] for r in raw if r[1] == room and r[3] == 0]
        nfs[room] = noise_floor(np.concatenate(q)) if q else None
    known = [v for v in nfs.values() if v]
    gnf = float(np.median(known)) if known else 1.0
    if not known: print("  warning: no 'Quiet' recordings, so no room noise floor. Record some Quiet data in each room.")
    out = []
    for person, room, fi, k, x, syn in raw:
        w = windows(x / (nfs.get(room) or gnf))
        if len(w): out.append((person, fi, k, w, syn, room, x))
    return (out, nfs) if return_room_noise_floors else out


def _room_floors(reference, rooms):
    quiet = {room: [i[6] for i in reference if i[5] == room and i[2] == 0] for room in rooms}
    all_quiet = [x for takes in quiet.values() for x in takes]
    if not all_quiet:
        raise ValueError("Training partition has no Quiet takes for room-noise normalization.")
    fallback = noise_floor(np.concatenate(all_quiet))
    floors = {
        room: noise_floor(np.concatenate(takes)) if takes else fallback
        for room, takes in quiet.items()
    }
    return floors, fallback


def _apply_room_floors(items, floors, fallback):
    out = []
    for item in items:
        room = item[5]
        w = windows(item[6] / floors.get(room, fallback))
        if len(w):
            out.append((item[0], item[1], item[2], w, item[4], room, item[6]))
    return out


def split(items):
    present = {i[2] for i in items}
    missing = [label for label in STARTER_CLASSES if CLASSES.index(label) not in present]
    if missing:
        raise SystemExit("Missing starter-class recordings: " + ", ".join(missing) +
                         ". Record at least 3 separate takes for every starter class first.")
    persons = sorted({i[0] for i in items})
    if len(persons) >= 2:
        te = [i for i in items if i[0] == persons[-1]]; pool = [i for i in items if i[0] != persons[-1]]
        how = f"test person = {persons[-1]}"
        va = [i for i in pool if i[1] % 6 == 5] or te
        tr = [i for i in pool if i not in va] or pool
    else:
        # Keep a held-out take from every class; tiny pilot sets use train loss
        # for early stopping so the model still sees more than one take/class.
        tr, va, te = [], [], []
        for label in sorted({i[2] for i in items}):
            files = sorted({i[1] for i in items if i[2] == label})
            if len(files) < 3:
                raise SystemExit(f"Need 3 separate recordings per class for a small-data train/validation/test split; class {CLASSES[label]} has {len(files)}. Run record_pilot.py to collect the pilot set.")
            te_file = files[-1]
            train_files = files[:-1]
            if len(files) == 3:
                val_files = train_files
            else:
                val_files = [files[-2]]
                train_files = files[:-2]
            tr.extend(i for i in items if i[2] == label and i[1] in train_files)
            va.extend(i for i in items if i[2] == label and i[1] in val_files)
            te.extend(i for i in items if i[2] == label and i[1] == te_file)
        how = "held-out take per class (training takes reused for validation in small pilots)"
    print(f"split: {how}; train files {len(tr)}, val files {len(va)}, test files {len(te)}")
    return tr, va, te


def stack(its):
    X = np.concatenate([i[3] for i in its]); y = np.concatenate([np.full(len(i[3]), i[2]) for i in its])
    return X, y


def remap_labels(labels, classes):
    indices = {CLASSES.index(label): index for index, label in enumerate(classes)}
    return np.asarray([indices[int(label)] for label in labels], dtype=np.int64)


def metrics(y, p, classes):
    K = len(classes)
    cm = np.zeros((K, K))
    for a, b in zip(y, p): cm[a, b] += 1
    tp = np.diag(cm); support = cm.sum(1); predicted = cm.sum(0); total = cm.sum()
    rec = tp / np.maximum(support, 1); pre = tp / np.maximum(predicted, 1)
    fp = predicted - tp; fn = support - tp; tn = total - tp - fp - fn
    specificity = tn / np.maximum(tn + fp, 1)
    f1 = 2 * rec * pre / np.maximum(rec + pre, 1e-9)
    present = support > 0
    fa = 0.0
    fall = classes.index("Person falling") if "Person falling" in classes else None
    if fall is not None:
        hours = len(y) * STEP / FS / 3600
        fa = ((p == fall) & (y != fall)).sum() / max(hours, 1e-9)
    return {"accuracy": float((y == p).mean()),
            "macro_precision": float(pre[present].mean()), "macro_recall": float(rec[present].mean()),
            "macro_sensitivity": float(rec[present].mean()), "macro_specificity": float(specificity[present].mean()),
            "balanced_accuracy": float(rec[present].mean()), "macro_f1": float(f1[present].mean()),
            "weighted_f1": float(np.average(f1[present], weights=support[present])),
            "precision": pre.round(4).tolist(), "recall": rec.round(4).tolist(),
            "sensitivity": rec.round(4).tolist(), "specificity": specificity.round(4).tolist(),
            "support": support.astype(int).tolist(), "f1": f1.round(4).tolist(),
            "fall_recall": float(rec[fall]) if fall is not None and cm[fall].sum() else None, "false_fall_alarms_per_hour": float(fa),
            "confusion_percent": (cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100).round(1).tolist()}


def permutation_importance(net, X, y, names, seed=0, repeats=10):
    baseline = float((net.predict_proba(X).argmax(1) == y).mean())
    rng = np.random.default_rng(seed)
    scores = []
    for j, name in enumerate(names):
        drops = []
        for _ in range(repeats):
            permuted = X.copy()
            permuted[:, j] = permuted[rng.permutation(len(permuted)), j]
            drops.append(baseline - float((net.predict_proba(permuted).argmax(1) == y).mean()))
        scores.append({"name": name, "accuracy_drop": float(np.mean(drops))})
    return sorted(scores, key=lambda x: x["accuracy_drop"], reverse=True)


def _class_weights(y, count):
    counts = np.bincount(y, minlength=count) + 1
    return counts.sum() / (count * counts)


def take_folds(items, count=3):
    """Assign whole chronological takes to the same deterministic, stratified folds."""
    grouped = {
        k: sorted((item for item in items if item[2] == k), key=lambda item: item[1])
        for k in sorted({item[2] for item in items})
    }
    if not grouped or min(map(len, grouped.values())) < count:
        raise SystemExit(f"Matched take-level evaluation needs at least {count} takes per class.")
    held_out = [[] for _ in range(count)]
    for group in grouped.values():
        for i, item in enumerate(group):
            held_out[i % count].append(item)
    for test in held_out:
        test_ids = {item[1] for item in test}
        train = [item for item in items if item[1] not in test_ids]
        yield train, test


def matched_take_folds(training_items, reference_items, count=3):
    """Train on one dataset size while holding out the same reference takes in every run."""
    grouped = {
        k: sorted((item for item in reference_items if item[2] == k), key=lambda item: item[1])
        for k in sorted({item[2] for item in reference_items})
    }
    if not grouped or min(map(len, grouped.values())) < count:
        raise SystemExit(f"Matched take-level evaluation needs at least {count} reference takes per class.")
    for fold in range(count):
        test = [group[fold] for group in grouped.values()]
        test_ids = {item[1] for item in test}
        train = [item for item in training_items if item[1] not in test_ids]
        yield train, test


def earliest_takes(items, count=3):
    grouped = {
        k: sorted((item for item in items if item[2] == k), key=lambda item: item[1])
        for k in sorted({item[2] for item in items})
    }
    if not grouped or min(map(len, grouped.values())) < count:
        raise SystemExit(f"The matched baseline needs at least {count} takes per class.")
    return [item for group in grouped.values() for item in group[:count]]


def vote_probabilities(probabilities, method="majority"):
    """Combine aligned class-probability vectors or [windows, classes] arrays."""
    stacked = np.stack(list(probabilities), axis=-2)
    mean_probability = stacked.mean(axis=-2)
    if method == "soft":
        return mean_probability
    if method != "majority":
        raise ValueError(f"Unknown ensemble vote method: {method}")
    winners = stacked.argmax(axis=-1)
    votes = np.eye(stacked.shape[-1], dtype=np.float64)[winners].sum(axis=-2)
    tied = votes == votes.max(axis=-1, keepdims=True)
    scores = votes + np.where(tied, mean_probability * 1e-6, 0)
    return scores / scores.sum(axis=-1, keepdims=True)


def confidence_decision(probabilities, labels, min_confidence=MIN_CONFIDENCE):
    """Keep the winning class only above threshold; otherwise abstain to Quiet."""
    values = np.asarray(probabilities)
    if values.ndim != 1 or len(values) != len(labels):
        raise ValueError("Expected one probability per label.")
    if "Quiet" not in labels:
        raise ValueError("Confidence fallback requires a Quiet class.")
    predicted = int(values.argmax())
    confidence = float(values[predicted])
    accepted = confidence >= min_confidence
    quiet = labels.index("Quiet")
    return predicted, predicted if accepted else quiet, confidence, accepted


def _fit_torch_fixed(name, x, y, class_weights, epochs, seed, eval_data=None, log=print):
    import torch
    import torch.nn as nn
    from .models import make

    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    net = make(name, x.shape[2], int(y.max()) + 1)
    optimizer = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))
    y_tensor = torch.tensor(y, dtype=torch.long)
    if eval_data is not None:
        eval_x, eval_y = eval_data
        eval_y_tensor = torch.tensor(eval_y, dtype=torch.long)
    history = []
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(order), 64):
            indices = order[start:start + 64]
            optimizer.zero_grad()
            loss_fn(net(x[indices]), y_tensor[indices]).backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            train_loss = float(loss_fn(net(x), y_tensor).item())
            eval_loss = float(loss_fn(net(eval_x), eval_y_tensor).item()) if eval_data is not None else None
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": eval_loss})
        if epoch == 0 or (epoch + 1) % 10 == 0:
            log(f"  epoch {epoch + 1:3d}  train loss {train_loss:.4f}" +
                (f"  held-out loss {eval_loss:.4f}" if eval_loss is not None else ""))
    return net, history


def _fit_fold_component(name, train_items, test_items, classes, epochs, seed):
    from .mlp_numpy import MLP

    Xtr, ytr = stack(train_items)
    Xte, yte = stack(test_items)
    ytr = remap_labels(ytr, classes)
    yte = remap_labels(yte, classes)
    class_weights = _class_weights(ytr, len(classes))
    if name == "mlp":
        Ftr, Fte = features(Xtr), features(Xte)
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
        A, B = (Ftr - mu) / sd, (Fte - mu) / sd
        net = MLP([A.shape[1], 64, 32, len(classes)], seed=seed)
        net.fit_fixed(A, ytr, class_weights, epochs=epochs, seed=seed, log=print)
        return net.predict_proba(B), net.history
    import torch
    gstd = float(Xtr.std()) + 1e-6
    xtr = torch.tensor(deep_input(Xtr, gstd))
    xte = torch.tensor(deep_input(Xte, gstd))
    net, history = _fit_torch_fixed(name, xtr, ytr, class_weights, epochs, seed)
    with torch.no_grad():
        probabilities = torch.softmax(net(xte), 1).numpy()
    return probabilities, history


def _metric_bundle(y_true, y_pred, take_ids, classes):
    take_ids = np.asarray(take_ids)
    take_y, take_pred = [], []
    for take_id in np.unique(take_ids):
        indices = np.flatnonzero(take_ids == take_id)
        take_y.append(int(y_true[indices[0]]))
        take_pred.append(int(np.bincount(y_pred[indices], minlength=len(classes)).argmax()))
    return {
        "window": metrics(y_true, y_pred, classes),
        "take": metrics(np.asarray(take_y), np.asarray(take_pred), classes),
    }


def _mean_histories(histories):
    if not histories:
        return []
    history = []
    for epoch in range(max(map(len, histories))):
        rows = [values[epoch] for values in histories if len(values) > epoch]
        history.append({
            "epoch": epoch + 1,
            "train_loss": float(np.mean([row["train_loss"] for row in rows])),
            "val_loss": None,
        })
    return history


def _fold_model_seed(model_name, fold):
    offsets = {"mlp": 0, "cnn1d": 1, "cnnlstm": 2, "transformer": 3}
    return fold * 101 + offsets.get(model_name, 0)


def evaluate_take_folds(items, model_names, epochs, count=3, reference_items=None):
    classes = [CLASSES[k] for k in sorted({item[2] for item in items})]
    all_y, all_take_ids = [], []
    all_probabilities = {name: [] for name in model_names}
    histories = {name: [] for name in model_names}
    fold_iter = matched_take_folds(items, reference_items, count) if reference_items is not None \
        else take_folds(items, count)
    for fold, (raw_train, raw_test) in enumerate(fold_iter, 1):
        floors, fallback = _room_floors(raw_train, {item[5] for item in raw_train + raw_test})
        train = _apply_room_floors(raw_train, floors, fallback)
        test = _apply_room_floors(raw_test, floors, fallback)
        _, y_test = stack(test)
        y_test = remap_labels(y_test, classes)
        take_ids = np.concatenate([np.full(len(item[3]), item[1], dtype=np.int64) for item in test])
        all_y.append(y_test)
        all_take_ids.append(take_ids)
        print(f"  fold {fold}/3: {len(train)} training takes, {len(test)} held-out takes")
        for name in model_names:
            print(f"    fitting {name} for {epochs[name]} fixed epochs")
            probability, history = _fit_fold_component(
                name, train, test, classes, epochs[name], seed=_fold_model_seed(name, fold)
            )
            all_probabilities[name].append(probability)
            histories[name].append(history)
    y_true = np.concatenate(all_y)
    take_ids = np.concatenate(all_take_ids)
    predictions = {
        name: np.concatenate(parts)
        for name, parts in all_probabilities.items()
    }
    output = {
        name: _metric_bundle(y_true, probability.argmax(axis=1), take_ids, classes)
        for name, probability in predictions.items()
    }
    if len(model_names) > 1:
        majority = vote_probabilities([predictions[name] for name in model_names], "majority")
        soft = vote_probabilities([predictions[name] for name in model_names], "soft")
        output["majority_vote"] = _metric_bundle(y_true, majority.argmax(axis=1), take_ids, classes)
        output["soft_vote"] = _metric_bundle(y_true, soft.argmax(axis=1), take_ids, classes)
    return {
        "takes": len({item[1] for item in items}),
        "windows": len(y_true),
        "folds": count,
        "models": output,
        "histories": {name: _mean_histories(values) for name, values in histories.items()},
    }


def _save_final_component(name, stem, items, classes, epochs, evaluation, room_noise_floors):
    from .mlp_numpy import MLP

    X, y = stack(items)
    remap = {CLASSES.index(label): i for i, label in enumerate(classes)}
    y = np.array([remap[k] for k in y], dtype=np.int64)
    class_weights = _class_weights(y, len(classes))
    if name == "mlp":
        F = features(X)
        mu, sd = F.mean(0), F.std(0) + 1e-6
        net = MLP([F.shape[1], 64, 32, len(classes)])
        net.fit_fixed((F - mu) / sd, y, class_weights, epochs=epochs, log=lambda _: None)
        np.savez(os.path.join("models", stem + ".npz"), mu=mu, sd=sd,
                 **{f"W{i}": W for i, W in enumerate(net.W)},
                 **{f"b{i}": b for i, b in enumerate(net.b)})
        component_meta = {"model": "mlp", "feature_names": list(FEATURE_NAMES)}
    else:
        import torch
        gstd = float(X.std()) + 1e-6
        x = torch.tensor(deep_input(X, gstd))
        net, _ = _fit_torch_fixed(name, x, y, class_weights, epochs, seed=700 + len(name),
                                  log=lambda _: None)
        torch.save(net.state_dict(), os.path.join("models", stem + ".pt"))
        component_meta = {"model": name, "gstd": gstd}
    score = evaluation["models"][name]
    meta = {
        **component_meta,
        "classes": classes, "win": WIN, "step": STEP, "fs": FS, "subcarriers": len(USE),
        "cv_folds": 3, "cv_noise_floor_fit": "training Quiet takes only",
        "evaluated_takes": evaluation["takes"], "evaluated_windows": evaluation["windows"],
        "take_accuracy": score["take"]["accuracy"], "final_epochs": epochs,
        "room_noise_floors": {room: float(nf) for room, nf in room_noise_floors.items() if nf is not None},
        "trained_on_synthetic_only": all(item[4] for item in items),
        **score["window"], "history": evaluation["histories"][name],
    }
    with open(os.path.join("models", stem + ".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


def _comparison_summary(result, keys):
    return {
        "takes": result["takes"],
        "folds": result["folds"],
        "windows": result["windows"],
        "models": {
            key: {
                "window_accuracy": result["models"][key]["window"]["accuracy"],
                "window_macro_precision": result["models"][key]["window"]["macro_precision"],
                "window_macro_f1": result["models"][key]["window"]["macro_f1"],
                "take_accuracy": result["models"][key]["take"]["accuracy"],
                "take_macro_precision": result["models"][key]["take"]["macro_precision"],
                "take_macro_f1": result["models"][key]["take"]["macro_f1"],
            }
            for key in keys
        },
    }


def run_matched_training(items, room_noise_floors, epochs_override=0, ensemble=True):
    model_names = ["mlp", "cnn1d", "cnnlstm"] if ensemble else ["mlp"]
    epochs = {
        "mlp": epochs_override or 60,
        "cnn1d": epochs_override or 25,
        "cnnlstm": epochs_override or 25,
    }
    old_items = earliest_takes(items, 3)
    print("== matched evaluation: 15 original takes, held-out take remains unseen ==")
    old_matched = evaluate_take_folds(old_items, model_names, epochs, count=3,
                                      reference_items=old_items)
    print("== matched evaluation: all 25 training takes, same held-out originals ==")
    expanded_matched = evaluate_take_folds(items, model_names, epochs, count=3,
                                           reference_items=old_items)
    print("== all-25-take three-fold out-of-fold evaluation ==")
    full_cv = evaluate_take_folds(items, model_names, epochs, count=3)
    keys = list(full_cv["models"])
    comparison = {
        "protocol": "paired 3-fold chronological, stratified by class; same original test takes in each data-size run",
        "baseline_selection": "earliest three recordings per class",
        "preprocessing": {
            "spike_filter": "Hampel, radius 5, threshold 3 MAD",
            "subcarriers": len(USE),
            "room_noise_floor": "training Quiet takes only, recomputed per fold",
            "feature_scaling": "fit on training windows only",
            "training_epochs": epochs,
        },
        "earliest_15": _comparison_summary(old_matched, keys),
        "all_25_same_test_takes": _comparison_summary(expanded_matched, keys),
        "all_25_three_fold_cv": _comparison_summary(full_cv, keys),
    }
    os.makedirs("models", exist_ok=True)
    with open(os.path.join("models", "training_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=1)

    if ensemble:
        for name in model_names:
            _save_final_component(name, "ensemble_" + name, items,
                                  [CLASSES[k] for k in sorted({item[2] for item in items})],
                                  epochs[name], full_cv, room_noise_floors)
        selected = full_cv["models"]["majority_vote"]
        meta = {
            "model": "ensemble",
            "components": ["ensemble_mlp.json", "ensemble_cnn1d.json", "ensemble_cnnlstm.json"],
            "vote_method": "per-window majority; mean-probability tie-break",
            "classes": [CLASSES[k] for k in sorted({item[2] for item in items})],
            "win": WIN, "step": STEP, "fs": FS, "subcarriers": len(USE),
            "cv_folds": 3, "cv_noise_floor_fit": "training Quiet takes only",
            "evaluated_takes": full_cv["takes"], "evaluated_windows": full_cv["windows"],
            "take_accuracy": selected["take"]["accuracy"],
            "room_noise_floors": {room: float(nf) for room, nf in room_noise_floors.items() if nf is not None},
            "trained_on_synthetic_only": all(item[4] for item in items),
            "candidate_metrics": full_cv["models"],
            "matched_comparison": {
                "earliest_15": comparison["earliest_15"],
                "all_25_same_test_takes": comparison["all_25_same_test_takes"],
            },
            "history_kind": "held-out-fold",
            "history_label": "MLP member",
            "history": full_cv["histories"]["mlp"],
            **selected["window"],
        }
        with open(os.path.join("models", "ensemble.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
    else:
        _save_final_component("mlp", "mlp", items,
                              [CLASSES[k] for k in sorted({item[2] for item in items})],
                              epochs["mlp"], full_cv, room_noise_floors)

    for key in keys:
        old_score = old_matched["models"][key]["window"]
        added_score = expanded_matched["models"][key]["window"]
        full_score = full_cv["models"][key]["window"]
        print(f"{key}: same original tests, 15-train accuracy {old_score['accuracy']*100:.1f}% / "
              f"25-train {added_score['accuracy']*100:.1f}% / all-25 OOF {full_score['accuracy']*100:.1f}%")
    if ensemble:
        print("  active predictor: three-model majority vote (MLP + 1D-CNN + CNN-LSTM)")
    print("  matched comparison saved to models/training_comparison.json")
    return meta if ensemble else full_cv


def run_mlp_cv(items, epochs, room_noise_floors):
    """Evaluate by held-out recording, then fit the deployable model on all recordings."""
    from .mlp_numpy import MLP

    classes = [CLASSES[k] for k in sorted({i[2] for i in items})]
    missing = [label for label in STARTER_CLASSES if CLASSES.index(label) not in {i[2] for i in items}]
    if missing:
        raise SystemExit("Missing starter-class recordings: " + ", ".join(missing))
    remap = {CLASSES.index(label): i for i, label in enumerate(classes)}
    grouped = {
        CLASSES.index(label): sorted((i for i in items if i[2] == CLASSES.index(label)), key=lambda i: i[1])
        for label in classes
    }
    folds = min(len(grouped[k]) for k in grouped)
    if folds < 3:
        raise SystemExit("Take-level cross-validation needs at least 3 separate takes per class.")

    y_oof, p_oof, y_takes, p_takes, histories, importances, best_epochs = [], [], [], [], [], [], []
    for fold in range(folds):
        raw_tr = [item for k in grouped for i, item in enumerate(grouped[k]) if i != fold]
        raw_va = [grouped[k][fold] for k in grouped]
        fold_floors, fold_fallback = _room_floors(raw_tr, {item[5] for item in raw_tr + raw_va})
        tr = _apply_room_floors(raw_tr, fold_floors, fold_fallback)
        va = _apply_room_floors(raw_va, fold_floors, fold_fallback)
        Xtr, ytr = stack(tr); Xva, yva = stack(va)
        ytr = np.array([remap[k] for k in ytr]); yva = np.array([remap[k] for k in yva])
        Ftr, Fva = features(Xtr), features(Xva)
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
        A, B = (Ftr - mu) / sd, (Fva - mu) / sd
        net = MLP([A.shape[1], 64, 32, len(classes)], seed=fold)
        print(f"  fold {fold + 1}/{folds}: {len(tr)} train takes, {len(va)} held-out takes")
        net.fit(A, ytr, B, yva, _class_weights(ytr, len(classes)), epochs=epochs, log=print)
        pred = net.predict_proba(B).argmax(1)
        y_oof.extend(yva.tolist()); p_oof.extend(pred.tolist())
        offset = 0
        for item in va:
            end = offset + len(item[3])
            y_takes.append(remap[item[2]])
            p_takes.append(int(np.bincount(pred[offset:end], minlength=len(classes)).argmax()))
            offset = end
        histories.append(net.history); best_epochs.append(len(net.history))
        importances.append(permutation_importance(net, B, yva, FEATURE_NAMES, seed=fold, repeats=10))

    history = []
    for ep in range(max(map(len, histories))):
        rows = [h[ep] for h in histories if len(h) > ep]
        history.append({
            "epoch": ep + 1,
            "train_loss": float(np.mean([r["train_loss"] for r in rows])),
            "val_loss": float(np.mean([r["val_loss"] for r in rows])),
        })
    importance = []
    for name in FEATURE_NAMES:
        values = [next(x["accuracy_drop"] for x in fold_scores if x["name"] == name) for fold_scores in importances]
        importance.append({"name": name, "accuracy_drop": float(np.mean(values))})
    importance.sort(key=lambda x: x["accuracy_drop"], reverse=True)

    Xall, yall = stack(items)
    yall = np.array([remap[k] for k in yall])
    Fall = features(Xall)
    mu, sd = Fall.mean(0), Fall.std(0) + 1e-6
    Aall = (Fall - mu) / sd
    final_epochs = max(1, int(round(float(np.median(best_epochs)))))
    net = MLP([Aall.shape[1], 64, 32, len(classes)])
    net.fit(Aall, yall, Aall, yall, _class_weights(yall, len(classes)),
            epochs=final_epochs, patience=final_epochs + 1, log=lambda _: None)
    np.savez("models/mlp.npz", mu=mu, sd=sd,
             **{f"W{i}": W for i, W in enumerate(net.W)},
             **{f"b{i}": b for i, b in enumerate(net.b)})

    meta = {
        "model": "mlp", "classes": classes, "win": WIN, "step": STEP, "fs": FS,
        "subcarriers": len(USE), "feature_names": list(FEATURE_NAMES),
        "feature_importance": importance, "feature_importance_method": "take-level cross-validation permutation accuracy drop",
        "cv_folds": folds, "cv_noise_floor_fit": "training Quiet takes only",
        "evaluated_takes": len(items), "evaluated_windows": len(y_oof),
        "take_accuracy": float(np.mean(np.asarray(y_takes) == np.asarray(p_takes))),
        "final_epochs": final_epochs,
        "room_noise_floors": {room: float(nf) for room, nf in room_noise_floors.items() if nf is not None},
        "trained_on_synthetic_only": all(i[4] for i in items),
        **metrics(np.asarray(y_oof), np.asarray(p_oof), classes),
        "history": history,
    }
    with open("models/mlp.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"mlp: {folds}-fold take-CV accuracy {meta['accuracy']*100:.1f}%  macro-F1 {meta['macro_f1']*100:.1f}%")
    print(f"  take-majority accuracy {meta['take_accuracy']*100:.1f}% ({len(y_takes)} held-out takes)")
    print("  most important:", ", ".join(x["name"] for x in importance[:5]))
    print(f"  final model trained on all {len(items)} takes for {final_epochs} epochs")
    return meta


def run_single_temporal(items, room_noise_floors, model_name="cnnlstm", epochs=50):
    """Evaluate a single temporal model on held-out takes, then fit it on all takes."""
    if model_name not in ("cnn1d", "cnnlstm"):
        raise ValueError(f"Unsupported single temporal model: {model_name}")
    classes = [CLASSES[k] for k in sorted({item[2] for item in items})]
    grouped = {label: {item[1] for item in items if item[2] == CLASSES.index(label)}
               for label in classes}
    insufficient = [label for label, takes in grouped.items() if len(takes) < 3]
    if insufficient:
        raise SystemExit("Need at least 3 separate takes per selected class: " + ", ".join(insufficient))
    print(f"== 3-fold take-level evaluation for the single {model_name} ({len(items)} takes)")
    evaluation = evaluate_take_folds(items, [model_name], {model_name: epochs}, count=3)
    meta = _save_final_component(
        model_name, "cnn1d", items, classes, epochs, evaluation, room_noise_floors
    )
    score = evaluation["models"][model_name]
    print(f"{model_name}: held-out window accuracy {score['window']['accuracy'] * 100:.1f}%  "
          f"macro-F1 {score['window']['macro_f1'] * 100:.1f}%")
    print(f"  held-out take accuracy {score['take']['accuracy'] * 100:.1f}%")
    print(f"  final {model_name} trained on all {len(items)} takes; saved to models/cnn1d.json")
    return meta


def save_room_profile(room_noise_floors):
    known = [nf for nf in room_noise_floors.values() if nf is not None]
    if len(room_noise_floors) == 1 and len(known) == 1:
        with open("models/room_profile.json", "w", encoding="utf-8") as f:
            json.dump({"nf": float(known[0])}, f)
        print(f"  saved training room noise floor ({known[0]:.3f}) for live inference")
    elif len(known) > 1:
        print("  multiple rooms found; keeping the live room profile unchanged")


def run(name, tr, va, te, epochs):
    train_floors, fallback = _room_floors(tr, {item[5] for item in tr + va + te})
    tr = _apply_room_floors(tr, train_floors, fallback)
    va = _apply_room_floors(va, train_floors, fallback)
    te = _apply_room_floors(te, train_floors, fallback)
    classes = [CLASSES[k] for k in sorted({i[2] for i in tr + va + te})]
    remap = {CLASSES.index(c): i for i, c in enumerate(classes)}
    Xtr, ytr = stack(tr); Xva, yva = stack(va); Xte, yte = stack(te)
    ytr = np.array([remap[k] for k in ytr]); yva = np.array([remap[k] for k in yva]); yte = np.array([remap[k] for k in yte])
    K = len(classes); cnt = np.bincount(ytr, minlength=K) + 1
    cw = (cnt.sum() / (K * cnt))
    if "Person falling" in classes: cw[classes.index("Person falling")] *= 2
    meta = {"model": name, "classes": classes, "win": WIN, "step": STEP, "fs": FS,
            "subcarriers": len(USE), "trained_on_synthetic_only": all(i[4] for i in tr + va + te),
            "room_noise_floors": {room: float(nf) for room, nf in train_floors.items()}}
    history = []
    if name == "mlp":
        from .mlp_numpy import MLP
        Ftr, Fva, Fte = features(Xtr), features(Xva), features(Xte)
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
        net = MLP([Ftr.shape[1], 64, 32, K]).fit((Ftr - mu) / sd, ytr, (Fva - mu) / sd, yva, cw, epochs=epochs)
        history = net.history
        scaled_test = (Fte - mu) / sd
        pred = net.predict_proba(scaled_test).argmax(1)
        meta["feature_names"] = list(FEATURE_NAMES)
        meta["feature_importance"] = permutation_importance(net, scaled_test, yte, FEATURE_NAMES)
        meta["feature_importance_method"] = "held-out window permutation accuracy drop"
        meta["evaluated_takes"] = len(te)
        meta["evaluated_windows"] = len(yte)
        np.savez("models/mlp.npz", mu=mu, sd=sd, **{f"W{i}": W for i, W in enumerate(net.W)}, **{f"b{i}": b for i, b in enumerate(net.b)})
    else:
        import torch, torch.nn as nn
        from .models import make
        g = float(Xtr.std()) + 1e-6; meta["gstd"] = g
        T = lambda X: torch.tensor(deep_input(X, g))
        xtr, xva, xte = T(Xtr), T(Xva), T(Xte)
        net = make(name, xtr.shape[2], K); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
        lossf = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32)); ytr_t = torch.tensor(ytr)
        best, bs, bad = 1e9, None, 0
        for ep in range(epochs):
            net.train(); idx = torch.randperm(len(xtr))
            for k in range(0, len(idx), 64):
                j = idx[k:k + 64]; opt.zero_grad(); lossf(net(xtr[j]), ytr_t[j]).backward(); opt.step()
            net.eval()
            with torch.no_grad():
                tl = lossf(net(xtr), ytr_t).item()
                vl = lossf(net(xva), torch.tensor(yva)).item()
            history.append({"epoch": ep + 1, "train_loss": tl, "val_loss": vl})
            if vl < best - 1e-4: best, bs, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 8: break
            if ep % 5 == 0: print(f"  epoch {ep + 1:3d}  train loss {tl:.4f}  val loss {vl:.4f}")
        net.load_state_dict(bs); net.eval()
        with torch.no_grad(): pred = net(xte).argmax(1).numpy()
        torch.save(net.state_dict(), f"models/{name}.pt")
    meta.update(metrics(yte, pred, classes)); meta["history"] = history
    json.dump(meta, open(f"models/{name}.json", "w"), indent=1)
    print(f"{name}: test accuracy {meta['accuracy']*100:.1f}%  macro-F1 {meta['macro_f1']*100:.1f}%  fall recall {meta['fall_recall']}  false falls/h {meta['false_fall_alarms_per_hour']:.2f}")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data"); ap.add_argument("--model", default="cnn1d"); ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--classes", default=",".join(BASELINE_CLASSES),
                    help="comma-separated classes (default: Quiet,Person walking,Person clapping)")
    a = ap.parse_args(); os.makedirs("models", exist_ok=True)
    try:
        selected_classes = parse_class_selection(a.classes)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    items, room_noise_floors = load(a.data, return_room_noise_floors=True, classes=selected_classes)
    if not items: raise SystemExit("No data files found. Record some (collect.py) or make synthetic ones (python -m aeris.synth).")
    os.makedirs("models", exist_ok=True)
    persons = {i[0] for i in items}
    if a.model == "ensemble" and len(persons) != 1:
        raise SystemExit("The matched ensemble comparison currently expects one participant; use --model all for the person-held-out workflow.")
    if a.model in ("ensemble", "mlp") and len(persons) == 1:
        print(f"== matched training/evaluation for {len(items)} whole takes")
        run_matched_training(items, room_noise_floors, a.epochs, ensemble=a.model == "ensemble")
    elif a.model in ("cnn1d", "cnnlstm") and len(persons) == 1:
        default_epochs = 50
        run_single_temporal(items, room_noise_floors, a.model, a.epochs or default_epochs)
    elif a.model in ("mlp", "all") and len(persons) == 1:
        print("== training mlp with take-level cross-validation")
        run_mlp_cv(items, a.epochs or 300, room_noise_floors)
        models = ["cnn1d", "cnnlstm", "transformer"] if a.model == "all" else []
        if models:
            tr, va, te = split(items)
            for m in models:
                print("== training", m)
                try: run(m, tr, va, te, a.epochs or 40)
                except ImportError as e: print("  skipped:", e)
    else:
        tr, va, te = split(items)
        models = ["mlp", "cnn1d", "cnnlstm", "transformer"] if a.model == "all" else [a.model]
        for m in models:
            print("== training", m)
            try: run(m, tr, va, te, a.epochs or (300 if m == "mlp" else 40))
            except ImportError as e: print("  skipped:", e)
    save_room_profile(room_noise_floors)
