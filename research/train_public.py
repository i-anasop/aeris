"""Public-dataset experiments (Lim & Ong ESP32 CSI, CC BY 4.0). Run from the repository root:
    python research/train_public.py --data ../dataset
Protocols: same people (random trial split), new people (7 and 8 held out), new room
(Environment 3 held out), and new people after adapting with a few of their own trials."""
import argparse, copy, csv, glob, json, os, re, sys
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "host"))
from aeris.preprocess import hampel

FIVE = {"standing": "Standing", "walk from center to Rx": "Walking", "walk from center to Tx": "Walking",
        "squatting": "Squatting", "jumping jack": "Jumping jack", "hand swing": "Hand swing"}

def read(path):
    """One trial as [T,52] amplitudes, resampled to 100 readings per second."""
    amps, stamps = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            v = np.fromstring(row["data"].strip("[]"), sep=",", dtype=np.float32)
            if v.size != 104: continue  # the files hold 52 subcarriers as (imaginary, real) pairs
            stamps.append(int(row["local_timestamp"])); amps.append(np.hypot(v[0::2], v[1::2]))
    # ESP32 microsecond counter; the text timestamps are damaged in some files
    gaps = np.diff(np.asarray(stamps, np.int64)) % 2**32
    gaps[gaps > 1_000_000] = 30_000  # out-of-order or restarted counter: assume the usual 30 ms
    t = np.concatenate([[0], np.cumsum(gaps)]) / 1e6
    a = np.asarray(amps)
    t, keep = np.unique(t, return_index=True); a = a[keep]
    grid = np.arange(0, t[-1], 0.01)
    return np.stack([np.interp(grid, t, a[:, c]) for c in range(a.shape[1])], 1).astype(np.float32)

def load(root, cache):
    """Every trial as [192 samples, 52 subcarriers]: about 6 s at the recorded rate."""
    if not os.path.exists(cache):
        X, act, env, sub = [], [], [], []
        for p in sorted(glob.glob(os.path.join(root, "Environment *", "*", "*.csv"))):
            x = read(p)[::3]
            x = x[:192] if len(x) >= 192 else np.pad(x, ((0, 192 - len(x)), (0, 0)), mode="edge")
            e, s = map(int, re.match(r"E(\d+)_S(\d+)_", os.path.basename(p)).groups())
            X.append(hampel(x).astype(np.float32)); act.append(os.path.basename(os.path.dirname(p)))
            env.append(e); sub.append(s)
        np.savez(cache, x=np.stack(X), act=act, env=env, sub=sub)
    z = np.load(cache)
    return z["x"], z["act"], z["env"], z["sub"]

def prepare(x):
    x = x / (x.mean(2, keepdims=True) + 1e-6)              # cancels receiver gain jumps
    x = x - x.mean(1, keepdims=True)
    x = x / (x.std(1, keepdims=True).mean(2, keepdims=True) + 1e-6)
    return torch.from_numpy(x / x.std()).transpose(1, 2)

def network(classes):
    block = lambda i, o: [nn.Conv1d(i, o, 7, padding=3), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(.15)]
    return nn.Sequential(*block(52, 64), *block(64, 96), *block(96, 128), nn.AdaptiveMaxPool1d(1),
                         nn.Flatten(), nn.Dropout(.4), nn.Linear(128, classes))

def accuracy(model, X, y, idx):
    model.eval()
    with torch.no_grad():
        return float((model(X[idx]).argmax(1).numpy() == y[idx]).mean())

def fit(model, X, y, train, val, epochs, rate):
    """Train, keeping the epoch with the best validation accuracy (last epoch if val is None)."""
    size = min(64, len(train)); steps = len(train) // size
    opt = torch.optim.AdamW(model.parameters(), rate / 3, weight_decay=.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=epochs * steps)
    loss = nn.CrossEntropyLoss(label_smoothing=.05); best, state = -1, None
    for _ in range(epochs):
        model.train(); order = np.random.permutation(train)
        for k in range(steps):
            i = order[k * size:(k + 1) * size]
            x = torch.roll(X[i], int(np.random.randint(-24, 25)), 2) * (1 + .15 * torch.randn(len(i), 52, 1))
            opt.zero_grad(); loss(model(x), torch.from_numpy(y[i])).backward(); opt.step(); sch.step()
        if val is not None:
            score = accuracy(model, X, y, val)
            if score > best: best, state = score, copy.deepcopy(model.state_dict())
    if state: model.load_state_dict(state)
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--cache", default="public_trials.npz")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--out", default="research/results.json")
    ap.add_argument("--classes", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--splits", nargs="+", default=["same_people", "new_people", "new_room"])
    a = ap.parse_args()
    R, act, env, sub = load(a.data, a.cache); X = prepare(R); results = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for count in a.classes:
        lab = np.array([FIVE.get(n, "") for n in act]) if count == 5 else act
        names = sorted(set(lab) - {""}); y = np.array([names.index(n) if n else -1 for n in lab])
        use = y >= 0; rnd = np.random.RandomState(1).rand(len(y))
        splits = {"same_people": (rnd > .85, (rnd > .7) & (rnd <= .85)),
                  "new_people": (np.isin(sub, [7, 8]), sub == 6),
                  "new_room": (env == 3, (env != 3) & (sub == 6))}
        for name, (test, val) in splits.items():
            if name not in a.splits: continue
            torch.manual_seed(0); np.random.seed(0)
            tr, va, te = (np.flatnonzero(use & m) for m in (~test & ~val, val, test))
            model = fit(network(len(names)), X, y, tr, va, a.epochs, 3e-3)
            results[f"{count}class_{name}"] = dict(accuracy=accuracy(model, X, y, te), train=len(tr), test=len(te))
            print(count, name, results[f"{count}class_{name}"], flush=True)
            if name == "new_room":   # adapt inside the unseen room with a few trials per person
                for shots in (2, 5):
                    hits = total = 0
                    for person in np.unique(sub[env == 3]):
                        own = np.flatnonzero(use & (sub == person) & (env == 3))
                        own = np.random.RandomState(int(person)).permutation(own)
                        few = np.concatenate([own[y[own] == c][:shots] for c in range(len(names))])
                        rest = np.setdiff1d(own, np.concatenate([own[y[own] == c][:5] for c in range(len(names))]))
                        tuned = fit(copy.deepcopy(model), X, y, few, None, 15, 1e-3)
                        hits += accuracy(tuned, X, y, rest) * len(rest); total += len(rest)
                    results[f"{count}class_new_room_plus_{shots}"] = dict(accuracy=hits / total, test=total)
                    print(count, shots, results[f"{count}class_new_room_plus_{shots}"], flush=True)
            if name != "new_people": continue
            for shots in (2, 5):        # adapt to each new person in each room with a few of their trials
                hits = total = 0
                for person in (7, 8):
                    for room in (1, 2, 3):
                        own = np.flatnonzero(use & (sub == person) & (env == room))
                        own = np.random.RandomState(person * 10 + room).permutation(own)
                        few = np.concatenate([own[y[own] == c][:shots] for c in range(len(names))])
                        rest = np.setdiff1d(own, np.concatenate([own[y[own] == c][:5] for c in range(len(names))]))
                        if not len(rest): continue
                        tuned = fit(copy.deepcopy(model), X, y, few, None, 15, 1e-3)
                        hits += accuracy(tuned, X, y, rest) * len(rest); total += len(rest)
                if total:
                    results[f"{count}class_new_people_plus_{shots}"] = dict(accuracy=hits / total, test=total)
                    print(count, shots, results[f"{count}class_new_people_plus_{shots}"], flush=True)
            json.dump(results, open(a.out, "w"), indent=1)
        json.dump(results, open(a.out, "w"), indent=1)

if __name__ == "__main__": main()
