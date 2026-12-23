"""Compare training on Aeris recordings alone with pretraining on the public dataset first.
    python research/finetune.py --public ../dataset --mine "../ds2/Aeris Personal Recordings"
Writes research/finetune_results.json and the live model host/pretrained/aeris_v2.pt."""
import argparse, copy, glob, json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "host"))
from train_public import load, fit, FIVE
from aeris.models import make
from aeris.preprocess import hampel
from aeris.config import STARTER_CLASSES

LABELS = ["Quiet", "Walking", "Clapping", "Squatting", "Jumping"]
FROM_PUBLIC = {"Standing": 0, "Walking": 1, "Hand swing": 2, "Squatting": 3, "Jumping jack": 4}
BINS = list(range(1, 27)) + list(range(38, 64))     # the 52 subcarriers that carry signal

class Net(torch.nn.Module):
    """The project's CNN1D, fed [batch, 52 subcarriers, 192 readings]."""
    def __init__(self):
        super().__init__(); self.cnn = make("cnn1d", 52, 5)

    def forward(self, x):
        return self.cnn(x.transpose(1, 2))

def prepare(x):
    """Per-window normalisation with no dataset statistics, so live windows are treated identically."""
    x = x / (x.mean(2, keepdims=True) + 1e-6)
    x = x - x.mean(1, keepdims=True)
    x = x / (x.std(1, keepdims=True).mean(2, keepdims=True) + 1e-6)
    return torch.from_numpy(x).transpose(1, 2)

def mine(folder):
    """Each take as overlapping windows of 192 readings at 33 Hz (about 6 s)."""
    X, y, take, label, session = [], [], [], [], []
    for n, path in enumerate(sorted(glob.glob(os.path.join(folder, "*.csv")))):
        name = os.path.basename(path)[:-4].split("_")
        d = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=np.float64)
        t = (d[:, 0] - d[0, 0]) / 1000
        grid = np.arange(0, t[-1], 0.03)
        a = np.stack([np.interp(grid, t, d[:, 2 + b]) for b in BINS], 1).astype(np.float32)
        a = hampel(a)
        cls = LABELS.index(name[-2].capitalize())
        label.append(cls); session.append(int(int(name[-1]) > 1797075000000))
        for s in range(0, len(a) - 191, 64):
            X.append(a[s:s + 192]); y.append(cls); take.append(n)
    return prepare(np.stack(X)), np.array(y), np.array(take), np.array(label), np.array(session)

def evaluate(model, X, y, take, test_takes):
    model.eval(); truth, guess, whole = [], [], []
    with torch.no_grad():
        for t in test_takes:
            i = np.flatnonzero(take == t); p = model(X[i]).softmax(1).numpy()
            truth += list(y[i]); guess += list(p.argmax(1)); whole.append(p.mean(0).argmax() == y[i[0]])
    return truth, guess, whole

def score(truth, guess, whole):
    truth, guess = np.array(truth), np.array(guess)
    f1 = [2 * ((truth == c) & (guess == c)).sum() / max((truth == c).sum() + (guess == c).sum(), 1) for c in range(5)]
    return dict(window=float((truth == guess).mean()), macro_f1=float(np.mean(f1)), take=float(np.mean(whole)),
                windows=len(truth), takes=len(whole))

def per_class(truth, guess):
    truth, guess = np.array(truth), np.array(guess)
    return [dict(name=n, precision=float(((truth == c) & (guess == c)).sum() / max((guess == c).sum(), 1)),
                 recall=float(((truth == c) & (guess == c)).sum() / max((truth == c).sum(), 1)))
            for c, n in enumerate(LABELS)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", required=True); ap.add_argument("--mine", required=True)
    ap.add_argument("--cache", default="public_trials.npz")
    a = ap.parse_args()
    R, act, env, sub = load(a.public, a.cache)
    py = np.array([FROM_PUBLIC.get(FIVE.get(n, ""), -1) for n in act])
    keep = np.flatnonzero(py >= 0); PX, py = prepare(R[keep]), py[keep]; del R
    torch.manual_seed(0); np.random.seed(0)
    base = fit(Net(), PX, py, np.arange(len(py)), None, 15, 3e-3); del PX
    X, y, take, label, session = mine(a.mine)
    takes = np.arange(len(label))
    order = np.random.RandomState(3).permutation(len(label))
    fold = np.empty(len(label), int)
    for c in range(5):
        fold[order[label[order] == c]] = np.arange((label == c).sum()) % 5
    protocols = {"five_fold": [(takes[fold != k], takes[fold == k]) for k in range(5)],
                 "across_sessions": [(takes[session == s], takes[session != s]) for s in (0, 1)]}
    results = {"public_only": score(*evaluate(base, X, y, take, takes))}
    for name, splits in protocols.items():
        for method, rate in (("mine_only", 3e-3), ("pretrained_then_mine", 1e-3)):
            truth, guess, whole = [], [], []
            for train_takes, test_takes in splits:
                torch.manual_seed(0); np.random.seed(0)
                model = Net() if method == "mine_only" else copy.deepcopy(base)
                fit(model, X, y, np.flatnonzero(np.isin(take, train_takes)), None, 12, rate)
                t, g, w = evaluate(model, X, y, take, test_takes); truth += t; guess += g; whole += w
            results[f"{name}:{method}"] = score(truth, guess, whole)
            results[f"{name}:{method}"]["per_class"] = per_class(truth, guess)
            print(name, method, results[f"{name}:{method}"], flush=True)
    print("public_only", results["public_only"])
    json.dump(results, open(os.path.join(HERE, "finetune_results.json"), "w"), indent=1)
    # Deployed model: the method that scored best, trained on every take. Reported scores are the cross-session ones.
    torch.manual_seed(0); np.random.seed(0)
    final = fit(Net(), X, y, np.arange(len(y)), None, 12, 3e-3)
    held = results["across_sessions:mine_only"]
    meta = dict(model="cnn1d", input_version=2, classes=list(STARTER_CLASSES), accuracy=held["window"], macro_f1=held["macro_f1"], per_class=held["per_class"],
                evaluated_takes=held["takes"], evaluated_windows=held["windows"], final_epochs=12,
                history=[], trained_on_synthetic_only=False,
                evaluation="trained on one recording session, tested on the other; one person, one room")
    os.makedirs(os.path.join(HERE, "..", "host", "pretrained"), exist_ok=True)
    torch.save(dict(state_dict=final.cnn.state_dict(), metadata=meta),
               os.path.join(HERE, "..", "host", "pretrained", "aeris_v2.pt"))

if __name__ == "__main__":
    main()
