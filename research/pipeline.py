"""Shared data preparation, training and scoring for the Aeris movement model."""
import glob, os, sys
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "host"))
from aeris.models import make
from aeris.preprocess import hampel

LABELS = ["Quiet", "Walking", "Clapping", "Squatting", "Jumping"]
BINS = list(range(1, 27)) + list(range(38, 64))     # the 52 subcarriers that carry signal

class Net(nn.Module):
    """A model from aeris.models, fed [batch, 52 subcarriers, 192 readings]."""
    def __init__(self, name="cnn1d"):
        super().__init__(); self.cnn = make(name, 52, 5)
        if name == "transformer":                   # position table sized for 192 readings
            self.cnn.p = nn.Parameter(torch.zeros(1, 192, 64))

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
        a = hampel(np.stack([np.interp(grid, t, d[:, 2 + b]) for b in BINS], 1).astype(np.float32))
        cls = LABELS.index(name[-2].capitalize())
        label.append(cls); session.append(int(int(name[-1]) > 1797075000000))
        for s in range(0, len(a) - 191, 64):
            X.append(a[s:s + 192]); y.append(cls); take.append(n)
    return prepare(np.stack(X)), np.array(y), np.array(take), np.array(label), np.array(session)

def fit(model, X, y, train, epochs=12, rate=3e-3):
    size = min(64, len(train)); steps = len(train) // size
    opt = torch.optim.AdamW(model.parameters(), rate / 3, weight_decay=.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=epochs * steps)
    loss = nn.CrossEntropyLoss(label_smoothing=.05)
    for _ in range(epochs):
        model.train(); order = np.random.permutation(train)
        for k in range(steps):
            i = order[k * size:(k + 1) * size]
            x = torch.roll(X[i], int(np.random.randint(-24, 25)), 2) * (1 + .15 * torch.randn(len(i), 52, 1))
            opt.zero_grad(); loss(model(x), torch.from_numpy(y[i])).backward(); opt.step(); sch.step()
    return model

def evaluate(model, X, y, take, test_takes):
    model.eval(); truth, guess, whole = [], [], []
    with torch.no_grad():
        for t in test_takes:
            i = np.flatnonzero(take == t); p = model(X[i]).softmax(1).numpy()
            truth += list(y[i]); guess += list(p.argmax(1)); whole.append(p.mean(0).argmax() == y[i[0]])
    return truth, guess, whole

def score(truth, guess, whole):
    cm = np.zeros((5, 5), int); np.add.at(cm, (np.array(truth), np.array(guess)), 1)
    hit, predicted, actual = np.diag(cm), np.maximum(cm.sum(0), 1), np.maximum(cm.sum(1), 1)
    f1 = 2 * hit / np.maximum(cm.sum(0) + cm.sum(1), 1)
    return dict(window=float(hit.sum() / cm.sum()), macro_precision=float((hit / predicted).mean()),
                macro_recall=float((hit / actual).mean()), macro_f1=float(f1.mean()),
                take=float(np.mean(whole)), windows=int(cm.sum()), takes=len(whole), confusion=cm.tolist(),
                per_class=[dict(name=n, precision=float(hit[c] / predicted[c]), recall=float(hit[c] / actual[c]))
                           for c, n in enumerate(LABELS)])

def splits(label, session):
    """The two protocols: stratified 5-fold over takes, and train on one session, test on the other."""
    takes = np.arange(len(label))
    order, fold = np.random.RandomState(3).permutation(len(label)), np.empty(len(label), int)
    for c in range(5):
        fold[order[label[order] == c]] = np.arange((label == c).sum()) % 5
    return {"five_fold": [(takes[fold != k], takes[fold == k]) for k in range(5)],
            "across_sessions": [(takes[session == s], takes[session != s]) for s in (0, 1)]}
