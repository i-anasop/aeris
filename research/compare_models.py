"""Compare the four networks on the same splits. Run from the repository root:
    python research/compare_models.py "path/to/recordings"
"""
import json, os, sys
import numpy as np, torch
from pipeline import Net, mine, fit, evaluate, score, splits
from aeris.mlp_numpy import MLP

X, y, take, label, session = mine(sys.argv[1])
# the from-scratch NumPy MLP uses two hand-made features per subcarrier: spread and mean step size
F = np.concatenate([X.std(2).numpy(), X.diff(dim=2).abs().mean(2).numpy()], 1).astype(np.float64)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
results = json.load(open(out)) if os.path.exists(out) else {}
for name in sys.argv[2:] or ["mlp", "cnn1d", "cnnlstm", "transformer"]:
    for protocol, parts in splits(label, session).items():
        truth, guess, whole = [], [], []
        for train_takes, test_takes in parts:
            torch.manual_seed(0); np.random.seed(0)
            train = np.flatnonzero(np.isin(take, train_takes))
            if name == "mlp":
                mean, std = F[train].mean(0), F[train].std(0) + 1e-6
                Z = (F - mean) / std
                net = MLP([104, 64, 32, 5]); net.fit_fixed(Z[train], y[train], epochs=60, log=lambda *_: None)
                for t in test_takes:
                    i = np.flatnonzero(take == t); p = net.predict_proba(Z[i])
                    truth += list(y[i]); guess += list(p.argmax(1)); whole.append(p.mean(0).argmax() == y[i[0]])
            else:
                net = fit(Net(name), X, y, train)
                t_, g_, w_ = evaluate(net, X, y, take, test_takes); truth += t_; guess += g_; whole += w_
        r = score(truth, guess, whole)
        if name != "mlp":
            r["parameters"] = sum(p.numel() for p in Net(name).parameters())
        else:
            r["parameters"] = sum(w.size for w in net.W) + sum(b.size for b in net.b)
        results[f"{name}:{protocol}"] = r
        json.dump(results, open(out, "w"), indent=1)
        print(name, protocol, {k: round(r[k], 3) for k in ("window", "macro_precision", "macro_recall", "macro_f1", "take")}, r["parameters"], flush=True)
