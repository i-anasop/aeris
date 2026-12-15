"""MLP written from scratch in NumPy: forward pass, backpropagation, Adam, gradient check.
This is the ANN baseline for the course project (no deep-learning library used)."""
import numpy as np


class MLP:
    def __init__(s, sizes, seed=0, l2=1e-4):
        r = np.random.default_rng(seed)
        s.W = [r.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]   # He init
        s.b = [np.zeros(b) for b in sizes[1:]]
        s.l2 = l2
        s.history = []

    def forward(s, X):
        s.a = [X]; h = X
        for i, (W, b) in enumerate(zip(s.W, s.b)):
            z = h @ W + b
            h = z if i == len(s.W) - 1 else np.maximum(z, 0)          # ReLU on hidden layers
            s.a.append(h)
        z = h - h.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)                             # softmax

    def loss(s, X, y, cw=None):
        p = s.forward(X)
        w = 1.0 if cw is None else cw[y]
        return float((-np.log(p[np.arange(len(y)), y] + 1e-12) * w).mean() + .5 * s.l2 * sum((W ** 2).sum() for W in s.W))

    def grads(s, X, y, cw=None):
        """Backpropagation of the class-weighted cross-entropy loss."""
        p = s.forward(X); n = len(y)
        w = np.ones(n) if cw is None else cw[y]
        d = p.copy(); d[np.arange(n), y] -= 1; d *= (w / n)[:, None]
        gW = [None] * len(s.W); gb = [None] * len(s.W)
        for i in reversed(range(len(s.W))):
            gW[i] = s.a[i].T @ d + s.l2 * s.W[i]
            gb[i] = d.sum(0)
            if i > 0:
                d = (d @ s.W[i].T) * (s.a[i] > 0)
        return gW, gb

    def predict_proba(s, X):
        return s.forward(X)

    def fit(s, X, y, Xv, yv, cw=None, epochs=300, lr=2e-3, batch=64, patience=25, seed=0, log=print):
        r = np.random.default_rng(seed)
        s.history = []
        m = [np.zeros_like(p) for p in s.W + s.b]; v = [np.zeros_like(p) for p in s.W + s.b]
        best, bw, bad, t = 1e9, None, 0, 0
        for ep in range(epochs):
            idx = r.permutation(len(X))
            for k in range(0, len(X), batch):
                j = idx[k:k + batch]
                gW, gb = s.grads(X[j], y[j], cw)
                t += 1
                for q, (P, G) in enumerate(zip(s.W + s.b, gW + gb)):                # Adam update
                    m[q] = .9 * m[q] + .1 * G; v[q] = .999 * v[q] + .001 * G * G
                    P -= lr * (m[q] / (1 - .9 ** t)) / (np.sqrt(v[q] / (1 - .999 ** t)) + 1e-8)
            tl, vl = s.loss(X, y, cw), s.loss(Xv, yv, cw)
            s.history.append({"epoch": ep + 1, "train_loss": tl, "val_loss": vl})
            if vl < best - 1e-4:
                best, bw, bad = vl, ([W.copy() for W in s.W], [b.copy() for b in s.b]), 0
            else:
                bad += 1
                if bad >= patience:                                                 # early stopping
                    break
            if ep % 20 == 0:
                log(f"  epoch {ep + 1:3d}  train loss {tl:.4f}  val loss {vl:.4f}")
        if bw:
            s.W, s.b = bw
        return s

    def fit_fixed(s, X, y, cw=None, epochs=60, lr=2e-3, batch=64, seed=0,
                  eval_data=None, log=lambda _: None):
        r = np.random.default_rng(seed)
        s.history = []
        m = [np.zeros_like(p) for p in s.W + s.b]; v = [np.zeros_like(p) for p in s.W + s.b]
        t = 0
        eval_x, eval_y = eval_data if eval_data is not None else (None, None)
        for ep in range(epochs):
            idx = r.permutation(len(X))
            for k in range(0, len(X), batch):
                j = idx[k:k + batch]
                gW, gb = s.grads(X[j], y[j], cw)
                t += 1
                for q, (P, G) in enumerate(zip(s.W + s.b, gW + gb)):
                    m[q] = .9 * m[q] + .1 * G; v[q] = .999 * v[q] + .001 * G * G
                    P -= lr * (m[q] / (1 - .9 ** t)) / (np.sqrt(v[q] / (1 - .999 ** t)) + 1e-8)
            train_loss = s.loss(X, y, cw)
            eval_loss = s.loss(eval_x, eval_y, cw) if eval_x is not None else None
            s.history.append({"epoch": ep + 1, "train_loss": train_loss, "val_loss": eval_loss})
            if ep == 0 or (ep + 1) % 10 == 0:
                log(f"  epoch {ep + 1:3d}  train loss {train_loss:.4f}" +
                    (f"  held-out loss {eval_loss:.4f}" if eval_loss is not None else ""))
        return s


def grad_check(seed=0):
    """Compare backprop gradients with numerical gradients. Should print a value below 1e-5."""
    r = np.random.default_rng(seed)
    net = MLP([6, 8, 5, 4], seed=seed)
    X = r.normal(size=(10, 6)); y = r.integers(0, 4, 10); cw = r.uniform(.5, 2, 4)
    gW, gb = net.grads(X, y, cw)
    worst = 0.0
    for P, G in zip(net.W + net.b, gW + gb):
        for _ in range(6):
            ix = tuple(r.integers(0, d) for d in P.shape)
            o = P[ix]
            P[ix] = o + 1e-5; lp = net.loss(X, y, cw)
            P[ix] = o - 1e-5; lm = net.loss(X, y, cw)
            P[ix] = o
            num = (lp - lm) / 2e-5
            worst = max(worst, abs(num - G[ix]) / (abs(num) + abs(G[ix]) + 1e-12))
    return worst


if __name__ == "__main__":
    print("max relative gradient error:", grad_check())
