"""Deep models (PyTorch). Input: [batch, time, subcarriers]. Output: class scores."""
import torch
import torch.nn as nn


class CNN1D(nn.Module):
    """Slides filters along time to catch short patterns (a step, a drop)."""
    def __init__(s, c, k):
        super().__init__()
        s.f = nn.Sequential(nn.Conv1d(c, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
                            nn.Conv1d(64, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        s.h = nn.Sequential(nn.Dropout(.3), nn.Linear(128, k))
    def forward(s, x, trace=False):
        activations = {}
        z = x.transpose(1, 2)
        z = s.f[3](s.f[2](s.f[1](s.f[0](z))))
        activations["Conv 1 · 64 filters"] = z
        z = s.f[7](s.f[6](s.f[5](s.f[4](z))))
        activations["Conv 2 · 128 filters"] = z
        z = z.squeeze(-1)
        logits = s.h(s.h[0](z))
        return (logits, activations) if trace else logits


class CNNLSTM(nn.Module):
    """CNN finds local patterns, LSTM follows how they unfold over the window."""
    def __init__(s, c, k):
        super().__init__()
        s.f = nn.Sequential(nn.Conv1d(c, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2))
        s.l = nn.LSTM(64, 96, batch_first=True)
        s.h = nn.Sequential(nn.Dropout(.3), nn.Linear(96, k))
    def forward(s, x):
        z = s.f(x.transpose(1, 2)).transpose(1, 2)
        return s.h(s.l(z)[0][:, -1])


class TransformerNet(nn.Module):
    """Self-attention over the whole window."""
    def __init__(s, c, k, d=64, T=160):
        super().__init__()
        s.i = nn.Linear(c, d); s.p = nn.Parameter(torch.zeros(1, T, d))
        s.e = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, .2, batch_first=True), 2)
        s.h = nn.Linear(d, k)
    def forward(s, x):
        z = s.i(x) + s.p[:, :x.shape[1]]
        return s.h(s.e(z).mean(1))


def make(name, c, k):
    return {"cnn1d": CNN1D, "cnnlstm": CNNLSTM, "transformer": TransformerNet}[name](c, k)
