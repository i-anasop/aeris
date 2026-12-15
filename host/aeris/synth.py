"""SYNTHETIC CSI generator. NOT real data: it only lets you test the whole pipeline (training,
live view, dashboard) before you have recordings. Patterns mimic how each movement disturbs CSI.
Usage: python -m aeris.synth --out ../data --minutes 2"""
import argparse, os, time
import numpy as np
from .config import CLASSES, SLUGS, FS

ONE_SHOT = {"Person sitting": 5.0, "Person squatting": 3.0, "Person lying down": 6.0, "Person falling": 5.0}


def pattern(name, t, f, i):
    """Disturbance (0..~1) of subcarrier index array i for a class at time t (s) / episode time f."""
    if name == "Person walking": return np.abs(np.sin(t * 8 + i * .28)) * (.6 + .4 * np.sin(i * .12 + 1)) * .75
    if name == "Person running": return np.abs(np.sin(t * 14 + i * .4)) * (.7 + .3 * np.sin(i * .2)) * .95
    if name == "Person clapping": return np.maximum(0, np.sin(t * 2 * np.pi * 2.1 + i * .06)) ** 8 * (.7 + .3 * np.sin(i * .16))
    if name == "Person squatting": return np.maximum(0, np.sin(f * np.pi / 3)) * (.6 + .4 * np.sin(i * .12 + .5))
    if name == "Person standing still": return (.5 + .5 * np.sin(t * 1.7 + i * .05)) * .25
    if name == "Person sitting": return -.55 / (1 + np.exp(-(f - 1) * 5)) * (.6 + .4 * np.sin(i * .15)) + .35 * np.exp(-(f - .9) ** 2 * 8) * np.sin(f * 9)
    if name == "Person falling":
        g = f - .4
        return (np.exp(-((i - 26) / 14.) ** 2) * np.abs(np.sin(g * 14 + i * .2)) * 1.4 * np.exp(-g * 2) if 0 <= g < 1.4 else 0.03 + 0 * i)
    if name == "Person lying down": return np.exp(-(f - 2.4) ** 2 / 1.5) * (.5 + .5 * np.sin(i * .09)) * .7
    if name == "Person jumping": return np.maximum(0, np.sin(t * 15.7)) ** 4 * (.8 + .2 * np.sin(i * .1)) * 1.15
    return 0 * i


class Gen:
    """Streaming generator: call frame(k) once per sample (1/FS s)."""
    def __init__(self, seed=0, room=0):
        self.r = np.random.default_rng(seed)
        self.i = np.arange(64)
        self.base = 40 + 8 * np.sin(self.i / 6 + room) + self.r.normal(0, 1, 64)
        self.gain = self.r.uniform(18, 26)
        self.n = 0

    def frame(self, k):
        t = self.n / FS; self.n += 1
        f = t % ONE_SHOT.get(CLASSES[k], 1e9)
        v = self.base + self.gain * pattern(CLASSES[k], t, f, self.i) + self.r.normal(0, .7, 64)
        return np.clip(v, 0, 180).astype(np.float32)


def make(k, seconds, seed=0, room=0):
    g = Gen(seed, room)
    return np.stack([g.frame(k) for _ in range(int(seconds * FS))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../data"); ap.add_argument("--minutes", type=float, default=1.0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    n = 0
    for person, seed in (("S01", 1), ("S02", 2), ("S03", 3)):
        for k, slug in enumerate(SLUGS):
            x = make(k, a.minutes * 60, seed * 100 + k, room=seed)
            name = f"{person}_roomA_{slug}_synthetic.csv"
            np.savetxt(os.path.join(a.out, name), np.column_stack([np.arange(len(x)) * 1000 // FS, np.full(len(x), -45), x]),
                       fmt="%d", delimiter=",", header="ts,rssi," + ",".join(f"a{j}" for j in range(64)), comments="")
            n += 1
    print(f"wrote {n} SYNTHETIC files to {a.out}")
