"""Room profile used to normalize CSI windows against a measured quiet-room noise floor."""
import json, os
import numpy as np


def noise_floor(x):
    """x: [T,53] cleaned non-zero LLTF amplitudes recorded in a quiet room -> one number."""
    return float(max(0.3, np.median(np.asarray(x).std(0))))


class Room:
    def __init__(self, path):
        self.path = path
        self.nf, self.calibrated = 1.0, False
        if os.path.exists(path):
            d = json.load(open(path)); self.nf, self.calibrated = d["nf"], True

    def calibrate(self, x):
        self.nf, self.calibrated = noise_floor(x), True; self.save()

    def save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        json.dump({"nf": self.nf}, open(self.path, "w"))
