"""Clean CSI, cut it into windows, and build features for the MLP."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from .config import FS, WIN, STEP, USE


def select(amps):
    """[T,64] -> [T,53] non-zero LLTF bins for the current ESP32 capture."""
    return np.asarray(amps, dtype=np.float32)[:, USE]


def hampel(x, k=5, n=3.0):
    """Replace outlier samples (spikes from corrupted packets) with the local median."""
    pad = np.pad(x, ((k, k), (0, 0)), mode="edge")
    w = sliding_window_view(pad, 2 * k + 1, axis=0)            # [T,C,2k+1]
    med = np.median(w, axis=-1)
    mad = np.median(np.abs(w - med[..., None]), axis=-1) * 1.4826 + 1e-6
    return np.where(np.abs(x - med) > n * mad, med, x)


def windows(x, win=WIN, step=STEP):
    """[T,C] -> [N,win,C]."""
    if len(x) < win:
        return np.zeros((0, win, x.shape[1]), np.float32)
    idx = np.arange(0, len(x) - win + 1, step)
    return np.stack([x[i:i + win] for i in idx]).astype(np.float32)


BANDS = ((0.5, 2), (2, 5), (5, 12), (12, 30), (30, 50))
FEATURE_NAMES = (
    "activity_mean", "activity_std", "activity_p90", "activity_max",
    "activity_delta_mean", "activity_delta_p90",
    "carrier_std_p50", "carrier_std_p90",
    "carrier_delta_p50", "carrier_delta_p90",
    "band_0.5_2hz_p50", "band_0.5_2hz_p90",
    "band_2_5hz_p50", "band_2_5hz_p90",
    "band_5_12hz_p50", "band_5_12hz_p90",
    "band_12_30hz_p50", "band_12_30hz_p90",
    "band_30_50hz_p50", "band_30_50hz_p90",
)


def features(w):
    """[N,T,C] -> [N,F], retaining temporal activity across individual subcarriers."""
    d = w - np.median(w, axis=1, keepdims=True)
    activity = np.sqrt(np.mean(d ** 2, axis=2))
    delta = np.abs(np.diff(activity, axis=1))
    carrier_std = d.std(1)
    carrier_delta = np.abs(np.diff(w, axis=1)).mean(1)
    f = [activity.mean(1), activity.std(1), np.quantile(activity, .9, axis=1), activity.max(1),
         delta.mean(1), np.quantile(delta, .9, axis=1)]
    for values in (carrier_std, carrier_delta):
        f.extend((np.quantile(values, .5, axis=1), np.quantile(values, .9, axis=1)))
    sp = np.abs(np.fft.rfft(d, axis=1)) ** 2
    fr = np.fft.rfftfreq(w.shape[1], 1 / FS)
    for lo, hi in BANDS:
        per_carrier = sp[:, (fr >= lo) & (fr < hi), :].sum(1)
        f.extend((np.log1p(np.quantile(per_carrier, .5, axis=1)),
                  np.log1p(np.quantile(per_carrier, .9, axis=1))))
    return np.stack(f, 1).astype(np.float32)


def deep_input(w, gstd):
    """[N,T,C] -> [N,T/2,C] zero-mean windows scaled by a global std, for the deep models."""
    d = w - w.mean(1, keepdims=True)
    return (d[:, ::2, :] / gstd).astype(np.float32)
