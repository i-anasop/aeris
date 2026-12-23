"""Try the public-dataset model on your own ESP32. Separate from the website and from aeris_v2.
Close live.py first, then from the repository root:
    python research/live_public.py --port COM5
The ESP32 must already be joined to Wi-Fi (the live setup stores the network on the board)."""
import argparse, collections, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "host"))
from train_public import network
from aeris.preprocess import hampel
from aeris.serial_reader import read

BINS = list(range(1, 27)) + list(range(38, 64))   # assumed to match the dataset's 52 subcarriers
MODEL = os.path.join(HERE, "public_model.pt")

def prepare(frames, scale):
    """[576, 52] amplitudes at 100 Hz to the model input, as in train_public.prepare."""
    x = hampel(np.asarray(frames, np.float32)[::3]).astype(np.float32)[None]
    x = x / (x.mean(2, keepdims=True) + 1e-6)
    x = x - x.mean(1, keepdims=True)
    x = x / (x.std(1, keepdims=True).mean(2, keepdims=True) + 1e-6)
    return torch.from_numpy(x / scale).transpose(1, 2)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", required=True)
    a = ap.parse_args()
    saved = torch.load(MODEL, weights_only=True)
    model = network(len(saved["classes"])); model.load_state_dict(saved["state"]); model.eval()
    frames, count, recent = collections.deque(maxlen=576), 0, collections.deque(maxlen=4)
    print("Listening. The first estimate takes about 6 seconds. Ctrl+C to stop.")
    for _, _, amps in read(a.port):
        frames.append(amps[BINS]); count += 1
        if len(frames) == 576 and count % 100 == 0:
            with torch.no_grad():
                recent.append(model(prepare(frames, saved["scale"])).softmax(1).numpy()[0])
            p = np.mean(recent, 0)
            print(f"{saved['classes'][p.argmax()]:13s}| " + "  ".join(f"{n} {v:3.0%}" for n, v in zip(saved["classes"], p)), flush=True)

if __name__ == "__main__":
    main()
