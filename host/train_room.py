"""Train the live model on recordings from the room you will demo in.

From host/:
    python record_pilot.py --port COM5 --consent --repeats 5
    python train_room.py --data ../data
Prints accuracy, precision and recall measured on takes left out of training, then replaces
pretrained/aeris_v2.pt. Restart live.py afterwards."""
import argparse, glob, os, shutil, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "research"))
from finetune import Net, mine, fit, evaluate, score, per_class
from aeris.config import STARTER_CLASSES


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "pretrained", "aeris_v2.pt"))
    a = ap.parse_args()
    if any("synthetic" in os.path.basename(p) for p in glob.glob(os.path.join(a.data, "*.csv"))):
        sys.exit("This folder contains synthetic files. Move them out before training.")
    X, y, take, label, _ = mine(a.data)
    folds = min(int((label == c).sum()) for c in range(5))
    if folds < 3:
        sys.exit("Record at least 3 takes of every movement.")
    order, fold = np.random.RandomState(3).permutation(len(label)), np.empty(len(label), int)
    for c in range(5):
        fold[order[label[order] == c]] = np.arange((label == c).sum()) % folds
    truth, guess, whole = [], [], []
    for k in range(folds):
        torch.manual_seed(0); np.random.seed(0)
        model = fit(Net(), X, y, np.flatnonzero(np.isin(take, np.flatnonzero(fold != k))), None, 12, 3e-3)
        t, g, w = evaluate(model, X, y, take, np.flatnonzero(fold == k))
        truth += t; guess += g; whole += w
        print(f"fold {k + 1}/{folds} done", flush=True)
    result, table = score(truth, guess, whole), per_class(truth, guess)
    print(f"\nAccuracy {result['window']:.1%}   macro-F1 {result['macro_f1']:.1%}")
    for row in table:
        print(f"{row['name']:10s} precision {row['precision']:.0%}   recall {row['recall']:.0%}")
    torch.manual_seed(0); np.random.seed(0)
    final = fit(Net(), X, y, np.arange(len(y)), None, 12, 3e-3)
    meta = dict(model="cnn1d", input_version=2, classes=list(STARTER_CLASSES), accuracy=result["window"],
                macro_f1=result["macro_f1"], per_class=table, evaluated_takes=result["takes"],
                evaluated_windows=result["windows"], final_epochs=12, history=[], trained_on_synthetic_only=False,
                evaluation="takes left out of training, recorded in the same setup")
    if os.path.exists(a.out):
        shutil.copy(a.out, a.out + ".bak")
    torch.save(dict(state_dict=final.cnn.state_dict(), metadata=meta), a.out)
    print(f"\nSaved {a.out}. Restart live.py to use it.")


if __name__ == "__main__":
    main()
