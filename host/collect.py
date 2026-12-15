"""Record labelled CSI from the ESP32 into ../data.
  python collect.py --port COM5 --person P01 --room roomA --label "Person walking" --seconds 60 --consent
Falls: do them gently on a crash mat, with someone supervising. Do not record without consent."""
import argparse, os, time
import numpy as np
from aeris.config import CLASSES, SLUGS
from aeris import serial_reader

ap = argparse.ArgumentParser()
ap.add_argument("--port", required=True); ap.add_argument("--person", required=True); ap.add_argument("--room", required=True)
ap.add_argument("--label", required=True, choices=CLASSES); ap.add_argument("--seconds", type=int, default=60)
ap.add_argument("--out", default="../data"); ap.add_argument("--consent", action="store_true", help="the participant agreed to be recorded")
a = ap.parse_args()
if not a.consent: raise SystemExit("Add --consent once the participant has agreed. No names or images are stored.")
os.makedirs(a.out, exist_ok=True)
rows = []
print(f"Get ready: '{a.label}' starts in 5 s ..."); time.sleep(5); print("Recording ... do the movement now")
t0 = time.time()
for ms, rssi, amps in serial_reader.read(a.port):
    rows.append([ms, rssi, *amps])
    if time.time() - t0 >= a.seconds: break
name = f"{a.person}_{a.room}_{SLUGS[CLASSES.index(a.label)]}_{int(time.time())}.csv"
np.savetxt(os.path.join(a.out, name), np.array(rows), fmt="%d", delimiter=",", header="ts,rssi," + ",".join(f"a{i}" for i in range(64)), comments="")
print(f"saved {len(rows)} samples ({len(rows)/a.seconds:.0f}/s) -> {name}")
