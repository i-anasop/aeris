"""Guided Aeris data collection: empty room, walking, clapping, squatting and jumping.

Run from host/: python record_pilot.py --port COM5 --consent
Each take is recorded as a separate file so training can test on an unseen take.
"""
import argparse
import subprocess
import sys
from pathlib import Path
from aeris.config import STARTER_CLASSES

HERE = Path(__file__).resolve().parent
COLLECT = HERE / "collect.py"
LABELS = STARTER_CLASSES
GUIDANCE = {
    "Quiet": "leave the room empty",
    "Person walking": "walk back and forth across the room at a normal pace",
    "Person clapping": "clap repeatedly at a comfortable pace between the devices",
    "Person squatting": "repeat a comfortable squat down-and-up movement",
    "Person jumping": "do small vertical jumps in place in a clear, safe area",
}

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--port", required=True, help="ESP32 serial port, e.g. COM5")
ap.add_argument("--person", default="P01", help="Anonymous participant ID")
ap.add_argument("--room", default="roomA", help="Room label")
ap.add_argument("--seconds", type=int, default=30, help="Seconds per take (default: 30)")
ap.add_argument("--repeats", type=int, default=3, help="Separate takes per label (default: 3)")
ap.add_argument("--consent", action="store_true", help="Confirm the participant agrees to recording")
a = ap.parse_args()

if not a.consent:
    raise SystemExit("No data recorded. Rerun with --consent after confirming the participant agrees.")
if a.seconds < 10 or a.repeats < 3:
    raise SystemExit("Use at least 10 seconds and 3 takes per class for the pilot split.")

total = len(LABELS) * a.repeats * a.seconds
print(f"Pilot: {len(LABELS)} labels × {a.repeats} takes × {a.seconds}s = "
      f"{total // 60} min {total % 60:02d} sec of recording.")
print("Only CSI numbers are stored; no audio, images, or real names.")
for take in range(1, a.repeats + 1):
    for label in LABELS:
        input(f"\nTake {take}/{a.repeats}: {label} — {GUIDANCE[label]}. "
              "Get ready, then press Enter.")
        subprocess.run([
            sys.executable, str(COLLECT), "--port", a.port,
            "--person", a.person, "--room", a.room,
            "--label", label, "--seconds", str(a.seconds), "--consent",
        ], cwd=HERE, check=True)

print("\nPilot recordings complete. Train the small baseline with:")
print(f'  "{sys.executable}" -m aeris.train --data ../data --model mlp')
