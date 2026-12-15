"""Shared settings. The class names must match the dashboard (dashboard/index.html)."""
CLASSES = ["Quiet", "Person walking", "Person running", "Person standing still", "Person sitting",
           "Person clapping", "Person squatting", "Person jumping", "Person lying down", "Person falling"]
STARTER_CLASSES = ("Quiet", "Person walking", "Person clapping", "Person squatting", "Person jumping")
BASELINE_CLASSES = STARTER_CLASSES
FALL = CLASSES.index("Person falling")
SLUGS = [c.lower().replace(" ", "_") for c in CLASSES]       # used in file names
FS = 100                    # CSI readings per second (set by PING_INTERVAL_MS in the firmware)
WIN = 300                   # window length in samples = 3 s
STEP = 150                  # 50 % overlap
SMOOTH = 1                  # use the latest prediction to avoid adding display lag
MIN_CONFIDENCE = 0.0        # always display the model's top class; scores are not calibrated
BAUD = 921600
USE = [i for i in range(64) if not 27 <= i <= 37]  # 53 non-zero LLTF bins in this ESP32 capture
