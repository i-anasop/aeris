"""Read CSI lines from the ESP32: 'CSI,<ms>,<rssi>,<amp0>,...'. Yields (ms, rssi, amps[64])."""
import numpy as np
from .config import BAUD


def read(port):
    import serial                                     # pip install pyserial
    with serial.Serial(port, BAUD, timeout=1) as s:
        while True:
            line = s.readline().decode("ascii", "ignore").strip()
            if not line.startswith("CSI,"):
                if line.startswith("#"):
                    print(line)
                continue
            p = line.split(",")
            try:
                amps = np.array(p[3:], dtype=np.float32)
            except ValueError:
                continue
            if len(amps) >= 64:
                yield int(p[1]), int(p[2]), amps[:64]
