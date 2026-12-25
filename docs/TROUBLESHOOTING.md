# Troubleshooting

## Local server

- `python live.py` listens on port 8000 by default; open `http://localhost:8000` after starting it from `host/`.
- If port 8000 is already in use, start the host with `python live.py --http 8001` and open `http://localhost:8001`.
- Use `python live.py --demo` to check the dashboard without an ESP32; it generates synthetic signal data and is not a real CSI or model evaluation.
- Run `live.py` and the `python -m aeris.train` command from `host/`; the package and default data paths assume that working directory.
- The local server listens on this computer only. `python live.py --host 0.0.0.0` opens it to your network; use that only on a network you trust, and never port-forward it.
- For local inference, `python live.py --model <path>` selects a model file; without `--model`, the host uses the first available model in `host/models/`.

## USB and browser

- Replace `COM5` in collection commands with the ESP32 port shown on your computer; `COM5` is only an example.
- The hosted USB flow needs a Web Serial-capable browser such as current Chrome or Edge and a secure page context; use the HTTPS site or `localhost`.
- If Aeris cannot open the board, close Arduino Serial Monitor, PlatformIO Monitor, and other apps using that port, then reconnect from the dashboard.
- A charge-only cable cannot carry serial CSI data; use a USB data cable and reconnect the board before selecting its port.
- If local port scanning reports that pyserial is missing, activate the project virtual environment, run `python -m pip install -r host/requirements.txt`, and restart the host.
- If the serial port opens but Aeris never receives the ready message, flash the repository firmware to the board and restart it before retrying.

## Wi-Fi and calibration

- The ESP32 scans and joins 2.4 GHz Wi-Fi only; a 5 GHz-only access point will not appear as a usable network.
- For local sensing, connect the computer running Aeris and the ESP32 to the same router or access point.
- The ESP32 serial command format does not support commas in the Wi-Fi network name; network names and passwords must also contain no line breaks.
- SSID names may be up to 32 UTF-8 bytes. Passwords may be blank for open networks, 8-63 bytes, or a 64-digit hexadecimal key.
- A scan waits up to 15 seconds. If it times out, confirm the access point is on 2.4 GHz; if repeated scans fail, restart the ESP32 and flash the current firmware.
- Room learning collects a quiet baseline for about 20 seconds and times out after 45 seconds; keep the room empty and avoid movement during the measurement.

## Recording and training

- The collectors refuse to record without `--consent`; obtain the participant's informed agreement before starting any take.
- Takes shorter than 10 seconds are discarded. Use at least 10 seconds per recording; the guided pilot defaults to 30 seconds.
- The small-data training split requires at least three separate source recordings for every selected class; multiple windows from one take do not replace separate takes.
- The default pilot records 3 takes for each of 5 labels at 30 seconds per take: 7 minutes 30 seconds of recording, plus prompts and setup.
- Each CSV filename follows `<participant>_<room>_<label>_<take>.csv`; use anonymous, consistent participant and room IDs rather than real names.
- The collector writes participant CSVs under the repository `data/` directory. Those recordings are intentionally excluded from Git; back up consented data separately if needed.

## Model and deployment

- The Lab training API saves its checkpoint under `host/models/`; restart the local host after training so inference loads the new checkpoint.
