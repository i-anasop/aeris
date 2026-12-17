# Aeris

**Movement, translated from Wi-Fi.** Aeris is an experimental Wi-Fi sensing project that records channel state information (CSI) using an ESP32, then classifies recorded or live CSI with a shared 1D convolutional neural network.

**Public site:** [getaeris.vercel.app](https://getaeris.vercel.app) 
· Vercel serves the web pages. The hosted dashboard is open to visitors; local USB sensing remains available.

> **Research prototype:** The current model recognizes only the five activities represented in its recordings: Quiet, Walking, Clapping, Squatting, and Jumping. Accuracy can vary across rooms, people, and hardware setups. Aeris does not identify people or determine exact positions.

## What it does

- **Simulation Lab:** The public site provides an illustrative preview with held-out model scores. On a local host, train and evaluate the shared 1D-CNN on recorded CSI, replay held-out signal windows, and inspect model activity.
- **Real-time sensing:** Connects to an ESP32 over USB, captures CSI from a 2.4 GHz Wi-Fi link, learns a quiet-room baseline, and classifies live signal windows.
- **One model:** Simulation and Real-time use the same `host/models/shared_cnn1d.pt` checkpoint. Lab retraining updates it for live inference.
- **Private by design:** The model runs on the computer connected to the ESP32. CSI data is not camera or microphone footage.

## Requirements

- Windows, macOS, or Linux computer with Python 3.10+.
- Classic ESP32 development board and USB data cable for live sensing.
- 2.4 GHz Wi-Fi router; the ESP32 cannot connect to 5 GHz networks.
- Python packages in [`host/requirements.txt`](host/requirements.txt). PyTorch is required for CNN training and inference.
- PlatformIO in VS Code to flash the firmware in [`firmware/`](firmware/).

## Run locally

1. Flash `firmware/` to the ESP32 using PlatformIO.
2. Install Python dependencies and start the host:

   ```powershell
   cd host
   python -m pip install -r requirements.txt
   python live.py
   ```

3. Open [http://localhost:8000](http://localhost:8000).
4. Choose **Simulation** to work with recorded CSI, or **Real-time sensing** to connect and configure the ESP32 from the setup checklist.

The Simulation Lab requires compatible labeled CSI recordings in `data/` (at least three separate takes for every supported class). User recordings, room profiles, model checkpoints, and other local artifacts are intentionally excluded from Git.

## How it works

1. The ESP32 captures CSI from packets exchanged with the router.
2. The host preprocesses 53 CSI channels into a time window.
3. The shared 1D-CNN learns temporal patterns and scores the window against the five recorded activity classes.

The Simulation animation is illustrative. Training and evaluation use the recorded CSI dataset, with whole takes separated between training, validation, and testing. See [How Aeris works](https://getaeris.vercel.app/how-it-works) for the visual overview.

## Hosting

The Vercel frontend routes requests to the Python service defined in [`render.yaml`](render.yaml). Visitors do not need a dashboard key: a Vercel server-side function uses `AERIS_BACKEND_URL` and `AERIS_DASHBOARD_TOKEN` from encrypted production environment variables to establish a session. The token stays out of browser code. The ESP32 cloud settings belong in the ignored `firmware/src/cloud_config.h`, never in Git.

The hosted Render service is a shared public demo, not a private or per-user cloud workspace; only one live device stream can use its shared state at a time. Cloud ingestion still requires the private `AERIS_INGEST_TOKEN` provisioned to the device. For private sensing and recording, use the local host.

Render's free service can sleep while idle and uses temporary storage. **Recording CSI and training the Simulation Lab stay on the local Python host** so datasets and trained models remain available. Cloud room calibration may need to be repeated after a service restart. A Vercel serverless function cannot access a USB device attached to your PC.

## Project layout

| Path | Purpose |
| --- | --- |
| `dashboard/` | Landing page, How It Works page, and local app interfaces |
| `host/` | Python server, CSI processing, model training, and inference |
| `firmware/` | ESP32 firmware |
| `docs/` | Research and recording guidance |
| `data/` | Local CSI recordings; not committed |

## License

No license has been specified yet. All rights remain with their respective authors.
