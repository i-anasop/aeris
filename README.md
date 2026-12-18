<p align="center">
  <img src="dashboard/favicon.svg" alt="Aeris logo" width="92">
</p>

<h1 align="center">Aeris</h1>

<p align="center">
  <strong>Movement, translated from Wi-Fi.</strong><br>
  A camera- and microphone-free research prototype for activity recognition using Wi-Fi Channel State Information (CSI).
</p>

<p align="center">
  <a href="https://getaeris.vercel.app">Live demo</a> ·
  <a href="https://getaeris.vercel.app/how-it-works">How it works</a> ·
</p>

---

## Overview

Aeris explores whether changes in a 2.4 GHz Wi-Fi signal can reveal broad movement patterns. An ESP32 captures Channel State Information (CSI), and a local Python application processes the signal and classifies it with a shared one-dimensional convolutional neural network (1D-CNN).

The current model supports five labels: **Quiet, Walking, Clapping, Squatting, and Jumping**. Aeris is an experimental prototype, not a production activity-monitoring or safety system.

> **Important:** The public Simulation page is an illustrative preview with saved model results. Its animation is not a live measurement of the visitor. Recordings, model training, and private USB sensing are available through the local host.

## Features

- **Real-time sensing:** Stream CSI from an ESP32 over USB and view model predictions in the browser.
- **Local data collection:** Record labeled CSI takes locally; the collector requires explicit consent.
- **Simulation Lab:** Explore the public model preview, or use the local dataset to train, evaluate, and inspect model activity.
- **Evaluation details:** Review held-out scores alongside separate training and validation accuracy curves.
- **Shared model:** The Simulation Lab and real-time host use the same deployable 1D-CNN checkpoint.
- **Camera- and microphone-free:** The sensing pipeline uses Wi-Fi signal measurements rather than image or audio capture.

## How it works

1. The ESP32 listens to packets exchanged with a 2.4 GHz Wi-Fi access point and emits CSI measurements.
2. The host receives the measurements over USB serial and extracts the selected CSI channels.
3. Signal windows are normalized and scored against the model's supported activity classes.
4. The dashboard displays the signal and classification output.

## Requirements

### Hardware

- A classic ESP32 development board (the firmware targets PlatformIO `esp32dev`).
- A USB **data** cable and a computer that can access the board's serial port.
- A 2.4 GHz Wi-Fi router or access point. The ESP32 does not connect to 5 GHz Wi-Fi.

### Software

- Windows, macOS, or Linux.
- Python 3.10 or later.
- VS Code with the PlatformIO extension to build and flash the firmware.
- Python packages listed in [`host/requirements.txt`](host/requirements.txt), including NumPy, pyserial, and PyTorch.

## Quick start

### 1. Clone the repository and install Python dependencies

```shell
git clone https://github.com/i-anasop/aeris.git
cd aeris
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```shell
# macOS or Linux
source .venv/bin/activate
```

Then install the host dependencies:

```shell
python -m pip install --upgrade pip
python -m pip install -r host/requirements.txt
```

### 2. Flash the ESP32

Open the `firmware/` directory in VS Code, select the `esp32dev` PlatformIO environment, and build and upload the firmware. Connect the ESP32 to the computer with the USB data cable.

### 3. Start the local host

From the repository root:

```shell
cd host
python live.py
```

Open [http://localhost:8000](http://localhost:8000) in a browser. Use the dashboard setup checklist to connect the board and configure its Wi-Fi.

## Collect data and train locally

The repository does not include participant recordings. To collect the starter dataset, connect an ESP32 and run the guided collector from `host/`:

```shell
python record_pilot.py --port COM5 --consent
```

Replace `COM5` with the ESP32's serial port on your computer. The pilot collector prompts for each take and records three separate takes for each of the five starter labels by default. Do not record anyone without their consent.

The collector writes CSV files to the repository's `data/` directory. Training expects files named in the form:

```text
<participant>_<room>_<label>_<take>.csv
```

With the starter recordings in place, train and evaluate the CNN:

```shell
python -m aeris.train --data ../data --model cnn1d
```

Run this command from the `host/` directory. The training workflow requires at least three distinct takes per selected class. It separates recordings for evaluation; with a single participant, evaluation is take-based. Local recordings, room profiles, and generated model files are excluded from Git.

## Public deployment

The public site is available at [getaeris.vercel.app](https://getaeris.vercel.app).

- **Vercel** serves the frontend and the server-side dashboard sign-in broker.
- **Render** runs the Python cloud service used by the hosted demo.
- Visitors can use the dashboard without entering a private dashboard key. The dashboard token is stored in deployment environment variables and is not sent to browser code.

The hosted Render service is a **shared demo**, not a private or per-user workspace. Its live state is shared, and cloud ingestion is restricted to provisioned firmware or an authenticated dashboard session. CSI is processed live and is not retained as a personal dataset on the free host.

To use a USB-connected ESP32 on the public site, open GetAeris in current Chrome or Edge, open the setup panel, choose **Connect USB**, and grant access to the ESP32. Keep that tab open while sensing; the browser reads the CSI stream and securely relays it to the shared cloud service. The setup panel can also scan nearby 2.4 GHz Wi-Fi and configure the board over USB. Close other serial-monitor apps before connecting. Browsers without Web Serial can use the local host at `http://localhost:8000/real`.

For deployment, configure secrets in the hosting providers rather than committing them:

- Vercel: `AERIS_BACKEND_URL` and `AERIS_DASHBOARD_TOKEN`.
- Render: `AERIS_DASHBOARD_TOKEN` and `AERIS_INGEST_TOKEN`.
- ESP32 cloud ingestion: local `firmware/src/cloud_config.h`, based on [`firmware/src/cloud_config.example.h`](firmware/src/cloud_config.example.h).

Never commit secret values, private CSI recordings, or locally generated model artifacts. Render's free service may sleep while idle and uses temporary storage; a restart can clear cloud state.

## Privacy and limitations

- The firmware records CSI measurements, not camera images or microphone audio. CSI is still sensor data and can reveal movement patterns.
- Obtain informed consent before collecting data. Use anonymous participant identifiers; do not put real names in filenames.
- The current dataset and five-class model are a small research pilot. Results may change across people, rooms, router placement, and hardware.
- Aeris does not identify individuals or estimate exact positions, and it should not be used for safety-critical decisions.
- The hosted animation is illustrative. The hosted backend is shared and does not provide isolated accounts or private per-user storage.

## Repository layout

| Path | Purpose |
| --- | --- |
| `api/` | Vercel server-side functions |
| `dashboard/` | Public landing page, simulation, real-time UI, and project overview |
| `firmware/` | ESP32 firmware and PlatformIO configuration |
| `host/` | Python server, CSI collection, signal processing, training, inference, and tests |
| `data/` | Local participant recordings; intentionally not committed |
| `docs/` | Research notes and data-collection guidance |
| `render.yaml` | Render service configuration |
| `vercel.json` | Vercel static-site routing configuration |

## Contributing

Issues and pull requests are welcome. For a useful bug report, include your operating system, Python version, ESP32 board, steps to reproduce, and sanitized logs. For model changes, describe the dataset split and held-out evaluation method.

Please do not attach private CSI recordings, credentials, Wi-Fi passwords, or local cloud configuration files to issues or pull requests.

## License

No license has been specified in this repository yet. Until the owner adds one, assume that standard copyright applies and that reuse, modification, and redistribution are not granted.
