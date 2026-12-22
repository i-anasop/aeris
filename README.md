<p align="center">
  <img src="dashboard/favicon.svg" alt="Aeris logo" width="92">
</p>

<h1 align="center">Aeris</h1>

<p align="center">
  <strong>Movement, translated from Wi-Fi.</strong><br>
  A camera- and microphone-free research prototype for activity recognition using Wi-Fi Channel State Information (CSI).
</p>

<p align="center">
  <a href="https://github.com/i-anasop/aeris/actions/workflows/ci.yml"><img src="https://github.com/i-anasop/aeris/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-1D--CNN-ee4c2c" alt="PyTorch 1D-CNN">
  <img src="https://img.shields.io/badge/hardware-ESP32-333333" alt="ESP32">
</p>

<p align="center">
  <a href="https://getaeris.vercel.app">Live demo</a> ·
  <a href="https://getaeris.vercel.app/how-it-works">How it works</a>
</p>

---

## Overview

Aeris explores whether changes in a 2.4 GHz Wi-Fi signal can reveal broad movement patterns. An ESP32 captures Channel State Information (CSI), and a local Python application processes the signal and classifies it with a shared one-dimensional convolutional neural network (1D-CNN).

The current model supports five labels: **Quiet, Walking, Clapping, Squatting, and Jumping**. Aeris is an experimental prototype, not a production activity-monitoring or safety system.

> **Important:** The public Simulation page is an illustrative preview with saved model results. Its animation is not a live measurement of the visitor. Recordings, model training, and private USB sensing are available through the local host.

## Screenshots

| Landing | Simulation |
| --- | --- |
| ![Landing page](docs/screenshots/landing.jpg) | ![Simulation page](docs/screenshots/simulation.jpg) |
| ![How it works, first step](docs/screenshots/how-it-works.jpg) | ![Movement signal cards](docs/screenshots/movements.jpg) |

## Architecture

```mermaid
flowchart LR
  R[2.4 GHz router] <-->|ping traffic| E[ESP32<br>CSI capture]
  E -->|USB serial| H[Python host]
  H --> P[Select 53 bins<br>Hampel filter<br>3 s windows]
  P --> N[1D-CNN]
  N --> D[Browser dashboard]
```

This is the local pipeline. The public deployment serves the dashboard from Vercel and runs the Python service on Render.

## Pilot results

| Metric (held-out takes) | Value |
| --- | --- |
| Window accuracy | 60.7% |
| Macro-F1 | 60.5% |
| Test set | 6 whole takes, 112 overlapping windows |
| Data | 31 takes, 1 participant, 1 room |

Uniform random guessing across five classes would average about 20%. These are preliminary results and do not show that the model works for other people or rooms. See [Deployed CNN and evaluation](#deployed-cnn-and-evaluation).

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

## Try it with Docker

No hardware needed. This runs demo mode with a synthetic signal and no trained model:

```shell
docker run --rm -p 127.0.0.1:8000:8000 ghcr.io/i-anasop/aeris:latest
```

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

> **Clean-clone note:** Participant recordings and trained model checkpoints are local-only and are not included in Git. Without a local checkpoint, the host can display incoming signal data but cannot make trained movement predictions. Collect consented data and train a model using the local workflow below before relying on local classification. The public demo uses a separately configured checkpoint.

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

Run this command from the `host/` directory. This is a separate cross-validation experiment; it does **not** create or report the checkpoint currently used by the public live demo. The training workflow requires at least three distinct takes per selected class. Local recordings, room profiles, and generated model files are excluded from Git.

### Deployed CNN and evaluation

The public real-time pipeline uses one **PyTorch 1D-CNN** (`shared_cnn1d.pt`), not the scripted animation on the Simulation page. It processes 3-second windows of 53 CSI bins (100 readings/second, 50% overlap) and predicts **Quiet, Walking, Clapping, Squatting, or Jumping**. The network has two Conv1D blocks (64 and 128 filters), global average pooling, and 59,141 trainable parameters.

The deployed checkpoint was trained for 50 epochs on recorded CSI using AdamW and weighted cross-entropy. Its seeded split keeps whole recordings together: **19 training takes (631 windows, augmented to 1,893), 6 validation takes (232 windows), and 6 held-out test takes (112 windows)**. The held-out result is **60.7% window accuracy** and **60.5% macro-F1**. The recordings are from one participant in one room; these metrics describe this small pilot, not performance on unseen people or environments. Test windows overlap and should not be treated as independent participants or calibrated probabilities.

To run the same local Lab training path, start the host from `host/`:

```shell
python live.py
```

In a second Windows PowerShell window, start the 50-epoch training run against the local `data/` recordings:

```powershell
Invoke-RestMethod -Uri http://localhost:8000/api/lab/train -Method Post -ContentType 'application/json' -Body '{"epochs":50,"learning_rate":0.001}'
```

The training API saves the resulting shared checkpoint under `host/models/`; restart the host to load that checkpoint for inference. The public demo's reported score above is for its deployed checkpoint, not a result from a newly run local experiment.

## Verify the project

Run the Python unit tests from the `host/` directory:

```shell
python -m unittest discover -s tests -v
```

Build the ESP32 firmware from the repository root (with PlatformIO installed):

```shell
pio run -d firmware
```

## Troubleshooting

See the [troubleshooting guide](docs/TROUBLESHOOTING.md) for server, USB, Wi-Fi, calibration, recording and model problems.

## Public deployment

The public site is available at [getaeris.vercel.app](https://getaeris.vercel.app).

- **Vercel** serves the frontend and the server-side dashboard sign-in broker.
- **Render** runs the Python cloud service used by the hosted demo.
- Visitors can use the dashboard without entering a private dashboard key. The dashboard token is stored in deployment environment variables and is not sent to browser code.

The hosted Render service is a **shared demo**, not a private or per-user workspace. Its live state is shared, and cloud ingestion is restricted to provisioned firmware or an authenticated dashboard session. CSI is processed live and is not retained as a personal dataset on the free host.

The Real page guides setup in two steps: connect the ESP32 over USB, then select its Wi-Fi and learn a quiet-room baseline. Your computer may use Wi-Fi or Ethernet; the ESP32 itself requires 2.4 GHz Wi-Fi (5 GHz-only networks are unsupported). Open Wi-Fi networks can leave the password blank; the ESP32 serial protocol does not support commas in network names. With the local host, keep the computer and ESP32 on the same router. On the public site, use current Chrome or Edge, grant USB access, and keep the tab open while it securely relays CSI to the shared cloud service. Close other serial-monitor apps before connecting. Browsers without Web Serial can use the local host at `http://localhost:8000/real`.

For deployment, configure secrets in the hosting providers rather than committing them:

- Vercel: `AERIS_BACKEND_URL` and `AERIS_DASHBOARD_TOKEN`.
- Render: `AERIS_DASHBOARD_TOKEN` and `AERIS_INGEST_TOKEN`.
- ESP32 cloud ingestion: local `firmware/src/cloud_config.h`, based on [`firmware/src/cloud_config.example.h`](firmware/src/cloud_config.example.h).

Never commit secret values, private CSI recordings, or locally generated model artifacts. Render's free service may sleep while idle and uses temporary storage; a restart can clear cloud state.

## Privacy and limitations

- The firmware records CSI measurements, not camera images or microphone audio. CSI is still sensor data and can reveal movement patterns.
- Obtain informed consent before collecting data. Use anonymous participant identifiers; do not put real names in filenames.
- The current dataset and five-class model are a small research pilot. Results may change across people, rooms, router placement, and hardware.
- The Real page's Dataset bookmark publishes summary metrics and recording filenames only; it does not show or offer downloads of CSV contents. Filenames can still reveal activity labels, pseudonymous participant/room codes, and recording times.
- The deployed checkpoint was evaluated on only six held-out takes (112 overlapping windows) from one participant and one room; the 60.7% accuracy is preliminary and does not establish generalization.
- Its saved evaluation metadata contains aggregate scores and training history, but no per-class scores or confusion matrix; the dashboard identifies those figures as unavailable rather than estimating them.
- The model reports one of five broad classes. Its scores are not calibrated probabilities, and a 3-second window can blur short actions.
- Aeris does not identify individuals or estimate exact positions, and it should not be used for safety-critical decisions.
- The Simulation page is illustrative and does not run visitor CSI through the CNN. The hosted backend is shared and does not provide isolated accounts or private per-user storage.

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

## Team

Built by [Muhammad Anas](https://github.com/i-anasop) (lead), [Inshal Raza Rabbani](https://github.com/Inshal-Rabbani), [Rehan Malik](https://github.com/i-rehanop) and [Ismail Shah](https://github.com/i-ismailop).

## License

Released under the [MIT License](LICENSE).
