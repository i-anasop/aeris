<div align="center">

<img src="dashboard/favicon.svg" alt="Aeris logo" width="96">

# Aeris

**Movement sensing from Wi-Fi, with no camera and no microphone**

An ESP32 reads how a 2.4 GHz signal changes as a person moves, and a neural network names the movement.

[**Live demo**](https://getaeris.vercel.app) &nbsp;|&nbsp; [**How it works**](https://getaeris.vercel.app/how-it-works) &nbsp;|&nbsp; [**Simulation**](https://getaeris.vercel.app/simulation) &nbsp;|&nbsp; [Run it yourself](#run-it-yourself)

[![CI](https://github.com/i-anasop/aeris/actions/workflows/ci.yml/badge.svg)](https://github.com/i-anasop/aeris/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/license-MIT-02A84B)
![Model](https://img.shields.io/badge/model-PyTorch%201D--CNN-ee4c2c)
![Hardware](https://img.shields.io/badge/hardware-ESP32-333333)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)

<img src="docs/screenshots/landing.jpg" alt="Aeris landing page" width="860">

</div>

## Overview

Cameras and wearables are the usual ways to recognize movement. Cameras record images, and wearables have to be worn. Aeris asks a narrower question: **can ordinary Wi-Fi tell broad movements apart?**

Wi-Fi reaches a receiver along many paths. A moving body changes those paths, and the change shows up in **Channel State Information (CSI)**, the per-subcarrier description of the radio channel. Aeris captures CSI with an ESP32 and classifies 3-second windows as **Quiet, Walking, Clapping, Squatting or Jumping**.

It is a university project for Artificial Neural Networks and Deep Learning, and a small research prototype. It is not a safety, security or medical system.

<table>
<tr>
<td width="50%"><img src="docs/screenshots/simulation.jpg" alt="Simulation page"></td>
<td width="50%"><img src="docs/screenshots/closing.jpg" alt="The five movements"></td>
</tr>
</table>

<table>
<tr>
<td width="33%"><img src="docs/screenshots/mobile-landing.jpg" alt="Mobile landing page"></td>
<td width="33%"><img src="docs/screenshots/mobile-guide.jpg" alt="Mobile guide"></td>
<td width="33%"><img src="docs/screenshots/mobile-simulation.jpg" alt="Mobile simulation"></td>
</tr>
</table>

## What you can do

| | |
| --- | --- |
| **Sense live** | Connect an ESP32 by USB, learn the empty room, and watch predictions in the browser. |
| **Try it without hardware** | The Simulation page is an illustrated preview. It does not read anything from the visitor. |
| **Look inside the model** | Inspect the network layers and evaluation results. |
| **Record your own data** | A guided collector saves labelled takes and requires consent. |
| **Train locally** | Retrain the CNN on your own recordings. |

## How it works

<table>
<tr>
<td width="50%"><img src="docs/screenshots/step-signal.jpg" alt="Step 1: a moving person changes the signal between router and ESP32"></td>
<td width="50%"><img src="docs/screenshots/step-capture.jpg" alt="Step 2: the ESP32 captures CSI"></td>
</tr>
<tr>
<td><img src="docs/screenshots/step-prepare.jpg" alt="Step 3: raw signal cleaned and windowed"></td>
<td><img src="docs/screenshots/step-model.jpg" alt="Step 4: the 1D-CNN scores each window"></td>
</tr>
</table>

<div align="center">
<img src="docs/screenshots/step-result.jpg" alt="Step 5: the dashboard shows the estimate" width="430">
</div>

```mermaid
flowchart LR
  R[2.4 GHz router] <--> E[ESP32<br>CSI capture]
  E -->|USB serial| H[Python host]
  H --> P[53 subcarriers<br>Hampel filter<br>3 s windows]
  P --> N[1D-CNN]
  N --> D[Browser dashboard]
```

1. **Capture.** The ESP32 exchanges packets with the router and reports 64 CSI amplitudes, about 100 times a second.
2. **Calibrate.** A short quiet-room recording sets the noise floor for that room.
3. **Clean.** The host keeps 53 useful subcarriers, removes spikes with a Hampel filter and normalizes the signal.
4. **Window.** The stream is cut into 3-second windows (300 readings) with 50% overlap.
5. **Classify.** The CNN scores each window against the five labels.

## The model

| | |
| --- | --- |
| **Input** | 3-second window, 53 channels |
| **Network** | Two Conv1D blocks (64 and 128 filters), global average pooling, classifier head |
| **Size** | 59,141 trainable parameters |
| **Training** | 50 epochs, AdamW, weighted cross-entropy, data augmentation |
| **Output** | Five classes |

The code also contains a NumPy MLP written from scratch (with its own backpropagation and gradient check), a CNN-LSTM and a transformer.

## Results

The deployed model was evaluated on whole recordings it never trained on.

| Split | Takes | Windows |
| --- | --- | --- |
| Training | 19 | 631 (augmented to 1,893) |
| Validation | 6 | 232 |
| Held-out test | 6 | 112 |

| Held-out metric | Value |
| --- | --- |
| Window accuracy | **60.7%** |
| Macro-F1 | **60.5%** |

Uniform random guessing would average about 20%.

**Read these numbers with care**

- The data is 31 recordings from **one person in one room**.
- Six test recordings are very few, and overlapping windows are not independent.
- Results may not carry over to other people, rooms, router positions or boards.
- Confidence scores are not calibrated probabilities.
- The deployed checkpoint was trained before the code started keeping the best validation epoch.

## Experiments on a public dataset

To test how far the approach can go with more data, we trained a separate CNN on the public ESP32 CSI dataset by Zhe Yu Lim and Lee-Yeng Ong ([Mendeley Data](https://doi.org/10.17632/x4x5xttvwt.1), CC BY 4.0; [our copy](https://github.com/i-anasop/dataset)): 8 people, 3 rooms, 52 subcarriers. The five classes (standing, walking, squatting, jumping jack, hand swing) were fixed before training.

| Test condition | Accuracy |
| --- | --- |
| Same people and rooms, unseen trials | 94.4% |
| New people | 41.5% |
| New people, after 2 trials per class from each | 88.8% |
| New people, after 5 trials per class from each | 93.2% |
| New room | 17.1% |
| New room, after 2 trials per class per person | 77.1% |
| New room, after 5 trials per class per person | 82.8% |
| All 10 classes, same people and rooms | 88.5% |

Chance is 20% for five classes. **The model does not carry over to new people or rooms by itself; a short recording of the user recovers most of the accuracy.** These are single-seed results from one dataset. The preprocessing was chosen on a validation person, after an earlier variant had already been scored on the test people.

This research model is **not** the one deployed on the website. Reproduce it with:

```shell
python research/train_public.py --data path/to/dataset
```

## Run it yourself

### Docker, no hardware

Demo mode with a synthetic signal and no trained model:

```shell
docker run --rm -p 127.0.0.1:8000:8000 ghcr.io/i-anasop/aeris:latest
```

Then open `http://localhost:8000`.

### With an ESP32

You need a classic ESP32 board (`esp32dev`), a USB **data** cable, a 2.4 GHz Wi-Fi network, Python 3.10+ and VS Code with PlatformIO.

```shell
git clone https://github.com/i-anasop/aeris.git
cd aeris
python -m venv .venv
.venv\Scripts\activate        # macOS or Linux: source .venv/bin/activate
pip install -r host/requirements.txt
```

1. Open `firmware/` in VS Code, then build and upload with PlatformIO.
2. Run `cd host` and `python live.py`.
3. Open `http://localhost:8000/real` and follow the setup steps. Learn the room while nobody is in it.

A fresh clone has **no recordings and no trained checkpoint**, so it shows the signal but makes no predictions until you train one.

### Record and train

From `host/`:

```shell
python record_pilot.py --port COM5 --consent     # use your own serial port
python -m aeris.train --data ../data --model cnn1d
```

The second command is a cross-validation experiment. To train the shared checkpoint the live host loads, start `python live.py` and run this in a second PowerShell window:

```powershell
Invoke-RestMethod -Uri http://localhost:8000/api/lab/train -Method Post -ContentType 'application/json' -Body '{"epochs":50,"learning_rate":0.001}'
```

Restart the host afterwards to load it.

### Tests

```shell
cd host && python -m unittest discover -s tests -v    # Python tests
pio run -d firmware                                   # firmware build, from the repo root
```

## Deployment

| Part | Where |
| --- | --- |
| Frontend and sign-in broker | Vercel (`vercel.json`, `api/`) |
| Python service | Render (`render.yaml`) |

Set `AERIS_BACKEND_URL` and `AERIS_DASHBOARD_TOKEN` on Vercel, and `AERIS_DASHBOARD_TOKEN` and `AERIS_INGEST_TOKEN` on Render. For direct ESP32 upload, copy `firmware/src/cloud_config.example.h` to `cloud_config.h` and keep it private.

The hosted backend is a **shared demo** without per-user storage. It may sleep when idle, and a restart can clear its state.

## Privacy and limitations

- No images or audio are captured. CSI is still sensor data and can reveal movement, so record people only with consent.
- Keep real names out of filenames. The published dataset summary shows filenames, which include labels and times.
- Aeris does not identify people or estimate their position.
- Do not expose the local host (port 8000) to the internet.

## Repository structure

```text
aeris/
├── api/          Server-side sign-in functions
├── dashboard/    Landing page, guide, simulation and live UI
├── firmware/     ESP32 firmware (PlatformIO)
├── host/         Server, signal processing, training and tests
├── docs/         Research notes, troubleshooting, screenshots
├── Dockerfile    Demo container
└── render.yaml   Render service
```

Help with problems is in the [troubleshooting guide](docs/TROUBLESHOOTING.md).

## Team

| Member | GitHub |
| --- | --- |
| Muhammad Anas (lead) | [@i-anasop](https://github.com/i-anasop) |
| Inshal Raza Rabbani | [@Inshal-Rabbani](https://github.com/Inshal-Rabbani) |
| Rehan Malik | [@i-rehanop](https://github.com/i-rehanop) |
| Ismail Shah | [@i-ismailop](https://github.com/i-ismailop) |

## Contributing

Issues and pull requests are welcome. Do not attach private recordings, passwords or local configuration files.

## License

Released under the [MIT License](LICENSE).
