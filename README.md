<div align="center">

<img src="docs/poster.jpg" alt="Aeris: see movement through Wi-Fi signals. A person walks between a router and an ESP32." width="100%">

# Aeris

**Movement sensing from Wi-Fi, with no camera and no microphone**

An ESP32 reads how a 2.4 GHz signal changes as a person moves, and a neural network names the movement.

[**Live demo**](https://getaeris.vercel.app) &nbsp;|&nbsp; [**How it works**](https://getaeris.vercel.app/how-it-works) &nbsp;|&nbsp; [**Simulation**](https://getaeris.vercel.app/simulation) &nbsp;|&nbsp; [Run it yourself](#run-it-yourself)

[![Featured on GenZTech](https://img.shields.io/badge/featured-GenZTech-dc2991)](https://genztech.blog/p/aeris-nutech-wifi-movement-sensing-esp32/)
[![CI](https://github.com/i-anasop/aeris/actions/workflows/ci.yml/badge.svg)](https://github.com/i-anasop/aeris/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/license-MIT-02A84B)
![Model](https://img.shields.io/badge/model-PyTorch%201D--CNN-ee4c2c)
![Hardware](https://img.shields.io/badge/hardware-ESP32-333333)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)

</div>

## Featured

> 📰 **GenZTech Campus Radar** · December 2026
>
> ### [NUTECH Students Built a Wi-Fi Motion Sensor With No Camera](https://genztech.blog/p/aeris-nutech-wifi-movement-sensing-esp32/)
>
> A spotlight on how Aeris works, what it gets right and where it still fails.

## Overview

Cameras and wearables are the usual ways to recognize movement. Cameras record images, and wearables have to be worn. Aeris asks a narrower question: **can ordinary Wi-Fi tell broad movements apart?**

Wi-Fi reaches a receiver along many paths. A moving body changes those paths, and the change shows up in **Channel State Information (CSI)**, the per-subcarrier description of the radio channel. Aeris captures CSI with an ESP32 and classifies windows of about 6 seconds as **Quiet, Walking, Clapping, Squatting or Jumping**.

It is a university project for Artificial Neural Networks and Deep Learning, and a small research prototype. It is not a safety, security or medical system.

<table>
<tr>
<td width="50%"><img src="docs/screenshots/landing.jpg" alt="Landing page"></td>
<td width="50%"><img src="docs/screenshots/simulation.jpg" alt="Simulation page"></td>
</tr>
</table>

<table>
<tr>
<td width="33%"><img src="docs/screenshots/mobile-landing.jpg" alt="Mobile landing page"></td>
<td width="33%"><img src="docs/screenshots/mobile-guide.jpg" alt="Mobile guide"></td>
<td width="33%"><img src="docs/screenshots/mobile-simulation.jpg" alt="Mobile simulation"></td>
</tr>
</table>

## At a glance

| Question | Answer |
| --- | --- |
| What goes in? | Wi-Fi signal measurements from an ESP32 (no images, no audio) |
| What comes out? | One of five movements, with a score for each |
| What does the model? | A small 1D convolutional neural network in PyTorch |
| How good is it? | 54% on a new recording session, one person, one room (chance is 20%) |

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
  H --> P[52 subcarriers<br>Hampel filter<br>6 s windows]
  P --> N[1D-CNN]
  N --> D[Browser dashboard]
```

1. **Capture.** The ESP32 exchanges packets with the router and reports 64 CSI amplitudes, about 100 times a second.
2. **Calibrate.** A short quiet-room recording sets the scale for the live view.
3. **Clean.** The host keeps the 52 subcarriers that carry signal, removes spikes with a Hampel filter and normalizes the signal.
4. **Window.** The stream is read as windows of about 6 seconds, with a new estimate twice a second.
5. **Classify.** The CNN scores each window against the five labels.

## The model

| | |
| --- | --- |
| **Input** | About 6 seconds of 52 subcarriers, sampled at 33 Hz (192 steps) |
| **Normalisation** | Per window, so no room calibration is needed for prediction |
| **Network** | Two Conv1D blocks (64 and 128 filters), global average pooling, classifier head |
| **Size** | 58,821 trainable parameters |
| **Training** | 12 epochs, AdamW, one-cycle schedule, shift and gain augmentation |
| **Weights** | [`host/pretrained/aeris_v2.pt`](host/pretrained/aeris_v2.pt), used by default |

## Dataset

31 recordings (about 26 minutes) made by the team lead with one ESP32 and router, in one room.

| Movement | Quiet | Walking | Clapping | Squatting | Jumping |
| --- | --- | --- | --- | --- | --- |
| Recordings | 7 | 6 | 8 | 5 | 5 |

The recordings are private and are not part of this repository.

## Results

Two tests, both on recordings the model did not train on:

- **Mixed sessions:** 5-fold cross-validation over whole recordings.
- **New session:** train on one recording session, test on the other. This is closer to real use.

### Model comparison

| Network | Parameters | Mixed: accuracy | Mixed: macro-F1 | New session: accuracy | New session: macro-F1 |
| --- | --- | --- | --- | --- | --- |
| **1D-CNN (deployed)** | 58,821 | **70.3%** | **69.7%** | **53.8%** | **49.2%** |
| MLP written from scratch in NumPy | 8,965 | 63.2% | 62.6% | 42.8% | 43.5% |
| Transformer | 82,949 | 62.6% | 61.6% | 43.5% | 41.5% |
| CNN-LSTM | 79,525 | 45.0% | 42.4% | 37.7% | 35.4% |

The MLP uses two hand-made features per subcarrier; the others read the signal directly. Chance is about 20%.

### Deployed model, per movement

| Movement | Mixed: precision | Mixed: recall | New session: precision | New session: recall |
| --- | --- | --- | --- | --- |
| Quiet | 95% | 90% | 90% | 77% |
| Walking | 66% | 65% | 32% | 56% |
| Clapping | 79% | 53% | 60% | 66% |
| Squatting | 62% | 62% | 5% | 1% |
| Jumping | 54% | 80% | 57% | 58% |

### Read these numbers with care

- One person, one room. Nothing shows the model works for anyone or anywhere else.
- On a new session, squatting is mostly mistaken for walking.
- Models and settings were compared on the same small dataset, so the best figures are likely a little optimistic.
- Each network was trained once, with one random seed.
- The deployed file is trained on all 31 recordings; the tables estimate how that method performs.

Reproduce with `python research/compare_models.py path/to/recordings`.

## Run it yourself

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

A fresh clone includes the trained model in `host/pretrained/`, but no recordings.

### Train it for your own room

Accuracy depends heavily on the room and setup. From `host/`, record and train where you will use it:

```shell
python record_pilot.py --port COM5 --consent --repeats 5
python train_room.py --data ../data
```

It prints precision and recall on takes left out of training and replaces the live model.

### Tests

```shell
cd host && python -m unittest discover -s tests -v    # Python tests
pio run -d firmware                                   # firmware build, from the repo root
```

## Reproducing the results

The scripts fix their random seeds and split by whole recordings. The reported numbers were produced with Python 3.11, PyTorch 2.15 and NumPy 2.4 on a CPU; other versions can differ slightly.

```shell
pip install -r host/requirements.txt
python research/compare_models.py path/to/recordings     # model comparison
python research/baseline_current.py path/to/recordings   # earlier design
```

Our 31 recordings are private and are not in this repository; they can be shared with the course instructor. Anyone else can record their own with `host/record_pilot.py`.

Changes between versions are listed in the [changelog](CHANGELOG.md).

## Deployment

| Part | Where |
| --- | --- |
| Frontend and sign-in broker | Vercel (`vercel.json`, `api/`) |
| Python service | Render (`render.yaml`) |

Set `AERIS_BACKEND_URL` and `AERIS_DASHBOARD_TOKEN` on Vercel, and `AERIS_DASHBOARD_TOKEN` and `AERIS_INGEST_TOKEN` on Render. For direct ESP32 upload, copy `firmware/src/cloud_config.example.h` to `cloud_config.h` and keep it private.

The hosted backend is a **shared demo** without per-user storage. It may sleep when idle, and a restart can clear its state.

## Privacy and limitations

- No images or audio are captured. CSI is still sensor data and can reveal movement, so record people only with consent.
- Keep real names out of filenames. The published dataset summary uses placeholder names.
- Aeris does not identify people or estimate their position.
- Do not expose the local host (port 8000) to the internet.

## Repository structure

```text
aeris/
├── api/          Server-side sign-in functions
├── dashboard/    Landing page, guide, simulation and live UI
├── firmware/     ESP32 firmware (PlatformIO)
├── host/         Server, signal processing, training and tests
├── research/     Model comparison and shared training code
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
| Moeen | [@m-moeen](https://github.com/muhammad-moeen) |

## Contributing

Issues and pull requests are welcome. Do not attach private recordings, passwords or local configuration files.

## License

Released under the [MIT License](LICENSE).
