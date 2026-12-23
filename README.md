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

Wi-Fi reaches a receiver along many paths. A moving body changes those paths, and the change shows up in **Channel State Information (CSI)**, the per-subcarrier description of the radio channel. Aeris captures CSI with an ESP32 and classifies windows of about 6 seconds as **Quiet, Walking, Clapping, Squatting or Jumping**.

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

The code also contains a NumPy MLP written from scratch, a CNN-LSTM and a transformer.

## Results

Scored on 31 recordings from **one person in one room**. Every number comes from recordings the model did not train on.

| Window accuracy | Mixed sessions (5-fold) | New session |
| --- | --- | --- |
| Previous design (3 s windows, noise-floor scaling) | 67% | 33% |
| **Current design, trained on our recordings** | **70%** | **54%** |
| Current design, pretrained on the public dataset first | 66% | 40% |

"New session" means training on one recording session and testing on another, which is closest to real use. Chance is 20%.

**Per movement, new session**

| Movement | Precision | Recall |
| --- | --- | --- |
| Quiet | 90% | 77% |
| Walking | 32% | 56% |
| Clapping | 60% | 66% |
| Squatting | 5% | 1% |
| Jumping | 57% | 58% |

Squatting is mostly mistaken for walking.

- 54% is still modest. Expect mistakes, and do not use this for anything that matters.
- Nothing shows that the model works for another person or room.
- The deployed file is trained on all 31 recordings; the table estimates how that method performs.
- These designs were compared on the same small set of recordings, so the best number is likely a little optimistic.

Reproduce with `research/finetune.py` and `research/baseline_current.py`.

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

These research models are **not** deployed. Pretraining on this data lowered accuracy on our recordings, so the deployed model uses our data only. Reproduce it with:

```shell
python research/train_public.py --data path/to/dataset
```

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

### Record and train

From `host/`:

```shell
python record_pilot.py --port COM5 --consent     # use your own serial port
python -m aeris.train --data ../data --model cnn1d
```

These train the older experimental models. To rebuild the default model from your own recordings, run `research/finetune.py`. To run a different checkpoint, start the host with `python live.py --model path/to/model.pt`.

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
