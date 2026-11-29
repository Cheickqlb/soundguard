# SoundGuard: AI Sound-Triggered Security Camera

IoT project: a dangerous sound (gunshot or scream) detected on an ESP32-S3 audio node triggers photographs, face recognition and an instant Telegram alert. This repository contains the server side, the audio node and sound model (`sound_edge_ai/`), and the measured results.

**Authors:** Zielieba Alberic Queneth Hien, Cheick Ould Nema

## How it works

1. The audio node classifies 1-second audio windows (gunshot / scream / background) and publishes an event over MQTT:
   `{"class": "scream", "confidence": 0.91, "timestamp": 1795604274.07}`
2. The server receives the event, takes 3 photos, and recognises enrolled faces (others are labelled "Unknown").
3. The server sends a Telegram alert with the annotated photo, stores the event in SQLite and shows it on a web dashboard.

![Architecture](docs/architecture.png)

## Repository contents

| Folder | Contents |
|---|---|
| `server/` | `server.py` (MQTT, face recognition, Telegram, dashboard), `enroll_face.py`, `fake_event.py` (event simulator), `check_mqtt.py`, `get_chat_id.py`, `config.py` |
| `sound_edge_ai/` | Audio node: dataset scripts, Edge Impulse model results, Wokwi ESP32-S3 sketch that publishes the MQTT events, evaluation scripts and figures. See [sound_edge_ai/README.md](sound_edge_ai/README.md) |
| `dataset_preparation/` | `prepare_dataset.py`: first version of the dataset script (5 s clips, Kaggle screams) |
| `results/` | `soundguard_events.csv` (79 recorded events) and `SoundGuard_Results.xlsx` (latency and face recognition analysis) |
| `docs/` | Figures |

## Run the server (Windows / Python 3.10)

```
pip install -r requirements.txt
```
On Windows, if `face_recognition` fails to build dlib, install a pre-built version:
```
pip install dlib-bin
pip install face_recognition --no-deps
pip install face_recognition_models click
```
Then, inside `server/`:
1. Put your Telegram bot token in `config.py`, send a message to your bot, and run `python get_chat_id.py` to get the chat ID.
2. Run `python check_mqtt.py` to find an MQTT broker reachable from your network and copy the suggested settings into `config.py`.
3. Enrol a consenting person: `python enroll_face.py <Name>` (SPACE = photo, Q = quit).
4. Start the server: `python server.py`, then open http://localhost:5000
5. In a second terminal, simulate sound events: `python fake_event.py scream`, or `python fake_event.py test 20` for a latency test.

## Dataset

The final sound model in the paper uses 1-second windows built with `sound_edge_ai/dataset/prepare_dataset.py` (1,464 training and 364 test windows, split by recording); see [sound_edge_ai/README.md](sound_edge_ai/README.md). The zip and steps below are the first 5-second version of the dataset.

**Prepared dataset used in the paper (1,454 clips, 16 kHz mono, 3 classes):** [SoundGuard_dataset.zip](https://drive.google.com/file/d/1zo9BDmILYICaghY-Y5-Z_Mu6yVgLJdUY/view?usp=sharing)

### Rebuild it yourself

Download into one folder (`data/`): UrbanSound8K, ESC-50 and the Kaggle Human Screaming Detection Dataset. Then run `python prepare_dataset.py`. Result used in the paper: gunshot 374, scream 499, background 581 clips.

- UrbanSound8K: https://urbansounddataset.weebly.com/urbansound8k.html
- ESC-50: https://github.com/karolpiczak/ESC-50
- Human Screaming Detection Dataset: https://www.kaggle.com/datasets/whats2000/human-screaming-detection-dataset

## Sound model results (364 unseen test windows)

- int8 CNN on the ESP32: 78.6% test accuracy (float32 78.9%), AUC 0.90
- 27 ms CNN inference per 1 s window (710 ms with MFE features), 22.3 KB RAM, 42.9 KB flash
- 16% of background windows flagged as a threat; details in [sound_edge_ai/README.md](sound_edge_ai/README.md)

## Results (78 events after optimisation)

- Median end-to-end alert time: 3.66 s; 89.7% of alerts within 5 s
- Face recognition with two enrolled users: 82.5% of events labelled exactly, no identity confusion

![Latency](docs/latency_per_event.png)

## Privacy

Enrolment photos, event photos and the database stay on the local machine and are excluded from this repository (`.gitignore`). Face data were collected only from the two authors, with consent (KVKK, Law No. 6698).
