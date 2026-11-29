# Sound detection on the edge (audio node)

Author: Zielieba Alberic Queneth Hien

This folder has the audio half of SoundGuard: the sound dataset, the Edge Impulse model, the Wokwi ESP32-S3 audio node that publishes MQTT events to the server, and the measured results.

```
sound_edge_ai/
├── dataset/
│   ├── prepare_dataset.py              builds 1 s / 16 kHz mono windows, split by recording
│   ├── freesound_screams.tsv           the 103 Freesound scream recordings used (CC0 / CC-BY)
│   └── download_freesound_screams.ps1  downloads them (Windows PowerShell)
├── evaluation/
│   ├── metrics.py                      accuracy, confusion matrix, false alarms, latency
│   └── diagnose_dataset.py             finds near-silent / mislabelled windows
├── training_fallback/train_local.py    same CNN trained on a PC, float32 + int8 TFLite export
├── mqtt/
│   ├── sound_event.schema.json         event payload sent to the server
│   └── sound_listener.py               test subscriber, logs sound-to-server delay
├── wokwi_audio_node/                   sketch.ino, diagram.json, libraries.txt
└── results/
    ├── edge_impulse_runs.md            every training run (v1 to v5) and the test results
    ├── wokwi_run_2026-11-25.md         Wokwi simulation tally
    └── figures/                        int8 confusion matrix, Wokwi gunshot alert
```

## Dataset

| Class | Source | Train | Test |
|---|---|---|---|
| gunshot | UrbanSound8K `gun_shot` | 270 | 65 |
| scream | 103 Freesound recordings (CC0 / CC-BY) | 294 | 74 |
| background | other UrbanSound8K classes + ESC-50 (hard negatives kept) | 900 | 225 |
| **total** | | **1,464** | **364** |

All audio is converted to 16 kHz mono (same as the INMP441 microphone) and cut into 1 s windows. Whole recordings stay on one side of the split (UrbanSound8K official folds), so no recording is in both sets. 47 near-silent gunshot / scream windows were removed (`evaluation/diagnose_dataset.py`).

```
pip install numpy librosa soundfile
python dataset/prepare_dataset.py --us8k data/UrbanSound8K --esc50 data/ESC-50-master \
    --scream-dir data/freesound_screams --out data/sound_windows --per-class 300 --max-per-clip 6
```

The datasets are not in the repository (`data/` is ignored). UrbanSound8K: https://urbansounddataset.weebly.com/urbansound8k.html, ESC-50: https://github.com/karolpiczak/ESC-50.

## Model (Edge Impulse)

- Window 1000 ms at 16 kHz; MFE features: 20 ms frames, 10 ms stride, 40 filters, FFT 512, noise floor −52 dB, giving a 99 × 40 input.
- 2D CNN: 3 conv layers (8, 16, 32 filters, 3 × 3), max-pooling, dropout 0.25, softmax over background / gunshot / scream.
- Training: 200 epochs, Adam (lr 0.001), class weighting, light augmentation, 20% validation.
- Deployment: int8 quantisation with the EON Compiler, Arduino library, target ESP32 at 240 MHz.

## Results (unseen test set, 364 windows)

| | float32 | int8 |
|---|---|---|
| Accuracy | 78.9% | 78.6% |
| Recall background / gunshot / scream | 84.0 / 67.7 / 73.0% | 84.0 / 67.7 / 71.6% |
| Background windows flagged as a threat | 16.0% | 16.0% |

AUC 0.90, weighted F1 0.79. On the device: CNN 27 ms and MFE 683 ms per 1 s window (710 ms total), 22.3 KB RAM, 42.9 KB flash. The node therefore classifies one window per second, without overlap.

![int8 confusion matrix](results/figures/ei_confusion_int8.png)

## Wokwi audio node

1. On wokwi.com create an ESP32-S3 project and paste `sketch.ino`, `diagram.json` and `libraries.txt` (PubSubClient, ArduinoJson).
2. Press Play. Red button = gunshot, yellow = scream, blue = background; the potentiometer sets room noise.
3. When a threat passes the threshold, the node lights the red LED, sounds the buzzer and publishes on `soundguard/cheick-alberic/events` (broker.emqx.io):
   `{"class": "gunshot", "confidence": 0.979, "timestamp": 1795604274.07, ...}`
4. To watch the events without the server: `pip install paho-mqtt` then `python mqtt/sound_listener.py`.

The browser demo uses a rule-based stand-in (`USE_EI_MODEL 0`), because Wokwi in the browser cannot load the Edge Impulse library. Set it to 1 and include the exported library to run the int8 model on a real ESP32-S3.

Wokwi run: gunshot (0.979) and scream (0.956) detected in a quiet room, 0 false alarms in 28 background windows, and threats missed at maximum noise.

![Wokwi gunshot alert](results/figures/wokwi_gunshot_alert.png)
