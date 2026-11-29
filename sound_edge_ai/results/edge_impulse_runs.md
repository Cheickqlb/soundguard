# Edge Impulse runs (validation set unless stated)

## v1 (2026-11-25): MFE 40 / 1D CNN 8-16, 100 cycles, lr 0.005, aug low, 300 per class
| Version | Accuracy | Loss | Bg->bg | Gun->gun | Scream->scream | F1 bg/gun/scr | AUC |
|---|---|---|---|---|---|---|---|
| int8 | 71.1% | 0.61 | 50.9% (22.8% gun, 26.3% scr) | 79.3% | 81.5% | 0.59/0.75/0.76 | 0.89 |
| float32 | 69.4% | 0.61 | 47.4% | 77.6% | 81.5% | 0.56/0.73/0.75 | 0.89 |
On-device (ESP32 target, EON RAM-optimized, int8): 86 ms inference, 35.0 KB peak RAM, 41.0 KB flash.
Issue: ~49% of background windows predicted as threats -> next: bigger net (16-32-64), 200 cycles, auto-weight; extra 600/150 background ready.

## v2 (2026-11-25): 1D CNN 16-32-64 (k3) + dropout 0.25, 200 cycles, auto-weight, target ESP-EYE 240 MHz
| Version | Accuracy | Loss | Bg->bg | Gun->gun | Scream->scream | F1 bg/gun/scr |
|---|---|---|---|---|---|---|
| float32 | 73.3% | 0.62 | 61.4% (5.3% gun, 33.3% scr) | 70.7% | 86.2% | 0.63/0.80/0.76 |
Background->gunshot false alarms fell from 22.8% to 5.3%; background->scream still 33%. Next: add 600/150 extra background.

## v3 (2026-11-25): v2 network + 600 extra background (900 bg / 300 / 300)
| Version | Accuracy | Loss | Bg->bg | Gun->gun | Scream->scream | F1 bg/gun/scr | AUC |
|---|---|---|---|---|---|---|---|
| float32 | 78.3% | 0.52 | 92.3% (0% gun, 7.7% scr) | 57.4% (42.6% -> bg) | 56.9% (40% -> bg) | 0.84/0.71/0.64 | 0.90 |
False alarms fixed (7.7%), but ~40% of threats now missed. Next: confirm auto-weight; else 2D conv network.

## v4 (2026-11-25): v3 + auto-weight classes
| float32 | 69.3% | 0.64 | Bg 84.5% (15.5% scr) | Gun 44.4% (37% bg, 18.5% scr) | Scream 47.7% (50.8% bg) | F1 0.79/0.61/0.46 |
Worse than v3. Next: 2D conv 8-16-32, lr 0.001; local diagnosis with train_local.py in parallel.

## Data diagnosis (2026-11-25, local, evaluation/diagnose_dataset.py)
Random forest on log-mel mean/std/max + RMS features, trained on train, scored on TEST (900 bg/300/300 train):
accuracy 84.3%; recall bg 0.911, gunshot 0.693, scream 0.787. Confusion [[205,6,14],[21,52,2],[15,1,59]].
47 gunshot/scream windows were near-silent (RMS < 0.005; mostly UrbanSound8K gunshot tails) = effectively mislabelled.
Clean threat set (quiet removed): cen4100_threats_clean = train 270 gunshot / 294 scream, test 65 / 74.

## v5 FINAL CANDIDATE (2026-11-25): clean threats (47 near-silent removed), 2D CNN 8-16-32 k3 + dropout 0.25, lr 0.001, 200 cycles, auto-weight
Data: train ~900 bg / 270 gunshot / 294 scream; test 375 bg (225 + 150 extra) / 65 / 74.
| Version | Accuracy | Loss | Bg->bg | Gun->gun | Scream->scream | F1 bg/gun/scr | AUC | W. precision/recall/F1 |
|---|---|---|---|---|---|---|---|---|
| float32 (val) | 83.3% | 0.46 | 89.5% (0.6% gun, 9.9% scr) | 83.9% (14.3% bg) | 66.7% (33.3% bg) | 0.86/0.90/0.69 | 0.92 | 0.83/0.83/0.83 |
Progression for report: v1 71.1% (int8) -> v5 83.3%; bg->threat false alarms 49% -> 10.5%.
| int8 (val) | 83.6% | - | 91.2% | 82.1% | 65.2% | 0.87/0.89/0.69 | 0.92 | 0.84/0.84/0.83 |
On-device (ESP-EYE ESP32 240 MHz, EON RAM-optimized, int8): 27 ms inference, 28.6 KB peak RAM, 60.1 KB flash (v1 was 86 ms / 35 KB / 41 KB).

### v5 Model testing (unseen TEST set, float32, EI default confidence threshold 0.6)
Test uploaded: 225 bg / 65 gunshot / 74 scream = 364 windows (the 150 extra bg test windows were not in this run).
Counts reconstructed from the % matrix (all rows sum exactly):
| True \ Pred | background | gunshot | scream | uncertain |
|---|---|---|---|---|
| background (225) | 152 | 3 | 26 | 44 |
| gunshot (65) | 9 | 43 | 0 | 13 |
| scream (74) | 11 | 0 | 39 | 24 |
Accuracy 64.29% (234/364, uncertain counted as wrong); AUC 0.90; weighted P/R/F1 0.80/0.79/0.79; F1 0.77/0.77/0.56.
Excluding uncertain (283 confident windows, 77.7% coverage): accuracy 82.7%; recall bg 84.0%, gunshot 82.7%, scream 78.0%.
Background -> threat (false alarm) rate: 29/225 = 12.9% of windows; gunshot<->scream confusion is zero.

### v5 Model testing, float32, confidence threshold 0.3 (= plain argmax for 3 classes, no "uncertain")
| True \ Pred | background | gunshot | scream |
|---|---|---|---|
| background (225) | 189 | 3 | 33 |
| gunshot (65) | 17 | 44 | 4 |
| scream (74) | 20 | 0 | 54 |
Accuracy 78.85% (287/364); AUC 0.90; weighted P/R/F1 0.80/0.79/0.79; F1 0.84/0.79/0.65.
Background -> threat: 36/225 = 16.0%. Threat -> background (missed): gunshot 26.2%, scream 27.0%.

### v5 Model testing, int8, threshold 0.3
Accuracy 78.57% (286/364); AUC 0.90; weighted P/R/F1 0.80/0.79/0.79; F1 0.84/0.79/0.65.
Matrix: bg 189/3/33, gunshot 17/44/4, scream 21/0/53. Only one window differs from float32 (a scream -> background).

### Deployment page estimate (ESP-EYE ESP32 240 MHz, int8, EON Compiler)
MFE 683 ms / 22.3 KB RAM; classifier 27 ms / 12.2 KB RAM / 42.9 KB flash; total 710 ms, 22.3 KB RAM. Accuracy 78.57%.
=> 250 ms hop impossible on ESP32; device runs one 1 s window per second. Faster option (future): MFE stride 0.02 or ESP32-S3 vector ops.
