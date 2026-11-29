"""Fallback for Edge Impulse: train the same small CNN on your own PC and export
an 8-bit (int8) TensorFlow Lite model.

Use it only if Edge Impulse is not possible before the deadline. It reads the
folders made by dataset/prepare_dataset.py and writes everything the report needs.

    pip install "tensorflow>=2.15" librosa soundfile numpy
    python train_local.py --data ~/data/cen4100_sound --out results_local

Outputs in --out:
    model_float32.tflite, model_int8.tflite   (sizes go in the report)
    preds_float32.csv, preds_int8.csv          (feed to evaluation/metrics.py --csv)
    summary.json                               (accuracy, sizes, PC inference time)
    model_int8.h                               (C array for TensorFlow Lite Micro on the ESP32-S3)

Inference time printed here is on your PC, not the ESP32-S3. Say so in the
report, or report model size + parameter count and cite TFLM numbers instead.
"""
import argparse, csv, json, time
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf

LABELS = ["background", "gunshot", "scream"]
SR, N_MELS, N_FFT, WIN, HOP = 16000, 40, 512, 320, 160    # 20 ms frames, 10 ms stride (like Edge Impulse MFE)


def features(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    y = np.pad(y, (0, max(0, SR - len(y))))[:SR]
    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, win_length=WIN, hop_length=HOP,
                                       n_mels=N_MELS, center=False, power=2.0)
    m = librosa.power_to_db(m + 1e-10, ref=1.0, top_db=None)
    m = (np.clip(m, -100, 20) + 100) / 120               # scale dB to 0..1
    return m.T.astype(np.float32)                         # (frames, 40)


def load_split(folder):
    X, y, names = [], [], []
    for p in sorted(Path(folder).glob("*.wav")):
        lab = p.name.split(".")[0]
        if lab not in LABELS:
            continue
        X.append(features(p)); y.append(LABELS.index(lab)); names.append(p.name)
    if not X:
        raise SystemExit(f"no labelled .wav files in {folder}")
    return np.stack(X), np.array(y), names


def build(input_shape):
    import tensorflow as tf
    L = tf.keras.layers
    return tf.keras.Sequential([
        L.Input(shape=input_shape),
        L.Conv1D(8, 3, padding="same", activation="relu"),
        L.MaxPooling1D(2, padding="same"), L.Dropout(0.25),
        L.Conv1D(16, 3, padding="same", activation="relu"),
        L.MaxPooling1D(2, padding="same"), L.Dropout(0.25),
        L.Flatten(),
        L.Dense(len(LABELS), activation="softmax"),
    ])


def augment(X, rng):
    """Light augmentation, like Edge Impulse's: noise + time and frequency masks."""
    X = X + rng.normal(0, 0.02, X.shape).astype(np.float32)
    for x in X:
        t = rng.integers(0, x.shape[0] - 10); x[t:t + rng.integers(0, 10)] = 0
        f = rng.integers(0, x.shape[1] - 4); x[:, f:f + rng.integers(0, 4)] = 0
    return np.clip(X, 0, 1)


def run_tflite(model_bytes, X):
    import tensorflow as tf
    it = tf.lite.Interpreter(model_content=model_bytes)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    probs, times = [], []
    for x in X:
        x = x[None]
        if inp["dtype"] == np.int8:
            s, z = inp["quantization"]; x = np.round(x / s + z).clip(-128, 127).astype(np.int8)
        it.set_tensor(inp["index"], x)
        t = time.perf_counter(); it.invoke(); times.append((time.perf_counter() - t) * 1000)
        o = it.get_tensor(out["index"])[0]
        if out["dtype"] == np.int8:
            s, z = out["quantization"]; o = (o.astype(np.float32) - z) * s
        probs.append(o)
    return np.array(probs), float(np.mean(times))


def write_preds(path, names, y, probs, ms):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "truth", "pred", "p_background", "p_gunshot", "p_scream", "infer_ms"])
        for n, t, p in zip(names, y, probs):
            w.writerow([n, LABELS[t], LABELS[int(np.argmax(p))], *[f"{v:.4f}" for v in p], f"{ms:.3f}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with training/ and testing/")
    ap.add_argument("--out", default="results_local")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import tensorflow as tf
    tf.keras.utils.set_random_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    print("extracting features ...")
    Xtr, ytr, _ = load_split(Path(a.data) / "training")
    Xte, yte, nte = load_split(Path(a.data) / "testing")
    print(f"train {Xtr.shape}, test {Xte.shape}, class counts train {np.bincount(ytr, minlength=3)}")

    idx = rng.permutation(len(Xtr)); nval = int(0.2 * len(Xtr))
    va, tr = idx[:nval], idx[nval:]
    model = build(Xtr.shape[1:])
    model.compile(optimizer=tf.keras.optimizers.Adam(a.lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    cw = {k: len(ytr) / (3 * max(1, (ytr == k).sum())) for k in range(3)}   # balance classes
    best = None; best_acc = -1
    for ep in range(a.epochs):                                            # fresh augmentation each epoch
        h = model.fit(augment(Xtr[tr].copy(), rng), ytr[tr], validation_data=(Xtr[va], ytr[va]),
                      epochs=1, batch_size=32, class_weight=cw, verbose=0)
        acc = h.history["val_accuracy"][-1]
        if acc > best_acc:
            best_acc, best = acc, model.get_weights()
        if ep % 10 == 0 or ep == a.epochs - 1:
            print(f"epoch {ep+1:3d}  loss {h.history['loss'][-1]:.3f}  val_acc {acc:.3f}")
    model.set_weights(best)

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    f32 = conv.convert()
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([Xtr[i:i + 1]] for i in rng.choice(len(Xtr), min(300, len(Xtr)), replace=False))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    i8 = conv.convert()
    (out / "model_float32.tflite").write_bytes(f32)
    (out / "model_int8.tflite").write_bytes(i8)
    arr = ",".join(str(b) for b in i8)
    (out / "model_int8.h").write_text(f"// int8 model, {len(i8)} bytes\nalignas(16) const unsigned char g_model[] = {{{arr}}};\n"
                                       f"const unsigned int g_model_len = {len(i8)};\n")

    summary = dict(params=int(model.count_params()), input_shape=list(Xtr.shape[1:]),
                   best_val_accuracy=float(best_acc), n_train=int(len(tr)), n_val=int(nval), n_test=int(len(Xte)))
    for name, mb in (("float32", f32), ("int8", i8)):
        probs, ms = run_tflite(mb, Xte)
        acc = float((probs.argmax(1) == yte).mean())
        write_preds(out / f"preds_{name}.csv", nte, yte, probs, ms)
        summary[name] = dict(test_accuracy=acc, size_kb=round(len(mb) / 1024, 1), pc_inference_ms=round(ms, 3))
        print(f"{name}: test accuracy {acc*100:.1f}%  size {len(mb)/1024:.1f} KB  PC inference {ms:.2f} ms")
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print(f"\nnext: python ../evaluation/metrics.py --csv {out}/preds_int8.csv --hop 0.25 --title 'int8 CNN (local)' --out {out}/metrics_int8")


if __name__ == "__main__":
    main()
