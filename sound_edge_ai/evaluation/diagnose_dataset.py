"""Quick data check: loudness per class/source and a fast baseline classifier
(random forest on log-mel statistics). If this baseline is also poor, the
problem is in the clips, not in the Edge Impulse settings.

    python diagnose_dataset.py <dir with training/ testing/> [<extra dir> ...]
"""
import sys, csv
from pathlib import Path
from collections import defaultdict
import numpy as np, soundfile as sf, librosa
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report

LABELS = ["background", "gunshot", "scream"]

def feats(y):
    m = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=16000, n_fft=512, hop_length=160, win_length=320, n_mels=40) + 1e-10)
    rms = librosa.feature.rms(y=y, frame_length=320, hop_length=160)[0]
    return np.concatenate([m.mean(1), m.std(1), m.max(1), [rms.max(), rms.mean(), rms.max() / (np.percentile(rms, 10) + 1e-6)]])

def load(dirs, split):
    X, y, src, info = [], [], [], defaultdict(list)
    for d in dirs:
        for p in sorted((Path(d) / split).glob("*.wav")):
            lab = p.name.split(".")[0]
            a, _ = sf.read(p, dtype="float32")
            X.append(feats(a)); y.append(LABELS.index(lab))
            s = p.name.split(".")[1].split("_")[0]
            info[(lab, s)].append((np.sqrt(np.mean(a ** 2)), np.abs(a).max()))
    return np.array(X), np.array(y), info

dirs = sys.argv[1:]
Xtr, ytr, info = load(dirs, "training")
Xte, yte, _ = load(dirs, "testing")
print("loudness by class/source (train): n, median RMS, median peak, % near-silent (RMS<0.005)")
for k, v in sorted(info.items()):
    a = np.array(v)
    print(f"  {k[0]:<10} {k[1]:<7} n={len(a):4d}  rms={np.median(a[:,0]):.4f}  peak={np.median(a[:,1]):.3f}  quiet={100*np.mean(a[:,0]<0.005):.0f}%")
clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0, n_jobs=-1).fit(Xtr, ytr)
p = clf.predict(Xte)
print("\nrandom-forest baseline on the TEST set")
print(confusion_matrix(yte, p))
print(classification_report(yte, p, target_names=LABELS, digits=3))
