"""Build the 3-class dataset (background / gunshot / scream) for Edge Impulse.

Output: 1-second, 16 kHz, mono, 16-bit WAV clips named "<label>.<id>.wav", which
the Edge Impulse uploader turns into labels automatically, split into
training/ and testing/ folders with no source recording shared between them.

Sources (download them first, see DATASET_PLAN.md):
  --us8k     UrbanSound8K root  (gun_shot -> gunshot, 9 other classes -> background)
  --esc50    ESC-50 root        (all 50 classes -> background, incl. hard negatives)
  --fsd50k   FSD50K root        (Screaming -> scream, Gunshot_and_gunfire -> gunshot)
  --scream-dir / --gunshot-dir / --background-dir
             any extra folders of audio files (Freesound downloads, own recordings)

Usage:
  pip install numpy librosa soundfile
  python prepare_dataset.py --us8k ~/data/UrbanSound8K --esc50 ~/data/ESC-50-master \
      --fsd50k ~/data/FSD50K --out ~/data/cen4100_sound --per-class 1200
  edge-impulse-uploader --category training ~/data/cen4100_sound/training/*.wav
  edge-impulse-uploader --category testing  ~/data/cen4100_sound/testing/*.wav
"""
import argparse, csv, hashlib, os, random, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf

SR = 16000
WIN = SR                     # 1 s
AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".aiff", ".aif"}
LABELS = ("background", "gunshot", "scream")

# ESC-50 categories that sound most like our threats: reported separately as
# "hard negatives" when measuring false alarms.
HARD_NEGATIVES = {"fireworks", "door_wood_knock", "clapping", "glass_breaking",
                  "door_wood_creaks", "crying_baby", "laughing", "siren",
                  "car_horn", "dog", "jackhammer", "drilling", "children_playing",
                  "dog_bark", "street_music"}


# --------------------------------------------------------------- helpers ---
def test_split(key, test_ratio):
    """Stable train/test assignment from a source id (same id -> same split)."""
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 1000
    return "testing" if h < test_ratio * 1000 else "training"


def load(path):
    try:
        y, _ = librosa.load(path, sr=SR, mono=True)
    except Exception as e:                       # unreadable / corrupt file
        print(f"  skip {path}: {e}", file=sys.stderr)
        return None
    if y.size == 0 or not np.isfinite(y).all():
        return None
    return y.astype(np.float32)


def frame_rms(y, frame=320):
    n = len(y) // frame
    if n == 0:
        return np.array([np.sqrt(np.mean(y ** 2))])
    return np.sqrt(np.mean(y[: n * frame].reshape(n, frame) ** 2, axis=1))


def pad(y):
    if len(y) >= WIN:
        return y[:WIN]
    out = np.zeros(WIN, dtype=np.float32)
    off = (WIN - len(y)) // 2
    out[off: off + len(y)] = y
    return out


def event_windows(y, label, max_per_clip, rng):
    """1 s windows that contain the event.
    gunshot: centred so the onset (loudest frame) sits 150-400 ms into the window.
    scream : sliding windows (50 % hop) whose energy is well above the clip's floor."""
    if len(y) <= WIN:
        return [(0.0, pad(y))]
    rms = frame_rms(y)
    floor = np.percentile(rms, 10) + 1e-6
    out = []
    if label == "gunshot":
        loud = np.argsort(rms)[::-1]
        used = []
        for f in loud:
            t = f * 320
            if any(abs(t - u) < WIN for u in used):
                continue
            if rms[f] < 4 * floor and used:
                break
            start = int(np.clip(t - rng.randint(int(0.15 * SR), int(0.4 * SR)), 0, len(y) - WIN))
            used.append(t)
            out.append((start / SR, y[start: start + WIN]))
            if len(out) >= max_per_clip:
                break
    else:  # scream
        hop = WIN // 2
        cands = []
        for start in range(0, len(y) - WIN + 1, hop):
            seg = y[start: start + WIN]
            e = np.sqrt(np.mean(seg ** 2))
            if e > 3 * floor:
                cands.append((e, start))
        cands.sort(reverse=True)
        for e, start in cands[:max_per_clip]:
            out.append((start / SR, y[start: start + WIN]))
        if not out:                               # quiet clip: take the loudest second
            f = int(np.argmax(rms)) * 320
            start = int(np.clip(f - WIN // 2, 0, len(y) - WIN))
            out.append((start / SR, y[start: start + WIN]))
    return out


def background_windows(y, max_per_clip, rng):
    if len(y) <= WIN:
        return [(0.0, pad(y))]
    starts = list(range(0, len(y) - WIN + 1, WIN // 2))
    rng.shuffle(starts)
    out = []
    for s in starts:
        seg = y[s: s + WIN]
        if np.max(np.abs(seg)) < 1e-3:            # digital silence adds nothing
            continue
        out.append((s / SR, seg))
        if len(out) >= max_per_clip:
            break
    return out


def normalise(seg):
    peak = np.max(np.abs(seg))
    if peak > 0.99:                               # avoid clipping only; keep loudness cues
        seg = seg * (0.99 / peak)
    return seg


# ---------------------------------------------------------- source scans ---
def scan_us8k(root):
    root = Path(root)
    # official layout: metadata/UrbanSound8K.csv + audio/foldN; Kaggle copy: CSV + foldN at the root
    meta = next(p for p in (root / "metadata" / "UrbanSound8K.csv", root / "UrbanSound8K.csv") if p.exists())
    audio = root / "audio" if (root / "audio").is_dir() else root
    with open(meta, newline="") as f:
        for r in csv.DictReader(f):
            label = "gunshot" if r["class"] == "gun_shot" else "background"
            path = audio / f"fold{r['fold']}" / r["slice_file_name"]
            # official folds: 1-8 train, 9-10 test. fsID keeps slices of one
            # recording together; UrbanSound8K already keeps an fsID in one fold.
            split = "testing" if int(r["fold"]) in (9, 10) else "training"
            yield dict(path=path, label=label, split=split, source="us8k",
                       group=f"us8k-{r['fsID']}", subclass=r["class"], license="CC (see UrbanSound8K)")


def scan_esc50(root):
    meta = Path(root) / "meta" / "esc50.csv"
    with open(meta, newline="") as f:
        for r in csv.DictReader(f):
            split = "testing" if r["fold"] == "5" else "training"
            yield dict(path=Path(root) / "audio" / r["filename"], label="background",
                       split=split, source="esc50", group=f"esc50-{r['src_file']}",
                       subclass=r["category"], license="CC BY-NC 3.0")


def scan_fsd50k(root, test_ratio):
    root = Path(root)
    gt = root / "FSD50K.ground_truth"
    for part, audio_dir in (("dev", "FSD50K.dev_audio"), ("eval", "FSD50K.eval_audio")):
        meta = gt / f"{part}.csv"
        if not meta.exists():
            continue
        with open(meta, newline="") as f:
            for r in csv.DictReader(f):
                labs = r["labels"].lower()
                if "gunshot" in labs:
                    label = "gunshot"
                elif "screaming" in labs:
                    label = "scream"
                else:
                    continue                      # background comes from US8K/ESC-50
                split = "testing" if part == "eval" else "training"
                yield dict(path=root / audio_dir / f"{r['fname']}.wav", label=label, split=split,
                           source="fsd50k", group=f"fsd-{r['fname']}", subclass=label,
                           license="CC (per clip, see FSD50K)")


def scan_folder(folder, label, test_ratio):
    for p in sorted(Path(folder).rglob("*")):
        if p.suffix.lower() in AUDIO_EXT:
            g = f"{label}-dir-{p.stem}"
            yield dict(path=p, label=label, split=test_split(g, test_ratio), source="folder",
                       group=g, subclass=p.parent.name, license="check source")


# ------------------------------------------------------------------ main ---
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--us8k"); ap.add_argument("--esc50"); ap.add_argument("--fsd50k")
    ap.add_argument("--scream-dir", action="append", default=[])
    ap.add_argument("--gunshot-dir", action="append", default=[])
    ap.add_argument("--background-dir", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=1200, help="max training windows per class")
    ap.add_argument("--test-ratio", type=float, default=0.2, help="for sources without official splits")
    ap.add_argument("--max-per-clip", type=int, default=3, help="max windows cut from one recording")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    items = []
    if a.us8k:  items += list(scan_us8k(a.us8k))
    if a.esc50: items += list(scan_esc50(a.esc50))
    if a.fsd50k: items += list(scan_fsd50k(a.fsd50k, a.test_ratio))
    for d in a.scream_dir:     items += list(scan_folder(d, "scream", a.test_ratio))
    for d in a.gunshot_dir:    items += list(scan_folder(d, "gunshot", a.test_ratio))
    for d in a.background_dir: items += list(scan_folder(d, "background", a.test_ratio))
    if not items:
        sys.exit("No sources given. Pass at least one of --us8k/--esc50/--fsd50k/--*-dir.")

    # a recording listed in both splits (rare in UrbanSound8K) goes to training only
    splits = defaultdict(set)
    for i in items:
        splits[i["group"]].add(i["split"])
    for i in items:
        if len(splits[i["group"]]) > 1:
            i["split"] = "training"

    print("source clips:", dict(Counter((i["label"], i["split"]) for i in items)))
    rng.shuffle(items)

    # Background is plentiful: cap windows per clip at 1 so it spreads across
    # many recordings and sub-classes instead of a few long ones.
    caps = {"training": a.per_class, "testing": max(1, int(a.per_class * a.test_ratio / (1 - a.test_ratio)))}
    counts = defaultdict(int)
    out = Path(a.out)
    for sp in ("training", "testing"):
        (out / sp).mkdir(parents=True, exist_ok=True)
    rows = []
    for it in items:
        key = (it["label"], it["split"])
        if counts[key] >= caps[it["split"]]:
            continue
        y = load(it["path"]) if Path(it["path"]).exists() else None
        if y is None:
            continue
        if it["label"] == "background":
            wins = background_windows(y, 1, rng)
        else:
            wins = event_windows(y, it["label"], a.max_per_clip, rng)
        for off, seg in wins:
            if counts[key] >= caps[it["split"]]:
                break
            counts[key] += 1
            uid = hashlib.md5(f"{it['path']}:{off}".encode()).hexdigest()[:10]
            name = f"{it['label']}.{it['source']}_{uid}.wav"
            sf.write(out / it["split"] / name, normalise(pad(seg)), SR, subtype="PCM_16")
            rows.append(dict(file=f"{it['split']}/{name}", label=it["label"], split=it["split"],
                             source=it["source"], group=it["group"], subclass=it["subclass"],
                             hard_negative=int(it["label"] == "background" and it["subclass"] in HARD_NEGATIVES),
                             original=str(it["path"]), offset_s=round(off, 3), license=it["license"]))

    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # leakage check: no recording group may appear in both splits
    g = defaultdict(set)
    for r in rows:
        g[r["group"]].add(r["split"])
    leaks = [k for k, v in g.items() if len(v) > 1]
    print("\nwindows written:")
    for lab in LABELS:
        print(f"  {lab:<11} train={counts[(lab, 'training')]:>5}  test={counts[(lab, 'testing')]:>5}")
    print(f"hard-negative background windows: {sum(r['hard_negative'] for r in rows)}")
    print("leakage check:", "OK, no recording in both splits" if not leaks else f"{len(leaks)} groups leak: {leaks[:5]}")
    low = [lab for lab in LABELS if counts[(lab, 'training')] < 0.5 * a.per_class]
    if low:
        print(f"WARNING: under half the target for {low}. Add sources or lower --per-class "
              "so the classes stay balanced (or use class weights in Edge Impulse).")
    print(f"manifest: {out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
