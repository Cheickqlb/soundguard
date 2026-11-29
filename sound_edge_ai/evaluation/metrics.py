"""Accuracy, confusion matrix, false alarms and latency for the sound classifier.

Inputs (pick one):
  --wokwi-log serial.txt    Wokwi serial monitor text; reads lines that start with "CSV,"
  --csv preds.csv           columns: truth,pred[,p_background,p_gunshot,p_scream][,subclass][,infer_ms]
                            (e.g. built from Edge Impulse "Model testing" or the EI Python SDK)
  --matrix "a,b,c;d,e,f;g,h,i"
                            raw counts in the order background,gunshot,scream (rows = true,
                            columns = predicted), copied from Edge Impulse

Options:
  --hop 0.25          seconds between windows in continuous listening (for false alarms/hour)
  --threshold 0.80    optional alert threshold applied when scores are present (default: argmax)
  --out results/      where to write confusion_matrix.png, threshold_sweep.png, results.md, results.json

Example:
  python metrics.py --matrix "410,6,4;9,71,0;5,1,74" --hop 0.25 --out results_ei
"""
import argparse, csv, json, math, sys
from pathlib import Path

LABELS = ["background", "gunshot", "scream"]
THREATS = {"gunshot", "scream"}


def read_rows(a):
    rows = []
    if a.wokwi_log:
        for line in open(a.wokwi_log, errors="ignore"):
            line = line.strip()
            if not line.startswith("CSV,") or line.startswith("CSV,window"):
                continue
            p = line.split(",")
            # CSV,window,truth,pred,p_bg,p_gs,p_sc,noise,infer_ms
            rows.append(dict(truth=p[2], pred=p[3], scores=[float(x) for x in p[4:7]],
                             noise=float(p[7]), infer_ms=float(p[8])))
    elif a.csv:
        with open(a.csv, newline="") as f:
            for r in csv.DictReader(f):
                row = dict(truth=r["truth"].strip(), pred=r["pred"].strip())
                if all(f"p_{k}" in r and r[f"p_{k}"] != "" for k in LABELS):
                    row["scores"] = [float(r[f"p_{k}"]) for k in LABELS]
                if r.get("subclass"):
                    row["subclass"] = r["subclass"]
                if r.get("infer_ms"):
                    row["infer_ms"] = float(r["infer_ms"])
                rows.append(row)
    return rows


def matrix_from_rows(rows, threshold=None):
    m = [[0] * 3 for _ in range(3)]
    for r in rows:
        pred = r["pred"]
        if threshold is not None and "scores" in r:
            top = max(range(3), key=lambda k: r["scores"][k])
            pred = LABELS[top] if (top == 0 or r["scores"][top] >= threshold) else "background"
        if r["truth"] in LABELS and pred in LABELS:
            m[LABELS.index(r["truth"])][LABELS.index(pred)] += 1
    return m


def stats(m, hop):
    n = sum(map(sum, m))
    correct = sum(m[i][i] for i in range(3))
    per = {}
    for i, lab in enumerate(LABELS):
        tp = m[i][i]
        fp = sum(m[j][i] for j in range(3)) - tp
        fn = sum(m[i]) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
        per[lab] = dict(precision=p, recall=rc, f1=f1, support=sum(m[i]))
    bg_total = sum(m[0])
    fa = m[0][1] + m[0][2]                       # background predicted as a threat
    threat_total = sum(m[1]) + sum(m[2])
    missed = m[1][0] + m[2][0]                   # threat predicted as background
    out = dict(
        n=n, accuracy=correct / n if n else 0.0,
        macro_f1=sum(v["f1"] for v in per.values()) / 3, per_class=per,
        false_alarms=fa, background_windows=bg_total,
        false_alarm_rate=fa / bg_total if bg_total else 0.0,
        missed_threats=missed, threat_windows=threat_total,
        miss_rate=missed / threat_total if threat_total else 0.0,
        threat_confusions=m[1][2] + m[2][1],
    )
    if hop and bg_total:
        hours = bg_total * hop / 3600.0
        out["false_alarms_per_hour"] = fa / hours
        out["listening_hours_equivalent"] = hours
    return out


def plot_matrix(m, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=200)
    rows_pct = [[(v / sum(r) * 100 if sum(r) else 0) for v in r] for r in m]
    ax.imshow(rows_pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{m[i][j]}\n{rows_pct[i][j]:.1f}%", ha="center", va="center",
                    color="white" if rows_pct[i][j] > 55 else "black", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels(LABELS)
    ax.set_yticks(range(3)); ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def sweep(rows, hop, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = []
    for t in [x / 100 for x in range(30, 100, 5)]:
        s = stats(matrix_from_rows(rows, t), hop)
        pts.append((t, 1 - s["miss_rate"], s["false_alarm_rate"], s.get("false_alarms_per_hour")))
    fig, ax = plt.subplots(figsize=(5, 3.2), dpi=200)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3, label="threat recall")
    ax.plot([p[0] for p in pts], [p[2] for p in pts], marker="s", ms=3, label="false alarm rate")
    ax.set_xlabel("alert threshold"); ax.set_ylim(-0.02, 1.02); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return pts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--wokwi-log"); src.add_argument("--csv"); src.add_argument("--matrix")
    ap.add_argument("--hop", type=float, default=0.25)
    ap.add_argument("--threshold", type=float, default=None,
                    help="alert threshold applied before counting (default: plain argmax, as Edge Impulse reports)")
    ap.add_argument("--title", default="Sound classifier, test set")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    rows = []
    if a.matrix:
        m = [[int(x) for x in r.split(",")] for r in a.matrix.split(";")]
        if len(m) != 3 or any(len(r) != 3 for r in m):
            sys.exit("--matrix needs 3 rows of 3 counts")
    else:
        rows = read_rows(a)
        if not rows:
            sys.exit("no rows read")
        m = matrix_from_rows(rows, a.threshold)

    s = stats(m, a.hop)
    s["confusion_matrix"] = dict(labels=LABELS, counts=m)
    plot_matrix(m, out / "confusion_matrix.png", a.title)

    lat = [r["infer_ms"] for r in rows if "infer_ms" in r]
    if lat:
        lat.sort()
        s["latency_ms"] = dict(mean=sum(lat) / len(lat), p95=lat[min(len(lat) - 1, math.ceil(0.95 * len(lat)) - 1)],
                               max=lat[-1], n=len(lat))
    hn = {}
    for r in rows:
        if r["truth"] == "background" and r.get("subclass"):
            d = hn.setdefault(r["subclass"], [0, 0]); d[1] += 1
            d[0] += r["pred"] in THREATS
    if hn:
        s["false_alarms_by_background_subclass"] = {k: dict(false_alarms=v[0], windows=v[1]) for k, v in sorted(hn.items(), key=lambda kv: -kv[1][0])}
    pts = sweep(rows, a.hop, out / "threshold_sweep.png") if any("scores" in r for r in rows) else None
    if pts:
        s["threshold_sweep"] = [dict(threshold=t, recall=r, far=f, fa_per_hour=h) for t, r, f, h in pts]

    json.dump(s, open(out / "results.json", "w"), indent=2)

    md = [f"# {a.title}", "", f"Windows evaluated: {s['n']}", "",
          f"| Metric | Value |", "|---|---|",
          f"| Accuracy | {s['accuracy']*100:.1f}% |",
          f"| Macro F1 | {s['macro_f1']:.3f} |",
          f"| False alarm rate (background windows flagged) | {s['false_alarm_rate']*100:.2f}% ({s['false_alarms']}/{s['background_windows']}) |",
          f"| Missed threats | {s['miss_rate']*100:.1f}% ({s['missed_threats']}/{s['threat_windows']}) |",
          f"| Gunshot/scream confused with each other | {s['threat_confusions']} |"]
    if "false_alarms_per_hour" in s:
        md.append(f"| False alarms per hour (hop {a.hop}s, no smoothing) | {s['false_alarms_per_hour']:.1f} |")
    if "latency_ms" in s:
        L = s["latency_ms"]; md.append(f"| Inference time mean / p95 | {L['mean']:.2f} / {L['p95']:.2f} ms |")
    md += ["", "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for lab, v in s["per_class"].items():
        md.append(f"| {lab} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']} |")
    md += ["", "Confusion matrix (rows = true, columns = predicted): confusion_matrix.png"]
    if pts:
        md.append("Threshold sweep: threshold_sweep.png")
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
