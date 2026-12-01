"""Week 1 - Data loading, exploration, and familiarisation.

- Inspects dictionary structure / sampling rates / label arrays for every subject.
- For S2, plots the full recording (ECG, EDA, Temp, ACC norm) with labels overlaid.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless: avoid Tk backend crashes when run via subprocess
import matplotlib.pyplot as plt

from config import FS_CHEST, OUT_FIGURES, OUT_TABLES, SUBJECTS
from wesad_loader import available_subjects, load_subject

LABEL_NAMES = {0: "transient", 1: "baseline", 2: "stress", 3: "amusement",
               4: "meditation", 5: "ignore", 6: "ignore", 7: "ignore"}


def summarize_dataset() -> pd.DataFrame:
    rows = []
    for sid in SUBJECTS:
        try:
            d = load_subject(sid)
        except FileNotFoundError:
            print(f"[week1] {sid}: pkl not found, skipping (dataset not extracted yet?)")
            continue
        n = len(d.label)
        duration_min = n / FS_CHEST / 60
        label_counts = pd.Series(d.label).value_counts().to_dict()
        row = {
            "subject": sid,
            "n_samples_chest": n,
            "duration_min": round(duration_min, 1),
            "wrist_bvp_len": len(d.wrist_bvp),
            "wrist_eda_len": len(d.wrist_eda),
        }
        for lbl, name in LABEL_NAMES.items():
            row[f"sec_{name}"] = round(label_counts.get(lbl, 0) / FS_CHEST, 1)
        rows.append(row)
        print(f"[week1] {sid}: {n} chest samples ({duration_min:.1f} min), "
              f"labels present: {sorted(label_counts.keys())}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_TABLES / "week1_dataset_summary.csv", index=False)
    return df


def plot_subject_overview(subject_id: str = "S2"):
    d = load_subject(subject_id)
    n = len(d.label)
    t = np.arange(n) / FS_CHEST

    acc_norm = np.linalg.norm(d.chest_acc, axis=1)

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    channels = [
        (d.chest_ecg, "ECG (raw, chest)"),
        (d.chest_eda, "EDA (raw, chest)"),
        (d.chest_temp, "Temperature (C, chest)"),
        (acc_norm, "ACC norm (chest)"),
    ]
    # decimate for plotting only, the underlying arrays stay full-resolution
    step = 10
    for ax, (sig, title) in zip(axes, channels):
        ax.plot(t[::step], sig[::step], linewidth=0.5, color="tab:blue")
        ax.set_ylabel(title)
        ax.axvspan(0, 0, alpha=0)  # no-op, keeps autoscale stable
    _overlay_labels(axes, t, d.label)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(f"WESAD {subject_id}: full recording with condition labels")
    fig.tight_layout()
    out = OUT_FIGURES / f"week1_{subject_id}_overview.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[week1] saved {out}")


def _overlay_labels(axes, t, label):
    colors = {1: "tab:green", 2: "tab:red", 3: "tab:orange", 4: "tab:purple"}
    change_idx = np.where(np.diff(label) != 0)[0] + 1
    bounds = np.concatenate(([0], change_idx, [len(label)]))
    for start, end in zip(bounds[:-1], bounds[1:]):
        lbl = label[start]
        if lbl in colors:
            for ax in axes:
                ax.axvspan(t[start], t[min(end, len(t) - 1)],
                           color=colors[lbl], alpha=0.12, linewidth=0)


if __name__ == "__main__":
    print(f"[week1] subjects found on disk: {available_subjects()}")
    summarize_dataset()
    plot_subject_overview("S2")
