"""Week 3 - Alignment, resampling, and subject-wise Z-score normalisation.

Builds one 1 Hz DataFrame per subject with columns:
    time, HR, EDA, RESP, TEMP, ACC_mag, label
using chest-derived HR/RESP (higher-fidelity ECG/respiration belt) and
wrist-derived EDA/TEMP/ACC_mag (the practical wearable channels), matching
the plan's split between chest and wrist sources.

Then applies per-subject baseline Z-score normalisation: mu/sigma computed
only on the baseline (label==1) period, applied to the whole recording, so
"recovered" corresponds to Z ~= 0.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from config import DATA_PROCESSED, LABEL_BASELINE, SUBJECTS
from extract_signals import extract_and_cache

FEATURE_COLS = ["HR", "EDA", "RESP", "TEMP", "ACC_mag"]


def build_subject_frame(subject_id: str) -> pd.DataFrame:
    ex = extract_and_cache(subject_id)
    n = len(ex["label_1hz"])
    df = pd.DataFrame({
        "time": np.arange(n),
        "HR": ex["hr_1hz"],
        "EDA": ex["wrist_eda_1hz"],
        "RESP": ex["resp_rate_1hz"],
        "TEMP": ex["wrist_temp_1hz"],
        "ACC_mag": ex["wrist_acc_mag_1hz"],
        "label": ex["label_1hz"],
    })
    df["subject"] = subject_id
    return df


def apply_baseline_zscore(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    baseline = df[df["label"] == LABEL_BASELINE]
    mu = baseline[FEATURE_COLS].mean()
    sd = baseline[FEATURE_COLS].std().replace(0, 1e-6)
    out[[f"{c}_z" for c in FEATURE_COLS]] = (df[FEATURE_COLS] - mu) / sd
    for c in FEATURE_COLS:
        out.attrs.setdefault("baseline_mu", {})[c] = float(mu[c])
        out.attrs.setdefault("baseline_sd", {})[c] = float(sd[c])
    return out


if __name__ == "__main__":
    all_frames = []
    for sid in SUBJECTS:
        print(f"[week3] building frame for {sid} ...")
        df = build_subject_frame(sid)
        df = apply_baseline_zscore(df)
        out_path = DATA_PROCESSED / f"{sid}_aligned_normalized.csv"
        df.to_csv(out_path, index=False)
        print(f"[week3] saved {out_path} ({len(df)} rows)")
        all_frames.append(df)

    combined = pd.concat(all_frames, ignore_index=True)
    combined_path = DATA_PROCESSED / "all_subjects_aligned_normalized.csv"
    combined.to_csv(combined_path, index=False)
    print(f"[week3] saved combined dataset -> {combined_path} ({len(combined)} rows, "
          f"{combined['subject'].nunique()} subjects)")
