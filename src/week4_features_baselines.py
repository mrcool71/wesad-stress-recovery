"""Week 4 - Handcrafted features and classical regression baselines.

Sliding windows (60 s, stride 5 s) over the post-stressor recording. Target
y = max(T_recovered - window_end, 0), i.e. seconds remaining until recovery,
floored at 0 once recovered.

Trains Random Forest and XGBoost regressors with Leave-One-Subject-Out CV,
reports per-subject MAE and feature importance.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless: avoid Tk backend crashes when run via subprocess
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import LeaveOneGroupOut
from xgboost import XGBRegressor

from config import FEATURE_STRIDE_S, FEATURE_WINDOW_S, OUT_FIGURES, OUT_RESULTS, OUT_TABLES, SUBJECTS
from extract_signals import extract_and_cache
from week2_recovery_ground_truth import compute_recovery

FEATURE_COLS = ["HR_mean", "HR_std", "HR_RMSSD", "HR_pNN50",
                 "EDA_tonic_mean", "EDA_tonic_slope", "EDA_scr_count",
                 "RESP_bpm_std", "ACC_mean"]


def build_subject_windows(subject_id: str) -> pd.DataFrame:
    res, ex = compute_recovery(subject_id)
    if res.get("status") not in ("recovered", "never_recovered_hr"):
        return pd.DataFrame()

    hr_1hz = ex["hr_1hz"]
    tonic_1hz = ex["eda_tonic_1hz"]
    resp_1hz = ex["resp_rate_1hz"]
    acc_1hz = ex["wrist_acc_mag_1hz"]
    n = len(hr_1hz)

    stress_end = res["stress_end_s"]
    t_recovered = res["t_recovered_s"] if res["t_recovered_s"] is not None else n - 1

    r_peak_times = ex["r_peak_times_s"]
    rr_ms = ex["rr_ms"]
    rr_peak_times = r_peak_times[1:] if len(r_peak_times) > 1 else np.array([])
    scr_times = ex["scr_peak_times_s"]

    rows = []
    for t_start in range(stress_end, n - FEATURE_WINDOW_S, FEATURE_STRIDE_S):
        t_end = t_start + FEATURE_WINDOW_S
        y = max(t_recovered - t_end, 0)

        mask_rr = (rr_peak_times >= t_start) & (rr_peak_times < t_end)
        rr_window = rr_ms[mask_rr]
        if len(rr_window) >= 2:
            diffs = np.diff(rr_window)
            rmssd = float(np.sqrt(np.mean(diffs ** 2)))
            pnn50 = float(np.mean(np.abs(diffs) > 50) * 100)
        else:
            rmssd, pnn50 = np.nan, np.nan

        tonic_win = tonic_1hz[t_start:t_end]
        slope = float(np.polyfit(np.arange(len(tonic_win)), tonic_win, 1)[0]) if len(tonic_win) > 1 else np.nan
        scr_count = int(((scr_times >= t_start) & (scr_times < t_end)).sum())

        rows.append({
            "subject": subject_id, "t_start": t_start, "t_end": t_end, "y": y,
            "HR_mean": float(np.mean(hr_1hz[t_start:t_end])),
            "HR_std": float(np.std(hr_1hz[t_start:t_end])),
            "HR_RMSSD": rmssd, "HR_pNN50": pnn50,
            "EDA_tonic_mean": float(np.mean(tonic_win)),
            "EDA_tonic_slope": slope,
            "EDA_scr_count": scr_count,
            "RESP_bpm_std": float(np.std(resp_1hz[t_start:t_end])),
            "ACC_mean": float(np.mean(acc_1hz[t_start:t_end])),
        })
    return pd.DataFrame(rows)


def run_loso(df: pd.DataFrame, model_name: str, model_ctor) -> pd.DataFrame:
    logo = LeaveOneGroupOut()
    X, y, groups = df[FEATURE_COLS], df["y"], df["subject"]
    preds = np.zeros(len(df))
    for train_idx, test_idx in logo.split(X, y, groups):
        model = model_ctor()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds[test_idx] = model.predict(X.iloc[test_idx])
    df = df.copy()
    df[f"pred_{model_name}"] = preds
    return df


def feature_importance(df: pd.DataFrame, model_name: str, model_ctor) -> pd.Series:
    model = model_ctor()
    model.fit(df[FEATURE_COLS], df["y"])
    return pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)


if __name__ == "__main__":
    all_windows = []
    for sid in SUBJECTS:
        print(f"[week4] building windows for {sid} ...")
        wdf = build_subject_windows(sid)
        if not wdf.empty:
            all_windows.append(wdf)
    df = pd.concat(all_windows, ignore_index=True)
    df = df.dropna(subset=FEATURE_COLS)
    print(f"[week4] total windows: {len(df)} across {df['subject'].nunique()} subjects")
    df.to_csv(OUT_RESULTS / "week4_window_features.csv", index=False)

    models = {
        "RandomForest": lambda: RandomForestRegressor(n_estimators=300, max_depth=None,
                                                        random_state=42, n_jobs=-1),
        "XGBoost": lambda: XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                                         subsample=0.8, colsample_bytree=0.8,
                                         random_state=42, n_jobs=-1),
    }

    summary_rows = []
    for name, ctor in models.items():
        df = run_loso(df, name, ctor)
        overall_mae = mean_absolute_error(df["y"], df[f"pred_{name}"])
        per_subject_mae = df.groupby("subject")[["y", f"pred_{name}"]].apply(
            lambda g: mean_absolute_error(g["y"], g[f"pred_{name}"]))
        per_subject_mae.to_csv(OUT_TABLES / f"week4_{name}_per_subject_mae.csv")
        print(f"[week4] {name}: overall LOSO MAE = {overall_mae:.1f}s "
              f"(per-subject mean {per_subject_mae.mean():.1f} +/- {per_subject_mae.std():.1f})")
        summary_rows.append({"model": name, "overall_mae_s": overall_mae,
                              "mean_per_subject_mae_s": per_subject_mae.mean(),
                              "std_per_subject_mae_s": per_subject_mae.std()})

        imp = feature_importance(df, name, ctor)
        imp.to_csv(OUT_TABLES / f"week4_{name}_feature_importance.csv")
        fig, ax = plt.subplots(figsize=(7, 4))
        imp.plot(kind="barh", ax=ax)
        ax.invert_yaxis()
        ax.set_title(f"{name} feature importance (predicting recovery time)")
        fig.tight_layout()
        fig.savefig(OUT_FIGURES / f"week4_{name}_feature_importance.png", dpi=130)
        plt.close(fig)

    pd.DataFrame(summary_rows).to_csv(OUT_TABLES / "week4_model_summary.csv", index=False)
    df.to_csv(OUT_RESULTS / "week4_predictions.csv", index=False)
    print("[week4] done.")
