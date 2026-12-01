"""Meditation-related impact on recovery parameters (advisor request).

WESAD's protocol order was counterbalanced across subjects: after the 20-min
baseline, half the subjects went Stress -> Meditation -> Amusement -> Meditation,
and the other half went Amusement -> Meditation -> Stress -> Meditation. That
means roughly half the cohort had a guided meditation session immediately
before the TSST stressor, and half went straight from baseline into stress.

We recover this split directly from each subject's own label sequence (no
external metadata needed):
    Group A = a meditation (label 4) segment immediately precedes stress (label 2)
    Group B = stress follows baseline (label 1) directly, no meditation between

We then test whether pre-stress meditation shows up in:
    1. recovery duration (T_recovered - stress_end)
    2. peak physiological response during stress itself (peak HR z, peak EDA tonic z)
    3. window-level features from Week 4 (does adding a meditation-group flag
       change LOSO MAE / rank high in feature importance?)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless: avoid Tk backend crashes when run via subprocess
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import LeaveOneGroupOut

from config import (IGNORE_LABELS, LABEL_BASELINE, LABEL_MEDITATION,
                     LABEL_STRESS, OUT_FIGURES, OUT_RESULTS, OUT_TABLES, SUBJECTS)
from extract_signals import extract_and_cache
from week2_recovery_ground_truth import compute_recovery
from week4_features_baselines import FEATURE_COLS, build_subject_windows


def run_length_segments(label: np.ndarray):
    change = np.where(np.diff(label) != 0)[0] + 1
    bounds = np.concatenate(([0], change, [len(label)]))
    return [(int(label[s]), int(s), int(e)) for s, e in zip(bounds[:-1], bounds[1:])]


def assign_group(label_1hz: np.ndarray) -> str:
    segs = run_length_segments(label_1hz)
    stress_positions = [i for i, (lbl, _, _) in enumerate(segs) if lbl == LABEL_STRESS]
    if not stress_positions:
        return "unknown"
    j = stress_positions[0] - 1
    while j >= 0 and segs[j][0] in IGNORE_LABELS:
        j -= 1
    if j < 0:
        return "unknown"
    preceding = segs[j][0]
    if preceding == LABEL_MEDITATION:
        return "A"  # meditation immediately before stress
    if preceding == LABEL_BASELINE:
        return "B"  # straight baseline -> stress, no meditation
    return "other"


def stress_phase_peaks(ex: dict, res: dict) -> dict:
    label = ex["label_1hz"]
    hr, tonic = ex["hr_1hz"], ex["eda_tonic_1hz"]
    stress_mask = label == LABEL_STRESS
    if not stress_mask.any():
        return {"peak_hr_z": np.nan, "peak_eda_tonic_z": np.nan, "mean_hr_z_stress": np.nan}
    hr_z = (hr[stress_mask] - res["baseline_hr_mean"]) / res["baseline_hr_std"]
    tonic_z = (tonic[stress_mask] - res["baseline_eda_tonic_mean"]) / res["baseline_eda_tonic_std"]
    return {
        "peak_hr_z": float(np.nanmax(hr_z)),
        "peak_eda_tonic_z": float(np.nanmax(tonic_z)),
        "mean_hr_z_stress": float(np.nanmean(hr_z)),
    }


def aligned_recovery_curve(ex: dict, res: dict, pre_s=60, post_s=600):
    hr, tonic = ex["hr_1hz"], ex["eda_tonic_1hz"]
    se = res["stress_end_s"]
    start, end = max(se - pre_s, 0), min(se + post_s, len(hr))
    hr_z = (hr[start:end] - res["baseline_hr_mean"]) / res["baseline_hr_std"]
    tonic_z = (tonic[start:end] - res["baseline_eda_tonic_mean"]) / res["baseline_eda_tonic_std"]
    rel_t = np.arange(start, end) - se
    return rel_t, hr_z, tonic_z


def build_group_table() -> pd.DataFrame:
    rows = []
    for sid in SUBJECTS:
        ex = extract_and_cache(sid)
        res, _ = compute_recovery(sid)
        if res.get("status") not in ("recovered", "never_recovered_hr"):
            continue
        group = assign_group(ex["label_1hz"])
        peaks = stress_phase_peaks(ex, res)
        rows.append({
            "subject": sid, "group": group,
            "stress_end_s": res["stress_end_s"],
            "t_recovered_s": res["t_recovered_s"],
            "recovery_duration_s": res["recovery_duration_s"],
            **peaks,
        })
    return pd.DataFrame(rows)


def compare_groups(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["recovery_duration_s", "peak_hr_z", "peak_eda_tonic_z", "mean_hr_z_stress"]
    ab = df[df["group"].isin(["A", "B"])]
    rows = []
    for m in metrics:
        a = ab.loc[ab["group"] == "A", m].dropna()
        b = ab.loc[ab["group"] == "B", m].dropna()
        if len(a) < 2 or len(b) < 2:
            continue
        u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append({
            "metric": m,
            "n_A": len(a), "n_B": len(b),
            "mean_A": a.mean(), "mean_B": b.mean(),
            "median_A": a.median(), "median_B": b.median(),
            "mannwhitney_U": u_stat, "p_value": p_val,
        })
    return pd.DataFrame(rows)


def plot_aligned_curves(df_groups: pd.DataFrame):
    curves = {"A": {"hr": [], "tonic": []}, "B": {"hr": [], "tonic": []}}
    common_t = None
    for sid, group in zip(df_groups["subject"], df_groups["group"]):
        if group not in ("A", "B"):
            continue
        ex = extract_and_cache(sid)
        res, _ = compute_recovery(sid)
        rel_t, hr_z, tonic_z = aligned_recovery_curve(ex, res)
        if common_t is None or len(rel_t) < len(common_t):
            common_t = rel_t
        curves[group]["hr"].append(hr_z)
        curves[group]["tonic"].append(tonic_z)

    def stack_trim(arrs, n):
        return np.vstack([a[:n] for a in arrs])

    n = len(common_t)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    colors = {"A": "tab:green", "B": "tab:gray"}
    labels = {"A": "Group A (meditation before stress)", "B": "Group B (no meditation before stress)"}
    for group in ("A", "B"):
        if not curves[group]["hr"]:
            continue
        hr_mat = stack_trim(curves[group]["hr"], n)
        tonic_mat = stack_trim(curves[group]["tonic"], n)
        hr_mean, hr_se = np.nanmean(hr_mat, axis=0), np.nanstd(hr_mat, axis=0) / np.sqrt(hr_mat.shape[0])
        tonic_mean, tonic_se = np.nanmean(tonic_mat, axis=0), np.nanstd(tonic_mat, axis=0) / np.sqrt(tonic_mat.shape[0])
        axes[0].plot(common_t, hr_mean, color=colors[group], label=labels[group])
        axes[0].fill_between(common_t, hr_mean - hr_se, hr_mean + hr_se, color=colors[group], alpha=0.2)
        axes[1].plot(common_t, tonic_mean, color=colors[group], label=labels[group])
        axes[1].fill_between(common_t, tonic_mean - tonic_se, tonic_mean + tonic_se, color=colors[group], alpha=0.2)

    for ax in axes:
        ax.axvline(0, color="k", linestyle=":", linewidth=1)
        ax.axhspan(-1, 1, color="k", alpha=0.05)
    axes[0].set_ylabel("HR (z-score vs baseline)")
    axes[1].set_ylabel("EDA tonic (z-score vs baseline)")
    axes[1].set_xlabel("time relative to stress end (s)")
    axes[0].legend()
    fig.suptitle("Recovery trajectories: meditation-before-stress vs not")
    fig.tight_layout()
    out = OUT_FIGURES / "meditation_group_recovery_curves.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[meditation] saved {out}")


def loso_with_and_without_group_flag(df_groups: pd.DataFrame):
    windows = []
    group_map = dict(zip(df_groups["subject"], df_groups["group"]))
    for sid in SUBJECTS:
        wdf = build_subject_windows(sid)
        if wdf.empty:
            continue
        wdf["group"] = group_map.get(sid, "unknown")
        windows.append(wdf)
    df = pd.concat(windows, ignore_index=True)
    df = df.dropna(subset=FEATURE_COLS)
    df = df[df["group"].isin(["A", "B"])].copy()
    df["meditation_before_stress"] = (df["group"] == "A").astype(int)

    logo = LeaveOneGroupOut()
    results = {}
    for label, cols in [("without_flag", FEATURE_COLS),
                         ("with_flag", FEATURE_COLS + ["meditation_before_stress"])]:
        X, y, groups = df[cols], df["y"], df["subject"]
        preds = np.zeros(len(df))
        model = None
        for train_idx, test_idx in logo.split(X, y, groups):
            model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            preds[test_idx] = model.predict(X.iloc[test_idx])
        mae = mean_absolute_error(y, preds)
        results[label] = mae
        if label == "with_flag" and model is not None:
            imp = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
            imp.to_csv(OUT_TABLES / "meditation_flag_feature_importance.csv")
            print("[meditation] feature importance with meditation flag:")
            print(imp.to_string())

    print(f"[meditation] LOSO MAE without meditation flag: {results['without_flag']:.1f}s")
    print(f"[meditation] LOSO MAE with meditation flag:    {results['with_flag']:.1f}s")
    pd.Series(results).to_csv(OUT_TABLES / "meditation_flag_mae_comparison.csv")


if __name__ == "__main__":
    df_groups = build_group_table()
    df_groups.to_csv(OUT_RESULTS / "meditation_group_assignment.csv", index=False)
    print(df_groups[["subject", "group", "recovery_duration_s"]].to_string(index=False))
    print(f"[meditation] Group A (meditation before stress): n={sum(df_groups['group'] == 'A')}")
    print(f"[meditation] Group B (no meditation before stress): n={sum(df_groups['group'] == 'B')}")

    comparison = compare_groups(df_groups)
    comparison.to_csv(OUT_TABLES / "meditation_group_comparison.csv", index=False)
    print(comparison.to_string(index=False))

    plot_aligned_curves(df_groups)
    loso_with_and_without_group_flag(df_groups)
    print("[meditation] done.")
