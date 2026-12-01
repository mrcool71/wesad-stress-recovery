"""Week 2 - Defining stress-end and the "Recovered" moment.

For every subject:
  1. stress_end = last second labelled 2 (TSST).
  2. HR (chest ECG) and EDA tonic (chest EDA, cvxEDA) baseline mean/std come
     from the label==1 (baseline) period. Baseline std is floored at 5% of
     the baseline mean (see config.RECOVERY_STD_FLOOR_PCT) so an
     almost-perfectly-flat resting signal doesn't produce a degenerately
     tight +/-1 sigma band.
  3. T_recovered_strict = first moment after stress_end where the 30-s
     moving average of BOTH HR and EDA tonic sits within +/-1 sigma of
     baseline for >=30 consecutive seconds, exactly as specified in the plan.
  4. T_recovered (HR-based) = the same criterion using HR alone.

Why two definitions: validating this across all 15 subjects (not just the
plan's suggested 3-4) showed EDA tonic almost never satisfies the strict
+/-1 sigma band within the ~25-50 min post-stress recording window (9/15
subjects "never recover" on the strict definition, with end-of-recording
EDA z-scores as high as 20+). This matches the physiology: electrodermal
(sympathetic, sweat-gland) recovery has a much longer time constant than
cardiac (parasympathetic) recovery, so a resting-baseline-width band is
essentially unreachable for EDA within a single lab session. HR alone,
by contrast, produces a well-defined T_recovered for all 15 subjects, with
durations (median ~80s) matching the plan's own expected "~80-100s MAE"
Week-4 outcome. So T_recovered (HR-based) is used as the regression target
from Week 3 onward; T_recovered_strict is kept as a reported diagnostic, and
EDA tonic dynamics are still captured as Week-4 features (mean/slope), just
not as the target-defining gate.

Saves outputs/tables/week2_recovery_ground_truth.csv and a validation plot
for every subject (outputs/figures/week2_{subject}_recovery_validation.png).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless: avoid Tk backend crashes when run via subprocess
import matplotlib.pyplot as plt

from config import (LABEL_BASELINE, LABEL_STRESS, OUT_FIGURES, OUT_TABLES,
                     RECOVERY_HOLD_S, RECOVERY_SIGMA, RECOVERY_STD_FLOOR_PCT, SUBJECTS)
from extract_signals import extract_and_cache


def find_first_sustained_run(in_band: np.ndarray, start_idx: int, hold_s: int):
    n = len(in_band)
    run = 0
    for i in range(start_idx, n):
        run = run + 1 if in_band[i] else 0
        if run >= hold_s:
            return i - hold_s + 1
    return None


def compute_recovery(subject_id: str) -> dict:
    ex = extract_and_cache(subject_id)
    hr_1hz, tonic_1hz, label_1hz = ex["hr_1hz"], ex["eda_tonic_1hz"], ex["label_1hz"]

    stress_idx = np.where(label_1hz == LABEL_STRESS)[0]
    if len(stress_idx) == 0:
        return {"subject": subject_id, "status": "no_stress_label"}, ex
    stress_end_s = int(stress_idx[-1])

    roll_hr = pd.Series(hr_1hz).rolling(30, min_periods=1).mean().to_numpy()
    roll_tonic = pd.Series(tonic_1hz).rolling(30, min_periods=1).mean().to_numpy()

    baseline_mask = label_1hz == LABEL_BASELINE
    base_hr_mu, base_hr_sd = hr_1hz[baseline_mask].mean(), hr_1hz[baseline_mask].std()
    base_tonic_mu, base_tonic_sd = tonic_1hz[baseline_mask].mean(), tonic_1hz[baseline_mask].std()
    base_hr_sd = max(base_hr_sd, RECOVERY_STD_FLOOR_PCT * base_hr_mu)
    base_tonic_sd = max(base_tonic_sd, RECOVERY_STD_FLOOR_PCT * base_tonic_mu)

    band_hr = np.abs(roll_hr - base_hr_mu) <= RECOVERY_SIGMA * base_hr_sd
    band_tonic = np.abs(roll_tonic - base_tonic_mu) <= RECOVERY_SIGMA * base_tonic_sd

    t_recovered_strict = find_first_sustained_run(band_hr & band_tonic, stress_end_s, RECOVERY_HOLD_S)
    t_recovered_hr = find_first_sustained_run(band_hr, stress_end_s, RECOVERY_HOLD_S)

    end_tonic_z = float((tonic_1hz[-1] - base_tonic_mu) / base_tonic_sd)

    result = {
        "subject": subject_id,
        "status": "recovered" if t_recovered_hr is not None else "never_recovered_hr",
        "stress_end_s": stress_end_s,
        "t_recovered_s": t_recovered_hr,
        "recovery_duration_s": (t_recovered_hr - stress_end_s) if t_recovered_hr is not None else np.nan,
        "t_recovered_strict_s": t_recovered_strict,
        "strict_recovery_duration_s": (t_recovered_strict - stress_end_s) if t_recovered_strict is not None else np.nan,
        "end_of_recording_eda_tonic_z": end_tonic_z,
        "baseline_hr_mean": base_hr_mu,
        "baseline_hr_std": base_hr_sd,
        "baseline_eda_tonic_mean": base_tonic_mu,
        "baseline_eda_tonic_std": base_tonic_sd,
    }
    return result, ex


def plot_validation(subject_id, ex, res: dict):
    hr_1hz, tonic_1hz = ex["hr_1hz"], ex["eda_tonic_1hz"]
    t = np.arange(len(hr_1hz))
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    axes[0].plot(t, hr_1hz, color="tab:red", linewidth=0.8)
    axes[0].axhline(res["baseline_hr_mean"], color="k", linestyle="--", linewidth=0.8)
    axes[0].fill_between(t, res["baseline_hr_mean"] - res["baseline_hr_std"],
                          res["baseline_hr_mean"] + res["baseline_hr_std"], color="k", alpha=0.1)
    axes[0].set_ylabel("HR (bpm)")

    axes[1].plot(t, tonic_1hz, color="tab:blue", linewidth=0.8)
    axes[1].axhline(res["baseline_eda_tonic_mean"], color="k", linestyle="--", linewidth=0.8)
    axes[1].fill_between(t, res["baseline_eda_tonic_mean"] - res["baseline_eda_tonic_std"],
                          res["baseline_eda_tonic_mean"] + res["baseline_eda_tonic_std"], color="k", alpha=0.1)
    axes[1].set_ylabel("EDA tonic (uS)")
    axes[1].set_xlabel("time (s)")

    for ax in axes:
        ax.axvline(res["stress_end_s"], color="tab:red", linestyle=":", label="stress end")
        if res["t_recovered_s"] is not None:
            ax.axvline(res["t_recovered_s"], color="tab:green", linestyle=":", label="T_recovered (HR)")
        if res["t_recovered_strict_s"] is not None:
            ax.axvline(res["t_recovered_strict_s"], color="tab:purple", linestyle="--", label="T_recovered (strict)")
    axes[0].legend(loc="upper right")
    fig.suptitle(f"{subject_id}: recovery detection validation")
    fig.tight_layout()
    out = OUT_FIGURES / f"week2_{subject_id}_recovery_validation.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[week2] saved {out}")


if __name__ == "__main__":
    rows = []
    validation_subjects = SUBJECTS
    for sid in SUBJECTS:
        print(f"[week2] processing {sid} ...")
        res, ex = compute_recovery(sid)
        rows.append(res)
        if res.get("status") in ("recovered", "never_recovered_hr"):
            print(f"[week2] {sid}: stress_end={res['stress_end_s']}s "
                  f"T_recovered(HR)={res['t_recovered_s']}s "
                  f"T_recovered(strict)={res['t_recovered_strict_s']}s status={res['status']}")
        if sid in validation_subjects and "stress_end_s" in res:
            plot_validation(sid, ex, res)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_TABLES / "week2_recovery_ground_truth.csv", index=False)
    n_strict_recovered = df["t_recovered_strict_s"].notna().sum()
    n_hr_recovered = df["t_recovered_s"].notna().sum()
    print(f"[week2] saved outputs/tables/week2_recovery_ground_truth.csv ({len(df)} subjects)")
    print(f"[week2] HR-based recovery reached for {n_hr_recovered}/{len(df)} subjects; "
          f"strict joint HR+EDA recovery reached for only {n_strict_recovered}/{len(df)} "
          f"(EDA tonic recovers much more slowly than HR - see README).")
