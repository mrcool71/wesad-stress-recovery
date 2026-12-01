"""How much does the recovery ground truth depend on its free choices?

Varies: band sides (two-sided as in Week 2 vs upper-only), band width, hold time, smoothing
window and the 5% s.d. floor. Reports durations per subject and the A/B comparison under each.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy import stats

from config import OUT_FIGURES, OUT_RESULTS, OUT_TABLES, SUBJECTS
from extract_signals import extract_and_cache
from plot_style import BLUE, INK2, ORANGE, plt, save
from week2_recovery_ground_truth import compute_recovery, find_first_sustained_run

VARIANTS = {
    "reference (two-sided, 1 s.d., 30 s hold)": {},
    "upper bound only": dict(upper=True),
    "band 0.5 s.d.": dict(k=0.5),
    "band 1.5 s.d.": dict(k=1.5),
    "band 2 s.d.": dict(k=2.0),
    "hold 60 s": dict(hold=60),
    "hold 120 s": dict(hold=120),
    "smoothing 10 s": dict(win=10),
    "smoothing 60 s": dict(win=60),
    "no s.d. floor": dict(floor=0.0),
    "upper bound only, hold 60 s": dict(upper=True, hold=60),
}


def duration_of(sid, upper=False, k=1.0, hold=30, win=30, floor=0.05):
    ex = extract_and_cache(sid)
    hr, lab = ex["hr_1hz"], ex["label_1hz"]
    se = int(np.where(lab == 2)[0][-1])
    b = hr[lab == 1]
    mu, sd = b.mean(), max(b.std(), floor * b.mean())
    r = pd.Series(hr).rolling(win, min_periods=1).mean().to_numpy()
    ok = (r - mu <= k * sd) if upper else (np.abs(r - mu) <= k * sd)
    t = find_first_sustained_run(ok, se, hold)
    return np.nan if t is None else t - se


if __name__ == "__main__":
    grp = pd.read_csv(OUT_RESULTS / "meditation_group_assignment.csv").set_index("subject").group
    D = pd.DataFrame({n: {s: duration_of(s, **kw) for s in SUBJECTS} for n, kw in VARIANTS.items()})
    ref = D.iloc[:, 0]
    assert (ref == pd.Series({s: compute_recovery(s)[0]["recovery_duration_s"] for s in SUBJECTS})).all()
    D.rename_axis("subject").to_csv(OUT_TABLES / "groundtruth_sensitivity_durations.csv")
    print(D.T.to_string())
    rows = []
    for n in D:
        d = D[n]
        a, b = d[grp == "A"].dropna(), d[grp == "B"].dropna()
        rows.append(dict(variant=n, n_defined=int(d.notna().sum()), n_zero=int((d == 0).sum()), median=d.median(), mean=d.mean(),
                         n_over_300=int((d > 300).sum()), spearman_vs_ref=d.corr(ref, method="spearman"),
                         median_A=a.median(), median_B=b.median(), p_mwu_AB=stats.mannwhitneyu(a, b).pvalue))
    T = pd.DataFrame(rows)
    T.to_csv(OUT_TABLES / "groundtruth_sensitivity_summary.csv", index=False)
    print(T.round(3).to_string())

    ex, (res, _) = extract_and_cache("S10"), compute_recovery("S10")
    r = pd.Series(ex["hr_1hz"]).rolling(30, min_periods=1).mean().to_numpy()
    t = np.arange(len(r)) - res["stress_end_s"]
    m = (t > -800) & (t < 1200)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.axhspan(res["baseline_hr_mean"] - res["baseline_hr_std"], res["baseline_hr_mean"] + res["baseline_hr_std"], color="#e4e3de", lw=0, label="baseline band")
    ax.plot(t[m], r[m], color=BLUE, lw=1.4, label="HR, 30-s moving average")
    ax.axvline(0, color=INK2, ls=":", lw=1)
    ax.axvline(346, color=ORANGE, lw=1.4, label="recovery by the reference rule (346 s)")
    ax.set_xlabel("seconds relative to stress end")
    ax.set_ylabel("heart rate (bpm)")
    ax.set_title("S10 is below its resting range at stress end, not above it")
    ax.legend(loc="lower left", fontsize=8)
    save(fig, OUT_FIGURES / "groundtruth_S10.png")
