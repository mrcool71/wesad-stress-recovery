"""Analysis of the Apple Watch pilot session (sequence A: baseline, exercise, break, meditation).

Input: collected_dataset/person1/person1_seqA_samples.csv, the raw heart-rate samples of the session
(seconds from session start, bpm).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from config import OUT_FIGURES, OUT_TABLES, ROOT
from plot_style import BLUE, INK2, NEUTRAL, ORANGE, plt, save

SESSION = ROOT / "collected_dataset" / "person1" / "person1_seqA_samples.csv"


if __name__ == "__main__":
    s = pd.read_csv(SESSION)
    phases = [("Baseline", 0, 300), ("Exercise", 300, 600), ("Break", 600, 720), ("Meditation", 720, 1020)]
    base = s[s.t_s < 300].hr_bpm
    pk = s.loc[s.hr_bpm.idxmax()]

    def at(x, w=10):
        return s[(s.t_s >= x - w) & (s.t_s <= x + w)].hr_bpm.mean()

    rec = s[s.t_s >= pk.t_s]
    f = lambda x, c, a, tau: c + a * np.exp(-x / tau)
    (c, a, tau), _ = curve_fit(f, rec.t_s - pk.t_s, rec.hr_bpm, p0=(100, 55, 60))
    band = max(base.std(), 0.05 * base.mean())
    smry = pd.DataFrame([dict(n_samples=len(s), median_sampling_s=float(np.median(np.diff(s.t_s))),
                              baseline_mean=base.mean(), baseline_sd=base.std(), peak=pk.hr_bpm, peak_time_s=pk.t_s,
                              hrr60=pk.hr_bpm - at(pk.t_s + 60), hrr120=pk.hr_bpm - at(pk.t_s + 120),
                              final_minute_mean=s[s.t_s >= 960].hr_bpm.mean(),
                              decay_tau_s=tau, decay_asymptote=c, baseline_band=band,
                              back_in_band=bool((s[s.t_s >= 960].hr_bpm.mean() - base.mean()) <= band))])
    smry.to_csv(OUT_TABLES / "pilot_P1_sessionA_summary.csv", index=False)
    print(smry.T)
    shade = {"Baseline": "#f0efec", "Exercise": "#fbe9e1", "Break": "#f7f6f2", "Meditation": "#e5f4ee"}
    fig, ax = plt.subplots(figsize=(10, 4))
    for n, x0, x1 in phases:
        ax.axvspan(x0 / 60, x1 / 60, color=shade[n], lw=0, zorder=0)
        ax.text((x0 + x1) / 120, 168, n, ha="center", fontsize=9, color=INK2)
    ax.plot(s.t_s / 60, s.hr_bpm, color=BLUE, lw=1.2, marker="o", ms=2, label="Apple Watch heart rate (raw samples)")
    x = np.linspace(0, rec.t_s.max() - pk.t_s, 200)
    ax.plot((x + pk.t_s) / 60, f(x, c, a, tau), color=ORANGE, lw=2, label=f"exponential fit, tau = {tau:.0f} s")
    ax.axhspan(base.mean() - band, base.mean() + band, color=NEUTRAL, alpha=.25, lw=0, label="baseline band")
    ax.set_ylim(70, 175)
    ax.set_xlabel("minutes from session start")
    ax.set_ylabel("heart rate (bpm)")
    ax.set_title("Pilot session, sequence A")
    ax.legend(loc="center left")
    save(fig, OUT_FIGURES / "pilot_P1_sessionA.png")
