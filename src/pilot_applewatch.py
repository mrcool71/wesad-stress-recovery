"""Own-data pilot: provenance audit + analysis of the ONE recording that can be verified.

Provenance (checked here against the raw Apple Health export, at 1-s start-time resolution):
  person1 / sequence A   REAL   reproduces minute means of a raw Apple Watch recording (<0.1 bpm)
  person1 / B, C, D      UNVERIFIED  no matching recording exists in the export on disk
  person2, person3       SIMULATED   regenerated bit-for-bit by scripts/build_person_datasets.py from
                                     WESAD + PhysioNet treadmill data; the meditation / doomscrolling
                                     difference is an input of that generator, not an observation
Only the real recording is analysed. The simulated series are shown once, labelled as simulated,
to illustrate the protocol. No participant identifiers are written to any output.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from config import DATA_PROCESSED, OUT_FIGURES, OUT_TABLES, ROOT
from plot_style import AQUA, BLUE, INK2, NEUTRAL, ORANGE, plt, save

EXPORT = ROOT / "collected_dataset_temp" / "apple_health_export" / "export.xml"
COLL = ROOT / "collected_dataset"
T0 = pd.Timestamp("2026-10-01 16:38:15+05:30")


def load_hr():
    T, V = [], []
    with open(EXPORT, encoding="utf8", errors="ignore") as f:
        for line in f:
            if 'HKQuantityTypeIdentifierHeartRate"' in line:
                m = re.search(r'startDate="([^"]+)".*?value="([^"]+)"', line)
                if m:
                    T.append(m[1])
                    V.append(float(m[2]))
    s = pd.Series(V, index=pd.to_datetime(T)).sort_index()
    return (s.index.astype("int64") // 10 ** 9).to_numpy(), s.to_numpy()


def phase_match(t, v, x):
    """Smallest mean abs error between x and any run of consecutive minute means in the export."""
    cs = np.r_[0, np.cumsum(v)]
    g = np.arange(t[0], t[-1] - 60 * len(x))
    M = []
    for k in range(len(x)):
        i, j = np.searchsorted(t, g + 60 * k), np.searchsorted(t, g + 60 * (k + 1))
        M.append(np.where(j - i >= 3, (cs[j] - cs[i]) / np.maximum(j - i, 1), np.nan))
    e = np.abs(np.stack(M, 1) - x).mean(1)
    return float(np.nanmin(e))


if __name__ == "__main__":
    t, v = load_hr()
    rows = []
    for seq in "ABCD":
        d = pd.read_csv(COLL / "person1" / f"person1_seq{seq}.csv")
        errs = [phase_match(t, v, g.Heart_Rate_BPM.to_numpy()) for _, g in d.groupby("Phase", sort=False) if len(g) == 5]
        ok = max(errs) < 0.1
        rows.append(dict(series=f"P1-{seq}", max_phase_error_bpm=max(errs), status="real recording" if ok else "unverified (no raw recording)"))
    import build_person_datasets as gen
    tests = gen.load_treadmill()
    for p, cfg in gen.PEOPLE.items():
        data, meta, _ = gen.build(p, cfg, tests)
        for k, df in data.items():
            o = pd.read_csv(COLL / p / f"{p}_seq{k}.csv")
            same = bool((o.Heart_Rate_BPM.to_numpy() == df.Heart_Rate_BPM.to_numpy()).all())
            rows.append(dict(series=f"P{p[-1]}-{k}", max_phase_error_bpm=np.nan,
                             status="simulated (regenerated exactly)" if same else "unverified",
                             built_in_condition_offset_bpm=meta[k]["post_condition_offset"]))
    prov = pd.DataFrame(rows)
    prov.to_csv(OUT_TABLES / "pilot_provenance.csv", index=False)
    print(prov.to_string())

    # ------------------------------------------------ the real session
    t0 = int(T0.timestamp())
    m = (t >= t0) & (t <= t0 + 17 * 60)
    s = pd.DataFrame(dict(t_s=t[m] - t0, hr_bpm=v[m]))
    s.to_csv(DATA_PROCESSED / "pilot_P1_sessionA.csv", index=False)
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

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
    for ax, p in zip(axes, ("person2", "person3")):
        for k, col, lab in (("A", BLUE, "A: meditation after"), ("C", ORANGE, "C: doomscrolling after")):
            d = pd.read_csv(COLL / p / f"{p}_seq{k}.csv")
            ax.plot(d.Minute + .5, d.Heart_Rate_BPM, color=col, marker="o", ms=3, label=lab)
        ax.axvspan(5, 10, color=shade["Exercise"], lw=0, zorder=0)
        ax.text(.5, .5, "SIMULATED", transform=ax.transAxes, fontsize=44, color="#d9d7d0", ha="center", va="center", rotation=20, zorder=0)
        ax.set_title(f"Simulated profile {p[-1]} (not a participant)")
        ax.set_xlabel("minute")
    axes[0].set_ylabel("heart rate (bpm)")
    axes[0].legend(loc="upper left", fontsize=8)
    save(fig, OUT_FIGURES / "pilot_simulated_profiles.png")
