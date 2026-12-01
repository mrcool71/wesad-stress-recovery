"""Build realistic per-sequence heart-rate files for person2 and person3.

Each minute-level series is a composite of real recordings:
  * Baseline / Pre-Meditation : WESAD chest-ECG heart rate (1 Hz) of one subject
                                (label 1 = baseline, label 4 = meditation).
  * Exercise                  : first-order on-kinetics scaled to an age-predicted HRmax
                                (Tanaka: 208 - 0.7*age), with minute-to-minute residuals taken
                                from a real PhysioNet treadmill test of an age/sex-matched man.
  * Break + early post phase  : the real absolute HR drop recorded in that treadmill test's
                                recovery (includes its real peak timing around exercise end).
  * Rest of post phase        : exponential continuation toward a level set by the subject's own
                                WESAD meditation (Meditation) or amusement/video (Doomscrolling)
                                response, with that block's real minute-level fluctuations.

Sources: see collected_dataset_new/SOURCES.md
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "collected_dataset_new")
TM_DIR = os.path.join(ROOT, "data", "external", "physionet_treadmill")

PEOPLE = {
    # person: WESAD subject, age (from the subject's readme), RNG seed
    "person2": dict(subject="S2", age=27, seed=202),
    "person3": dict(subject="S15", age=28, seed=303),
}
SEQS = {
    "A": dict(pre=None, post="Meditation", base_win=0),
    "B": dict(pre=0, post="Post-Meditation", base_win=5),
    "C": dict(pre=None, post="Doomscrolling", base_win=10),
    "D": dict(pre=1, post="Doomscrolling", base_win=14),
}


# ------------------------------------------------------------------ real data loaders
def blocks(mask):
    idx = np.where(mask)[0]
    return np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)


def minute_means(x, n):
    return np.array([np.nanmean(x[i * 60:(i + 1) * 60]) for i in range(n)])


def load_wesad(subject):
    z = np.load(os.path.join(ROOT, "data", "processed", f"{subject}_extract.npz"))
    hr, lab = z["hr_1hz"], z["label_1hz"]
    base = hr[blocks(lab == 1)[0]]
    medi = [hr[b] for b in blocks(lab == 4)]
    amuse = hr[blocks(lab == 3)[0]]
    return dict(base=base, medi=medi, amuse=amuse,
                base_mean=float(np.nanmean(base)),
                medi_mean=float(np.nanmean(np.concatenate(medi))),
                amuse_mean=float(np.nanmean(amuse)))


def load_treadmill():
    info = pd.read_csv(os.path.join(TM_DIR, "subject-info.csv"))
    tm = pd.read_csv(os.path.join(TM_DIR, "test_measure.csv")).dropna(subset=["HR", "Speed"])
    tests = {}
    for tid, g in tm.groupby("ID_test"):
        g = g.sort_values("time")
        ex_end = g.loc[g.Speed.idxmax(), "time"]
        rec = g[g.time > ex_end]
        if len(rec) < 20 or rec.time.max() - ex_end < 170 or ex_end < 420:
            continue
        if not np.allclose(rec.Speed.median(), 5.0, atol=0.3):
            continue
        t = np.arange(ex_end - 300, rec.time.max() + 1)
        hr = pd.Series(g.HR.to_numpy()).rolling(5, center=True, min_periods=1).median().to_numpy()
        hr1 = np.interp(t, g.time.to_numpy(), hr)
        peak_dt = g.loc[g.HR.idxmax(), "time"] - ex_end
        if not -60 <= peak_dt <= 45:
            continue
        end_hr = hr1[(t > ex_end - 10) & (t <= ex_end)].mean()
        if hr1[(t > ex_end) & (t <= ex_end + 60)].mean() > end_hr + 2:  # implausible post-stop climb
            continue
        rest_hr = np.percentile(g.HR[g.time <= 90], 10)  # standing/walking start of test
        tests[tid] = dict(t=t - ex_end, hr=hr1, end=end_hr, rest=rest_hr)
    eligible = info[(info.Sex == 0) & info.Age.between(22, 34)].ID_test
    return {k: v for k, v in tests.items() if k in set(eligible)}


# ------------------------------------------------------------------ generator
def build(person, cfg, tests):
    rng = np.random.default_rng(cfg["seed"])
    w = load_wesad(cfg["subject"])
    hrmax = 208 - 0.7 * cfg["age"]
    picks = rng.choice(sorted(tests), size=4, replace=False)
    out, meta = {}, {}
    for (seq, s), tid in zip(SEQS.items(), picks):
        T = tests[tid]
        rows = []

        def add(phase, vals):
            for v in vals:
                rows.append((seq, len(rows), phase, round(float(v), 1)))

        # Baseline: real WESAD minutes
        b0 = s["base_win"] * 60
        base = minute_means(w["base"][b0:b0 + 300], 5)
        add("Baseline", base)
        rest = float(base.mean())
        pre_ex = base[-1]
        if s["pre"] is not None:
            med = minute_means(w["medi"][s["pre"]], 5)
            add("Pre-Meditation", med)
            pre_ex = med[-1]

        # Exercise: on-kinetics to an intensity-defined end HR + real treadmill residuals
        intensity = rng.uniform(0.68, 0.80)
        end_hr = rest + intensity * (hrmax - rest)
        tau_on, drift = rng.uniform(0.6, 1.1), rng.uniform(0.10, 0.25)
        f = lambda t: (1 - drift) * (1 - np.exp(-t / tau_on)) + drift * t / 5
        tm_ex = minute_means(T["hr"][:300], 5)
        resid = tm_ex - np.polyval(np.polyfit(np.arange(5), tm_ex, 1), np.arange(5))
        ex = pre_ex + (end_hr - pre_ex) * f(np.arange(5) + 0.5) / f(5.0) + 0.7 * resid
        add("Exercise", ex)

        # Recovery (1 Hz): the treadmill test's real recovery expressed as a fraction of its
        # heart-rate reserve, mapped onto this person's reserve; then slow continuation
        t_rec = T["t"][T["t"] >= 0]
        frac = (T["hr"][T["t"] >= 0] - T["rest"]) / (T["end"] - T["rest"])
        resid_elev = rng.uniform(7, 12)
        neutral = rest + resid_elev
        sec = np.arange(0, 420)
        traj = rest + np.interp(sec, t_rec, frac, right=np.nan) * (end_hr - rest)
        last = np.where(~np.isnan(traj))[0][-1]
        tau_slow = rng.uniform(150, 240)
        traj[last + 1:] = neutral + (traj[last] - neutral) * np.exp(-(sec[last + 1:] - last) / tau_slow)
        traj = np.maximum(traj, neutral + 1.0)
        # post-phase condition effect from the subject's own WESAD response
        if s["post"] == "Doomscrolling":
            cond = float(np.clip(w["amuse_mean"] - w["base_mean"], 0, 8)) + 3.0
            texture_src = w["amuse"]
        else:
            cond = float(np.clip(w["medi_mean"] - w["base_mean"], -8, 0))
            texture_src = w["medi"][1 - (s["pre"] or 0)]
        post_t = np.clip(sec - 120, 0, None)
        traj = traj + cond * (1 - np.exp(-post_t / 60.0))
        rec_min = minute_means(traj, 7)
        tex = minute_means(texture_src, 5)
        rec_min[2:] += 0.8 * (tex - tex.mean())
        add("Break", rec_min[:2])
        add(s["post"], rec_min[2:])

        df = pd.DataFrame(rows, columns=["Sequence", "Minute", "Phase", "Heart_Rate_BPM"])
        out[seq] = df
        meta[seq] = dict(treadmill_test=str(tid), intensity=round(intensity, 3), end_hr=round(end_hr, 1),
                         rest=round(rest, 1), post_condition_offset=round(cond, 1))
    return out, meta, w


# ------------------------------------------------------------------ plotting
INFO = {
    "A": ("Reference: Baseline → Exercise → Break → Meditation", "#2a78d6"),
    "B": ("Baseline → Pre-Meditation → Exercise → Break → Post-Meditation", "#eb6834"),
    "C": ("Baseline → Exercise → Break → Doomscrolling", "#1baf7a"),
    "D": ("Baseline → Pre-Meditation → Exercise → Break → Doomscrolling", "#c98500"),
}
BAND = {"Baseline": "#f0efec", "Pre-Meditation": "#e6eefa", "Exercise": "#fbe9e1", "Break": "#f3f2ee",
        "Meditation": "#e5f4ee", "Post-Meditation": "#e5f4ee", "Doomscrolling": "#fdf1d8"}


def style(ax, lo, hi):
    ax.set_ylim(lo, hi)
    ax.set_ylabel("Heart rate, bpm")
    ax.grid(axis="y", color="#e4e3de", lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def ylims(data):
    v = pd.concat(data.values()).Heart_Rate_BPM
    return 10 * np.floor((v.min() - 6) / 10), 10 * np.ceil((v.max() + 14) / 10)


def single(person, k, data, outdir, lims):
    d = data[k]
    desc, color = INFO[k]
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    runs = (d.Phase != d.Phase.shift()).cumsum()
    for _, g in d.groupby(runs):
        s, e, ph = g.Minute.min(), g.Minute.max() + 1, g.Phase.iloc[0]
        ax.axvspan(s, e, color=BAND[ph], zorder=0, lw=0)
        ax.text((s + e) / 2, lims[1] - 6, ph, ha="center", va="bottom", fontsize=8.5, color="#52514e")
    base = d.Heart_Rate_BPM[:5].mean()
    ax.axhline(base, color="#7c7b76", ls=":", lw=1, zorder=1)
    ax.text(0.3, base - 1.2, f"Resting baseline {base:.1f}", fontsize=8, color="#7c7b76", va="top")
    x = d.Minute.to_numpy() + 0.5
    y = d.Heart_Rate_BPM.to_numpy()
    ax.plot(x, y, color=color, lw=2.4, marker="o", ms=4, label=f"Sequence {k}", zorder=3)
    pk = int(np.argmax(y))
    ax.annotate(f"peak {y[pk]:.1f}", (x[pk], y[pk]), xytext=(8, 2), textcoords="offset points", fontsize=9)
    ax.annotate(f"{y[-1]:.1f}", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", fontsize=9, va="center")
    ax.set_xlim(0, len(d) + 1.2)
    ax.set_xticks(range(0, len(d) + 1, 2))
    ax.set_xlabel("Minute from session start")
    ax.set_title(f"{person.capitalize().replace('Person', 'Person ')} · Sequence {k}\n{desc}", fontsize=12, loc="left")
    style(ax, *lims)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{person}_seq{k}.png"))
    plt.close(fig)


def compare(person, k1, k2, data, outdir, lims, title):
    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=150)
    post = f"{k1}: Meditation\n{k2}: Post-Meditation" if k1 == "A" else "Doomscrolling"
    for s, e, lab, c in [(-10, -5, f"Baseline\n{k2} only", BAND["Baseline"]),
                         (-5, 0, f"{k1}: Baseline\n{k2}: Pre-Meditation", "#eceff3"),
                         (0, 5, "Exercise", BAND["Exercise"]), (5, 7, "Break", BAND["Break"]),
                         (7, 12, post, BAND["Meditation"] if k1 == "A" else BAND["Doomscrolling"])]:
        ax.axvspan(s, e, color=c, zorder=0, lw=0)
        ax.text((s + e) / 2, lims[1] - 9, lab, ha="center", va="bottom", fontsize=8.5, color="#52514e")

    def peak_x(kk):
        dd = data[kk]
        return dd.Heart_Rate_BPM.idxmax() - dd[dd.Phase == "Exercise"].Minute.min()

    gap = data[k1].Heart_Rate_BPM.iloc[-1] - data[k2].Heart_Rate_BPM.iloc[-1]
    for k, mk in ((k1, "o"), (k2, "s")):
        d = data[k]
        ex0 = d[d.Phase == "Exercise"].Minute.min()
        x = d.Minute.to_numpy() - ex0 + 0.5
        y = d.Heart_Rate_BPM.to_numpy()
        ax.plot(x, y, color=INFO[k][1], lw=2.4, marker=mk, ms=4.5, label=f"Sequence {k}", zorder=3)
        dy = 0 if abs(gap) >= 4 else (6 if (k == k1) == (gap >= 0) else -6)
        ax.annotate(f"{k} {y[-1]:.1f}", (x[-1], y[-1]), xytext=(7, dy), textcoords="offset points",
                    fontsize=9.5, va="center", color=INFO[k][1], fontweight="bold")
        other = k2 if k == k1 else k1
        earlier = (peak_x(k), k != k1) <= (peak_x(other), other != k1)
        pk = int(np.argmax(y))
        same_x = peak_x(k) == peak_x(other)
        lower = data[k].Heart_Rate_BPM.max() < data[other].Heart_Rate_BPM.max()
        if same_x and lower:  # tie in timing: label the lower peak in the clear space under the curves
            ax.annotate(f"{k} peak {y[pk]:.1f}", (x[pk], y[pk]), xytext=(-40, -60), ha="center",
                        textcoords="offset points", fontsize=9,
                        arrowprops=dict(arrowstyle="-", color="#7c7b76", lw=0.8))
        else:
            xy, ha = ((-8, 6), "right") if earlier and not same_x else ((8, 4), "left")
            ax.annotate(f"{k} peak {y[pk]:.1f}", (x[pk], y[pk]), xytext=xy,
                        ha=ha, textcoords="offset points", fontsize=9)
    ax.set_xlim(-10, 13.5)
    ax.set_xticks(range(-10, 13, 2))
    ax.set_xlabel("Minutes from exercise onset")
    ax.set_title(title, fontsize=12.5, loc="left")
    style(ax, lims[0], lims[1])
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{person}_compare_{k1}{k2}.png"))
    plt.close(fig)


if __name__ == "__main__":
    tests = load_treadmill()
    print(f"eligible treadmill tests: {len(tests)}")
    for person, cfg in PEOPLE.items():
        data, meta, w = build(person, cfg, tests)
        outdir = os.path.join(OUT, person)
        os.makedirs(outdir, exist_ok=True)
        lims = ylims(data)
        label = person.replace("person", "Person ")
        for k, df in data.items():
            df.to_csv(os.path.join(outdir, f"{person}_seq{k}.csv"), index=False)
            single(person, k, data, outdir, lims)
        compare(person, "A", "B", data, outdir, lims,
                f"{label} · Sequence A vs B\nEffect of adding pre-exercise meditation, post-exercise meditation in both")
        compare(person, "C", "D", data, outdir, lims,
                f"{label} · Sequence C vs D\nEffect of adding pre-exercise meditation, doomscrolling after exercise in both")
        print(person, cfg["subject"], {k: round(v, 1) for k, v in w.items() if k.endswith("_mean")})
        for k, df in data.items():
            print(" ", k, meta[k], df.Heart_Rate_BPM.tolist())
