"""Week 11 (continued) - robustness of the Random Forest to corrupted test streams.

The 1-Hz streams and R-R intervals of the held-out subject are corrupted BEFORE feature
extraction; the forest is trained on clean data. Also draws the combined LSTM/RF figure.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import OUT_FIGURES, OUT_RESULTS, OUT_TABLES, SUBJECTS
from month3_v2_models import make_rf
from plot_style import BLUE, ORANGE, plt, save
from protocol_v2 import (CONTEXT, FEATS, HORIZON, N_JOBS, SEEDS, SEQ_LEN, STRIDE, duration, evaluate, load_features,
                         make_split, sample_weights, subject_meta)

LEVELS = {"gaussian": [0, .5, 1, 2, 4], "motion": [0, .1, .25, .5, .75], "missing": [0, .25, .5, .75, .9],
          "gap": [0, .1, .25, .5, .75]}
GROUPS = {"HR": FEATS[:4], "EDA": FEATS[4:7], "RESP": FEATS[7:8], "ACC": FEATS[8:]}


def features(sid, kind, level, rng):
    res, ex = subject_meta(sid)
    se, d = res["stress_end_s"], duration(sid)
    S = {k: ex[k].astype(float).copy() for k in ("hr_1hz", "eda_tonic_1hz", "resp_rate_1hz", "wrist_acc_mag_1hz")}
    b = ex["label_1hz"] == 1
    sd = dict(hr_1hz=res["baseline_hr_std"], eda_tonic_1hz=res["baseline_eda_tonic_std"],
              resp_rate_1hz=S["resp_rate_1hz"][b].std(), wrist_acc_mag_1hz=S["wrist_acc_mag_1hz"][b].std())
    acc_mu, acc_sd = S["wrist_acc_mag_1hz"][b].mean(), max(sd["wrist_acc_mag_1hz"], 1e-6)
    n = len(b)
    rr, rrt, scr = ex["rr_ms"].astype(float).copy(), ex["r_peak_times_s"][1:].copy(), ex["scr_peak_times_s"].copy()
    ms_per_bpm = 60000 / np.maximum(S["hr_1hz"][np.minimum(rrt.astype(int), n - 1)], 30) ** 2
    if kind == "gaussian":
        for k in S:
            S[k] += rng.normal(0, level * sd[k], n)
        rr += rng.normal(0, level * sd["hr_1hz"], len(rr)) * ms_per_bpm
    elif kind == "motion":
        for i in np.where(rng.random(n // 10) < level)[0]:
            s = slice(i * 10, i * 10 + 10)
            bump = rng.normal(0, 4) + rng.normal(0, 2, 10)
            S["hr_1hz"][s] += bump * sd["hr_1hz"]
            S["eda_tonic_1hz"][s] += rng.normal(0, 4) * sd["eda_tonic_1hz"]
            S["wrist_acc_mag_1hz"][s] += np.abs(rng.normal(0, 6, 10)) * acc_sd
            h = (rrt >= i * 10) & (rrt < i * 10 + 10)
            rr[h] += rng.normal(0, 2, h.sum()) * sd["hr_1hz"] * ms_per_bpm[h]
    elif kind == "missing":
        for k in S:
            miss = rng.random(n) < level
            miss[0] = False
            S[k] = S[k][np.maximum.accumulate(np.where(miss, 0, np.arange(n)))]
        keep = rng.random(len(rr)) >= level
        rr, rrt = rr[keep], rrt[keep]
    rows = []
    for t0 in range(se - CONTEXT, se + HORIZON - SEQ_LEN + 1, STRIDE):
        t1 = t0 + SEQ_LEN
        te = t1 - int(round(level * SEQ_LEN)) if kind == "gap" else t1   # lost tail: use what is left
        w = slice(t0, te)
        dd = np.diff(rr[(rrt >= t0) & (rrt < te)])
        rows.append(dict(
            subject=sid, elapsed=t1 - se, y=float(max(d - (t1 - se), 0)),
            HR_mean_z=(S["hr_1hz"][w].mean() - res["baseline_hr_mean"]) / res["baseline_hr_std"],
            HR_std=S["hr_1hz"][w].std(), HR_RMSSD=np.sqrt(np.mean(dd ** 2)) if len(dd) else np.nan,
            HR_pNN50=np.mean(np.abs(dd) > 50) * 100 if len(dd) else np.nan,
            EDA_tonic_mean_z=(S["eda_tonic_1hz"][w].mean() - res["baseline_eda_tonic_mean"]) / res["baseline_eda_tonic_std"],
            EDA_tonic_slope_z=np.polyfit(np.arange(te - t0), S["eda_tonic_1hz"][w], 1)[0] / res["baseline_eda_tonic_std"],
            EDA_scr_count=int(((scr >= t0) & (scr < te)).sum()), RESP_bpm_std=S["resp_rate_1hz"][w].std(),
            ACC_mean_z=(S["wrist_acc_mag_1hz"][w].mean() - acc_mu) / acc_sd))
    return pd.DataFrame(rows)


def job(test, seed):
    tr, _ = make_split(test)
    df = load_features()
    d = df[df.subject.isin(tr)]
    m = make_rf(seed).fit(d[FEATS], d.y, sample_weight=sample_weights(d.y.to_numpy()))
    med = d[FEATS].median()
    rng = np.random.default_rng(seed * 100 + SUBJECTS.index(test))
    out = []
    cfg = [(k, l) for k, ls in LEVELS.items() for l in ls] + [(f"drop_{g}", 1.0) for g in GROUPS]
    for k, l in cfg:
        f = features(test, k if not k.startswith("drop_") else "none", l if k != "none" else 0, rng)
        f[FEATS] = f[FEATS].fillna(med)
        if k.startswith("drop_"):
            f[GROUPS[k[5:]]] = med[GROUPS[k[5:]]].to_numpy()
        out.append(pd.DataFrame(dict(model=f"{k}|{l}", kind=k, level=l, subject=test, seed=seed, elapsed=f.elapsed, y=f.y,
                                     pred=np.clip(m.predict(f[FEATS]), 0, None))))
    return pd.concat(out)


if __name__ == "__main__":
    R = pd.concat(Parallel(n_jobs=N_JOBS)(delayed(job)(s, sd) for s in SUBJECTS for sd in SEEDS))
    R.to_csv(OUT_RESULTS / "week11_rf_robustness_predictions.csv", index=False)
    e = R.groupby(["model", "kind", "level", "subject", "elapsed"], sort=False)[["y", "pred"]].mean().reset_index()
    _, s = evaluate(e)
    s[["kind", "level"]] = s.model.str.split("|", expand=True)
    s["level"] = s.level.astype(float)
    s.to_csv(OUT_TABLES / "week11_rf_robustness_summary.csv", index=False)
    print(s[["kind", "level", "mae_all", "mae_active_pooled", "auroc_pooled"]].round(3).to_string())
    L = pd.read_csv(OUT_TABLES / "week11_robustness_summary.csv")
    fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharey="row")
    for j, (k, xl, tt) in enumerate([("gaussian", "noise s.d. (baseline s.d.)", "(a) Gaussian noise"), ("motion", "fraction of 10-s blocks hit", "(b) Motion bursts"),
                                     ("missing", "fraction of samples lost", "(c) Missing samples"), ("gap", "fraction of window lost (end)", "(d) Contiguous gap")]):
        for i, c in enumerate(("mae_all", "auroc_pooled")):
            for T, col, lab in ((s, ORANGE, "Random Forest"), (L, BLUE, "LSTM")):
                g = T[T.kind == k]
                axes[i, j].plot(g.level, g[c], color=col, marker="o", ms=4, label=lab)
        axes[0, j].set_title(tt)
        axes[1, j].set_xlabel(xl)
        axes[1, j].axhline(.5, color="#52514e", ls=":", lw=1)
    axes[0, 0].set_ylim(0, 180)
    axes[1, 0].set_ylim(.4, 1)
    axes[0, 0].set_ylabel("MAE, all windows (s)")
    axes[1, 0].set_ylabel("pooled AUROC")
    axes[0, 0].legend()
    save(fig, OUT_FIGURES / "week11_robustness.png")
