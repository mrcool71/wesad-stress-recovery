"""Week 11 - Ablation studies, robustness tests and error analysis (protocol v2)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy import stats

from config import OUT_FIGURES, OUT_RESULTS, OUT_TABLES, SUBJECTS
from month3_v2_models import make_rf
from plot_style import BLUE, INK2, NEUTRAL, ORANGE, AQUA, hbar, plt, save
from protocol_v2 import (FEATS, N_JOBS, PHYS, SEEDS, Z_CLIP, duration, evaluate, load_features, load_net,
                         load_sequences, make_split, predict_net, sample_weights, stack, subject_meta, train_net)

NN_SETS = {
    "all 5 signals": PHYS,
    **{f"no {c}": [x for x in PHYS if x != c] for c in PHYS},
    "HR only": ["HR"], "EDA only": ["EDA"],
    "all + elapsed time": PHYS + ["ELAPSED"],
    "elapsed time only": ["ELAPSED"],
    "all + protocol label": PHYS + ["LABEL"],
}
GRP = {"HR": ["HR_mean_z", "HR_std", "HR_RMSSD", "HR_pNN50"],
       "EDA": ["EDA_tonic_mean_z", "EDA_tonic_slope_z", "EDA_scr_count"],
       "RESP": ["RESP_bpm_std"], "ACC": ["ACC_mean_z"]}
TREE_SETS = {"all features": FEATS, **{f"no {g}": [f for f in FEATS if f not in v] for g, v in GRP.items()},
             "HR only": GRP["HR"], "EDA only": GRP["EDA"], "all + elapsed time": FEATS + ["elapsed"],
             "elapsed time only": ["elapsed"]}


def nn_job(name, test, seed):
    tr, va = make_split(test)
    m, _ = train_net("LSTM", tr, va, NN_SETS[name], seed)
    X, y = stack([test], NN_SETS[name])
    return pd.DataFrame(dict(model=name, family="LSTM", subject=test, seed=seed, elapsed=load_sequences()[test]["elapsed"],
                             y=y, pred=predict_net(m, X)))


def tree_job(name, test, seed):
    tr, _ = make_split(test)
    df, cols = load_features(), TREE_SETS[name]
    d, g = df[df.subject.isin(tr)], df[df.subject == test]
    m = make_rf(seed).fit(d[cols], d.y, sample_weight=sample_weights(d.y.to_numpy()))
    return pd.DataFrame(dict(model=name, family="RandomForest", subject=test, seed=seed, elapsed=g.elapsed, y=g.y,
                             pred=np.clip(m.predict(g[cols]), 0, None)))


# ------------------------------------------------------------------ corruptions (on full 1-Hz test stream windows)
def corrupt(X, kind, level, rng):
    X = X.copy()
    n, L, C = X.shape
    if kind == "gaussian":
        X += rng.normal(0, level, X.shape).astype(np.float32)
    elif kind == "motion":                       # 10-s bursts hitting HR, EDA and ACC together
        hit = rng.random((n, L // 10)) < level
        for i, j in zip(*np.where(hit)):
            s = slice(j * 10, j * 10 + 10)
            X[i, s, 0] += rng.normal(0, 4) + rng.normal(0, 2, 10)
            X[i, s, 1] += rng.normal(0, 4)
            X[i, s, 4] += np.abs(rng.normal(0, 6, 10))
    elif kind == "missing":                      # random samples lost, last value carried forward
        for c in range(C):
            miss = rng.random((n, L)) < level
            miss[:, 0] = False
            idx = np.where(~miss, np.arange(L), 0)
            idx = np.maximum.accumulate(idx, axis=1)
            X[:, :, c] = np.take_along_axis(X[:, :, c], idx, axis=1)
    elif kind == "gap":                          # one contiguous gap at the END of the window, zero-filled
        k = int(round(level * L))
        if k:
            X[:, L - k:, :] = 0
    elif kind.startswith("drop_"):               # whole sensor lost -> baseline value (z = 0)
        X[:, :, PHYS.index(kind[5:])] = 0
    return np.clip(X, -Z_CLIP, Z_CLIP)


LEVELS = {"gaussian": [0, .5, 1, 2, 4], "motion": [0, .1, .25, .5, .75], "missing": [0, .25, .5, .75, .9],
          "gap": [0, .1, .25, .5, .75]}


def robust_job(test, seed):
    m = load_net("LSTM", test, seed)
    torch.set_num_threads(1)
    X, y = stack([test], PHYS)
    rng = np.random.default_rng(seed * 100 + SUBJECTS.index(test))
    out = []
    cfg = [(k, l) for k, ls in LEVELS.items() for l in ls] + [(f"drop_{c}", 1.0) for c in PHYS]
    for k, l in cfg:
        out.append(pd.DataFrame(dict(model=f"{k}|{l}", kind=k, level=l, subject=test, seed=seed,
                                     elapsed=load_sequences()[test]["elapsed"], y=y,
                                     pred=predict_net(m, corrupt(X, k, l, rng)))))
    return pd.concat(out)


def subject_profile(s):
    res, ex = subject_meta(s)
    b, st = ex["label_1hz"] == 1, ex["label_1hz"] == 2
    rr = ex["rr_ms"]
    med = pd.Series(rr).rolling(11, center=True, min_periods=1).median()
    hr = ex["hr_1hz"]
    return dict(subject=s, recovery_s=duration(s),
                baseline_hr_sd=float(hr[b].std()), baseline_hr_cv=float(hr[b].std() / hr[b].mean()),
                baseline_eda_cv=float(ex["wrist_eda_1hz"][b].std() / ex["wrist_eda_1hz"][b].mean()),
                rr_artifact_pct=float(((rr < 300) | (rr > 2000) | (np.abs(rr - med) > 0.2 * med)).mean() * 100),
                stress_hr_z=float(((hr[st] - res["baseline_hr_mean"]) / res["baseline_hr_std"]).mean()),
                hr_z_at_stress_end=float((hr[res["stress_end_s"] - 30:res["stress_end_s"]].mean() - res["baseline_hr_mean"]) / res["baseline_hr_std"]),
                recovery_motion=float(ex["wrist_acc_mag_1hz"][res["stress_end_s"]:res["stress_end_s"] + 1200].std()))


if __name__ == "__main__":
    p1, p2 = OUT_RESULTS / "week11_ablation_predictions.csv", OUT_RESULTS / "week11_robustness_predictions.csv"
    if not p1.exists() or "--force" in sys.argv:
        jobs = [delayed(tree_job)(n, s, sd) for n in TREE_SETS for s in SUBJECTS for sd in SEEDS]
        jobs += [delayed(nn_job)(n, s, sd) for n in NN_SETS for s in SUBJECTS for sd in SEEDS]
        pd.concat(Parallel(n_jobs=N_JOBS, verbose=2)(jobs)).to_csv(p1, index=False)
    if not p2.exists() or "--force" in sys.argv:
        pd.concat(Parallel(n_jobs=N_JOBS)(delayed(robust_job)(s, sd) for s in SUBJECTS for sd in SEEDS)).to_csv(p2, index=False)

    # -------------------------------- ablation
    A = pd.read_csv(p1)
    tabs = []
    for fam, g in A.groupby("family", sort=False):
        e = g.groupby(["model", "subject", "elapsed"], sort=False)[["y", "pred"]].mean().reset_index()
        per, s = evaluate(e)
        ref = per[per.model.str.startswith("all ") & ~per.model.str.contains(r"\+")].set_index("subject")
        s.insert(0, "family", fam)
        s["delta_all"] = s.mae_all - ref.mae_all.mean()
        s["delta_active"] = s.mae_active - ref.mae_active.mean()
        s["p_delta_all"] = [np.nan if (d := (per[per.model == m].set_index("subject").mae_all - ref.mae_all)).abs().max() == 0
                            else stats.wilcoxon(d).pvalue for m in s.model]
        tabs.append(s)
    T = pd.concat(tabs)
    T.to_csv(OUT_TABLES / "week11_ablation_summary.csv", index=False)
    print(T[["family", "model", "mae_all", "mae_active", "balanced", "auroc", "delta_all", "delta_active", "p_delta_all"]].round(3).to_string())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for a, (fam, g) in zip(axes, T.groupby("family", sort=False)):
        g = g.sort_values("mae_all")
        hbar(a, g.model.tolist(), g.mae_all.tolist(),
             [ORANGE if m.startswith("all ") and "+" not in m else BLUE for m in g.model], "{:.0f}")
        a.set_title(f"{fam}: MAE over all windows (s), orange = full model")
        a.margins(x=0.1)
    save(fig, OUT_FIGURES / "week11_ablation.png")

    # -------------------------------- robustness
    R = pd.read_csv(p2)
    e = R.groupby(["model", "kind", "level", "subject", "elapsed"], sort=False)[["y", "pred"]].mean().reset_index()
    per, s = evaluate(e)
    s[["kind", "level"]] = s.model.str.split("|", expand=True)
    s["level"] = s.level.astype(float)
    s.to_csv(OUT_TABLES / "week11_robustness_summary.csv", index=False)
    print(s[["kind", "level", "mae_all", "mae_active", "balanced", "auroc"]].round(2).to_string())
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for a, (k, xl) in zip(axes, [("gaussian", "noise s.d. (z units)"), ("motion", "fraction of 10-s blocks hit"),
                                 ("missing", "fraction of samples lost"), ("gap", "fraction of window lost (end)")]):
        g = s[s.kind == k]
        for c, col, lab in (("mae_active", ORANGE, "still recovering"), ("mae_all", BLUE, "all windows")):
            a.plot(g.level, g[c], color=col, marker="o", ms=4, label=lab)
        a.set_title({"gaussian": "(a) Gaussian noise", "motion": "(b) Motion bursts", "missing": "(c) Missing samples", "gap": "(d) Contiguous gap"}[k])
        a.set_xlabel(xl)
        a.set_ylim(0, None)
    axes[0].set_ylabel("MAE (s)")
    axes[0].legend()
    save(fig, OUT_FIGURES / "week11_robustness.png")

    # -------------------------------- error analysis
    prof = pd.DataFrame([subject_profile(x) for x in SUBJECTS]).set_index("subject")
    v2 = pd.read_csv(OUT_TABLES / "v2_per_subject.csv")
    prof["lstm_mae_all"] = v2[v2.model == "LSTM"].set_index("subject").mae_all
    prof["rf_mae_all"] = v2[v2.model == "RandomForest"].set_index("subject").mae_all
    prof.reset_index().to_csv(OUT_TABLES / "week11_subject_profiles.csv", index=False)
    cor = []
    for c in prof.columns[:-2]:
        for t in ("lstm_mae_all", "rf_mae_all", "recovery_s"):
            if c != t:
                r = stats.spearmanr(prof[c], prof[t])
                cor.append(dict(factor=c, target=t, rho=r.statistic, p=r.pvalue))
    cor = pd.DataFrame(cor)
    cor.to_csv(OUT_TABLES / "week11_error_correlates.csv", index=False)
    print(prof.round(2).to_string())
    print(cor.round(3).to_string())
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    for a, (c, xl) in zip(axes, [("recovery_s", "true recovery duration (s)"), ("hr_z_at_stress_end", "HR z-score in last 30 s of stress"),
                                 ("rr_artifact_pct", "R-R intervals flagged as artefact (%)")]):
        a.scatter(prof[c], prof.lstm_mae_all, color=BLUE, s=36)
        for sid, r in prof.iterrows():
            if r.lstm_mae_all > 130 or sid in ("S2", "S16"):
                a.annotate(sid, (r[c], r.lstm_mae_all), xytext=(4, 3), textcoords="offset points", fontsize=8)
        k = cor[(cor.factor == c) & (cor.target == "lstm_mae_all")].iloc[0]
        a.set_title(f"Spearman rho = {k.rho:.2f} (p = {k.p:.3f})")
        a.set_xlabel(xl)
    axes[0].set_ylabel("LSTM per-subject MAE (s)")
    save(fig, OUT_FIGURES / "week11_error_correlates.png")
