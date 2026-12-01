"""Retrain every model family under the corrected protocol (protocol_v2) with LOSO x 3 seeds.

Saves out-of-fold test predictions, inner-validation predictions (used by the Week-10 Kalman
tuning), per-fold checkpoints (used by Weeks 11-12) and the summary table / figures.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from config import OUT_FIGURES, OUT_RESULTS, OUT_TABLES, SUBJECTS
from plot_style import AQUA, BLUE, INK2, NEUTRAL, ORANGE, hbar, plt, save
from protocol_v2 import (FEATS, N_JOBS, OUT_MODELS_V2, PHYS, SEEDS, baselines, duration, evaluate,
                         load_features, load_sequences, make_split, predict_net, sample_weights,
                         stack, train_net)

XGB = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=1)


def make_rf(seed):
    return RandomForestRegressor(300, min_samples_leaf=5, random_state=seed, n_jobs=1)


def deep_job(kind, test, seed):
    tr, va = make_split(test)
    model, info = train_net(kind, tr, va, PHYS, seed)
    torch.save(model.state_dict(), OUT_MODELS_V2 / f"{kind}_{test}_s{seed}.pt")
    out = []
    for role, sids in (("test", [test]), ("val", va)):
        for s in sids:
            X, y = stack([s], PHYS)
            out.append(pd.DataFrame(dict(model=kind, fold=test, role=role, subject=s, seed=seed,
                                         elapsed=load_sequences()[s]["elapsed"], y=y,
                                         pred=predict_net(model, X))))
    return pd.concat(out), dict(model=kind, fold=test, seed=seed, **info)


def tree_job(kind, test, seed):
    tr, va = make_split(test)
    df = load_features()
    d = df[df.subject.isin(tr)]
    m = (make_rf(seed) if kind == "RandomForest"
         else XGBRegressor(random_state=seed, **XGB))
    m.fit(d[FEATS], d.y, sample_weight=sample_weights(d.y.to_numpy()))
    out = []
    for role, sids in (("test", [test]), ("val", va)):
        g = df[df.subject.isin(sids)]
        out.append(pd.DataFrame(dict(model=kind, fold=test, role=role, subject=g.subject, seed=seed,
                                     elapsed=g.elapsed, y=g.y,
                                     pred=np.clip(m.predict(g[FEATS]), 0, None))))
    return pd.concat(out), dict(model=kind, fold=test, seed=seed, train_s=np.nan)


if __name__ == "__main__":
    path = OUT_RESULTS / "v2_predictions.csv"
    if not path.exists() or "--force" in sys.argv:
        jobs = [delayed(tree_job)(k, s, sd) for k in ("RandomForest", "XGBoost") for s in SUBJECTS for sd in SEEDS]
        jobs += [delayed(deep_job)(k, s, sd) for k in ("LSTM", "TCN", "Transformer") for s in SUBJECTS for sd in SEEDS]
        res = Parallel(n_jobs=N_JOBS, verbose=5)(jobs)
        pd.concat([r[0] for r in res]).to_csv(path, index=False)
        pd.DataFrame([r[1] for r in res]).to_csv(OUT_RESULTS / "v2_training_log.csv", index=False)
    pr = pd.read_csv(path)
    test = pr[pr.role == "test"]

    base = []
    for s in SUBJECTS:
        d = load_sequences()[s]
        for name, p in baselines(s).items():
            base.append(pd.DataFrame(dict(model=name, subject=s, elapsed=d["elapsed"], y=d["y"], pred=p)))
    base = pd.concat(base)
    base.to_csv(OUT_RESULTS / "v2_baseline_predictions.csv", index=False)
    ens = test.groupby(["model", "subject", "elapsed"], sort=False)[["y", "pred"]].mean().reset_index()
    per, summ = evaluate(pd.concat([base, ens]))

    # seed-to-seed spread of the single-seed model
    sd_rows = []
    for (m, sd), g in test.groupby(["model", "seed"]):
        _, q = evaluate(g)
        sd_rows.append(dict(model=m, seed=sd, **q.iloc[0][["mae_all", "mae_active", "mae_recovered", "auroc"]]))
    seeds = pd.DataFrame(sd_rows)
    seeds.to_csv(OUT_TABLES / "v2_per_seed.csv", index=False)
    sp = seeds.groupby("model")[["mae_all", "mae_active"]].std()
    summ["seed_sd_all"] = summ.model.map(sp.mae_all)
    summ["seed_sd_active"] = summ.model.map(sp.mae_active)

    # paired tests against the strongest baselines
    refs = {"zero": "Always zero", "median": "Median countdown", "rule": "HR rule + mean residual"}
    ref = per[per.model == "Elapsed-time mean"].set_index("subject")
    extra = {}
    for k, rname in refs.items():
        base_mae = per[per.model == rname].set_index("subject").mae_all
        extra[k] = {}
        for mname, gg in per.groupby("model", sort=False):
            dd = gg.set_index("subject").mae_all - base_mae
            extra[k][mname] = np.nan if (dd.abs() < 1e-9).all() else stats.wilcoxon(dd).pvalue
    pv = []
    for m, g in per.groupby("model", sort=False):
        g = g.set_index("subject")
        dif = (g.mae_all - ref.mae_all).dropna()
        dia = (g.mae_active - ref.mae_active).dropna()
        pv.append(dict(model=m,
                       p_all=np.nan if (dif == 0).all() else stats.wilcoxon(dif).pvalue,
                       p_active=np.nan if (dia == 0).all() else stats.wilcoxon(dia).pvalue,
                       wins_all=int((dif < 0).sum()), wins_active=int((dia < 0).sum())))
    summ = summ.merge(pd.DataFrame(pv), on="model")
    for k in refs:
        summ[f"p_vs_{k}"] = summ.model.map(extra[k])
    per.to_csv(OUT_TABLES / "v2_per_subject.csv", index=False)
    summ.to_csv(OUT_TABLES / "v2_model_summary.csv", index=False)
    print(summ.round(3).to_string())
    log = pd.read_csv(OUT_RESULTS / "v2_training_log.csv")
    print(log.groupby("model")[["val_bal_mae", "epochs", "train_s"]].mean().round(2))

    # ---------------------------------------------------------------- figures
    deep = ["LSTM", "TCN", "Transformer", "RandomForest", "XGBoost"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    s2 = summ.copy()
    s2["o"] = [0 if m in deep else 1 for m in s2.model]
    s2 = s2.sort_values(["o", "mae_all"])
    cols = [BLUE if m in deep else NEUTRAL for m in s2.model]
    for a, c, t in zip(axes, ["mae_all", "mae_active_pooled", "auroc_pooled"],
                       ["(a) MAE, all windows (s)", "(b) MAE, active windows, pooled (s)",
                        "(c) Pooled AUROC: still recovering?"]):
        hbar(a, s2.model.tolist(), s2[c].tolist(), cols, "{:.2f}" if "auroc" in c else "{:.0f}")
        a.set_title(t)
        a.margins(x=0.14)
    axes[2].axvline(0.5, color=INK2, lw=1, ls=":")
    save(fig, OUT_FIGURES / "v2_model_comparison.png")

    fig, axes = plt.subplots(3, 5, figsize=(15, 7.6), sharex=True)
    order = sorted(SUBJECTS, key=duration)
    for a, s in zip(axes.ravel(), order):
        g = ens[ens.subject == s]
        y = g[g.model == "LSTM"]
        a.plot(y.elapsed, y.y, color=INK2, lw=2, label="actual")
        for m, c, ls in (("RandomForest", ORANGE, "-"), ("LSTM", BLUE, "--")):
            q = g[g.model == m]
            a.plot(q.elapsed, q.pred, color=c, ls=ls, lw=1.4, label=m)
        a.set_title(f"{s}  (T = {duration(s)} s)")
    for a in axes[:, 0]:
        a.set_ylabel("s remaining")
    for a in axes[-1]:
        a.set_xlabel("s since stress end")
    axes[0, 0].legend(fontsize=8)
    save(fig, OUT_FIGURES / "v2_pred_vs_actual_all_subjects.png")

    # heat map of per-subject active MAE
    models = ["Elapsed-time mean", "HR rule + mean residual", "RandomForest", "XGBoost", "LSTM", "TCN", "Transformer"]
    M = per.pivot(index="model", columns="subject", values="mae_all").loc[models, order]
    from plot_style import SEQ
    fig, a = plt.subplots(figsize=(12, 3.8))
    im = a.imshow(M, cmap=SEQ, aspect="auto", vmax=400)
    a.grid(False)
    a.set_xticks(range(15), [f"{s}\n{duration(s)}s" for s in order], fontsize=8)
    a.set_yticks(range(len(models)), models)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]
            a.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 180 else "#0b0b0b")
    a.set_title("Per-subject MAE (s), all windows; subjects ordered by true recovery duration")
    fig.colorbar(im, ax=a, fraction=0.02, pad=0.01)
    save(fig, OUT_FIGURES / "v2_per_subject_heatmap.png")
