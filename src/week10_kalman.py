"""Week 10 - Two-state Kalman filter on top of the neural predictions.

State x = [progress, rate]; progress runs 0 -> 1. The network's predicted remaining time r_hat is
mapped to an observed progress p = e / (e + r_hat), where e is the (known) time since stress end;
the filtered progress is mapped back with r = e (1 - p) / p. Constant-rate dynamics, dt = 5 s.
The process-noise scale q, the observation-noise variance and the initial rate come only from the
inner-validation subjects of each LOSO fold.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy import stats

from config import OUT_FIGURES, OUT_RESULTS, OUT_TABLES, SUBJECTS
from plot_style import BLUE, INK2, ORANGE, plt, save
from protocol_v2 import STRIDE, balanced_mae, causal_detection, duration, evaluate, subject_meta

Q_GRID = np.logspace(-12, -4, 9)
R_GRID = (1e-3, 1e-2, 1e-1, 1.0)
EPS = 1e-3


def to_progress(e, r):
    return np.clip(e / (e + np.maximum(r, 0)), EPS, 1.0)


def to_remaining(e, p):
    return e * (1 - p) / np.maximum(p, EPS)


def kalman(e, r_hat, q, R, rate0, dt=STRIDE):
    z = to_progress(e, r_hat)
    F = np.array([[1, dt], [0, 1.0]])
    Q = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    x, P = np.array([z[0], rate0]), np.diag([R, 1e-5])
    out = np.empty_like(z)
    for k, zk in enumerate(z):
        if k:
            x, P = F @ x, F @ P @ F.T + Q
        K = P[:, 0] / (P[0, 0] + R)
        x = x + K * (zk - x[0])
        P = P - np.outer(K, P[0])
        x[0] = np.clip(x[0], EPS, 1.0)
        out[k] = x[0]
    return to_remaining(e, out), out


def latch(sid, e, r):
    """Output 0 once the HR rule has fired (causal): recovery is absorbing in the target."""
    res, ex = subject_meta(sid)
    det = causal_detection(ex["hr_1hz"], res["baseline_hr_mean"], res["baseline_hr_std"], res["stress_end_s"])
    return np.where(e >= (det if det is not None else 1e9), 0.0, r)


def moving_average(r, k=6):
    return pd.Series(r).rolling(k, min_periods=1).mean().to_numpy()


if __name__ == "__main__":
    pr = pd.read_csv(OUT_RESULTS / "v2_predictions.csv")
    pr = pr.groupby(["model", "fold", "role", "subject", "elapsed"], sort=False)[["y", "pred"]].mean().reset_index()
    rows, chosen = [], []
    for model in ("RandomForest", "LSTM", "Transformer", "TCN"):
        for s in SUBJECTS:
            f = pr[(pr.model == model) & (pr.fold == s)]
            val, te = f[f.role == "val"], f[f.role == "test"].sort_values("elapsed")
            vds = [duration(v) for v in val.subject.unique()]
            rate0 = 1 / max(np.median(vds), 60)
            best = (np.inf, None, None)
            for q in Q_GRID:
                for R in R_GRID:
                    sc = np.mean([balanced_mae(g.y.to_numpy(), kalman(g.elapsed.to_numpy(float), g.pred.to_numpy(), q, R, rate0)[0])
                                  for _, g in val.sort_values("elapsed").groupby("subject")])
                    if sc < best[0]:
                        best = (sc, q, R)
            chosen.append(dict(model=model, fold=s, q=best[1], R=best[2], val_bal=best[0]))
            e, r = te.elapsed.to_numpy(float), te.pred.to_numpy()
            kf, prog = kalman(e, r, best[1], best[2], rate0)
            for nm, p in (("raw", r), ("Kalman", kf), ("30-s moving average", moving_average(r)),
                          ("prior countdown only", np.maximum(1 / rate0 - e, 0)),
                          ("raw + HR latch", latch(s, e, r)), ("Kalman + HR latch", latch(s, e, kf))):
                rows.append(pd.DataFrame(dict(base=model, variant=nm, subject=s, elapsed=e, y=te.y.to_numpy(), pred=p,
                                              progress=to_progress(e, p))))
    D = pd.concat(rows)
    D.to_csv(OUT_RESULTS / "week10_kalman_trajectories.csv", index=False)
    pd.DataFrame(chosen).to_csv(OUT_TABLES / "week10_kalman_parameters.csv", index=False)
    D["model"] = D.base + " | " + D.variant
    per, summ = evaluate(D)
    jit = D.groupby(["model", "subject"]).pred.apply(lambda x: np.abs(np.diff(x)).mean()).groupby("model").mean()
    inc = D.groupby(["model", "subject"]).pred.apply(lambda x: (np.diff(x) > 1).mean() * 100).groupby("model").mean()
    summ["jitter_s_per_step"], summ["pct_increasing"] = summ.model.map(jit), summ.model.map(inc)
    for m in ("RandomForest", "LSTM", "Transformer", "TCN"):
        a = per[per.model == f"{m} | raw"].set_index("subject").mae_all
        for v in ("Kalman", "30-s moving average", "prior countdown only", "raw + HR latch", "Kalman + HR latch"):
            b = per[per.model == f"{m} | {v}"].set_index("subject").mae_all
            summ.loc[summ.model == f"{m} | {v}", "p_vs_raw"] = stats.wilcoxon(b - a).pvalue
    summ.to_csv(OUT_TABLES / "week10_kalman_summary.csv", index=False)
    print(summ[["model", "mae_all", "mae_active", "mae_recovered", "auroc", "jitter_s_per_step", "pct_increasing", "p_vs_raw"]].round(3).to_string())
    print(pd.DataFrame(chosen).groupby("model")[["q", "R"]].median())

    fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharex=True)
    for j, s in enumerate(["S6", "S10", "S14", "S11"]):
        for i, c in enumerate(("pred", "progress")):
            a = axes[i, j]
            g = D[(D.base == "RandomForest") & (D.subject == s)]
            raw, kf = g[g.variant == "raw"], g[g.variant == "Kalman"]
            truth = raw.y if i == 0 else np.minimum(raw.elapsed / max(duration(s), 1), 1)
            a.plot(raw.elapsed, truth, color=INK2, lw=2, label="actual")
            a.plot(raw.elapsed, raw[c], color=ORANGE, lw=1, label="raw Random Forest")
            a.plot(kf.elapsed, kf[c], color=BLUE, lw=2, label="Kalman")
            if i == 0:
                a.set_title(f"{s} (T = {duration(s)} s)")
        axes[1, j].set_xlabel("s since stress end")
    axes[0, 0].set_ylabel("seconds remaining")
    axes[1, 0].set_ylabel("recovery progress (0-1)")
    axes[0, 0].legend(fontsize=8)
    save(fig, OUT_FIGURES / "week10_kalman_trajectories.png")
