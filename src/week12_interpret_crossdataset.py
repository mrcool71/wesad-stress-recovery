"""Week 12 - SHAP, attention diagnosis and cross-dataset test on PhysioNet DriveDB.

All explanations are computed on HELD-OUT subjects with the corresponding LOSO model.
DriveDB (Healey & Picard 2005): 15-min rest -> ~50 min city/highway driving -> 15-min rest, so the
end of driving plays the role of "stress end" and the final rest the role of recovery. Recovery is
labelled with exactly the WESAD rule, using the first rest as the baseline. Nothing is re-fitted
on DriveDB. Only HR, EDA and RESP exist in both datasets, so dedicated 3-signal models are used.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from config import DATA_PROCESSED, OUT_FIGURES, OUT_RESULTS, OUT_TABLES, ROOT, SUBJECTS
from month3_v2_models import make_rf
from plot_style import AQUA, BLUE, DIV, INK2, NEUTRAL, ORANGE, SEQ, hbar, plt, save
from protocol_v2 import (FEATS, N_JOBS, PHYS, SEEDS, SEQ_LEN, STRIDE, Y_SCALE, Z_CLIP, baselines, causal_detection, duration,
                         evaluate, load_features, load_net, load_sequences, make_split, predict_net,
                         sample_weights, stack, time_only, train_net)

DRIVE_DIR = ROOT / "data" / "external" / "drivedb"
DRIVES = ["drive04", "drive05", "drive06", "drive07", "drive08", "drive10", "drive11", "drive12", "drive15"]
COLS3 = ["HR", "EDA", "RESP"]
FEATS3 = [f for f in FEATS if f != "ACC_mean_z"]


# ================================================================== SHAP
def shap_tree(test):
    import shap
    tr, _ = make_split(test)
    df = load_features()
    d, g = df[df.subject.isin(tr)], df[df.subject == test]
    m = make_rf(0).fit(d[FEATS], d.y, sample_weight=sample_weights(d.y.to_numpy()))
    sv = shap.TreeExplainer(m).shap_values(g[FEATS], check_additivity=False)
    o = pd.DataFrame(sv, columns=[f"shap_{c}" for c in FEATS])
    return pd.concat([g.reset_index(drop=True), o], axis=1)


def shap_lstm(test, seed=0):
    import shap
    torch.set_num_threads(1)
    torch.manual_seed(0)
    tr, _ = make_split(test)
    m = load_net("LSTM", test, seed)
    Xb, yb = stack(tr, PHYS)
    rng = np.random.default_rng(0)
    p = sample_weights(yb) / sample_weights(yb).sum()
    bg = torch.from_numpy(np.ascontiguousarray(Xb[rng.choice(len(yb), 200, replace=False, p=p)]))
    X, y = stack([test], PHYS)
    k = np.unique(np.linspace(0, len(y) - 1, 80).astype(int))
    ex = shap.GradientExplainer(m, bg)
    sv = ex.shap_values(torch.from_numpy(np.ascontiguousarray(X[k])), nsamples=200)
    sv = np.asarray(sv).reshape(len(k), SEQ_LEN, len(PHYS)) * Y_SCALE
    return test, k, y[k], X[k], sv


# ================================================================== attention
def attention(test, seed=0):
    torch.set_num_threads(1)
    m = load_net("Transformer", test, seed)
    X, y = stack([test], PHYS)
    with torch.no_grad():
        m(torch.from_numpy(np.ascontiguousarray(X)), return_attn=True)
    out = []
    for layer, A in enumerate(m.last_attn_weights):
        rec = A.numpy().mean(axis=1)                         # attention received by each key step
        ent = -(rec * np.log(rec)).sum(1) / np.log(SEQ_LEN)  # 1 = perfectly uniform
        out.append((layer, rec, ent))
    return test, y, out


# ================================================================== DriveDB
def load_drive(rec):
    cache = DATA_PROCESSED / f"drivedb_{rec}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    import wfdb
    from scipy.signal import find_peaks
    from signal_processing import ecg_hr_series, eda_scr_peak_times, eda_tonic_phasic, resp_rate_series
    r = wfdb.rdrecord(str(DRIVE_DIR / rec), smooth_frames=False)
    name = [n.lower() for n in r.sig_name]
    get = lambda n: np.nan_to_num(r.e_p_signal[name.index(n)].astype(float))
    fs = lambda n: r.fs * r.samps_per_frame[name.index(n)]
    mk = get("marker")
    x = mk - pd.Series(mk).rolling(1001, center=True, min_periods=1).median().to_numpy()
    pk = find_peaks(x, height=3, distance=int(60 * fs("marker")))[0] / fs("marker")
    n = int(len(get("ecg")) / fs("ecg"))

    def to_1hz(sig, f):
        idx = np.minimum((np.arange(len(sig)) / f).astype(int), n)
        s = np.bincount(idx, sig, n + 1)[:n]
        return s / np.maximum(np.bincount(idx, minlength=n + 1)[:n], 1)

    hr, peaks, rr = ecg_hr_series(get("ecg"), int(round(fs("ecg"))))
    g, fg = get("hand gsr"), fs("hand gsr")
    t20 = np.arange(0, n, 1 / 20)
    g20 = np.interp(t20, np.arange(len(g)) / fg, g)
    ton, pha = eda_tonic_phasic(g20, 20, 20)
    rsp, fr = get("resp"), fs("resp")
    out = dict(markers=pk, hr=to_1hz(hr, fs("ecg")), eda=to_1hz(g, fg), tonic=to_1hz(ton, 20),
               resp=to_1hz(resp_rate_series(rsp, int(round(fr))), fr),
               r_peak_times_s=peaks / fs("ecg"), rr_ms=rr, scr=eda_scr_peak_times(pha, 20))
    np.savez_compressed(cache, **out)
    return out


def build_drive(rec):
    from week2_recovery_ground_truth import find_first_sustained_run
    d = load_drive(rec)
    pk = d["markers"]
    rest, se, end = slice(int(pk[0]), int(pk[1])), int(pk[-2]), int(pk[-1])
    mu, sd = d["hr"][rest].mean(), d["hr"][rest].std()
    sd = max(sd, 0.05 * mu)
    roll = pd.Series(d["hr"]).rolling(30, min_periods=1).mean().to_numpy()
    inb = np.abs(roll - mu) <= sd
    tr = find_first_sustained_run(inb[:end], se, 30)
    censored = tr is None
    dur = (end if censored else tr) - se
    H = end - se

    def z(x):
        return np.clip((x - x[rest].mean()) / max(x[rest].std(), 1e-6), -Z_CLIP, Z_CLIP)

    Z = np.stack([z(d["hr"]), z(d["eda"]), z(d["resp"])], 1).astype(np.float32)
    tmu, tsd = d["tonic"][rest].mean(), max(d["tonic"][rest].std(), 0.05 * abs(d["tonic"][rest].mean()))
    rrt = d["r_peak_times_s"][1:]
    Xs, es, fr = [], [], []
    for t0 in range(se - 30, se + H - SEQ_LEN + 1, STRIDE):
        t1 = t0 + SEQ_LEN
        Xs.append(Z[t0:t1])
        es.append(t1 - se)
        dd = np.diff(d["rr_ms"][(rrt >= t0) & (rrt < t1)])
        fr.append(dict(HR_mean_z=(d["hr"][t0:t1].mean() - mu) / sd, HR_std=d["hr"][t0:t1].std(),
                       HR_RMSSD=np.sqrt(np.mean(dd ** 2)), HR_pNN50=np.mean(np.abs(dd) > 50) * 100,
                       EDA_tonic_mean_z=(d["tonic"][t0:t1].mean() - tmu) / tsd,
                       EDA_tonic_slope_z=np.polyfit(np.arange(SEQ_LEN), d["tonic"][t0:t1], 1)[0] / tsd,
                       EDA_scr_count=int(((d["scr"] >= t0) & (d["scr"] < t1)).sum()),
                       RESP_bpm_std=d["resp"][t0:t1].std()))
    e = np.array(es)
    drv = slice(int(pk[1]), se)
    info = dict(record=rec, rest_hr=mu, rest_hr_sd=sd, drive_min=(se - pk[1]) / 60, horizon_s=H, recovery_s=dur,
                censored=censored, mean_drive_hr_z=float(((d["hr"][drv] - mu) / sd).mean()))
    return dict(X=np.stack(Xs), y=np.maximum(dur - e, 0).astype(np.float32), elapsed=e, feat=pd.DataFrame(fr),
                info=info, det=causal_detection(d["hr"], mu, sd, se))


def lstm3_full(seed):
    ranked = sorted(SUBJECTS, key=lambda s: (duration(s), s))
    va = [ranked[2 + seed], ranked[6 + seed], ranked[11 + seed]]
    m, _ = train_net("LSTM", [s for s in SUBJECTS if s not in va], va, COLS3, seed)
    return {k: v.numpy() for k, v in m.state_dict().items()}


def lstm3_loso(test, seed):
    tr, va = make_split(test)
    m, _ = train_net("LSTM", tr, va, COLS3, seed)
    X, y = stack([test], COLS3)
    return pd.DataFrame(dict(model="LSTM (HR+EDA+RESP)", subject=test, seed=seed,
                             elapsed=load_sequences()[test]["elapsed"], y=y, pred=predict_net(m, X)))


if __name__ == "__main__":
    # ---------------------------------------------------------------- SHAP: XGBoost
    S = pd.concat(Parallel(n_jobs=N_JOBS)(delayed(shap_tree)(s) for s in SUBJECTS))
    S.to_csv(OUT_RESULTS / "week12_shap_rf.csv", index=False)
    imp = pd.DataFrame(dict(feature=FEATS, mean_abs_shap=[S[f"shap_{f}"].abs().mean() for f in FEATS],
                            mean_abs_active=[S.loc[S.y > 0, f"shap_{f}"].abs().mean() for f in FEATS],
                            spearman_value_vs_shap=[S[f].corr(S[f"shap_{f}"], method="spearman") for f in FEATS]))
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(OUT_TABLES / "week12_shap_rf_importance.csv", index=False)
    print(imp.round(2).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.4, 1]))
    rng = np.random.default_rng(0)
    for i, f in enumerate(imp.feature[::-1]):
        v = S[f].rank(pct=True)
        sc = ax[0].scatter(S[f"shap_{f}"], i + rng.uniform(-.3, .3, len(S)), c=v, cmap=DIV, s=3, alpha=.6, rasterized=True)
    ax[0].set_yticks(range(len(FEATS)), imp.feature[::-1])
    ax[0].axvline(0, color=INK2, lw=1)
    ax[0].set_xlabel("SHAP value (s added to predicted remaining time)")
    ax[0].set_title("(a) Random Forest SHAP on held-out subjects")
    cb = fig.colorbar(sc, ax=ax[0], fraction=.03, pad=.01, ticks=[0.02, 0.98])
    cb.ax.set_yticklabels(["low", "high"])
    cb.set_label("feature value (rank)")
    ax[1].scatter(S.HR_mean_z, S.shap_HR_mean_z, s=4, c=BLUE, alpha=.4, rasterized=True)
    ax[1].axvspan(-1, 1, color=NEUTRAL, alpha=.2)
    ax[1].set_xlabel("HR_mean_z (baseline s.d.; grey = recovery band)")
    ax[1].set_ylabel("SHAP value (s)")
    ax[1].set_title("(b) Dependence on mean HR")
    save(fig, OUT_FIGURES / "week12_shap_rf.png")

    # ---------------------------------------------------------------- SHAP: LSTM
    res = Parallel(n_jobs=N_JOBS)(delayed(shap_lstm)(s) for s in SUBJECTS)
    sv = np.concatenate([r[4] for r in res])
    yy = np.concatenate([r[2] for r in res])
    chan = pd.DataFrame(dict(signal=PHYS, mean_abs_shap=np.abs(sv.sum(1)).mean(0),
                             mean_abs_active=np.abs(sv.sum(1))[yy > 0].mean(0)))
    chan.to_csv(OUT_TABLES / "week12_shap_lstm_channels.csv", index=False)
    prof = np.abs(sv).mean(0).T
    np.savez_compressed(OUT_RESULTS / "week12_shap_lstm.npz", shap=sv, y=yy)
    print(chan.round(2), "\nshare of LSTM |SHAP| in last 20 s:", prof[:, 40:].sum() / prof.sum())
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.4), gridspec_kw=dict(width_ratios=[1, 1.6]))
    o = np.argsort(-chan.mean_abs_shap)
    hbar(ax[0], [PHYS[i] for i in o], chan.mean_abs_shap.to_numpy()[o].tolist(), fmt="{:.1f}")
    ax[0].set_title("(a) Mean |SHAP| per signal (s)")
    im = ax[1].imshow(prof, aspect="auto", cmap=SEQ, extent=[-60, 0, 4.5, -.5])
    ax[1].grid(False)
    ax[1].set_yticks(range(5), PHYS)
    ax[1].set_xlabel("seconds before window end")
    ax[1].set_title("(b) Mean |SHAP| over the 60-s window (s)")
    fig.colorbar(im, ax=ax[1], fraction=.03, pad=.01)
    save(fig, OUT_FIGURES / "week12_shap_lstm.png")

    # ---------------------------------------------------------------- attention
    at = Parallel(n_jobs=N_JOBS)(delayed(attention)(s) for s in SUBJECTS)
    ent = [dict(subject=s, layer=l + 1, entropy_ratio=e.mean(), min_weight=r.min(), max_weight=r.max(),
                recent20_share=r[:, 40:].sum(1).mean()) for s, y, o in at for l, r, e in o]
    ent = pd.DataFrame(ent)
    ent.to_csv(OUT_TABLES / "week12_attention_summary.csv", index=False)
    print(ent.groupby("layer").mean(numeric_only=True).round(4))
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for l in (0, 1):
        for phase, c in (("still recovering", ORANGE), ("recovered", BLUE)):
            R = np.concatenate([o[l][1][(y > 0) if phase == "still recovering" else (y == 0)] for s, y, o in at])
            mu, lo, hi = R.mean(0), *np.percentile(R, [10, 90], axis=0)
            ax[l].plot(np.arange(-60, 0), mu, color=c, label=phase)
            ax[l].fill_between(np.arange(-60, 0), lo, hi, color=c, alpha=.15, lw=0)
        ax[l].axhline(1 / 60, color=INK2, ls=":", lw=1)
        ax[l].set_title(f"Layer {l + 1} (dotted = uniform 1/60)")
        ax[l].set_xlabel("seconds before window end")
    ax[0].set_ylabel("attention received")
    ax[0].legend()
    save(fig, OUT_FIGURES / "week12_attention_profile.png")

    # ---------------------------------------------------------------- DriveDB
    D = dict(zip(DRIVES, Parallel(n_jobs=min(N_JOBS, 5))(delayed(build_drive)(r) for r in DRIVES)))
    info = pd.DataFrame([v["info"] for v in D.values()])
    info.to_csv(OUT_TABLES / "week12_drivedb_records.csv", index=False)
    print(info.round(2).to_string())
    states = Parallel(n_jobs=3)(delayed(lstm3_full)(s) for s in SEEDS)
    from protocol_v2 import make_model
    nets = []
    for st in states:
        m = make_model("LSTM", 3)
        m.load_state_dict({k: torch.from_numpy(v) for k, v in st.items()})
        nets.append(m.eval())
    df = load_features()
    trees = [make_rf(s).fit(df[FEATS3], df.y, sample_weight=sample_weights(df.y.to_numpy())) for s in SEEDS]
    durs = [duration(s) for s in SUBJECTS]
    ytr = np.concatenate([load_sequences()[s]["y"] for s in SUBJECTS])
    rows = []
    for r, v in D.items():
        e = v["elapsed"].astype(float)
        cond, mrl, med = time_only(durs, e)
        P = {"LSTM (HR+EDA+RESP)": np.mean([predict_net(m, v["X"]) for m in nets], 0),
             "RandomForest (no ACC)": np.mean([np.clip(t.predict(v["feat"][FEATS3]), 0, None) for t in trees], 0),
             "Always zero": np.zeros_like(e), "Median countdown": med, "Elapsed-time mean": cond,
             "HR rule + mean residual": np.where(e >= (v["det"] or 1e9), 0, mrl)}
        for k, p in P.items():
            rows.append(pd.DataFrame(dict(model=k, subject=r, elapsed=e, y=v["y"], pred=p)))
    X = pd.concat(rows)
    X.to_csv(OUT_RESULTS / "week12_drivedb_predictions.csv", index=False)
    unc = info[~info.censored].record
    per, s = evaluate(X[X.subject.isin(unc)])
    s["dataset"] = "DriveDB"
    per.to_csv(OUT_TABLES / "week12_drivedb_per_record.csv", index=False)
    # in-domain reference with the same 3-signal inputs and the same horizon
    L = pd.concat(Parallel(n_jobs=N_JOBS)(delayed(lstm3_loso)(x, sd) for x in SUBJECTS for sd in SEEDS))
    L = L.groupby(["model", "subject", "elapsed"])[["y", "pred"]].mean().reset_index()
    xs = []
    for x in SUBJECTS:
        tr, _ = make_split(x)
        d, g = df[df.subject.isin(tr)], df[df.subject == x]
        p = np.mean([np.clip(make_rf(sd).fit(d[FEATS3], d.y, sample_weight=sample_weights(d.y.to_numpy()))
                             .predict(g[FEATS3]), 0, None) for sd in SEEDS], 0)
        xs.append(pd.DataFrame(dict(model="RandomForest (no ACC)", subject=x, elapsed=g.elapsed, y=g.y, pred=p)))
    base = pd.read_csv(OUT_RESULTS / "v2_baseline_predictions.csv")
    W = pd.concat([L, *xs, base[base.model != "Train mean"]])
    W = W[W.elapsed <= 870]
    _, sw = evaluate(W)
    sw["dataset"] = "WESAD (LOSO)"
    T = pd.concat([sw, s])
    T.to_csv(OUT_TABLES / "week12_crossdataset_summary.csv", index=False)
    print(T[["dataset", "model", "mae_all", "mae_active", "mae_recovered", "auroc", "auroc_pooled"]].round(3).to_string())

    order = ["LSTM (HR+EDA+RESP)", "RandomForest (no ACC)", "HR rule + mean residual", "Elapsed-time mean", "Median countdown", "Always zero"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), sharey=True)
    for a, c, t in zip(axes, ["mae_all", "mae_active_pooled", "auroc_pooled"], ["(a) MAE, all windows (s)", "(b) MAE, active, pooled (s)", "(c) Pooled AUROC"]):
        yv = np.arange(len(order))[::-1]
        for off, ds, col in ((.19, "WESAD (LOSO)", BLUE), (-.19, "DriveDB", ORANGE)):
            v = T[T.dataset == ds].set_index("model").loc[order, c]
            a.barh(yv + off, v, .34, color=col, label=ds)
            for yy_, vv in zip(yv + off, v):
                a.text(vv, yy_, f" {vv:.2f}" if "auroc" in c else f" {vv:.0f}", va="center", fontsize=8)
        a.set_yticks(yv, order)
        a.grid(axis="y", visible=False)
        a.set_title(t)
        a.margins(x=.14)
    axes[0].legend(loc="lower right")
    save(fig, OUT_FIGURES / "week12_crossdataset.png")

    fig, axes = plt.subplots(3, 3, figsize=(13, 7), sharex=True)
    for a, r in zip(axes.ravel(), DRIVES):
        g = X[X.subject == r]
        q = g[g.model == "LSTM (HR+EDA+RESP)"]
        a.plot(q.elapsed, q.y, color=INK2, lw=2, label="actual")
        a.plot(q.elapsed, q.pred, color=BLUE, lw=1.4, label="LSTM trained on WESAD")
        q = g[g.model == "RandomForest (no ACC)"]
        a.plot(q.elapsed, q.pred, color=ORANGE, lw=1.4, ls="--", label="RF trained on WESAD")
        i = info.set_index("record").loc[r]
        a.set_title(f"{r}  (T = {i.recovery_s} s{', censored' if i.censored else ''})")
    for a in axes[-1]:
        a.set_xlabel("s since end of driving")
    for a in axes[:, 0]:
        a.set_ylabel("s remaining")
    axes[0, 0].legend(fontsize=7)
    save(fig, OUT_FIGURES / "week12_drivedb_trajectories.png")
