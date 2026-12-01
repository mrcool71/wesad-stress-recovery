"""Corrected evaluation protocol ("v2") used for all Month-3 work.

Why it exists. The Month-1/2 protocol evaluates on every window from stress end to the END of
the recording. Recovery is usually complete within ~80 s, so ~90% of those windows have target 0
and the constant prediction "0 s" already scores 35.8 s MAE, better than every trained model
(see audit_month2.py). In addition, early stopping used a single validation subject whose targets
are often almost all zero, which selects a network that has barely left its initialisation.

What changes (ground truth, 60 s window, 5 s stride and LOSO are unchanged):
  * fixed evaluation horizon: windows ending 30..1200 s after stress end, identical for every
    subject and needing no knowledge of T_recovered (longest observed recovery: 1035 s);
  * the protocol `label` channel is NOT a model input: it is an experimenter annotation that a
    deployed wearable does not have, and it encodes elapsed protocol time;
  * z-scored inputs are clipped to +-10 (wrist EDA baselines are so flat that raw z reaches 289);
  * three inner-validation subjects, one from each recovery-duration tertile;
  * class-balanced sampling (active y>0 vs recovered y=0), Huber loss on y/300;
  * metrics are reported separately for ACTIVE (y>0) and RECOVERED (y=0) windows, plus AUROC for
    "still recovering", and always next to trivial baselines.
"""
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from config import DATA_PROCESSED, ROOT, SUBJECTS
from week2_recovery_ground_truth import compute_recovery

HORIZON, SEQ_LEN, STRIDE, CONTEXT = 1200, 60, 5, 30
Y_SCALE, Z_CLIP, ELAPSED_SCALE = 300.0, 10.0, 600.0
ALL_COLS = ["HR", "EDA", "RESP", "TEMP", "ACC", "LABEL", "ELAPSED"]
PHYS = ["HR", "EDA", "RESP", "TEMP", "ACC"]
SEEDS = (0, 1, 2)
OUT_MODELS_V2 = ROOT / "outputs" / "models" / "v2"
OUT_MODELS_V2.mkdir(parents=True, exist_ok=True)
N_JOBS = max(1, (os.cpu_count() or 4) - 4)


@lru_cache(maxsize=None)
def subject_meta(sid):
    return compute_recovery(sid)


def duration(sid):
    return int(subject_meta(sid)[0]["recovery_duration_s"])


@lru_cache(maxsize=1)
def load_sequences():
    """sid -> dict(X (n,60,7), y, elapsed)."""
    out = {}
    for sid in SUBJECTS:
        res, _ = subject_meta(sid)
        se, d = res["stress_end_s"], int(res["recovery_duration_s"])
        df = pd.read_csv(DATA_PROCESSED / f"{sid}_aligned_normalized.csv")
        z = df[["HR_z", "EDA_z", "RESP_z", "TEMP_z", "ACC_mag_z"]].to_numpy(np.float32)
        z = np.clip(z, -Z_CLIP, Z_CLIP)
        lab = df["label"].to_numpy(np.float32)[:, None]
        ela = ((np.arange(len(df)) - se) / ELAPSED_SCALE).astype(np.float32)[:, None]
        arr = np.hstack([z, lab, ela])
        Xs, es = [], []
        for t0 in range(se - CONTEXT, se + HORIZON - SEQ_LEN + 1, STRIDE):
            Xs.append(arr[t0:t0 + SEQ_LEN])
            es.append(t0 + SEQ_LEN - se)
        e = np.array(es)
        out[sid] = dict(X=np.stack(Xs), y=np.maximum(d - e, 0).astype(np.float32), elapsed=e)
    return out


FEATS = ["HR_mean_z", "HR_std", "HR_RMSSD", "HR_pNN50", "EDA_tonic_mean_z", "EDA_tonic_slope_z",
         "EDA_scr_count", "RESP_bpm_std", "ACC_mean_z"]


@lru_cache(maxsize=1)
def load_features():
    """Week-4 hand-crafted features on the v2 windows, baseline-normalised per subject."""
    rows = []
    for sid in SUBJECTS:
        res, ex = subject_meta(sid)
        se, d = res["stress_end_s"], int(res["recovery_duration_s"])
        hr, ton, rsp, acc = (ex[k] for k in
                             ("hr_1hz", "eda_tonic_1hz", "resp_rate_1hz", "wrist_acc_mag_1hz"))
        b = ex["label_1hz"] == 1
        rr_t, rr, scr = ex["r_peak_times_s"][1:], ex["rr_ms"], ex["scr_peak_times_s"]
        for t0 in range(se - CONTEXT, se + HORIZON - SEQ_LEN + 1, STRIDE):
            t1 = t0 + SEQ_LEN
            dd = np.diff(rr[(rr_t >= t0) & (rr_t < t1)])
            slope = np.polyfit(np.arange(SEQ_LEN), ton[t0:t1], 1)[0]
            rows.append(dict(
                subject=sid, elapsed=t1 - se, y=float(max(d - (t1 - se), 0)),
                HR_mean_z=(hr[t0:t1].mean() - res["baseline_hr_mean"]) / res["baseline_hr_std"],
                HR_std=hr[t0:t1].std(),
                HR_RMSSD=np.sqrt(np.mean(dd ** 2)) if len(dd) else np.nan,
                HR_pNN50=np.mean(np.abs(dd) > 50) * 100 if len(dd) else np.nan,
                EDA_tonic_mean_z=(ton[t0:t1].mean() - res["baseline_eda_tonic_mean"])
                / res["baseline_eda_tonic_std"],
                EDA_tonic_slope_z=slope / res["baseline_eda_tonic_std"],
                EDA_scr_count=int(((scr >= t0) & (scr < t1)).sum()),
                RESP_bpm_std=rsp[t0:t1].std(),
                ACC_mean_z=(acc[t0:t1].mean() - acc[b].mean()) / max(acc[b].std(), 1e-6)))
    df = pd.DataFrame(rows)
    df[FEATS] = df[FEATS].fillna(df[FEATS].median())
    return df


# ------------------------------------------------------------------ splits
def make_split(test_sid, exclude=(), subjects=SUBJECTS):
    """(train, val): val = one subject per recovery-duration tertile of the remaining pool."""
    pool = [s for s in subjects if s != test_sid and s not in exclude]
    ranked = sorted(pool, key=lambda s: (duration(s), s))
    k = SUBJECTS.index(test_sid) if test_sid in SUBJECTS else 0
    val = [str(part[k % len(part)]) for part in np.array_split(ranked, 3)]
    return [s for s in pool if s not in val], val


def sample_weights(y):
    """Equal total weight for active and recovered windows."""
    act = y > 0
    w = np.where(act, 0.5 / max(act.sum(), 1), 0.5 / max((~act).sum(), 1))
    return w * len(y)


# ------------------------------------------------------------------ deep models
def make_model(kind, n_features):
    from week5_lstm import LSTMRegressor
    from week6_tcn import TCNRegressor
    from week7_transformer import TransformerRegressor
    return {"LSTM": LSTMRegressor, "TCN": TCNRegressor,
            "Transformer": TransformerRegressor}[kind](n_features=n_features)


def col_idx(cols):
    return [ALL_COLS.index(c) for c in cols]


def stack(sids, cols):
    d = load_sequences()
    return (np.concatenate([d[s]["X"][:, :, col_idx(cols)] for s in sids]),
            np.concatenate([d[s]["y"] for s in sids]))


@torch.no_grad()
def predict_net(model, X, batch=1024):
    model.eval()
    out = [model(torch.from_numpy(np.ascontiguousarray(X[i:i + batch]))).squeeze(-1).numpy()
           for i in range(0, len(X), batch)]
    return np.clip(np.concatenate(out) * Y_SCALE, 0, None)


def balanced_mae(y, p):
    e, a = np.abs(y - p), y > 0
    return float(np.mean([e[m].mean() for m in (a, ~a) if m.any()]))


def train_net(kind, train_sids, val_sids, cols, seed, lr=1e-3, max_epochs=40, patience=8, batch=128):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, y = stack(train_sids, cols)
    Xv, yv = stack(val_sids, cols)
    model = make_model(kind, len(cols))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.HuberLoss(delta=1.0)
    p = sample_weights(y)
    p = p / p.sum()
    Xt, yt = torch.from_numpy(np.ascontiguousarray(X)), torch.from_numpy(y / np.float32(Y_SCALE))
    best, best_state, bad, t0 = np.inf, None, 0, time.time()
    for ep in range(max_epochs):
        model.train()
        order = rng.choice(len(y), size=len(y), p=p)
        for i in range(0, len(order), batch):
            b = order[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]).squeeze(-1), yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        v = balanced_mae(yv, predict_net(model, Xv))
        if v < best - 0.05:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, dict(val_bal_mae=best, epochs=ep + 1, train_s=time.time() - t0)


def load_net(kind, test_sid, seed, cols=PHYS):
    m = make_model(kind, len(cols))
    m.load_state_dict(torch.load(OUT_MODELS_V2 / f"{kind}_{test_sid}_s{seed}.pt", weights_only=True))
    return m.eval()


# ------------------------------------------------------------------ trivial baselines
def time_only(durs, e):
    """Baselines that only know the training subjects' durations and elapsed time."""
    durs = np.asarray(durs, float)
    cond = np.array([np.maximum(durs - x, 0).mean() for x in e])
    mrl = np.array([(durs[durs > x] - x).mean() if (durs > x).any() else 0.0 for x in e])
    return cond, mrl, np.maximum(np.median(durs) - e, 0)


def causal_detection(hr, mu, sd, se):
    """First second at which a 30-s in-band hold of the 30-s MA is *known* (no look-ahead)."""
    roll = pd.Series(hr).rolling(30, min_periods=1).mean().to_numpy()
    run = 0
    for i in range(se, len(roll)):
        run = run + 1 if abs(roll[i] - mu) <= sd else 0
        if run >= 30:
            return i - se + 1
    return None


def baselines(test_sid):
    d = load_sequences()[test_sid]
    e = d["elapsed"].astype(float)
    others = [s for s in SUBJECTS if s != test_sid]
    cond, mrl, med = time_only([duration(s) for s in others], e)
    ytr = np.concatenate([load_sequences()[s]["y"] for s in others])
    res, ex = subject_meta(test_sid)
    det = causal_detection(ex["hr_1hz"], res["baseline_hr_mean"], res["baseline_hr_std"],
                           res["stress_end_s"])
    rule = np.where(e >= (det if det is not None else 1e9), 0.0, mrl)
    return {"Always zero": np.zeros_like(e), "Train mean": np.full_like(e, ytr.mean()),
            "Median countdown": med, "Elapsed-time mean": cond, "HR rule + mean residual": rule}


# ------------------------------------------------------------------ metrics
def subject_metrics(y, p):
    a = y > 0
    e = np.abs(y - p)
    auc = np.nan
    if a.any() and (~a).any():
        auc = roc_auc_score(a, p) if np.ptp(p) > 0 else 0.5
    return dict(mae_all=e.mean(), mae_active=e[a].mean() if a.any() else np.nan,
                mae_recovered=e[~a].mean() if (~a).any() else np.nan, auroc=auc)


def evaluate(pred_df, by="model"):
    """pred_df columns: <by>, subject, y, pred. Returns (per-subject, macro summary)."""
    per = pd.DataFrame([{by: k[0], "subject": k[1],
                         **subject_metrics(g.y.to_numpy(), g.pred.to_numpy())}
                        for k, g in pred_df.groupby([by, "subject"], sort=False)])
    gp = per.groupby(by, sort=False)
    s = gp[["mae_all", "mae_active", "mae_recovered", "auroc"]].mean()
    s["mae_all_sd"], s["mae_active_sd"] = gp.mae_all.std(), gp.mae_active.std()
    s["balanced"] = (s.mae_active + s.mae_recovered) / 2
    pooled = {k: (roc_auc_score(g.y > 0, g.pred) if np.ptp(g.pred) > 0 else 0.5,
                  (g.y - g.pred).abs()[g.y > 0].mean())
              for k, g in pred_df.groupby(by, sort=False)}
    s["auroc_pooled"] = [pooled[k][0] for k in s.index]
    s["mae_active_pooled"] = [pooled[k][1] for k in s.index]
    return per, s.reset_index()
