"""Audit of the Month-1/2 results: trivial baselines, target imbalance, the Week-8 lr bug.

Original Week 4-8 outputs are left untouched; everything here is written to new audit_* files.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from torch.utils.data import DataLoader

from config import OUT_FIGURES, OUT_RESULTS, OUT_TABLES, SUBJECTS
from plot_style import BLUE, INK2, ORANGE, hbar, plt, save
from torch_datasets import (WESADSequenceDataset, build_all_sequences, nested_loso_splits, predict,
                            train_with_early_stopping)


def one_fold(arch, lr, tr, va, te, seed=42):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    from week5_lstm import LSTMRegressor
    from week6_tcn import TCNRegressor
    from week7_transformer import TransformerRegressor
    data = build_all_sequences()

    def mk(sids, shuffle):
        return DataLoader(WESADSequenceDataset(data, sids), batch_size=256, shuffle=shuffle)

    m = {"LSTM": LSTMRegressor, "TCN": TCNRegressor, "Transformer": TransformerRegressor}[arch]()
    m, _, _ = train_with_early_stopping(m, mk(tr, True), mk([va], False), lr=lr, max_epochs=30, patience=4)
    return pd.DataFrame(dict(model=f"{arch} lr={lr:g}", subject=te, t_end=data[te][2], y=data[te][1],
                             pred=predict(m, mk([te], False))))


if __name__ == "__main__":
    w4 = pd.read_csv(OUT_RESULTS / "week4_predictions.csv")
    w5 = pd.read_csv(OUT_RESULTS / "week5_lstm_predictions.csv").rename(
        columns={"y_true": "y", "y_pred": "pred"})
    rerun_path = OUT_RESULTS / "audit_v1_reruns.csv"
    if rerun_path.exists():
        runs = pd.read_csv(rerun_path)
    else:
        cfgs = [("LSTM", 1e-3), ("LSTM", 5e-4), ("TCN", 1e-3), ("Transformer", 1e-3), ("Transformer", 5e-4)]
        jobs = [(a, lr, tr, va, te) for a, lr in cfgs for tr, va, te in nested_loso_splits(SUBJECTS)]
        runs = pd.concat(Parallel(n_jobs=12)(delayed(one_fold)(*j) for j in jobs))
        runs.to_csv(rerun_path, index=False)

    rows = []

    def add(name, y, p, src):
        a, e = y > 0, np.abs(y - p)
        rows.append(dict(model=name, source=src, n=len(y), zero_frac=float((~a).mean()),
                         mae_all=e.mean(), mae_active=e[a].mean(), mae_recovered=e[~a].mean(),
                         max_pred=p.max(), mean_pred_active=p[a].mean()))

    y5 = w5.y.to_numpy()
    add("Always predict 0", y5, np.zeros_like(y5), "trivial")
    mu = {s: y5[(w5.subject != s).to_numpy()].mean() for s in SUBJECTS}
    add("Always predict train mean", y5, w5.subject.map(mu).to_numpy(), "trivial")
    y4 = w4.y.to_numpy().astype(float)
    add("Always predict 0 (classical windows)", y4, np.zeros_like(y4), "trivial")
    for m in ("RandomForest", "XGBoost"):
        add(m, y4, w4[f"pred_{m}"].to_numpy(), "original")
    add("LSTM", y5, w5.pred.to_numpy(), "original")
    for m, g in runs.groupby("model", sort=False):
        add(m, g.y.to_numpy(), g.pred.to_numpy(), "audit rerun (lr applied)")
    out = pd.DataFrame(rows)
    out.to_csv(OUT_TABLES / "audit_v1_protocol.csv", index=False)
    print(out.round(2).to_string())

    cmp = pd.read_csv(OUT_TABLES / "week8_final_model_comparison.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1, 1.35]))
    fr = w5.groupby("subject").y.apply(lambda s: (s > 0).mean() * 100).reindex(SUBJECTS)
    ax[0].bar(SUBJECTS, fr, color=BLUE, width=0.65)
    ax[0].set_ylim(0, 100)
    ax[0].grid(axis="x", visible=False)
    ax[0].tick_params(axis="x", rotation=60)
    ax[0].set_ylabel("windows with y > 0 (%)")
    ax[0].set_title(f"(a) Only {(w5.y > 0).mean() * 100:.1f}% of windows are still recovering")
    lab = ["Always predict 0"] + cmp.model.tolist()
    val = [rows[0]["mae_all"]] + cmp.overall_mae_s.tolist()
    o = np.argsort(val)
    hbar(ax[1], [lab[i] for i in o], [val[i] for i in o],
         [ORANGE if lab[i].startswith("Always") else BLUE for i in o], "{:.1f}")
    ax[1].set_xlabel("overall LOSO MAE (s), original protocol")
    ax[1].set_title("(b) No model beats a constant zero prediction")
    save(fig, OUT_FIGURES / "audit_v1_trivial_baseline.png")

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.1), sharey=True)
    for a, s in zip(axes, ["S5", "S14", "S16", "S11"]):
        g = w5[w5.subject == s]
        x = g.t_end - g.t_end.iloc[0] + 30
        a.plot(x, g.y, color=INK2, label="actual")
        a.plot(x, g.pred, color=ORANGE, label="initial LSTM")
        a.set_title(f"{s}: max prediction {g.pred.max():.1f} s")
        a.set_xlabel("seconds since stress end")
        a.set_xlim(0, 1300)
    axes[0].set_ylabel("seconds remaining")
    axes[0].legend()
    save(fig, OUT_FIGURES / "audit_v1_lstm_collapse.png")
