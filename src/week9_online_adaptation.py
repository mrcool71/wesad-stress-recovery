"""Week 9 - Online learning via sliding-window fine-tuning with experience replay.

Experiment A (plan): for each subject `a`, a global LSTM is trained WITHOUT `a` and WITHOUT a
second held-out subject `b`. `a`'s windows are streamed (predictions recorded as they arrive);
once T_recovered is known the model is fine-tuned on `a`'s labelled windows plus a small replay
buffer of training windows, and the MAE change is measured on `b`. Learning rates 1e-5 (plan),
1e-4, 1e-3, with and without replay. `a` itself (resubstitution) and the replay pool (forgetting)
are reported too.

Experiment B (prequential): model trained on 7 subjects, the other 8 arrive one after another;
predict first, then adapt. Compared with the frozen model, 5 random arrival orders.
"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from scipy import stats

from config import OUT_FIGURES, OUT_RESULTS, OUT_TABLES, SUBJECTS
from plot_style import AQUA, BLUE, INK2, NEUTRAL, ORANGE, plt, save
from protocol_v2 import (N_JOBS, PHYS, SEEDS, Y_SCALE, balanced_mae, duration, make_split, predict_net,
                         sample_weights, stack, subject_metrics, train_net)

REPLAY_N, FT_EPOCHS, FT_BATCH = 128, 10, 32
LRS = (1e-5, 1e-4, 1e-3)


def fine_tune(model, X, y, Xr, yr, lr, seed, epochs=FT_EPOCHS):
    """Class-balanced passes over the new subject's windows, each batch topped up with replay."""
    torch.set_num_threads(1)
    m = copy.deepcopy(model)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    loss_fn = nn.HuberLoss(delta=1.0)
    p = sample_weights(y) / sample_weights(y).sum()
    Xt, yt = torch.from_numpy(np.ascontiguousarray(X)), torch.from_numpy(y / np.float32(Y_SCALE))
    if Xr is not None:
        Xrt, yrt = torch.from_numpy(np.ascontiguousarray(Xr)), torch.from_numpy(yr / np.float32(Y_SCALE))
    m.train()
    for _ in range(epochs):
        order = rng.choice(len(y), len(y), p=p)
        for i in range(0, len(order), FT_BATCH):
            b = order[i:i + FT_BATCH]
            xb, yb = Xt[b], yt[b]
            if Xr is not None:
                r = rng.choice(len(yr), FT_BATCH)
                xb, yb = torch.cat([xb, Xrt[r]]), torch.cat([yb, yrt[r]])
            opt.zero_grad()
            loss_fn(m(xb).squeeze(-1), yb).backward()
            opt.step()
    return m


def replay_buffer(train_sids, seed, n=REPLAY_N):
    X, y = stack(train_sids, PHYS)
    rng = np.random.default_rng(seed)
    p = sample_weights(y) / sample_weights(y).sum()
    k = rng.choice(len(y), n, replace=False, p=p)
    return X[k], y[k]


def exp_a(i, seed):
    a, b = SUBJECTS[i], SUBJECTS[(i + 1) % len(SUBJECTS)]
    tr, va = make_split(a, exclude=(b,))
    model, _ = train_net("LSTM", tr, va, PHYS, seed)
    Xa, ya = stack([a], PHYS)
    Xb, yb = stack([b], PHYS)
    Xt, yt = stack(tr, PHYS)
    Xr, yr = replay_buffer(tr, seed)

    def score(m):
        out = {}
        for nm, X, y in (("adapt", Xa, ya), ("heldout", Xb, yb), ("train", Xt, yt)):
            p = predict_net(m, X)
            out.update({f"{nm}_{k}": v for k, v in subject_metrics(y, p).items()})
            out[f"{nm}_bal"] = balanced_mae(y, p)
        return out

    rows = [dict(adapt=a, heldout=b, seed=seed, lr=0.0, replay="frozen", **score(model))]
    for lr in LRS:
        for rep in (True, False):
            m = fine_tune(model, Xa, ya, Xr if rep else None, yr if rep else None, lr, seed)
            rows.append(dict(adapt=a, heldout=b, seed=seed, lr=lr, replay="replay" if rep else "no replay", **score(m)))
    return rows


def exp_b(order_seed, lr, replay):
    rng = np.random.default_rng(1000 + order_seed)
    perm = list(rng.permutation(SUBJECTS))
    base, stream = [str(s) for s in perm[:7]], [str(s) for s in perm[7:]]
    ranked = sorted(base, key=duration)
    va = [ranked[0], ranked[3], ranked[-1]]
    tr = [s for s in base if s not in va]
    model, _ = train_net("LSTM", tr, va, PHYS, order_seed)
    frozen = copy.deepcopy(model)
    seen, rows = list(tr), []
    for k, s in enumerate(stream):
        X, y = stack([s], PHYS)
        for nm, m in (("frozen", frozen), ("adaptive", model)):
            p = predict_net(m, X)
            rows.append(dict(order=order_seed, lr=lr, replay=replay, step=k + 1, subject=s, model=nm,
                             bal=balanced_mae(y, p), **subject_metrics(y, p)))
        Xr, yr = replay_buffer(seen, order_seed) if replay else (None, None)
        model = fine_tune(model, X, y, Xr, yr, lr, order_seed)
        seen.append(s)
    return rows


if __name__ == "__main__":
    pa, pb = OUT_RESULTS / "week9_expA.csv", OUT_RESULTS / "week9_expB.csv"
    if not pa.exists() or "--force" in sys.argv:
        r = Parallel(n_jobs=N_JOBS, verbose=2)(delayed(exp_a)(i, s) for i in range(15) for s in SEEDS)
        pd.DataFrame(sum(r, [])).to_csv(pa, index=False)
    if not pb.exists() or "--force" in sys.argv:
        r = Parallel(n_jobs=N_JOBS, verbose=2)(delayed(exp_b)(o, lr, True) for o in range(5) for lr in LRS)
        pd.DataFrame(sum(r, [])).to_csv(pb, index=False)
    A, B = pd.read_csv(pa), pd.read_csv(pb)

    key = ["adapt", "heldout", "lr", "replay"]
    m = A.groupby(key)[[c for c in A if c not in key + ["seed"]]].mean().reset_index()
    fz = m[m.replay == "frozen"].set_index("adapt")
    rows = []
    for (lr, rep), g in m[m.replay != "frozen"].groupby(["lr", "replay"]):
        g = g.set_index("adapt")
        dh = g.heldout_mae_all - fz.heldout_mae_all
        row = dict(lr=lr, replay=rep)
        for nm in ("adapt", "heldout", "train"):
            row[f"{nm}_mae_before"], row[f"{nm}_mae_after"] = fz[f"{nm}_mae_all"].mean(), g[f"{nm}_mae_all"].mean()
            row[f"{nm}_bal_before"], row[f"{nm}_bal_after"] = fz[f"{nm}_bal"].mean(), g[f"{nm}_bal"].mean()
        row["heldout_delta"], row["heldout_improved"] = dh.mean(), int((dh < 0).sum())
        row["heldout_p_wilcoxon"] = stats.wilcoxon(dh).pvalue
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(OUT_TABLES / "week9_adaptation_summary.csv", index=False)
    print(T.round(3).to_string())

    q = B.groupby(["lr", "order", "model"])[["mae_all", "bal"]].mean().groupby(["lr", "model"]).agg(["mean", "std"])
    q.columns = ["_".join(c) for c in q.columns]
    q.reset_index().to_csv(OUT_TABLES / "week9_prequential_summary.csv", index=False)
    print(q.round(2))

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    xs = np.arange(3)
    for off, rep, c in ((-0.2, "replay", BLUE), (0.2, "no replay", ORANGE)):
        g = T[T.replay == rep]
        ax[0].bar(xs + off, g.heldout_mae_after - g.heldout_mae_before, 0.36, color=c, label=rep)
        ax[1].bar(xs + off, g.train_mae_after - g.train_mae_before, 0.36, color=c, label=rep)
    for a, t in zip(ax[:2], ["(a) Second held-out subject", "(b) Forgetting on training subjects"]):
        a.axhline(0, color=INK2, lw=1)
        a.set_xticks(xs, ["1e-5", "1e-4", "1e-3"])
        a.set_xlabel("fine-tuning learning rate")
        a.set_title(t)
        a.set_ylabel("change in MAE (s); negative = better")
        a.legend()
        a.grid(axis="x", visible=False)
    for lr, c in zip(LRS, (NEUTRAL, BLUE, ORANGE)):
        g = B[(B.lr == lr) & (B.model == "adaptive")].groupby("step").bal.mean()
        ax[2].plot(g.index, g, color=c, marker="o", ms=4, label=f"adaptive, lr {lr:g}")
    g = B[(B.lr == LRS[0]) & (B.model == "frozen")].groupby("step").bal.mean()
    ax[2].plot(g.index, g, color=INK2, ls="--", label="frozen")
    ax[2].set_title("(c) Prequential stream (5 orders)")
    ax[2].set_xlabel("arrival position of new subject")
    ax[2].set_ylabel("balanced MAE before adapting (s)")
    ax[2].legend()
    save(fig, OUT_FIGURES / "week9_online_adaptation.png")
