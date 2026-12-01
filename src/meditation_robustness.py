"""Robustness of the meditation-before-stress comparison, plus the decay-shaped ITSA that the
Month-2 write-up named as the natural next step.

1. effect size (Cliff's delta) with bootstrap CI, exact permutation tests on mean and median;
2. leave-one-subject-out sensitivity of the p-value;
3. confounds: what differs between the two protocol orders besides meditation;
4. ANCOVA on log(1 + duration) adjusting for stress reactivity;
5. power: how large an effect n = 8 vs 7 could detect;
6. ITSA with an exponential-approach exposure 1 - exp(-(t - t0)/tau) vs the step/linear form.
"""
import itertools
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from config import OUT_FIGURES, OUT_RESULTS, OUT_TABLES
from extract_signals import extract_and_cache
from itsa_meditation import SIGNALS, build_series
from meditation_groups import run_length_segments
from plot_style import BLUE, INK2, NEUTRAL, ORANGE, plt, save
from week2_recovery_ground_truth import compute_recovery

RNG = np.random.default_rng(0)


def cliffs(a, b):
    return np.sign(np.subtract.outer(np.asarray(a), np.asarray(b))).mean()


def exact_perm(x, n_a, stat):
    obs = stat(x[:n_a]) - stat(x[n_a:])
    idx = range(len(x))
    d = []
    for c in itertools.combinations(idx, n_a):
        m = np.zeros(len(x), bool)
        m[list(c)] = True
        d.append(stat(x[m]) - stat(x[~m]))
    return obs, float((np.abs(d) >= abs(obs) - 1e-9).mean())


def itsa_fit(t, z, pre, tau=None):
    E = (~pre).astype(float)
    if tau is None:
        X = np.column_stack([np.ones_like(t), t, E, E * t])
    else:
        X = np.column_stack([np.ones_like(t), t, E * (1 - np.exp(-np.clip(t, 0, None) / tau))])
    b, *_ = np.linalg.lstsq(X, z, rcond=None)
    res = z - X @ b
    rss, n, k = float(res @ res), len(z), X.shape[1] + (tau is not None)
    return b, rss, n * np.log(rss / n) + 2 * k, 1 - float((res[~pre] ** 2).sum()) / float(((z[~pre] - z[~pre].mean()) ** 2).sum())


if __name__ == "__main__":
    g = pd.read_csv(OUT_RESULTS / "meditation_group_assignment.csv")
    A, B = g[g.group == "A"], g[g.group == "B"]
    rows = []
    for c in ["recovery_duration_s", "mean_hr_z_stress", "peak_hr_z", "peak_eda_tonic_z"]:
        a, b = A[c].to_numpy(), B[c].to_numpy()
        x = np.r_[a, b]
        bs = [cliffs(RNG.choice(a, len(a)), RNG.choice(b, len(b))) for _ in range(5000)]
        om, pm = exact_perm(x, len(a), np.mean)
        od, pd_ = exact_perm(x, len(a), np.median)
        rows.append(dict(metric=c, mean_diff=om, p_perm_mean=pm, median_diff=od, p_perm_median=pd_,
                         cliffs_delta=cliffs(a, b), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                         p_mwu=stats.mannwhitneyu(a, b).pvalue))
    R = pd.DataFrame(rows)
    R.to_csv(OUT_TABLES / "meditation_robust_effects.csv", index=False)
    print(R.round(3).to_string())

    loo = []
    for s in g.subject:
        h = g[g.subject != s]
        a, b = h[h.group == "A"].recovery_duration_s, h[h.group == "B"].recovery_duration_s
        loo.append(dict(left_out=s, group=g.set_index("subject").group[s], mean_diff=a.mean() - b.mean(),
                        median_diff=a.median() - b.median(), p_mwu=stats.mannwhitneyu(a, b).pvalue))
    loo = pd.DataFrame(loo)
    loo.to_csv(OUT_TABLES / "meditation_leave_one_out.csv", index=False)
    print(loo.round(3).to_string())

    conf = []
    for _, r in g.iterrows():
        lab = extract_and_cache(r.subject)["label_1hz"]
        seg = [(l, s, e) for l, s, e in run_length_segments(lab) if l in (1, 2, 3, 4) and e - s > 30]
        st = [x for x in seg if x[0] == 2][0]
        med_after = [x for x in seg if x[0] == 4 and x[1] > st[2]][0]
        med_before = [x for x in seg if x[0] == 4 and x[2] < st[1]]
        conf.append(dict(subject=r.subject, group=r.group, stress_onset_min=st[1] / 60,
                         baseline_to_stress_min=(st[1] - seg[0][2]) / 60,
                         amusement_before_stress=any(x[0] == 3 and x[2] < st[1] for x in seg),
                         gap_meditation_to_stress_min=(st[1] - med_before[-1][2]) / 60 if med_before else np.nan,
                         next_meditation_after_stress_min=(med_after[1] - st[2]) / 60))
    conf = pd.DataFrame(conf).merge(g[["subject", "mean_hr_z_stress", "recovery_duration_s"]])
    conf.to_csv(OUT_TABLES / "meditation_confounds.csv", index=False)
    print(conf.groupby("group").mean(numeric_only=True).round(2))

    g["logd"], g["is_A"] = np.log1p(g.recovery_duration_s), (g.group == "A").astype(int)
    m0 = smf.ols("logd ~ is_A", g).fit()
    m1 = smf.ols("logd ~ is_A + mean_hr_z_stress", g).fit()
    an = pd.DataFrame([dict(model=n, beta_A=m.params["is_A"], se=m.bse["is_A"], p=m.pvalues["is_A"], r2=m.rsquared,
                            beta_reactivity=m.params.get("mean_hr_z_stress"), p_reactivity=m.pvalues.get("mean_hr_z_stress"))
                       for n, m in (("unadjusted", m0), ("adjusted for stress HR", m1))])
    an.to_csv(OUT_TABLES / "meditation_ancova.csv", index=False)
    print(an.round(3).to_string())
    print("Spearman reactivity vs duration:", stats.spearmanr(g.mean_hr_z_stress, g.recovery_duration_s))

    pw = []
    for d in np.arange(0, 2.6, 0.25):
        hit = [stats.mannwhitneyu(RNG.normal(d, 1, 8), RNG.normal(0, 1, 7)).pvalue < .05 for _ in range(2000)]
        pw.append(dict(cohens_d=d, power=np.mean(hit)))
    pw = pd.DataFrame(pw)
    pw.to_csv(OUT_TABLES / "meditation_power.csv", index=False)
    print(pw.T.round(2))

    # ---------------------------------------------------------------- decay ITSA
    rows, taus = [], np.unique(np.round(np.geomspace(5, 600, 60)))
    keep = {}
    for _, r in g.iterrows():
        ex = extract_and_cache(r.subject)
        res, _ = compute_recovery(r.subject)
        for sig, spec in SIGNALS.items():
            t, z, pre, post = build_series(ex, res, *spec)
            bs_, rs, aic_s, r2s = itsa_fit(t, z, pre)
            fits = [(itsa_fit(t, z, pre, tau), tau) for tau in taus]
            (bd, rd, aic_d, r2d), tau = min(fits, key=lambda f: f[0][1])
            rows.append(dict(subject=r.subject, group=r.group, signal=sig, aic_step=aic_s, aic_decay=aic_d,
                             r2post_step=r2s, r2post_decay=r2d, tau_s=tau, at_bound=tau in (taus[0], taus[-1]),
                             asymptotic_change=bd[2], step_beta2=bs_[2], step_beta3=bs_[3]))
            keep[(r.subject, sig)] = (t, z, pre, bs_, bd, tau)
    F = pd.DataFrame(rows)
    F.to_csv(OUT_TABLES / "itsa_decay_coefficients.csv", index=False)
    cmp = []
    for sig, f in F.groupby("signal"):
        for c in ("tau_s", "asymptotic_change"):
            a, b = f[f.group == "A"][c], f[f.group == "B"][c]
            cmp.append(dict(signal=sig, parameter=c, mean_A=a.mean(), mean_B=b.mean(), median_A=a.median(), median_B=b.median(),
                            cliffs_delta=cliffs(a, b), p_mwu=stats.mannwhitneyu(a, b).pvalue))
        print(sig, "decay preferred by AIC in", int((f.aic_decay < f.aic_step).sum()), "of", len(f), "at bound", int(f.at_bound.sum()))
    C = pd.DataFrame(cmp)
    C.to_csv(OUT_TABLES / "itsa_decay_group_comparison.csv", index=False)
    print(C.round(3).to_string())

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.5))
    for a, s in zip(axes, ["S4", "S5", "S3", "S11"]):
        t, z, pre, bs_, bd, tau = keep[(s, "HR")]
        E = (~pre).astype(float)
        a.plot(t, z, color=NEUTRAL, lw=.7)
        a.plot(t, bs_[0] + bs_[1] * t + bs_[2] * E + bs_[3] * E * t, color=ORANGE, label="step + slope")
        a.plot(t, bd[0] + bd[1] * t + bd[2] * E * (1 - np.exp(-np.clip(t, 0, None) / tau)), color=BLUE, label=f"decay, tau = {tau:.0f} s")
        a.axvline(0, color=INK2, ls=":", lw=1)
        a.set_title(f"{s} (group {g.set_index('subject').group[s]})")
        a.set_xlabel("s relative to stress end")
        a.legend(fontsize=8)
    axes[0].set_ylabel("HR z-score")
    save(fig, OUT_FIGURES / "itsa_decay_fits.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for i, (gr, c) in enumerate((("A", BLUE), ("B", ORANGE))):
        d = g[g.group == gr].sort_values("recovery_duration_s")
        x = np.linspace(-.22, .22, len(d)) + i
        axes[0].scatter(x, d.recovery_duration_s, color=c, s=40)
        axes[0].hlines(d.recovery_duration_s.median(), i - .3, i + .3, color=INK2, lw=2)
        for xx, (_, r) in zip(x, d.iterrows()):
            if r.recovery_duration_s > 200:
                axes[0].annotate(r.subject, (xx, r.recovery_duration_s), xytext=(5, 3), textcoords="offset points", fontsize=8)
        axes[1].scatter(d.mean_hr_z_stress, d.recovery_duration_s, color=c, s=40, label=f"group {gr}")
    axes[0].set_xticks([0, 1], ["A: meditation\nbefore stress (n=8)", "B: no meditation\nbefore stress (n=7)"])
    axes[0].set_xlim(-.6, 1.6)
    axes[0].set_ylabel("recovery duration (s)")
    axes[0].set_title(f"(a) Medians 80 vs 87 s (p = {R.p_mwu[0]:.2f})")
    rho = stats.spearmanr(g.mean_hr_z_stress, g.recovery_duration_s)
    axes[1].set_xlabel("mean HR z-score during stress")
    axes[1].set_title(f"(b) Reactivity vs duration (rho = {rho.statistic:.2f})")
    axes[1].legend()
    axes[2].plot(pw.cohens_d, pw.power, color=BLUE, marker="o", ms=4)
    axes[2].axhline(.8, color=INK2, ls=":", lw=1)
    axes[2].set_xlabel("true standardised effect (Cohen's d)")
    axes[2].set_ylabel("power (Mann-Whitney, n = 8 vs 7)")
    axes[2].set_title("(c) What this sample could detect")
    save(fig, OUT_FIGURES / "meditation_robustness.png")
