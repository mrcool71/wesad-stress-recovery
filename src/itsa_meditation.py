"""Interrupted Time Series Analysis (ITSA) of the meditation-recovery
question (professor request, Month-2 add-on).

Rather than the naive pre/post comparison in ``meditation_groups.py`` (a
single scalar T_recovered - stress_end per subject, Mann-Whitney A vs B),
this fits a segmented regression per subject that treats "stress ends" as a
clean, known intervention (T0 = stress_end_s) and estimates the recovery
effect as *observed vs. counterfactual* (the stress-phase trend extrapolated
forward), exactly the identification strategy described in the professor's
attached article ("How I Built a Multi-Agent System for Interrupted Time
Series Analysis"):

    y_t = beta0 + beta1*t + beta2*E_t + beta3*(t - t0)*E_t + eps_t

- t is seconds relative to stress_end_s (t=0 at T0).
- E_t is a step exposure: 0 during the pre-period (the TSST stress phase
  itself), 1 during the post-period (up to 600s of recovery).
- beta2 = immediate level change at T0 (how far the trajectory jumps at the
  moment stress ends, relative to where the stress-phase trend was heading).
- beta3 = recovery-rate slope (how fast the post-T0 trajectory pulls away
  from the counterfactual per second).

Both HR z-score and EDA-tonic z-score (chest signals, same baseline
mean/std used for T_recovered in week2_recovery_ground_truth.py) are
modelled. Deterministic diagnostics (stationarity, autocorrelation,
pre-trend strength, pre-T0 excursion) are computed BEFORE any regression
output is trusted, per the article's "a prompt is a wishlist, you need a
checklist" argument -- the routing decision (HAC standard errors or not) is
a fixed rule applied to those diagnostics, not something inferred loosely.

Group A (meditation immediately precedes stress) vs Group B (no meditation)
are then compared on beta2 and beta3 via Mann-Whitney U -- the ITSA-based
answer to "does meditation help recovery happen earlier", to be read
alongside (not instead of) the Month-1 T_recovered-based comparison.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless: avoid Tk backend crashes when run via subprocess
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, kpss

from config import OUT_FIGURES, OUT_RESULTS, OUT_TABLES, SUBJECTS
from extract_signals import extract_and_cache
from meditation_groups import assign_group
from week2_recovery_ground_truth import compute_recovery

warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")
warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels")
warnings.filterwarnings("ignore", message="The test statistic is outside")

PRE_S = None          # use the full stress phase as the pre-period (variable length)
POST_S = 600           # post-period window length, capped by recording length
LJUNG_LAGS = (1, 7, 14, 30)
SIGNALS = {
    "HR": ("hr_1hz", "baseline_hr_mean", "baseline_hr_std"),
    "EDA_tonic": ("eda_tonic_1hz", "baseline_eda_tonic_mean", "baseline_eda_tonic_std"),
}


def build_series(ex: dict, res: dict, signal_key: str, mean_key: str, std_key: str):
    """Return (t_rel, y_z, pre_mask, post_mask) for one subject/signal, centred on stress_end_s."""
    raw = ex[signal_key]
    label = ex["label_1hz"]
    se = res["stress_end_s"]
    stress_mask_full = label == 2  # LABEL_STRESS
    stress_idx = np.where(stress_mask_full)[0]
    if len(stress_idx) == 0:
        return None
    pre_start = int(stress_idx[0])
    pre_end = se  # inclusive-ish; se is last stress sample
    post_end = min(se + POST_S, len(raw) - 1)
    if post_end <= se or pre_end <= pre_start:
        return None

    idx = np.arange(pre_start, post_end + 1)
    t_rel = (idx - se).astype(float)
    z = (raw[idx] - res[mean_key]) / res[std_key]
    pre_mask = idx <= pre_end
    post_mask = idx > pre_end
    return t_rel, z, pre_mask, post_mask


def diagnostics_for(t_rel, z, pre_mask):
    """Deterministic diagnostics computed on the pre-period, before any regression is trusted."""
    t_pre, z_pre = t_rel[pre_mask], z[pre_mask]
    n_pre = len(z_pre)
    out = {"n_pre": n_pre, "n_post": int((~pre_mask).sum())}

    # Pre-trend strength (counterfactual-continuity guard)
    X_pre = sm.add_constant(t_pre)
    pre_fit = sm.OLS(z_pre, X_pre).fit()
    out["pre_trend_rsq"] = float(pre_fit.rsquared)
    out["pre_trend_slope"] = float(pre_fit.params[1])
    out["pre_trend_slope_pval"] = float(pre_fit.pvalues[1])

    # Pre-both-halves-sig: is the trend direction consistent across both halves of the pre-period?
    half = n_pre // 2
    if half >= 3:
        s1 = sm.OLS(z_pre[:half], sm.add_constant(t_pre[:half])).fit()
        s2 = sm.OLS(z_pre[half:], sm.add_constant(t_pre[half:])).fit()
        same_sign = np.sign(s1.params[1]) == np.sign(s2.params[1])
        out["pre_both_halves_sig"] = bool(same_sign and s1.pvalues[1] < 0.10 and s2.pvalues[1] < 0.10)
    else:
        out["pre_both_halves_sig"] = False

    # Pre-T0 excursion (no-anticipation guard): last 10s of stress vs. the stress-phase mean/std
    tail = z_pre[-10:] if n_pre >= 10 else z_pre
    rest = z_pre[:-10] if n_pre >= 10 else z_pre
    rest_std = rest.std() if rest.std() > 1e-6 else 1e-6
    out["pre_end_excursion_z"] = float((tail.mean() - rest.mean()) / rest_std)

    # Stationarity: ADF (H0 = unit root / non-stationary) + KPSS (H0 = stationary)
    try:
        adf_p = float(adfuller(z_pre, autolag="AIC")[1])
    except Exception:
        adf_p = np.nan
    try:
        kpss_p = float(kpss(z_pre, regression="c", nlags="auto")[1])
    except Exception:
        kpss_p = np.nan
    out["adf_pvalue"] = adf_p
    out["kpss_pvalue"] = kpss_p
    adf_nonstationary = np.isnan(adf_p) or adf_p > 0.05
    kpss_nonstationary = (not np.isnan(kpss_p)) and kpss_p < 0.05
    out["stationarity_routing"] = "NON_STATIONARY" if (adf_nonstationary or kpss_nonstationary) else "STATIONARY"

    # Autocorrelation on the pre-trend OLS residuals -> HAC routing decision
    resid = pre_fit.resid
    dw = float(sm.stats.stattools.durbin_watson(resid))
    out["durbin_watson"] = dw
    lags = [l for l in LJUNG_LAGS if l < n_pre]
    if lags:
        lb = acorr_ljungbox(resid, lags=lags, return_df=True)
        out["ljungbox_min_pvalue"] = float(lb["lb_pvalue"].min())
    else:
        out["ljungbox_min_pvalue"] = np.nan
    has_autocorr = (not np.isnan(out["ljungbox_min_pvalue"]) and out["ljungbox_min_pvalue"] < 0.05) or dw < 1.5 or dw > 2.5
    out["has_autocorrelation"] = bool(has_autocorr)
    out["se_routing"] = "HAC" if has_autocorr else "OLS"
    return out


def fit_segmented_regression(t_rel, z, pre_mask, diag: dict):
    """Fit y_t ~ t + E_t + E_t*t with HAC (Newey-West) or plain OLS SEs per the routing decision."""
    E = (~pre_mask).astype(float)
    X = np.column_stack([t_rel, E, E * t_rel])
    X = sm.add_constant(X)
    if diag["se_routing"] == "HAC":
        maxlags = max(1, min(30, len(z) // 10))
        fit = sm.OLS(z, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    else:
        fit = sm.OLS(z, X).fit()
    beta0, beta1, beta2, beta3 = fit.params
    return {
        "beta0": float(beta0), "beta1_pre_trend": float(beta1),
        "beta2_level_change": float(beta2), "beta2_pvalue": float(fit.pvalues[2]),
        "beta3_recovery_rate": float(beta3), "beta3_pvalue": float(fit.pvalues[3]),
    }, fit


def counterfactual_line(t_rel, pre_mask, z):
    """Extrapolate the pre-period-only trend forward as the counterfactual (dashed line + band)."""
    t_pre, z_pre = t_rel[pre_mask], z[pre_mask]
    X_pre = sm.add_constant(t_pre)
    fit = sm.OLS(z_pre, X_pre).fit()
    pred = fit.get_prediction(sm.add_constant(t_rel))
    mean = pred.predicted_mean
    ci = pred.conf_int(alpha=0.05)
    return mean, ci[:, 0], ci[:, 1]


def analyze_subject(subject_id: str) -> list:
    ex = extract_and_cache(subject_id)
    res, _ = compute_recovery(subject_id)
    if res.get("status") not in ("recovered", "never_recovered_hr"):
        return []
    group = assign_group(ex["label_1hz"])
    rows = []
    for sig_name, (raw_key, mean_key, std_key) in SIGNALS.items():
        built = build_series(ex, res, raw_key, mean_key, std_key)
        if built is None:
            continue
        t_rel, z, pre_mask, post_mask = built
        diag = diagnostics_for(t_rel, z, pre_mask)
        coefs, fit = fit_segmented_regression(t_rel, z, pre_mask, diag)
        rows.append({"subject": subject_id, "signal": sig_name, "group": group,
                      **diag, **coefs})
    return rows


def plot_counterfactual_examples(subject_a: str, subject_b: str):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for row, sid in enumerate((subject_a, subject_b)):
        ex = extract_and_cache(sid)
        res, _ = compute_recovery(sid)
        group = assign_group(ex["label_1hz"])
        for col, (sig_name, (raw_key, mean_key, std_key)) in enumerate(SIGNALS.items()):
            ax = axes[row, col]
            built = build_series(ex, res, raw_key, mean_key, std_key)
            if built is None:
                continue
            t_rel, z, pre_mask, post_mask = built
            cf_mean, cf_lo, cf_hi = counterfactual_line(t_rel, pre_mask, z)

            ax.plot(t_rel, z, color="tab:blue", linewidth=0.9, label="Observed")
            ax.plot(t_rel, cf_mean, color="tab:red", linestyle="--", linewidth=1.3,
                     label="Counterfactual (extrapolated pre-trend)")
            ax.fill_between(t_rel, cf_lo, cf_hi, color="tab:red", alpha=0.15)
            ax.fill_between(t_rel[post_mask], z[post_mask], cf_mean[post_mask],
                              color="tab:green", alpha=0.15, label="Observed - counterfactual gap")
            ax.axvline(0, color="k", linestyle=":", linewidth=1)
            ax.axhspan(-1, 1, color="k", alpha=0.05)
            ax.set_title(f"{sid} (Group {group}) - {sig_name} z-score")
            if row == 1:
                ax.set_xlabel("time relative to stress end T0 (s)")
            if col == 0:
                ax.set_ylabel("z-score vs. baseline")
            if row == 0 and col == 0:
                ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("ITSA counterfactual examples: observed recovery vs. extrapolated stress-trend "
                 "(dashed = 'what if stress had kept trending')", fontsize=11)
    fig.tight_layout()
    out = OUT_FIGURES / "itsa_counterfactual_examples.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[itsa] saved {out}")


def plot_diagnostics_summary(df: pd.DataFrame):
    hr = df[df["signal"] == "HR"].sort_values("subject")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    ax = axes[0, 0]
    colors = ["tab:red" if v == "NON_STATIONARY" else "tab:green" for v in hr["stationarity_routing"]]
    ax.bar(hr["subject"], hr["adf_pvalue"], color=colors)
    ax.axhline(0.05, color="k", linestyle=":", linewidth=1)
    ax.set_title("ADF p-value per subject (HR pre-period)\nred = routed NON-STATIONARY")
    ax.set_ylabel("ADF p-value")
    ax.tick_params(axis="x", rotation=90)

    ax = axes[0, 1]
    colors = ["tab:orange" if v else "tab:blue" for v in hr["has_autocorrelation"]]
    ax.bar(hr["subject"], hr["durbin_watson"], color=colors)
    ax.axhspan(1.5, 2.5, color="k", alpha=0.07)
    ax.set_title("Durbin-Watson per subject (HR pre-trend residuals)\norange = routed to HAC SEs")
    ax.set_ylabel("Durbin-Watson statistic")
    ax.tick_params(axis="x", rotation=90)

    ax = axes[1, 0]
    ax.bar(hr["subject"], hr["pre_trend_rsq"], color="tab:purple")
    ax.set_title("Pre-trend R² per subject (HR)\n(counterfactual-continuity guard)")
    ax.set_ylabel("R² of linear fit, stress phase")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=90)

    ax = axes[1, 1]
    colors = ["tab:red" if abs(v) > 2 else "tab:green" for v in hr["pre_end_excursion_z"]]
    ax.bar(hr["subject"], hr["pre_end_excursion_z"], color=colors)
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_title("Pre-T0 excursion z per subject (HR)\n(no-anticipation guard; red = |z|>2)")
    ax.set_ylabel("excursion z-score")
    ax.tick_params(axis="x", rotation=90)

    fig.suptitle("ITSA diagnostics summary (HR channel) - deterministic checks computed before "
                 "any regression output is trusted", fontsize=11)
    fig.tight_layout()
    out = OUT_FIGURES / "itsa_diagnostics_summary.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[itsa] saved {out}")


def plot_group_effect_comparison(df: pd.DataFrame, group_stats: pd.DataFrame):
    hr = df[(df["signal"] == "HR") & (df["group"].isin(["A", "B"]))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    labels = {"A": "Group A\n(meditation before stress)", "B": "Group B\n(no meditation)"}
    colors = {"A": "tab:green", "B": "tab:gray"}

    for ax, col, title in [(axes[0], "beta2_level_change", "β2: immediate level change at T0"),
                            (axes[1], "beta3_recovery_rate", "β3: recovery-rate slope")]:
        data = [hr.loc[hr["group"] == g, col].dropna().values for g in ("A", "B")]
        bp = ax.boxplot(data, tick_labels=[labels[g] for g in ("A", "B")], patch_artist=True, widths=0.5)
        for patch, g in zip(bp["boxes"], ("A", "B")):
            patch.set_facecolor(colors[g])
            patch.set_alpha(0.4)
        for i, (g, d) in enumerate(zip(("A", "B"), data), start=1):
            ax.scatter(np.random.normal(i, 0.04, size=len(d)), d, color=colors[g], zorder=3, s=25)
        ax.axhline(0, color="k", linewidth=0.8, linestyle=":")
        ax.set_title(title)
        ax.set_ylabel("z-score units per second" if "rate" in col else "z-score units")

    fig.suptitle("Does meditation before stress change the ITSA-fitted recovery trajectory? (HR channel)",
                 fontsize=11)
    fig.tight_layout()
    out = OUT_FIGURES / "itsa_group_effect_comparison.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[itsa] saved {out}")


def plot_group_mean_counterfactual(df_groups_meta: pd.DataFrame):
    curves = {"A": {"obs": [], "cf": []}, "B": {"obs": [], "cf": []}}
    common_t = None
    for sid, group in zip(df_groups_meta["subject"], df_groups_meta["group"]):
        if group not in ("A", "B"):
            continue
        ex = extract_and_cache(sid)
        res, _ = compute_recovery(sid)
        built = build_series(ex, res, *SIGNALS["HR"])
        if built is None:
            continue
        t_rel, z, pre_mask, post_mask = built
        cf_mean, _, _ = counterfactual_line(t_rel, pre_mask, z)
        mask = t_rel >= -60  # align on a common window like meditation_groups.py's plot
        t_use, z_use, cf_use = t_rel[mask], z[mask], cf_mean[mask]
        if common_t is None or len(t_use) < len(common_t):
            common_t = t_use
        curves[group]["obs"].append(z_use)
        curves[group]["cf"].append(cf_use)

    def stack_trim(arrs, n):
        return np.vstack([a[:n] for a in arrs])

    n = len(common_t)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {"A": "tab:green", "B": "tab:gray"}
    labels = {"A": "Group A (meditation before stress)", "B": "Group B (no meditation before stress)"}
    for group in ("A", "B"):
        if not curves[group]["obs"]:
            continue
        obs_mat = stack_trim(curves[group]["obs"], n)
        cf_mat = stack_trim(curves[group]["cf"], n)
        obs_mean = np.nanmean(obs_mat, axis=0)
        obs_se = np.nanstd(obs_mat, axis=0) / np.sqrt(obs_mat.shape[0])
        cf_mean = np.nanmean(cf_mat, axis=0)
        ax.plot(common_t, obs_mean, color=colors[group], linewidth=2, label=f"{labels[group]} - observed")
        ax.fill_between(common_t, obs_mean - obs_se, obs_mean + obs_se, color=colors[group], alpha=0.15)
        ax.plot(common_t, cf_mean, color=colors[group], linewidth=1.3, linestyle="--",
                 label=f"{labels[group]} - counterfactual")

    ax.axvline(0, color="k", linestyle=":", linewidth=1)
    ax.axhspan(-1, 1, color="k", alpha=0.05)
    ax.set_xlabel("time relative to stress end T0 (s)")
    ax.set_ylabel("HR (z-score vs. baseline)")
    ax.set_title("Group-mean observed vs. counterfactual HR trajectories\n"
                 "(gap between solid and dashed = ITSA-estimated recovery effect)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = OUT_FIGURES / "itsa_group_mean_counterfactual.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[itsa] saved {out}")


if __name__ == "__main__":
    all_rows = []
    group_meta = []
    for sid in SUBJECTS:
        print(f"[itsa] analyzing {sid} ...")
        rows = analyze_subject(sid)
        all_rows.extend(rows)
        if rows:
            group_meta.append({"subject": sid, "group": rows[0]["group"]})

    df = pd.DataFrame(all_rows)
    df_groups_meta = pd.DataFrame(group_meta)
    df.to_csv(OUT_RESULTS / "itsa_subject_results.csv", index=False)

    diag_cols = ["subject", "signal", "group", "n_pre", "n_post", "pre_trend_rsq", "pre_trend_slope",
                 "pre_trend_slope_pval", "pre_both_halves_sig", "pre_end_excursion_z",
                 "adf_pvalue", "kpss_pvalue", "stationarity_routing", "durbin_watson",
                 "ljungbox_min_pvalue", "has_autocorrelation", "se_routing"]
    df[diag_cols].to_csv(OUT_TABLES / "itsa_diagnostics.csv", index=False)

    coef_cols = ["subject", "signal", "group", "beta0", "beta1_pre_trend",
                 "beta2_level_change", "beta2_pvalue", "beta3_recovery_rate", "beta3_pvalue"]
    df[coef_cols].to_csv(OUT_TABLES / "itsa_subject_coefficients.csv", index=False)

    print(f"[itsa] {df['stationarity_routing'].eq('NON_STATIONARY').sum()}/{len(df)} "
          f"subject-signal series routed NON_STATIONARY")
    print(f"[itsa] {df['has_autocorrelation'].sum()}/{len(df)} routed to HAC standard errors")

    hr = df[(df["signal"] == "HR") & (df["group"].isin(["A", "B"]))]
    comparison_rows = []
    for metric in ("beta2_level_change", "beta3_recovery_rate"):
        a = hr.loc[hr["group"] == "A", metric].dropna()
        b = hr.loc[hr["group"] == "B", metric].dropna()
        if len(a) < 2 or len(b) < 2:
            continue
        u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
        comparison_rows.append({
            "metric": metric, "n_A": len(a), "n_B": len(b),
            "mean_A": a.mean(), "mean_B": b.mean(),
            "median_A": a.median(), "median_B": b.median(),
            "mannwhitney_U": u_stat, "p_value": p_val,
        })
    group_stats = pd.DataFrame(comparison_rows)
    group_stats.to_csv(OUT_TABLES / "itsa_group_comparison.csv", index=False)
    print(group_stats.to_string(index=False))

    a_subjects = df_groups_meta.loc[df_groups_meta["group"] == "A", "subject"].tolist()
    b_subjects = df_groups_meta.loc[df_groups_meta["group"] == "B", "subject"].tolist()
    if a_subjects and b_subjects:
        plot_counterfactual_examples(a_subjects[0], b_subjects[0])
    plot_diagnostics_summary(df)
    plot_group_effect_comparison(df, group_stats)
    plot_group_mean_counterfactual(df_groups_meta)
    print("[itsa] done.")
