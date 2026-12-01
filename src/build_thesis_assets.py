"""Copies figures and writes LaTeX tables (from the result CSVs) into thesis_overleaf/."""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from config import OUT_FIGURES, OUT_TABLES, ROOT, SUBJECTS
from plot_style import BLUE, INK2, ORANGE, plt, save

TH = ROOT / "thesis_overleaf"
FIG, TAB = TH / "figures", TH / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def esc(x):
    return str(x).replace("_", r"\_").replace("%", r"\%")


def num(v, d=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    return f"{v:,.{d}f}".replace(",", "{,}").replace("-", "$-$", 1) if v < 0 else f"{v:,.{d}f}".replace(",", "{,}")


def pval(p):
    return "--" if pd.isna(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


def table(name, caption, label, cols, header, rows, size=r"\small", pos="!htbp", sep=None):
    s = [rf"\begin{{table}}[{pos}]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", size]
    if sep:
        s.append(rf"\setlength{{\tabcolsep}}{{{sep}}}")
    s += [r"\begin{adjustbox}{max width=\linewidth}", rf"\begin{{tabular}}{{{cols}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    s += [r if r.startswith("\\midrule") else r + r" \\" for r in rows]
    s += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}"]
    (TAB / f"{name}.tex").write_text("\n".join(s) + "\n", encoding="utf-8")
    print("[table]", name)


def read(n):
    return pd.read_csv(OUT_TABLES / f"{n}.csv")


if __name__ == "__main__":
    # ------------------------------------------------------------- figure of durations
    gt = read("week2_recovery_ground_truth").set_index("subject")
    grp = pd.read_csv(ROOT / "outputs/results/meditation_group_assignment.csv").set_index("subject").group
    d = gt.recovery_duration_s.sort_values()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.bar(d.index, d, color=[BLUE if grp[s] == "A" else ORANGE for s in d.index], width=.65)
    for i, v in enumerate(d):
        ax.text(i, v + 12, f"{v:.0f}", ha="center", fontsize=9)
    ax.bar([0], [0], color=BLUE, label="group A (meditation before stress)")
    ax.bar([0], [0], color=ORANGE, label="group B")
    ax.axhline(d.median(), color=INK2, ls=":", lw=1.2, label=f"median {d.median():.0f} s")
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("recovery duration (s)")
    ax.legend(loc="upper left")
    save(fig, OUT_FIGURES / "recovery_durations.png")

    for p in OUT_FIGURES.glob("*.png"):
        shutil.copy2(p, FIG / p.name)
    print("[figures]", len(list(FIG.glob("*.png"))))

    # ------------------------------------------------------------- Weeks 1-2
    w1 = read("week1_dataset_summary")
    table("week1_dataset", "Recordings used. Durations of labelled phases in seconds.", "tab:dataset", "lrrrrrrl",
          ["Subject", "Total (min)", "Transient", "Baseline", "Stress", "Amusement", "Meditation", "Group"],
          [f"{r.subject} & {r.duration_min:.1f} & {r.sec_transient:.0f} & {r.sec_baseline:.0f} & {r.sec_stress:.0f} & {r.sec_amusement:.0f} & {r.sec_meditation:.0f} & {grp[r.subject]}"
           for r in w1.itertuples()])
    table("week2_groundtruth", "Recovery ground truth. ``Strict'' requires HR and tonic EDA simultaneously; ``--'' means never reached within the recording. The last column is the tonic EDA $z$-score at the end of the recording.",
          "tab:groundtruth", "lrrrrrr",
          ["Subject", "Stress end (s)", "HR duration (s)", "Strict duration (s)", "Baseline HR", "HR band", "Final EDA $z$"],
          [f"{s} & {r.stress_end_s:.0f} & {r.recovery_duration_s:.0f} & {num(r.strict_recovery_duration_s, 0)} & {r.baseline_hr_mean:.1f} & $\\pm${r.baseline_hr_std:.1f} & {num(r.end_of_recording_eda_tonic_z)}"
           for s, r in gt.iterrows()], pos="htb")

    # ------------------------------------------------------------- audit
    a = read("audit_v1_protocol")
    table("audit_v1", "Original protocol, re-scored. Active: windows with $y>0$; recovered: $y=0$. Rows marked ``rerun'' are fresh trainings of the original code with the learning rate actually applied.",
          "tab:audit", "llrrrrr", ["Model", "Source", "Zero (\\%)", "MAE all", "MAE active", "MAE recov.", "Max.\\ pred."],
          [f"{esc(r.model)} & {esc(r.source.replace('audit rerun (lr applied)', 'rerun'))} & {r.zero_frac * 100:.1f} & {num(r.mae_all)} & {num(r.mae_active)} & {num(r.mae_recovered)} & {num(r.max_pred, 0)}"
           for r in a.itertuples()], size=r"\footnotesize", sep="4pt")

    # ------------------------------------------------------------- v2
    v = read("v2_model_summary")
    learned = ["RandomForest", "XGBoost", "LSTM", "TCN", "Transformer"]
    v["k"] = [1 if m in learned else 0 for m in v.model]
    v = v.sort_values(["k", "mae_all"])
    rows = []
    for k, g in v.groupby("k"):
        rows += [f"{esc(r.model)} & {num(r.mae_all)} & {num(r.mae_active)} & {num(r.mae_recovered)} & {num(r.mae_active_pooled)} & {r.auroc_pooled:.2f} & {pval(r.p_vs_zero)} & {pval(r.p_vs_median)} & {pval(r.p_vs_rule)}"
                 for r in g.itertuples()]
        if k == 0:
            rows.append(r"\midrule")
    table("v2_summary", "Corrected protocol (LOSO, macro average over subjects; learned models average three seeds). Pooled columns use all windows of all subjects together. Last three columns: Wilcoxon signed-rank $p$ of per-subject MAE (all windows) against always zero, the median countdown and the HR rule.",
          "tab:v2", "lrrrrrrrr", ["Model", "MAE all", "Active", "Recov.", "Active pooled", "AUROC pooled", r"$p_{\mathrm{zero}}$", r"$p_{\mathrm{med}}$", r"$p_{\mathrm{rule}}$"], rows,
          size=r"\footnotesize", sep="4pt")
    ps = read("v2_per_seed").groupby("model")[["mae_all", "mae_active", "mae_recovered"]].agg(["mean", "std"])
    table("v2_seeds", "Seed-to-seed variation (mean $\\pm$ s.d.\\ of three single-seed runs, MAE in seconds).", "tab:v2seeds", "lrrr",
          ["Model", "All", "Active", "Recovered"],
          [f"{m} & " + " & ".join(f"{r[(c, 'mean')]:.1f} $\\pm$ {r[(c, 'std')]:.1f}" for c in ("mae_all", "mae_active", "mae_recovered")) for m, r in ps.iterrows()])
    per = read("v2_per_subject")
    ms = ["Always zero", "Median countdown", "Elapsed-time mean", "HR rule + mean residual", "RandomForest", "XGBoost", "LSTM", "TCN", "Transformer"]
    P = per.pivot(index="subject", columns="model", values="mae_all").loc[SUBJECTS, ms]
    Q = per.pivot(index="subject", columns="model", values="mae_active").loc[SUBJECTS, ms]
    hd = ["Subject", "$T$", "Zero", "Median", "Elapsed", "HR rule", "RF", "XGB", "LSTM", "TCN", "Transf."]
    for nm, M, lab in (("all", P, "all windows"), ("active", Q, "active windows")):
        table(f"v2_per_subject_{nm}", f"Per-subject MAE (s), {lab}, corrected protocol.", f"tab:v2sub{nm}", "l" + "r" * 10, hd,
              [f"{s} & {gt.recovery_duration_s[s]:.0f} & " + " & ".join(num(x, 0) for x in M.loc[s]) for s in SUBJECTS], size=r"\footnotesize")

    # ------------------------------------------------------------- week 9
    t = read("week9_adaptation_summary")
    table("week9", "Online adaptation, Experiment A (mean over 15 adapt/held-out pairs, 3 seeds; MAE in seconds, before $\\rightarrow$ after fine-tuning). $p$: Wilcoxon test on the second held-out subject.",
          "tab:week9", "llrrrrr", ["Learning rate", "Replay", "Adapted subject", "Second held-out", "Training subjects", "Improved", "$p$"],
          [f"{r.lr:.0e} & {'yes' if r.replay == 'replay' else 'no'} & {r.adapt_mae_before:.1f} $\\rightarrow$ {r.adapt_mae_after:.1f} & {r.heldout_mae_before:.1f} $\\rightarrow$ {r.heldout_mae_after:.1f} & {r.train_mae_before:.1f} $\\rightarrow$ {r.train_mae_after:.1f} & {r.heldout_improved}/15 & {pval(r.heldout_p_wilcoxon)}"
           for r in t.itertuples()], size=r"\footnotesize", sep="4pt")

    # ------------------------------------------------------------- week 10
    t = read("week10_kalman_summary")
    t = t[t.model.str.startswith(("RandomForest", "LSTM"))]
    table("week10", "Kalman filtering and HR latch for the Random Forest and the LSTM (corrected protocol; the Transformer and TCN behave like the LSTM). Jitter: mean absolute change per 5~s step. Rising: share of steps where the predicted remaining time goes up by more than 1~s.",
          "tab:week10", "lrrrrrr", ["Model and filter", "MAE all", "Active", "Recov.", "Jitter (s)", "Rising (\\%)", "$p$ vs raw"],
          [f"{esc(r.model.replace(' | ', ', '))} & {num(r.mae_all)} & {num(r.mae_active)} & {num(r.mae_recovered)} & {num(r.jitter_s_per_step)} & {num(r.pct_increasing)} & {pval(r.p_vs_raw)}"
           for r in t.itertuples()], size=r"\footnotesize", sep="4pt")

    # ------------------------------------------------------------- week 11
    t = read("week11_ablation_summary")
    rows = []
    for fam in ("LSTM", "RandomForest"):
        g = t[t.family == fam].sort_values("mae_all")
        rows += [f"{'RF' if fam != 'LSTM' else fam} & {esc(r.model)} & {num(r.mae_all)} & {num(r.mae_active)} & {num(r.mae_active_pooled)} & {r.auroc_pooled:.2f} & {num(r.delta_all)} & {num(r.delta_active)} & {pval(r.p_delta_all)}" for r in g.itertuples()]
        if fam == "LSTM":
            rows.append(r"\midrule")
    table("week11_ablation", "Ablation, sorted by MAE over all windows. AUROC is pooled. $\\Delta$: change against the full model (positive means worse). $p$: Wilcoxon test on per-subject MAE.",
          "tab:ablation", "llrrrrrrr", ["Family", "Inputs", "MAE all", "Active", "Act.\\ pooled", "AUROC", "$\\Delta$ all", "$\\Delta$ act.", "$p$"], rows,
          size=r"\footnotesize", sep="3pt")
    t = read("week11_robustness_summary")
    nm = {"gaussian": "Gaussian noise (s.d.\\ in $z$)", "motion": "Motion bursts (share of blocks)", "missing": "Missing samples (share)", "gap": "Gap at window end (share)"}
    rows = [f"{nm.get(r.kind, 'Sensor lost: ' + r.kind[5:])} & {'' if r.kind.startswith('drop') else f'{r.level:g}'} & {num(r.mae_all)} & {num(r.mae_active)} & {num(r.mae_active_pooled)} & {r.auroc_pooled:.2f}" for r in t.itertuples()]
    table("week11_robust", "Robustness of the trained LSTM to corrupted test inputs.", "tab:robust", "lrrrrr",
          ["Corruption", "Level", "MAE all", "Active", "Active pooled", "AUROC pooled"], rows, size=r"\footnotesize")
    t = read("week11_rf_robustness_summary")
    rows = [f"{nm.get(r.kind, 'Sensor lost: ' + r.kind[5:])} & {'' if r.kind.startswith('drop') else f'{r.level:g}'} & {num(r.mae_all)} & {num(r.mae_active)} & {num(r.mae_active_pooled)} & {r.auroc_pooled:.2f}" for r in t.itertuples()]
    table("week11_rf_robust", "Robustness of the Random Forest when the test streams are corrupted before feature extraction.", "tab:rfrobust", "lrrrrr",
          ["Corruption", "Level", "MAE all", "Active", "Active pooled", "AUROC pooled"], rows, size=r"\footnotesize")
    t = read("groundtruth_sensitivity_summary")
    table("gt_sensitivity", r"Recovery durations under alternative definitions ($n$ def.: participants for whom recovery is reached; $\rho$: rank correlation with the reference; $p_{AB}$: Mann--Whitney test of meditation groups A and B).", "tab:gtsens", "lrrrrrrrr",
          ["Definition", "$n$ def.", "Zero", "Median", "Mean", "$>$300 s", r"$\rho$", "Median A / B", "$p_{AB}$"],
          [f"{esc(r.variant)} & {r.n_defined} & {r.n_zero} & {num(r.median, 0)} & {num(r.mean, 0)} & {r.n_over_300} & {r.spearman_vs_ref:.2f} & {r.median_A:.0f} / {r.median_B:.0f} & {pval(r.p_mwu_AB)}" for r in t.itertuples()], size=r"\footnotesize", sep="3pt")
    t = read("week11_subject_profiles")
    table("week11_profiles", "Subject profiles used in the error analysis.", "tab:profiles", "lrrrrrrr",
          ["Subject", "$T$ (s)", "LSTM MAE", "RF MAE", "Stress HR $z$", "HR $z$ at end", "Baseline HR CV", "RR artefact (\\%)"],
          [f"{r.subject} & {r.recovery_s:.0f} & {num(r.lstm_mae_all, 0)} & {num(r.rf_mae_all, 0)} & {num(r.stress_hr_z)} & {num(r.hr_z_at_stress_end)} & {r.baseline_hr_cv:.3f} & {r.rr_artifact_pct:.1f}" for r in t.itertuples()],
          size=r"\footnotesize")
    t = read("week11_error_correlates")
    fac = {"recovery_s": "Recovery duration", "baseline_hr_sd": "Baseline HR s.d.", "baseline_hr_cv": "Baseline HR CV", "baseline_eda_cv": "Baseline EDA CV",
           "rr_artifact_pct": "RR artefact rate", "stress_hr_z": "Mean HR $z$ in stress", "hr_z_at_stress_end": "HR $z$ at stress end", "recovery_motion": "Motion during recovery"}
    pv = t.pivot(index="factor", columns="target", values=["rho", "p"])
    table("week11_correlates", "Spearman correlation of subject characteristics with per-subject error and with recovery duration ($n=15$).", "tab:correlates", "lrrrrrr",
          ["Factor", "LSTM MAE", "$p$", "RF MAE", "$p$", "Duration", "$p$"],
          [f"{fac[f]} & " + " & ".join(f"{num(pv.loc[f, ('rho', x)], 2)} & {pval(pv.loc[f, ('p', x)])}" for x in ("lstm_mae_all", "rf_mae_all", "recovery_s")) for f in fac], size=r"\footnotesize")

    # ------------------------------------------------------------- week 12
    t = read("week12_shap_rf_importance")
    table("week12_shap", "Mean absolute SHAP value (s) of Random Forest features on held-out subjects, and the rank correlation between feature value and SHAP value.", "tab:shap", "lrrr",
          ["Feature", "All windows", "Active windows", "$\\rho$(value, SHAP)"],
          [f"\\texttt{{{esc(r.feature)}}} & {num(r.mean_abs_shap)} & {num(r.mean_abs_active)} & {num(r.spearman_value_vs_shap, 2)}" for r in t.itertuples()])
    t = read("week12_drivedb_records")
    table("week12_drives", "DriveDB recordings used. Recovery is computed with the WESAD rule relative to the first rest.", "tab:drives", "lrrrrrl",
          ["Record", "Rest HR", "Drive (min)", "Final rest (s)", "Recovery (s)", "Drive HR $z$", "Censored"],
          [f"{r.record} & {r.rest_hr:.1f} & {r.drive_min:.1f} & {r.horizon_s:.0f} & {r.recovery_s:.0f} & {num(r.mean_drive_hr_z)} & {'yes' if r.censored else 'no'}" for r in t.itertuples()])
    t = read("week12_crossdataset_summary")
    rows = []
    for ds in ("WESAD (LOSO)", "DriveDB"):
        g = t[t.dataset == ds].sort_values("mae_all")
        rows += [f"{ds} & {esc(r.model)} & {num(r.mae_all)} & {num(r.mae_active)} & {num(r.mae_recovered)} & {num(r.mae_active_pooled)} & {r.auroc_pooled:.2f}" for r in g.itertuples()]
        if ds.startswith("WESAD"):
            rows.append(r"\midrule")
    table("week12_cross", "Cross-dataset test with HR, EDA and RESP only, WESAD: windows up to 870~s after stress end. DriveDB: windows of the whole final rest (868--947~s).", "tab:cross", "llrrrrr",
          ["Dataset", "Model", "MAE all", "Active", "Recov.", "Act.\\ pooled", "AUROC pooled"], rows, size=r"\footnotesize", sep="4pt")
