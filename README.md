# WESAD Recovery: Months 1-3

> **Corrections (Month 3 audit) - read first.** The Month 1/2 results below are kept as they were
> produced, but three of their conclusions do not hold:
> 1. **No Month 1/2 model beats predicting 0.** 90% of the windows have target 0; a constant 0 scores
>    35.8 s MAE (33.3 s on the Week-4 windows) vs. 37.7 s for the "best" LSTM, whose largest prediction
>    for any window is 26 s. The 80-100 s target in the plan is not a meaningful bar.
> 2. **Week 8 never applied the tuned learning rate** (`run_nested_loso` had no `lr` argument; now fixed).
>    "Tuning barely moved either model" was therefore not tested.
> 3. **The Week-7 attention is nearly uniform**, not a "narrow band of time steps".
>
> `docs/FINDINGS.pdf` predates this and repeats the old claims, including that the meditation effect is
> "convincing"; `thesis_overleaf/` supersedes it. See `src/audit_month2.py` and thesis chapter 7.

Implements Weeks 1-8 of the thesis plan on the WESAD dataset, plus two
advisor-requested add-ons: a meditation-recovery comparison (Month 1) and an
Interrupted-Time-Series-Analysis (ITSA) re-analysis of the same question
(Month 2). See `docs/FINDINGS.pdf` for the consolidated
write-up with all diagrams and inferences to date.

## Month 1: Data Curation, Recovery Ground-Truth, and Classical Baselines

Weeks 1-4: data curation, `T_recovered` ground truth, classical RF/XGBoost
baselines, plus an added analysis of meditation's impact on recovery
(advisor request, see below).

## Setup

```
python -m venv .venv
./.venv/Scripts/pip install -r requirements.txt
./.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

(torch is installed separately, CPU-only build, for Month 2's Weeks 5-8 —
see `requirements.txt` for why it's not just in the main install list.)

The WESAD dataset (~2.25 GB) is downloaded to `data/raw/WESAD.zip` and
extracted to `data/raw/WESAD/S2/S2.pkl`, `data/raw/WESAD/S3/S3.pkl`, etc.
(15 subjects: S2-S11, S13-S17; S1 and S12 were excluded by the WESAD authors
due to sensor malfunctions.)

## Running

```
./.venv/Scripts/python src/run_month1.py
```

or run each week individually (`src/week1_explore.py`, `src/week2_...py`, ...).
Each script can also be re-run standalone; expensive signal processing
(R-peak detection, cvxEDA decomposition, respiration peaks) is cached per
subject in `data/processed/{subject}_extract.npz` so it only runs once.

## Pipeline

- **Week 1** (`week1_explore.py`): loads all subjects, summarizes sampling
  rates / label durations, plots S2's full recording with condition labels
  overlaid. -> `outputs/tables/week1_dataset_summary.csv`,
  `outputs/figures/week1_S2_overview.png`
- **Week 2** (`week2_recovery_ground_truth.py`): detects TSST stress end
  (last sample labelled 2) and `T_recovered` — the first moment after stress
  where the 30-s moving average of both HR (from chest ECG, via NeuroKit2)
  and EDA tonic (from chest EDA, via cvxEDA) stays within ±1σ of the
  subject's own baseline for ≥30 s. -> `outputs/tables/week2_recovery_ground_truth.csv`,
  validation plots for the first 4 subjects.
- **Week 3** (`week3_align_normalize.py`): builds a 1 Hz per-subject table
  (`time, HR, EDA, RESP, TEMP, ACC_mag, label`) — HR/RESP from chest
  (higher-fidelity ECG/respiration belt), EDA/TEMP/ACC_mag from wrist (the
  practical wearable channels) — then applies subject-wise baseline Z-score
  normalization (μ, σ from the baseline segment only). ->
  `data/processed/{subject}_aligned_normalized.csv`.
- **Week 4** (`week4_features_baselines.py`): 60-s/5-s sliding-window
  features (HR mean/std/RMSSD/pNN50, EDA tonic mean/slope + phasic peak
  count, respiration-rate variability, mean ACC magnitude), target
  `y = max(T_recovered - window_end, 0)`, Random Forest + XGBoost regressors
  under Leave-One-Subject-Out CV. -> per-subject MAE, feature importance,
  `outputs/tables/week4_model_summary.csv`.

## Meditation-related impact on recovery parameters (advisor request)

WESAD's protocol order was counterbalanced: after the baseline, subjects
either did **Stress → Meditation → Amusement → Meditation**, or
**Amusement → Meditation → Stress → Meditation**. So about half the cohort
had a guided meditation session immediately before the stress test, and half
went straight from baseline into stress. `meditation_groups.py` recovers this
split directly from each subject's own label sequence (no external metadata
needed):

- **Group A** — a meditation segment (label 4) immediately precedes stress
  (label 2).
- **Group B** — stress follows baseline (label 1) directly.

It then reports:
1. Group A vs B comparison (Mann-Whitney U) on recovery duration
   (`T_recovered - stress_end`) and on stress-phase peak HR/EDA-tonic
   z-scores. -> `outputs/tables/meditation_group_comparison.csv`
2. Aligned recovery-trajectory plot (mean ± SE of z-scored HR and EDA
   tonic, time-locked to stress end) for both groups. ->
   `outputs/figures/meditation_group_recovery_curves.png`
3. Whether adding a binary `meditation_before_stress` flag to the Week 4
   feature set changes LOSO MAE or ranks highly in feature importance. ->
   `outputs/tables/meditation_flag_mae_comparison.csv`,
   `outputs/tables/meditation_flag_feature_importance.csv`

Caveat: this is an observational, not randomized, split (protocol order was
counterbalanced for the original stress/amusement study, not designed as a
meditation trial), and n≈7-8 per group, so treat p-values as exploratory
signal rather than confirmatory evidence.

## Results (this run, 15/15 subjects)

**Recovery ground truth.** Validating the plan's literal "HR AND EDA-tonic
both within ±1σ of baseline" criterion across all 15 subjects (not just the
suggested 3-4) surfaced a real methodological issue: a resting person's EDA
tonic level is often nearly flat (baseline std as low as 0.6% of the mean for
some subjects), so a raw ±1σ band on EDA tonic is either trivially loose or
essentially unreachable. Under the strict joint criterion, only 6/15 subjects
"recover" within the recording; end-of-recording EDA-tonic z-scores are as
high as 20+ for the rest — consistent with the known physiology that
electrodermal (sympathetic) recovery is much slower than cardiac
(parasympathetic) recovery. Two fixes are applied and documented in
`week2_recovery_ground_truth.py`: (1) baseline std is floored at 5% of the
baseline mean, and (2) **T_recovered used as the regression target is
HR-based** (well-defined for all 15 subjects, median duration 80s, matching
the plan's own expected "~80-100s MAE"); the strict joint criterion is kept
as a reported diagnostic column, and EDA tonic dynamics still feed Week 4 as
features (mean, slope), just not as the target-defining gate.

**Week 4 baselines (LOSO CV, 6,951 windows across 15 subjects):**

| Model | Overall MAE | Per-subject MAE (mean ± std) |
|---|---|---|
| Random Forest | 47.7 s | 46.1 s ± 49.7 s |
| XGBoost | 50.3 s | 49.4 s ± 44.7 s |

Both beat the plan's ~80-100s expectation. Top features: `HR_mean`, then
`EDA_tonic_slope` and `EDA_tonic_mean` — i.e. the model leans on chest HR
level plus the EDA tonic trend, matching the physiological picture above.

**Meditation-before-stress (Group A, n=8) vs no meditation (Group B, n=7):**

| Metric | Group A mean (median) | Group B mean (median) | Mann-Whitney p |
|---|---|---|---|
| Recovery duration (s) | 151 (80) | 399 (87) | 0.52 |
| Peak HR during stress (z) | 8.3 (7.9) | 10.0 (12.0) | 0.54 |
| Peak EDA tonic during stress (z) | 19.8 (12.1) | 16.5 (5.2) | 0.23 |
| Mean HR during stress (z) | 3.2 (3.2) | 5.4 (5.6) | 0.46 |

None reach significance at n=7-8/group — expected at this sample size — but
the time-aligned trajectory plot
(`outputs/figures/meditation_group_recovery_curves.png`) shows a visually
clear pattern: Group A's mean HR z-score drops back inside the baseline band
within ~60-100s of stress ending and stays there, while Group B's stays
around z≈2 for the full 600s window shown. The group means for recovery
duration are pulled apart mainly by three slow-recovering Group-B subjects
(S11: 1035s, S16: 934s, S14: 595s) rather than a uniform shift — worth
flagging as a specific pattern to look at further, not a clean group effect.
Adding a `meditation_before_stress` flag to the Week 4 features did not
improve LOSO MAE (47.7s -> 48.5s) and ranked 6th of 10 in importance — its
signal is mostly already captured by the HR/EDA features themselves.

All numbers reproduce from `outputs/tables/`, `outputs/figures/`, and
`outputs/results/` after running `src/run_month1.py`.

## Month 2: Deep Sequence Models + ITSA Meditation Analysis

### ITSA-based meditation recovery analysis (professor request)

The professor sent an article on Interrupted Time Series Analysis (ITSA) —
a causal-inference method that estimates an intervention's effect as
*observed vs. counterfactual* (the pre-intervention trend extrapolated
forward), rather than a naive pre/post mean difference — and asked us to try
it on the WESAD data. `src/itsa_meditation.py` re-runs the meditation
question through this lens: it treats "stress ends" (`stress_end_s`) as a
clean, known intervention, fits a segmented regression per subject

```
y_t = β0 + β1·t + β2·E_t + β3·(t - t0)·E_t + ε_t
```

on the HR and EDA-tonic z-score series (`t` = seconds relative to
stress end, `E_t` = 0 during the TSST stress phase / 1 during the following
600s of recovery), and extracts β2 (immediate level change at T0) and β3
(recovery-rate slope) per subject. Deterministic diagnostics are computed
*before* trusting any regression output, per the article's "a prompt is a
wishlist, you need a checklist" argument:

- **Stationarity** (ADF + KPSS on the pre-period): 13/15 subjects' HR series
  and all 15 EDA-tonic series were routed NON-STATIONARY — expected, since
  the stress phase itself is a rising trend, not noise around a fixed mean.
- **Autocorrelation** (Durbin-Watson + Ljung-Box on pre-trend residuals):
  **30/30** subject-signal series were routed to HAC (Newey-West) standard
  errors — 1Hz physiological data is essentially always serially correlated,
  so every regression here uses autocorrelation-robust SEs, not plain OLS.
- **Pre-trend R²** and **pre-T0 excursion z** (counterfactual-continuity and
  no-anticipation guards) are reported per subject in
  `outputs/tables/itsa_diagnostics.csv` and visualised in
  `outputs/figures/itsa_diagnostics_summary.png`.

**Group A (meditation before stress, n=8) vs Group B (no meditation, n=7),
on the fitted HR coefficients:**

| Coefficient | Group A mean (median) | Group B mean (median) | Mann-Whitney p |
|---|---|---|---|
| β2 — level change at T0 | -2.00 (-1.74) | -1.33 (-1.65) | 0.54 |
| β3 — recovery-rate slope | -0.00094 (-0.0014) | +0.00051 (-0.00010) | 0.78 |

Same conclusion as Month 1's simpler comparison: **no statistically
significant group difference at n=7-8/group** (expected at this sample
size). But `outputs/figures/itsa_group_mean_counterfactual.png` — which
plots each group's *mean observed trajectory against its own mean
counterfactual* — shows the same visually consistent pattern Month 1 found:
Group A's observed HR falls back to baseline (and below its counterfactual)
within ~60-100s and stays there, while Group B's observed HR stays well
above its counterfactual (z≈2) for the full 600s window. A genuine
limitation of the linear segmented-regression specification used here: a
single straight-line β3 slope over a 600s window is a poor summary of a
recovery curve that actually drops fast and then plateaus (the article
itself flags this — "when the true counterfactual bends, the linear
extrapolation doesn't fail loudly, it quietly overestimates/underestimates
the effect"). A decay- or ramp-shaped exposure (`E_t`), rather than a step,
would likely fit this non-linear shape better and is a natural next step,
not implemented here.

**Bottom line on "does meditation help recovery happen earlier?"**: two
independent analyses (Month 1's threshold-crossing `T_recovered` comparison,
and this ITSA segmented regression) agree that there is a consistent,
visually clear directional signal — meditation-before-stress subjects'
mean HR trajectory returns to baseline faster and stays there — but neither
reaches statistical significance at n≈7-8/group, and in both analyses the
group-level effect is driven by a handful of slow-recovering Group-B
subjects (S11, S14, S16) rather than a uniform shift across all subjects.
Treat this as suggestive, not confirmatory, evidence, exactly as both
methods' own diagnostics recommend at this sample size.

Reproduce with `.venv/Scripts/python src/itsa_meditation.py`. Outputs:
`outputs/tables/itsa_diagnostics.csv`, `itsa_subject_coefficients.csv`,
`itsa_group_comparison.csv`; `outputs/figures/itsa_counterfactual_examples.png`,
`itsa_diagnostics_summary.png`, `itsa_group_effect_comparison.png`,
`itsa_group_mean_counterfactual.png`.

### Weeks 5-8: Deep Sequence Models for Recovery Trajectory

Same Week-4 regression target (`y = max(T_recovered - window_end, 0)`), now
predicted from raw (60s, 6-feature) sequences — `HR_z, EDA_z, RESP_z,
TEMP_z, ACC_mag_z, label` from the Week-3 aligned/normalized tables —
instead of hand-engineered window statistics. All three architectures share
the same nested-LOSO protocol (`src/torch_datasets.py`): for each of the 15
subjects as the outer test fold, one other subject is held out purely for
early stopping, the remaining 13 train the model. PyTorch, CPU-only
(`pip install torch --index-url https://download.pytorch.org/whl/cpu`).

- **Week 5** (`week5_lstm.py`): 2-layer LSTM (64→32, dropout 0.2) → dense(1).
- **Week 6** (`week6_tcn.py`): TCN, dilated causal residual blocks
  (receptive field 125 steps ≥ the 60-step window).
- **Week 7** (`week7_transformer.py`): 2-layer Transformer encoder (4 heads,
  sinusoidal positional encoding), plus attention-weight heatmaps.
- **Week 8** (`week8_tuning_comparison.py`): hyperparameter tuning (learning
  rate, hidden size, sequence length) for the top-2 architectures by Week
  5-7 LOSO MAE, screened on a 5-subject outer-fold subsample and re-run with
  the full 15-fold nested LOSO for the reported numbers (an explicit
  compute trade-off — see the script's docstring). Saves the best checkpoint
  to `outputs/models/`.

**Results (nested LOSO, 15 subjects, untuned default configs):**

| Model | Overall MAE | Per-subject MAE (mean ± std) | Mean train time / fold |
|---|---|---|---|
| LSTM (Week 5) | 37.7 s | 34.6 s ± 59.0 s | 18.7 s |
| TCN (Week 6) | 54.0 s | 53.6 s ± 53.6 s | 48.1 s |
| Transformer (Week 7) | 39.9 s | 37.6 s ± 57.7 s | 107.4 s |

Both LSTM and the Transformer **beat the Month-1 classical baseline**
(RF 47.7s / XGB 50.3s) out of the box, with the LSTM the strongest and
cheapest to train. The TCN underperforms the classical baseline here and
is the slowest to train per fold — with only 15 subjects and ~7,000
windows total, its larger effective capacity (5 stacked dilated residual
blocks) doesn't have enough data to earn an advantage over the simpler
recurrent model. As with Week 4, error is dominated by a handful of
atypical, slow-recovering subjects (e.g. S11, S16) that every architecture
struggles with regardless of inductive bias — see
`outputs/figures/week5_lstm_pred_vs_actual.png` for a direct look at where
the LSTM tracks the recovery countdown well (S2, S3, S4) vs. where it
misses a long, slow ramp entirely (S5). The Week-7 attention heatmaps
(`outputs/figures/week7_attention_heatmap.png`) show the Transformer
consistently keying on a narrow band of time steps within each 60s window
rather than spreading attention evenly — i.e. it has learned to treat a
specific part of the window as most informative, not just averaging.

**Week 8 tuning results** — hyperparameter search (learning rate, hidden
size, sequence length) over the top-2 architectures (LSTM, Transformer),
screened on a 5-subject outer-fold subsample then re-run with the full
15-fold nested LOSO:

| Model | Overall MAE | Config |
|---|---|---|
| LSTM (tuned) | 38.2 s | hidden=(64,32), lr=5e-4, seq_len=60 |
| Transformer (tuned) | 39.8 s | hidden=(32,), lr=5e-4, seq_len=60 |

**Tuning barely moved either model** (LSTM: 37.7s → 38.2s, Transformer:
39.9s → 39.8s, both within run-to-run noise) — the winning "tuned" configs
are essentially the same as the untuned defaults, just a lower learning
rate. This itself is a finding: at 15 subjects, LOSO error is dominated by
a handful of structurally atypical subjects (S11, S14, S16 recur as the
worst-predicted across *every* architecture, with 140-190s errors), not by
under-tuned model capacity — no amount of hidden-size/learning-rate tuning
fixes a subject whose recovery pattern is genuinely unlike the training
set's other 14. See `outputs/tables/week8_tuning_results.csv` for the full
grid and `outputs/figures/week8_final_model_comparison.png` below for the
complete picture:

![Week 8 final model comparison](outputs/figures/week8_final_model_comparison.png)

**Final ranking (overall LOSO MAE): LSTM (37.7s) < LSTM tuned (38.2s) <
Transformer tuned (39.8s) < Transformer (39.9s) < RF (47.7s) < XGB (50.3s)
< TCN (54.0s).** The plain default-config LSTM is the best model overall
in this project — a useful, slightly humbling result: neither more
architectural sophistication (TCN, Transformer) nor hyperparameter tuning
beat the simplest recurrent baseline once the classical Week-4 baseline was
already this strong. The tuned-LSTM checkpoint is saved to
`outputs/models/best_model_LSTM.pt` as the starting point for Month 3's
online-adaptation phase.

Reproduce all of Month 2 with `.venv/Scripts/python src/run_month2.py`.


## Month 3: Audit, Corrected Protocol, Weeks 9-12

```
./.venv/Scripts/python -m pip install shap wfdb
./.venv/Scripts/python src/run_month3.py            # cold run ~2-3 h on 16 threads; cached afterwards
./.venv/Scripts/python src/build_thesis_assets.py   # thesis figures + LaTeX tables
```

DriveDB (PhysioNet, records drive04-drive12, 15, 16) goes to `data/external/drivedb/`.

**Corrected protocol** (`src/protocol_v2.py`): fixed horizon (windows ending 30-1200 s after stress end),
no protocol label as input, z clipped to +-10, 3 stratified validation subjects, class-balanced Huber
training, metrics split into active (y>0) / recovered, pooled AUROC, trivial baselines, 3 seeds.

| Model (LOSO, macro over 15 subjects) | MAE all | Active MAE (pooled) | AUROC (pooled) |
|---|---|---|---|
| Random Forest + causal HR latch | **44.5 s** | 211 s | 0.99 |
| Random Forest | 55.5 s | 211 s | 0.94 |
| HR rule + mean residual (no learning) | 60.8 s | 256 s | 0.97 |
| XGBoost | 68.1 s | 251 s | 0.89 |
| Median countdown | 71.1 s | 341 s | 0.57 |
| Always zero | 71.6 s | 345 s | 0.50 |
| LSTM / Transformer / TCN | 91.3 / 93.3 / 99.5 s | 298 / 267 / 321 s | 0.65 / 0.76 / 0.69 |

RF+latch beats the HR rule (11/15 subjects, p = 0.006 uncorrected) but not "always zero" per subject
(p = 0.43). Deep models are worse than zero on overall MAE.

- **Ground-truth sensitivity** (`groundtruth_sensitivity.py`): S10's 346 s is an artefact of the two-sided
  band (HR is *below* baseline); slow recoveries change 2-3x with a 60 s hold.
- **Week 9** (`week9_online_adaptation.py`): fine-tuning at 1e-5 + replay improves the next subject by 2.3 s
  (p = 0.035, uncorrected); replay prevents forgetting; no gain in a prequential stream.
- **Week 10** (`week10_kalman.py`): Kalman lowers MAE by 7-16 s and jitter 4-12x; for the networks that gain
  comes mostly from the prior.
- **Week 11** (`week11_ablation_robustness.py`, `week11b_rf_robustness.py`): HR indispensable
  (55.5 -> 139.1 s without), EDA adds ~3 s; RF tolerant to missing data, sensitive to noise.
- **Week 12** (`week12_interpret_crossdataset.py`): SHAP = mean HR dominates; attention entropy 0.90 / 0.999 of
  uniform; DriveDB: AUROC 0.82 (RF), but recoveries there are 0-79 s and only 25 of 1573 windows are active.
- **Meditation** (`meditation_robustness.py`): no significant difference in any analysis; stress reactivity
  predicts duration (rho = 0.81, p = 0.0003) and removes the group effect (p = 0.44 -> 0.93); meditation is
  confounded with amusement and ~21 min of lab time; 80% power only for d ~ 1.7. **Inconclusive.**
- **Own-data pilot** (`pilot_applewatch.py`): see `collected_dataset/README.md` - only P1 sequence A is a
  verified recording.

The thesis (LaTeX, Overleaf-ready) is in `thesis_overleaf/`; `thesis_overleaf.zip` is the upload.
