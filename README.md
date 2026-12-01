# Stress recovery prediction on WESAD

Code for my B.E. thesis (BITS Pilani, K K Birla Goa Campus), supervised by Prof. Neena Goveas.

Most work on WESAD asks whether someone is stressed. I wanted to know how long it takes them to recover
afterwards. For each of the 15 subjects I find the moment their heart rate is back at baseline after the
Trier Social Stress Test. I then train models to predict, from a 60 s window of wearable data, how many
seconds of recovery are left, testing on subjects the model has never seen (leave-one-subject-out).

## Recovery time

A subject counts as recovered once the 30 s moving average of heart rate is within 1 SD of their own
baseline and stays there for 30 s. Everyone recovers under this rule. The median is 84 s, but the
range runs from 0 to 1035 s: ten subjects are done within two minutes and five take between 6 and 17 minutes.
Requiring skin conductance to recover as well only works for 6 of the 15 subjects, so the target uses
heart rate alone.

![Recovery durations](outputs/figures/recovery_durations.png)

## Results

The first round of models (weeks 4-8 in the code) looked good: the LSTM reached 37.7 s MAE. It was
predicting zero almost everywhere. About 90% of windows have a target of 0, so a constant 0 scores 35.8 s
and no model beat it. I rebuilt the evaluation (`src/protocol_v2.py`) around five changes:

- a fixed window range (30-1200 s after the stressor);
- class-balanced training;
- separate errors for windows where the subject is still recovering;
- pooled AUROC;
- a set of trivial baselines to compare against.

`src/audit_month2.py` shows what went wrong with the first version.

Corrected protocol, LOSO over 15 subjects, 3 seeds:

| Model | MAE (s) | MAE while recovering, pooled (s) | AUROC, pooled |
|---|---|---|---|
| Random Forest + HR latch | 44.5 | 211 | 0.99 |
| Random Forest + Kalman filter | 48.6 | 212 | 0.96 |
| Random Forest | 55.5 | 211 | 0.94 |
| HR rule (no learning) | 60.8 | 256 | 0.97 |
| XGBoost | 68.1 | 251 | 0.89 |
| Always predict 0 | 71.6 | 345 | 0.50 |
| LSTM / Transformer / TCN | 91.3 / 93.3 / 99.5 | 298 / 267 / 321 | 0.65 / 0.76 / 0.69 |

The HR latch sets the prediction to 0 once a causal version of the recovery rule has fired.
RF + latch is better than the HR rule in 11 of 15 subjects (p = 0.006, uncorrected). Per subject, it is
not significantly better than always predicting 0 (p = 0.43): it helps a lot on the slow recoverers and
costs a few seconds on the fast ones. With 15 subjects, the deep models did worse than the tree models.

![Model comparison](outputs/figures/v2_model_comparison.png)

Other things I tried:

- Online fine-tuning with a replay buffer: replay stops forgetting, but the next subject only improves by
  about 2 s.
- Kalman smoothing: 7-16 s lower MAE and much smoother predictions.
- Ablation: heart rate is essential (MAE goes from 55.5 to 139 s without it). EDA and respiration add
  almost nothing.
- Robustness: the RF copes with missing data but not with noise.
- SHAP: mean HR dominates.
- Transfer to DriveDB (driving instead of the TSST): the models rank windows reasonably (AUROC 0.82) but
  overestimate recovery, because recoveries there only take 0-79 s.

### Meditation

Half the WESAD subjects did a guided meditation before the stress test. The meditation group recovers a
bit faster on average, but nothing is significant: the medians are 80 vs 87 s, including with an
interrupted time series analysis. The difference goes away once stress reactivity is controlled for
(reactivity vs recovery time: Spearman rho = 0.81). Meditation is also confounded with the order of the
protocol. With 8 vs 7 subjects there is only 80% power for an effect of d ~ 1.7, so I'd call it
inconclusive rather than negative.

### Pilot recording

`collected_dataset/` has one Apple Watch session of a protocol I designed for a follow-up study:
baseline, exercise, break, then meditation. After 7 minutes, HR had levelled off about 13 bpm above
baseline, so the recovery phase in that protocol needs to be longer.

## Layout

```
src/
  config.py, wesad_loader.py, signal_processing.py, extract_signals.py   loading, R-peaks, cvxEDA, caching
  week1_explore.py ... week4_features_baselines.py    data, recovery target, alignment, RF/XGBoost
  week5_lstm.py ... week8_tuning_comparison.py        LSTM, TCN, Transformer, tuning (first protocol)
  audit_month2.py                                     re-scoring of the first results against baselines
  protocol_v2.py, month3_v2_models.py                 corrected protocol and all models under it
  week9_online_adaptation.py                          fine-tuning with replay
  week10_kalman.py                                    Kalman filter and HR latch
  week11_ablation_robustness.py, week11b_rf_robustness.py
  week12_interpret_crossdataset.py                    SHAP, attention, DriveDB
  groundtruth_sensitivity.py                          how the recovery times change with the rule's parameters
  meditation_groups.py, itsa_meditation.py, meditation_robustness.py
  pilot_applewatch.py
  run_month1.py, run_month2.py, run_month3.py         run each stage end to end
outputs/figures, outputs/tables                       everything the scripts produce
collected_dataset/                                    pilot recording
```

The file names follow the weekly plan the project was organised around.

## Running it

Python 3.12.

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Data is not included:

- WESAD (about 2.3 GB zipped): download it from the authors and unpack to `data/raw/WESAD/S2/S2.pkl`,
  `data/raw/WESAD/S3/S3.pkl`, and so on. S1 and S12 are not part of the dataset.
- DriveDB, only needed for `week12_interpret_crossdataset.py`: get records drive04-drive12, 15 and 16 from
  PhysioNet and put them in `data/external/drivedb/`.

Then run:

```
.venv/Scripts/python src/run_month1.py
.venv/Scripts/python src/run_month2.py
.venv/Scripts/python src/run_month3.py
```

Signal extraction is cached in `data/processed/`, and model predictions are cached in `outputs/results/`,
so only the first run is slow. A cold `run_month3.py` takes 2-3 hours on 16 CPU threads; everything runs on CPU.

## Data credits

- WESAD: Schmidt et al., "Introducing WESAD, a multimodal dataset for wearable stress and affect detection",
  ICMI 2018.
- DriveDB: Healey and Picard, "Detecting stress during real-world driving tasks using physiological
  sensors", IEEE T-ITS 2005, via PhysioNet.
