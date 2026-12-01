"""Week 5 - Deep learning data pipeline and LSTM prototype.

2-layer LSTM (64 -> 32 units, dropout) -> dense(1) regression head,
predicting the same target as Week 4 (seconds remaining to T_recovered),
now from raw (L=60s, 6-feature) sequences instead of hand-engineered
window statistics.

Nested Leave-One-Subject-Out: for each of the 15 subjects as the outer test
fold, one other subject is held out as an inner validation subject purely
for early stopping (see torch_datasets.nested_loso_splits); the remaining
13 subjects train the model. Reports per-subject MAE and plots predicted vs.
actual recovery curves for a few test subjects.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

from config import OUT_FIGURES, OUT_RESULTS, OUT_TABLES, SUBJECTS
from torch_datasets import (N_FEATURES, WESADSequenceDataset, build_all_sequences,
                              nested_loso_splits, predict, train_with_early_stopping)

torch.manual_seed(42)
BATCH_SIZE = 256
MAX_EPOCHS = 30
PATIENCE = 4


class LSTMRegressor(nn.Module):
    def __init__(self, n_features=N_FEATURES, h1=64, h2=32, dropout=0.2):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, h1, batch_first=True)
        self.lstm2 = nn.LSTM(h1, h2, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(h2, 1)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out, (h_n, _) = self.lstm2(out)
        last = h_n[-1]
        return self.head(self.dropout(last))


def run_nested_loso(subject_data: dict, subjects: list, model_ctor, lr: float = 1e-3):
    rows = []
    all_preds = {}
    for train_sids, val_sid, test_sid in nested_loso_splits(subjects):
        if test_sid not in subject_data:
            continue
        train_sids = [s for s in train_sids if s in subject_data]
        if val_sid not in subject_data or not train_sids:
            continue

        train_ds = WESADSequenceDataset(subject_data, train_sids)
        val_ds = WESADSequenceDataset(subject_data, [val_sid])
        test_ds = WESADSequenceDataset(subject_data, [test_sid])
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

        model = model_ctor()
        model, best_val, train_time_s = train_with_early_stopping(
            model, train_loader, val_loader, lr=lr, max_epochs=MAX_EPOCHS, patience=PATIENCE)
        preds = predict(model, test_loader)
        y_true = subject_data[test_sid][1]
        mae = mean_absolute_error(y_true, preds)
        rows.append({"subject": test_sid, "val_subject": val_sid, "mae_s": mae,
                      "n_windows": len(y_true), "train_time_s": train_time_s})
        all_preds[test_sid] = (subject_data[test_sid][2], y_true, preds)
        print(f"  test={test_sid} val={val_sid}: MAE={mae:.1f}s ({len(y_true)} windows, "
              f"{train_time_s:.1f}s train)")
    return pd.DataFrame(rows), all_preds


def plot_pred_vs_actual(all_preds: dict, subjects_to_plot: list, out_path: Path, title: str):
    fig, axes = plt.subplots(len(subjects_to_plot), 1, figsize=(10, 3 * len(subjects_to_plot)), sharex=False)
    if len(subjects_to_plot) == 1:
        axes = [axes]
    for ax, sid in zip(axes, subjects_to_plot):
        if sid not in all_preds:
            continue
        t_end, y_true, y_pred = all_preds[sid]
        ax.plot(t_end, y_true, label="Actual (T_recovered - t)", color="tab:blue")
        ax.plot(t_end, y_pred, label="Predicted", color="tab:orange", linestyle="--")
        ax.set_title(f"{sid}: predicted vs. actual recovery countdown")
        ax.set_ylabel("seconds remaining")
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[week5] saved {out_path}")


if __name__ == "__main__":
    print("[week5] building sequence windows for all subjects ...")
    subject_data = build_all_sequences()
    usable_subjects = [s for s in SUBJECTS if s in subject_data]
    print(f"[week5] {len(usable_subjects)}/{len(SUBJECTS)} subjects usable, "
          f"{sum(len(y) for _, y, _ in subject_data.values())} total windows")

    print("[week5] running nested LOSO for LSTM (64->32, dropout 0.2) ...")
    results, all_preds = run_nested_loso(subject_data, usable_subjects,
                                           lambda: LSTMRegressor())
    results.to_csv(OUT_TABLES / "week5_lstm_per_subject_mae.csv", index=False)

    overall_mae = np.average(results["mae_s"], weights=results["n_windows"])
    print(f"[week5] LSTM overall LOSO MAE = {overall_mae:.1f}s "
          f"(per-subject mean {results['mae_s'].mean():.1f} +/- {results['mae_s'].std():.1f})")

    summary = pd.DataFrame([{"model": "LSTM", "overall_mae_s": overall_mae,
                               "mean_per_subject_mae_s": results["mae_s"].mean(),
                               "std_per_subject_mae_s": results["mae_s"].std(),
                               "mean_train_time_s": results["train_time_s"].mean()}])
    summary.to_csv(OUT_TABLES / "week5_lstm_summary.csv", index=False)

    example_subjects = usable_subjects[:4]
    plot_pred_vs_actual(all_preds, example_subjects, OUT_FIGURES / "week5_lstm_pred_vs_actual.png",
                          "LSTM predicted vs. actual recovery countdown (nested LOSO)")

    pd.concat([pd.DataFrame({"subject": sid, "t_end": t, "y_true": yt, "y_pred": yp})
               for sid, (t, yt, yp) in all_preds.items()], ignore_index=True
              ).to_csv(OUT_RESULTS / "week5_lstm_predictions.csv", index=False)
    print("[week5] done.")
