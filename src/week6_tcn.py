"""Week 6 - Temporal Convolutional Network (TCN).

Dilated causal convolutions with residual connections (dilations
1/2/4/8/16 -> receptive field 63 >= the 60-step window), same nested-LOSO
protocol, same (L=60s, 6-feature) windows and target as Week 5. Compares
training speed and MAE against the LSTM.
"""
import sys
import time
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

from config import OUT_FIGURES, OUT_TABLES, SUBJECTS
from torch_datasets import N_FEATURES, build_all_sequences
from week5_lstm import run_nested_loso

torch.manual_seed(42)


class Chomp1d(nn.Module):
    """Removes the extra right-side padding so a 'same'-padded causal conv stays causal."""

    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size] if self.chomp_size > 0 else x


class TemporalBlock(nn.Module):
    def __init__(self, n_in, n_out, kernel_size, dilation, dropout=0.2):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(n_in, n_out, kernel_size, padding=pad, dilation=dilation),
            Chomp1d(pad),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(n_out, n_out, kernel_size, padding=pad, dilation=dilation),
            Chomp1d(pad),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCNRegressor(nn.Module):
    def __init__(self, n_features=N_FEATURES, channels=(32, 32, 32, 32, 32),
                 kernel_size=3, dropout=0.2):
        super().__init__()
        layers = []
        n_prev = n_features
        for i, n_ch in enumerate(channels):
            dilation = 2 ** i
            layers.append(TemporalBlock(n_prev, n_ch, kernel_size, dilation, dropout))
            n_prev = n_ch
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Linear(n_prev, 1)
        receptive_field = 1 + 2 * (kernel_size - 1) * sum(2 ** i for i in range(len(channels)))
        self.receptive_field = receptive_field

    def forward(self, x):
        # x: (batch, seq_len, features) -> conv1d wants (batch, features, seq_len)
        x = x.transpose(1, 2)
        out = self.tcn(x)
        last = out[:, :, -1]
        return self.head(last)


if __name__ == "__main__":
    print("[week6] building sequence windows for all subjects ...")
    subject_data = build_all_sequences()
    usable_subjects = [s for s in SUBJECTS if s in subject_data]

    model = TCNRegressor()
    print(f"[week6] TCN receptive field = {model.receptive_field} steps (window length = 60)")

    print("[week6] running nested LOSO for TCN (dilated causal residual blocks) ...")
    results, all_preds = run_nested_loso(subject_data, usable_subjects, lambda: TCNRegressor())
    results.to_csv(OUT_TABLES / "week6_tcn_per_subject_mae.csv", index=False)

    overall_mae = np.average(results["mae_s"], weights=results["n_windows"])
    print(f"[week6] TCN overall LOSO MAE = {overall_mae:.1f}s "
          f"(per-subject mean {results['mae_s'].mean():.1f} +/- {results['mae_s'].std():.1f}, "
          f"mean train time {results['train_time_s'].mean():.1f}s)")

    summary = pd.DataFrame([{"model": "TCN", "overall_mae_s": overall_mae,
                               "mean_per_subject_mae_s": results["mae_s"].mean(),
                               "std_per_subject_mae_s": results["mae_s"].std(),
                               "mean_train_time_s": results["train_time_s"].mean()}])
    summary.to_csv(OUT_TABLES / "week6_tcn_summary.csv", index=False)

    # --- MAE and training-speed comparison against Week 5's LSTM ---
    lstm_summary = pd.read_csv(OUT_TABLES / "week5_lstm_summary.csv")
    combined = pd.concat([lstm_summary, summary], ignore_index=True)
    combined.to_csv(OUT_TABLES / "week6_lstm_vs_tcn_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].bar(combined["model"], combined["overall_mae_s"], color=["tab:blue", "tab:orange"])
    axes[0].set_ylabel("overall LOSO MAE (s)")
    axes[0].set_title("Prediction accuracy")
    for i, v in enumerate(combined["overall_mae_s"]):
        axes[0].text(i, v, f"{v:.1f}s", ha="center", va="bottom")

    axes[1].bar(combined["model"], combined["mean_train_time_s"], color=["tab:blue", "tab:orange"])
    axes[1].set_ylabel("mean training time per LOSO fold (s)")
    axes[1].set_title("Training speed")
    for i, v in enumerate(combined["mean_train_time_s"]):
        axes[1].text(i, v, f"{v:.1f}s", ha="center", va="bottom")

    fig.suptitle("LSTM vs. TCN - accuracy and training-speed comparison")
    fig.tight_layout()
    out = OUT_FIGURES / "week6_lstm_vs_tcn_mae_and_speed.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[week6] saved {out}")
    print("[week6] done.")
