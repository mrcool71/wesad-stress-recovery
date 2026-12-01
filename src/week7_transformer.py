"""Week 7 - Cross-Modality Transformer.

Lightweight Transformer encoder (2 layers, 4 heads, sinusoidal positional
encoding) over the same (L=60s, 6-feature) windows and nested-LOSO protocol
as Weeks 5-6. Also extracts attention weights for two example subjects to
show which part of the window (late-stress vs. early-recovery) the model
leans on.
"""
import sys
import math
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
from torch_datasets import N_FEATURES, WESADSequenceDataset, build_all_sequences, nested_loso_splits
from week5_lstm import run_nested_loso

torch.manual_seed(42)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerRegressor(nn.Module):
    def __init__(self, n_features=N_FEATURES, d_model=32, n_heads=4, n_layers=2,
                  dim_ff=64, dropout=0.2, seq_len=60):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=seq_len + 1)
        self.self_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            for _ in range(n_layers)
        ])
        self.ff_layers = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, dim_ff), nn.ReLU(), nn.Linear(dim_ff, d_model))
            for _ in range(n_layers)
        ])
        self.norm1_layers = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.norm2_layers = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, 1)
        self.last_attn_weights = None

    def forward(self, x, return_attn=False):
        h = self.input_proj(x)
        h = self.pos_enc(h)
        attn_maps = []
        for attn, ff, norm1, norm2 in zip(self.self_attn_layers, self.ff_layers,
                                            self.norm1_layers, self.norm2_layers):
            attn_out, attn_weights = attn(h, h, h, need_weights=True, average_attn_weights=True)
            h = norm1(h + self.dropout(attn_out))
            ff_out = ff(h)
            h = norm2(h + self.dropout(ff_out))
            attn_maps.append(attn_weights)
        pooled = h.mean(dim=1)
        out = self.head(pooled)
        if return_attn:
            self.last_attn_weights = attn_maps
        return out


def plot_attention_heatmap(model, subject_data, subjects, out_path):
    fig, axes = plt.subplots(1, len(subjects), figsize=(6 * len(subjects), 5))
    if len(subjects) == 1:
        axes = [axes]
    for ax, sid in zip(axes, subjects):
        X, y, t_end = subject_data[sid]
        mid = len(X) // 2
        x = torch.from_numpy(X[mid:mid + 1])
        with torch.no_grad():
            model(x, return_attn=True)
        attn = model.last_attn_weights[-1][0].numpy()  # last layer, first (only) sample: (seq_len, seq_len)
        im = ax.imshow(attn, cmap="viridis", aspect="auto")
        ax.set_title(f"{sid}: last-layer self-attention\n(window ending at t={t_end[mid]}s)")
        ax.set_xlabel("key time step (within 60s window)")
        ax.set_ylabel("query time step")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Transformer self-attention weights (which time steps the model relies on)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[week7] saved {out_path}")


if __name__ == "__main__":
    print("[week7] building sequence windows for all subjects ...")
    subject_data = build_all_sequences()
    usable_subjects = [s for s in SUBJECTS if s in subject_data]

    print("[week7] running nested LOSO for Transformer (2 layers, 4 heads) ...")
    results, all_preds = run_nested_loso(subject_data, usable_subjects, lambda: TransformerRegressor())
    results.to_csv(OUT_TABLES / "week7_transformer_per_subject_mae.csv", index=False)

    overall_mae = np.average(results["mae_s"], weights=results["n_windows"])
    print(f"[week7] Transformer overall LOSO MAE = {overall_mae:.1f}s "
          f"(per-subject mean {results['mae_s'].mean():.1f} +/- {results['mae_s'].std():.1f}, "
          f"mean train time {results['train_time_s'].mean():.1f}s)")

    summary = pd.DataFrame([{"model": "Transformer", "overall_mae_s": overall_mae,
                               "mean_per_subject_mae_s": results["mae_s"].mean(),
                               "std_per_subject_mae_s": results["mae_s"].std(),
                               "mean_train_time_s": results["train_time_s"].mean()}])
    summary.to_csv(OUT_TABLES / "week7_transformer_summary.csv", index=False)

    # Train one full model on all-but-two subjects to extract attention weights for illustration.
    example_subjects = usable_subjects[:2]
    attn_train_sids = [s for s in usable_subjects if s not in example_subjects]
    train_ds = WESADSequenceDataset(subject_data, attn_train_sids)
    val_ds = WESADSequenceDataset(subject_data, [example_subjects[0]])
    from torch_datasets import train_with_early_stopping
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256)
    attn_model = TransformerRegressor()
    attn_model, _, _ = train_with_early_stopping(attn_model, train_loader, val_loader,
                                                    max_epochs=30, patience=4)
    plot_attention_heatmap(attn_model, subject_data, example_subjects,
                             OUT_FIGURES / "week7_attention_heatmap.png")
    print("[week7] done.")
