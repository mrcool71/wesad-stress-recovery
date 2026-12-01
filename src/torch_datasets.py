"""Shared sequence-window builder and nested-LOSO helpers for Month 2
(Weeks 5-8: LSTM, TCN, Transformer, tuning).

Reuses the Week 3 per-subject aligned/normalized tables
(data/processed/{subject}_aligned_normalized.csv) as the sequence source:
columns HR_z, EDA_z, RESP_z, TEMP_z, ACC_mag_z, label are the plan's "6
features" (the DataFrame's non-time columns). Reuses Week 2's T_recovered
(compute_recovery) for the same regression target Week 4 used:
y = max(T_recovered - window_end, 0).

Windows start 30s before stress end (last 30s of stress for context, per
the Week 5 spec) through n - L, stride 5s.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import DATA_PROCESSED, SUBJECTS
from week2_recovery_ground_truth import compute_recovery

SEQ_FEATURE_COLS = ["HR_z", "EDA_z", "RESP_z", "TEMP_z", "ACC_mag_z", "label"]
N_FEATURES = len(SEQ_FEATURE_COLS)


def build_subject_sequences(subject_id: str, seq_len: int = 60, stride: int = 5,
                              context_s: int = 30):
    """Return (X, y, t_end) for one subject: X is (n_windows, seq_len, N_FEATURES)."""
    res, _ = compute_recovery(subject_id)
    if res.get("status") not in ("recovered", "never_recovered_hr"):
        return None

    csv_path = DATA_PROCESSED / f"{subject_id}_aligned_normalized.csv"
    df = pd.read_csv(csv_path)
    arr = df[SEQ_FEATURE_COLS].to_numpy(dtype=np.float32)
    n = len(arr)

    stress_end = res["stress_end_s"]
    t_recovered = res["t_recovered_s"] if res["t_recovered_s"] is not None else n - 1

    start = max(stress_end - context_s, 0)
    X_list, y_list, t_end_list = [], [], []
    for t_start in range(start, n - seq_len, stride):
        t_end = t_start + seq_len
        y = max(t_recovered - t_end, 0)
        X_list.append(arr[t_start:t_end])
        y_list.append(float(y))
        t_end_list.append(t_end)

    if not X_list:
        return None
    X = np.stack(X_list)
    y = np.array(y_list, dtype=np.float32)
    t_end_arr = np.array(t_end_list, dtype=np.int64)
    return X, y, t_end_arr


def build_all_sequences(subjects=SUBJECTS, seq_len: int = 60, stride: int = 5,
                          context_s: int = 30) -> dict:
    """subject_id -> (X, y, t_end) for all subjects with usable recovery ground truth."""
    data = {}
    for sid in subjects:
        built = build_subject_sequences(sid, seq_len=seq_len, stride=stride, context_s=context_s)
        if built is not None:
            data[sid] = built
    return data


class WESADSequenceDataset(Dataset):
    """Wraps pre-built (X, y) arrays for a list of subjects into one flat torch Dataset."""

    def __init__(self, subject_data: dict, subjects: list):
        Xs, ys = [], []
        for sid in subjects:
            if sid not in subject_data:
                continue
            X, y, _ = subject_data[sid]
            Xs.append(X)
            ys.append(y)
        self.X = np.concatenate(Xs, axis=0) if Xs else np.zeros((0, 60, N_FEATURES), dtype=np.float32)
        self.y = np.concatenate(ys, axis=0) if ys else np.zeros((0,), dtype=np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.tensor(self.y[idx])


def nested_loso_splits(subjects=SUBJECTS):
    """Yield (train_subjects, val_subject, test_subject) for every subject as outer test fold.

    Inner validation subject = the next subject in the (fixed) list after the
    test subject, wrapping around; used purely for early stopping, never for
    reported metrics.
    """
    n = len(subjects)
    for i, test_sid in enumerate(subjects):
        val_sid = subjects[(i + 1) % n]
        train_sids = [s for s in subjects if s not in (test_sid, val_sid)]
        yield train_sids, val_sid, test_sid


def train_with_early_stopping(model, train_loader, val_loader, lr=1e-3, max_epochs=50,
                                patience=5, device="cpu", verbose=False):
    """Generic Adam + MSE training loop with early stopping on validation loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    best_val = float("inf")
    best_state = None
    epochs_since_improve = 0
    t0 = time.time()

    for epoch in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb).squeeze(-1)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb).squeeze(-1)
                val_losses.append(loss_fn(pred, yb).item() * len(yb))
        val_loss = sum(val_losses) / max(len(val_loader.dataset), 1)

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= patience:
                if verbose:
                    print(f"    early stop at epoch {epoch+1} (best val MSE={best_val:.1f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    train_time_s = time.time() - t0
    return model, best_val, train_time_s


@torch.no_grad()
def predict(model, loader, device="cpu"):
    model.eval()
    preds = []
    for xb, _ in loader:
        xb = xb.to(device)
        preds.append(model(xb).squeeze(-1).cpu().numpy())
    return np.concatenate(preds) if preds else np.array([])
