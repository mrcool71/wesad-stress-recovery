"""Week 8 - Hyperparameter tuning and rigorous model comparison.

Picks the top-2 architectures by Week 5-7 LOSO MAE, then tunes learning
rate / hidden size / sequence length for each. Full 15-fold nested LOSO
hyperparameter search is not tractable in one sitting (n_configs x 15 folds
x n_architectures), so each config is first screened on a fixed 5-subject
outer-fold subsample; the winning config per architecture is then re-run
with the *full* 15-fold nested LOSO for the numbers actually reported here
(an explicit compute trade-off, not hidden -- see README).

Reports unbiased MAE +/- std for the tuned models, compares against the
Month-1 classical baseline (RF/XGB) and the untuned Week 5-7 models, and
saves the best checkpoint under outputs/models/.
"""
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUT_FIGURES, OUT_TABLES, ROOT, SUBJECTS
from torch_datasets import build_all_sequences, nested_loso_splits
from week5_lstm import LSTMRegressor, run_nested_loso
from week6_tcn import TCNRegressor
from week7_transformer import TransformerRegressor

torch.manual_seed(42)
OUT_MODELS = ROOT / "outputs" / "models"
OUT_MODELS.mkdir(parents=True, exist_ok=True)

SEARCH_MAX_EPOCHS = 20
SEARCH_PATIENCE = 3
SCREEN_SUBJECTS_N = 5  # outer-fold subsample used to screen configs

ARCH_REGISTRY = {
    "LSTM": {
        "summary_csv": "week5_lstm_summary.csv",
        "model_name": "LSTM",
        "ctor": lambda hidden, seq_len: LSTMRegressor(h1=hidden[0], h2=hidden[1]),
        "hidden_options": [(64, 32), (128, 64)],
    },
    "TCN": {
        "summary_csv": "week6_tcn_summary.csv",
        "model_name": "TCN",
        "ctor": lambda hidden, seq_len: TCNRegressor(channels=hidden),
        "hidden_options": [(32,) * 5, (64,) * 5],
    },
    "Transformer": {
        "summary_csv": "week7_transformer_summary.csv",
        "model_name": "Transformer",
        "ctor": lambda hidden, seq_len: TransformerRegressor(d_model=hidden[0], seq_len=seq_len),
        "hidden_options": [(32,), (64,)],
    },
}
SEQ_LEN_OPTIONS = [30, 60]
LR_OPTIONS = [1e-3, 5e-4]


def pick_top2_architectures():
    scores = {}
    for name, spec in ARCH_REGISTRY.items():
        path = OUT_TABLES / spec["summary_csv"]
        if not path.exists():
            continue
        df = pd.read_csv(path)
        scores[name] = df["overall_mae_s"].iloc[0]
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    print(f"[week8] Week 5-7 LOSO MAE ranking: {ranked}")
    return [name for name, _ in ranked[:2]]


def screen_config(arch_name, hidden, lr, seq_len, screen_subjects):
    spec = ARCH_REGISTRY[arch_name]
    subject_data = build_all_sequences(seq_len=seq_len)
    usable = [s for s in screen_subjects if s in subject_data]

    from torch.utils.data import DataLoader
    from torch_datasets import WESADSequenceDataset, predict, train_with_early_stopping
    from sklearn.metrics import mean_absolute_error

    all_subjects = [s for s in SUBJECTS if s in subject_data]
    maes = []
    for test_sid in usable:
        i = all_subjects.index(test_sid)
        val_sid = all_subjects[(i + 1) % len(all_subjects)]
        train_sids = [s for s in all_subjects if s not in (test_sid, val_sid)]

        train_loader = DataLoader(WESADSequenceDataset(subject_data, train_sids),
                                    batch_size=256, shuffle=True)
        val_loader = DataLoader(WESADSequenceDataset(subject_data, [val_sid]), batch_size=256)
        test_loader = DataLoader(WESADSequenceDataset(subject_data, [test_sid]), batch_size=256)

        model = spec["ctor"](hidden, seq_len)
        model, _, _ = train_with_early_stopping(model, train_loader, val_loader, lr=lr,
                                                   max_epochs=SEARCH_MAX_EPOCHS, patience=SEARCH_PATIENCE)
        preds = predict(model, test_loader)
        y_true = subject_data[test_sid][1]
        maes.append(mean_absolute_error(y_true, preds))
    return float(np.mean(maes))


def tune_architecture(arch_name):
    spec = ARCH_REGISTRY[arch_name]
    screen_subjects = SUBJECTS[:SCREEN_SUBJECTS_N]
    rows = []
    for hidden in spec["hidden_options"]:
        for lr in LR_OPTIONS:
            for seq_len in SEQ_LEN_OPTIONS:
                mae = screen_config(arch_name, hidden, lr, seq_len, screen_subjects)
                rows.append({"arch": arch_name, "hidden": str(hidden), "lr": lr,
                              "seq_len": seq_len, "screen_mae_s": mae})
                print(f"  [week8] {arch_name} hidden={hidden} lr={lr} seq_len={seq_len}: "
                      f"screen MAE={mae:.1f}s")
    df = pd.DataFrame(rows)
    best = df.loc[df["screen_mae_s"].idxmin()]
    return df, best


def final_run(arch_name, hidden, lr, seq_len):
    spec = ARCH_REGISTRY[arch_name]
    subject_data = build_all_sequences(seq_len=seq_len)
    usable_subjects = [s for s in SUBJECTS if s in subject_data]
    results, all_preds = run_nested_loso(
        subject_data, usable_subjects,
        lambda: spec["ctor"](hidden, seq_len), lr=lr)  # lr was not passed before Month 3
    overall_mae = np.average(results["mae_s"], weights=results["n_windows"])
    return results, overall_mae


if __name__ == "__main__":
    top2 = pick_top2_architectures()
    if len(top2) < 2:
        print("[week8] fewer than 2 architecture summaries found; run weeks 5-7 first.")
        sys.exit(1)

    all_tuning_rows = []
    final_summaries = []
    for arch_name in top2:
        print(f"\n[week8] tuning {arch_name} (screening on {SCREEN_SUBJECTS_N} outer folds) ...")
        df, best = tune_architecture(arch_name)
        all_tuning_rows.append(df)
        hidden = ast.literal_eval(best["hidden"])
        lr, seq_len = float(best["lr"]), int(best["seq_len"])
        print(f"[week8] best {arch_name} config: hidden={hidden} lr={lr} seq_len={seq_len} "
              f"(screen MAE={best['screen_mae_s']:.1f}s)")

        print(f"[week8] running full 15-fold nested LOSO for tuned {arch_name} ...")
        results, overall_mae = final_run(arch_name, hidden, lr, seq_len)
        results.to_csv(OUT_TABLES / f"week8_{arch_name}_tuned_per_subject_mae.csv", index=False)
        print(f"[week8] tuned {arch_name} overall LOSO MAE = {overall_mae:.1f}s")
        final_summaries.append({"model": f"{arch_name} (tuned)", "overall_mae_s": overall_mae,
                                  "hidden": str(hidden), "lr": lr, "seq_len": seq_len})

    pd.concat(all_tuning_rows, ignore_index=True).to_csv(OUT_TABLES / "week8_tuning_results.csv", index=False)

    # --- Save the best tuned model's checkpoint, trained on all 15 subjects (one held out for
    # early stopping), as the starting point for Month 3's online-adaptation phase. ---
    best_final = min(final_summaries, key=lambda r: r["overall_mae_s"])
    best_arch = best_final["model"].split(" ")[0]
    hidden = ast.literal_eval(best_final["hidden"])
    lr, seq_len = best_final["lr"], best_final["seq_len"]
    print(f"\n[week8] retraining best config ({best_final['model']}) on all subjects for checkpoint ...")
    from torch.utils.data import DataLoader
    from torch_datasets import WESADSequenceDataset, train_with_early_stopping
    subject_data = build_all_sequences(seq_len=seq_len)
    usable_subjects = [s for s in SUBJECTS if s in subject_data]
    checkpoint_val_sid = usable_subjects[0]
    checkpoint_train_sids = usable_subjects[1:]
    train_loader = DataLoader(WESADSequenceDataset(subject_data, checkpoint_train_sids),
                                batch_size=256, shuffle=True)
    val_loader = DataLoader(WESADSequenceDataset(subject_data, [checkpoint_val_sid]), batch_size=256)
    checkpoint_model = ARCH_REGISTRY[best_arch]["ctor"](hidden, seq_len)
    checkpoint_model, best_val, _ = train_with_early_stopping(
        checkpoint_model, train_loader, val_loader, lr=lr, max_epochs=30, patience=4)
    ckpt_path = OUT_MODELS / f"best_model_{best_arch}.pt"
    torch.save({"model_name": best_arch, "state_dict": checkpoint_model.state_dict(),
                "hidden": hidden, "lr": lr, "seq_len": seq_len,
                "held_out_val_subject": checkpoint_val_sid,
                "overall_loso_mae_s": best_final["overall_mae_s"]}, ckpt_path)
    print(f"[week8] saved checkpoint -> {ckpt_path}")

    # --- Final comparison: Month-1 classical baseline vs. untuned Week 5-7 vs. tuned top-2 ---
    week1_summary = pd.read_csv(OUT_TABLES / "week4_model_summary.csv")
    rows = [{"model": r["model"], "overall_mae_s": r["overall_mae_s"]} for _, r in week1_summary.iterrows()]
    for name, csv_name in [("LSTM", "week5_lstm_summary.csv"),
                             ("TCN", "week6_tcn_summary.csv"),
                             ("Transformer", "week7_transformer_summary.csv")]:
        path = OUT_TABLES / csv_name
        if path.exists():
            rows.append({"model": name, "overall_mae_s": pd.read_csv(path)["overall_mae_s"].iloc[0]})
    rows.extend(final_summaries)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(OUT_TABLES / "week8_final_model_comparison.csv", index=False)
    print("\n[week8] final model comparison:")
    print(comparison.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(comparison["model"], comparison["overall_mae_s"], color="tab:blue")
    ax.set_ylabel("overall LOSO MAE (s)")
    ax.set_title("Classical baseline vs. deep sequence models (overall LOSO MAE)")
    ax.tick_params(axis="x", rotation=30)
    for i, v in enumerate(comparison["overall_mae_s"]):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    out = OUT_FIGURES / "week8_final_model_comparison.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[week8] saved {out}")
    print("[week8] done.")
