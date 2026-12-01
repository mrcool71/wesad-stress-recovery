"""Builds a clean, labeled folder of every figure produced so far, organized
into sections, for uploading to Google Drive / sharing with the professor.
Copies (does not move) from outputs/figures/ with clearer names, grouped to
match docs/FINDINGS.md's structure. No per-folder index files -- just the
images, named to be self-explanatory.

CAUTION: re-running this DELETES and rebuilds WESAD_Recovery_Figures/ from
scratch, using the folder/file names below -- any manual renames made
directly in that folder will be lost. If you've renamed things by hand,
update SECTIONS below to match instead of just re-running this.

Usage:
    .venv/Scripts/python src/build_drive_export.py
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import OUT_FIGURES, ROOT, SUBJECTS

EXPORT_ROOT = ROOT / "WESAD_Recovery_Figures"

# (source filename in outputs/figures/, new filename)
SECTIONS = [
    ("Data_and_Recovery_Detection", [
        ("week1_S2_overview.png", "00_S2_full_recording_overview.png"),
        *[
            (f"week2_S{n}_recovery_validation.png", f"{i:02d}_S{n}_recovery_detection_validation.png")
            for i, n in enumerate([s[1:] for s in SUBJECTS], start=1)
        ],
    ]),
    ("Classical_Baselines", [
        ("week4_RandomForest_feature_importance.png", "01_RandomForest_feature_importance.png"),
        ("week4_XGBoost_feature_importance.png", "02_XGBoost_feature_importance.png"),
    ]),
    ("Meditation_Recovery_Comparison", [
        ("meditation_group_recovery_curves.png", "01_meditation_vs_no_meditation_recovery_curves.png"),
    ]),
    ("ITSA_Analysis", [
        ("itsa_diagnostics_summary.png", "01_itsa_diagnostics_summary.png"),
        ("itsa_counterfactual_examples.png", "02_itsa_counterfactual_examples.png"),
        ("itsa_group_effect_comparison.png", "03_itsa_group_effect_comparison.png"),
        ("itsa_group_mean_counterfactual.png", "04_itsa_group_mean_counterfactual.png"),
    ]),
    ("05_Month2_Deep_Learning_Models", [
        ("week5_lstm_pred_vs_actual.png", "01_lstm_predicted_vs_actual.png"),
        ("week6_lstm_vs_tcn_mae_and_speed.png", "02_lstm_vs_tcn_accuracy_and_speed.png"),
        ("week7_attention_heatmap.png", "03_transformer_attention_heatmap.png"),
        ("week8_final_model_comparison.png", "04_final_model_comparison_all_models.png"),
    ]),
]


def main():
    if EXPORT_ROOT.exists():
        shutil.rmtree(EXPORT_ROOT)
    EXPORT_ROOT.mkdir(parents=True)

    missing = []
    for folder_name, files in SECTIONS:
        folder = EXPORT_ROOT / folder_name
        folder.mkdir(parents=True, exist_ok=True)
        for src_name, dst_name in files:
            src_path = OUT_FIGURES / src_name
            if not src_path.exists():
                missing.append(str(src_path))
                continue
            shutil.copy2(src_path, folder / dst_name)

    total = sum(len(files) for _, files in SECTIONS)
    print(f"[build_drive_export] copied {total - len(missing)}/{total} images into {EXPORT_ROOT}")
    if missing:
        print(f"[build_drive_export] MISSING (not found in outputs/figures/): {missing}")
    else:
        print("[build_drive_export] all expected figures present, including all 15 subjects for Week 2.")


if __name__ == "__main__":
    main()
