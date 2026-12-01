"""Runs the full Month-1 pipeline end to end: Weeks 1-4 plus the
meditation-group analysis requested by the advisor.

Usage:
    .venv/Scripts/python src/run_month1.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    "week1_explore.py",
    "week2_recovery_ground_truth.py",
    "week3_align_normalize.py",
    "week4_features_baselines.py",
    "meditation_groups.py",
]

if __name__ == "__main__":
    for step in STEPS:
        print(f"\n{'=' * 70}\nRUNNING {step}\n{'=' * 70}")
        result = subprocess.run([sys.executable, str(HERE / step)])
        if result.returncode != 0:
            print(f"[run_month1] {step} failed with exit code {result.returncode}, stopping.")
            sys.exit(result.returncode)
    print("\n[run_month1] Month 1 pipeline complete. See outputs/tables, outputs/figures, outputs/results.")
