"""Runs the full Month-2 pipeline end to end: the professor's ITSA-based
meditation-recovery analysis, then Weeks 5-8 (LSTM, TCN, Transformer,
tuning + final comparison).

Usage:
    .venv/Scripts/python src/run_month2.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    "itsa_meditation.py",
    "week5_lstm.py",
    "week6_tcn.py",
    "week7_transformer.py",
    "week8_tuning_comparison.py",
]

if __name__ == "__main__":
    for step in STEPS:
        print(f"\n{'=' * 70}\nRUNNING {step}\n{'=' * 70}")
        result = subprocess.run([sys.executable, str(HERE / step)])
        if result.returncode != 0:
            print(f"[run_month2] {step} failed with exit code {result.returncode}, stopping.")
            sys.exit(result.returncode)
    print("\n[run_month2] Month 2 pipeline complete. See outputs/tables, outputs/figures, outputs/models.")
