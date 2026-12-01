"""Runs Month 3 end to end: audit of Months 1-2, corrected protocol (v2), Weeks 9-12, the
meditation robustness analysis and the own-data pilot.

Expensive steps cache their predictions in outputs/results and are skipped when present
(pass --force to an individual script to recompute). Cold run: roughly 2-3 h on 16 threads.

Usage:
    .venv/Scripts/python src/run_month3.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    "groundtruth_sensitivity.py",
    "audit_month2.py",
    "month3_v2_models.py",
    "week9_online_adaptation.py",
    "week10_kalman.py",
    "week11_ablation_robustness.py",
    "week11b_rf_robustness.py",
    "week12_interpret_crossdataset.py",
    "meditation_robustness.py",
    "pilot_applewatch.py",
]

if __name__ == "__main__":
    for step in STEPS:
        print(f"\n{'=' * 70}\nRUNNING {step}\n{'=' * 70}", flush=True)
        result = subprocess.run([sys.executable, str(HERE / step)])
        if result.returncode != 0:
            print(f"[run_month3] {step} failed with exit code {result.returncode}, stopping.")
            sys.exit(result.returncode)
    print("\n[run_month3] Month 3 pipeline complete.")
