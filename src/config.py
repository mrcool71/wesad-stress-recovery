"""Shared paths and constants for the WESAD Month-1 pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
WESAD_DIR = DATA_RAW / "WESAD"
DATA_PROCESSED = ROOT / "data" / "processed"
OUT_FIGURES = ROOT / "outputs" / "figures"
OUT_TABLES = ROOT / "outputs" / "tables"
OUT_RESULTS = ROOT / "outputs" / "results"

for d in (DATA_PROCESSED, OUT_FIGURES, OUT_TABLES, OUT_RESULTS):
    d.mkdir(parents=True, exist_ok=True)

# S1 and S12 were dropped by the WESAD authors (sensor malfunctions).
SUBJECTS = [f"S{n}" for n in list(range(2, 12)) + list(range(13, 18))]

FS_CHEST = 700  # Hz, RespiBAN
FS_WRIST_BVP = 64
FS_WRIST_EDA_TEMP = 4
FS_WRIST_ACC = 32
FS_TARGET = 1  # Hz, the common analysis grid from Week 3 onward

# WESAD label codes (Schmidt et al., 2018 readme)
LABEL_TRANSIENT = 0
LABEL_BASELINE = 1
LABEL_STRESS = 2
LABEL_AMUSEMENT = 3
LABEL_MEDITATION = 4
IGNORE_LABELS = (0, 5, 6, 7)

RECOVERY_WINDOW_S = 30  # moving-average window for the recovery criterion
RECOVERY_SIGMA = 1.0    # +/- 1 sigma band around baseline
RECOVERY_HOLD_S = 30    # must stay inside the band for this long

# Baseline std floor (as a fraction of the baseline mean). Validated on all 15
# subjects: EDA-tonic baseline std ranges from 0.6% to 52% of the baseline
# mean across subjects (a resting person's tonic skin conductance is often
# nearly flat), so an un-floored +/-1 sigma band is either degenerately tight
# (never satisfied -> "never recovered") or degenerately loose (satisfied at
# stress end itself). Flooring stabilises the band without changing subjects
# whose baseline was already reasonably variable (e.g. HR, which is untouched
# by this floor in practice).
RECOVERY_STD_FLOOR_PCT = 0.05

FEATURE_WINDOW_S = 60
FEATURE_STRIDE_S = 5
