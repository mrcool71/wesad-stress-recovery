"""Shared, cached signal extraction used by Weeks 2-4.

Runs the expensive NeuroKit2 processing (R-peak detection, cvxEDA
decomposition, respiration peak detection) exactly once per subject and
caches the 1 Hz derived channels plus native R-peak timing to
data/processed/{subject}_extract.npz.
"""
import numpy as np

from config import (DATA_PROCESSED, FS_CHEST, FS_TARGET, FS_WRIST_ACC,
                     FS_WRIST_EDA_TEMP)
from signal_processing import (block_average, block_mode, ecg_hr_series,
                                eda_scr_peak_times, eda_tonic_phasic,
                                resp_rate_series)
from wesad_loader import load_subject


def extract_and_cache(subject_id: str, force: bool = False) -> dict:
    cache_path = DATA_PROCESSED / f"{subject_id}_extract.npz"
    if cache_path.exists() and not force:
        npz = np.load(cache_path)
        return {k: npz[k] for k in npz.files}

    d = load_subject(subject_id)

    hr_native, r_peaks, rr_ms = ecg_hr_series(d.chest_ecg, FS_CHEST)
    tonic_native, phasic_native = eda_tonic_phasic(d.chest_eda, FS_CHEST)
    resp_rate_native = resp_rate_series(d.chest_resp, FS_CHEST)
    chest_acc_mag_native = np.linalg.norm(d.chest_acc, axis=1)
    scr_peak_times_s = eda_scr_peak_times(phasic_native, FS_CHEST)

    hr_1hz = block_average(hr_native, FS_CHEST, FS_TARGET)
    eda_tonic_1hz = block_average(tonic_native, FS_CHEST, FS_TARGET)
    eda_phasic_1hz = block_average(phasic_native, FS_CHEST, FS_TARGET)
    resp_rate_1hz = block_average(resp_rate_native, FS_CHEST, FS_TARGET)
    chest_acc_mag_1hz = block_average(chest_acc_mag_native, FS_CHEST, FS_TARGET)
    label_1hz = block_mode(d.label, FS_CHEST, FS_TARGET)

    wrist_eda_1hz = block_average(d.wrist_eda, FS_WRIST_EDA_TEMP, FS_TARGET)
    wrist_temp_1hz = block_average(d.wrist_temp, FS_WRIST_EDA_TEMP, FS_TARGET)
    wrist_acc_mag_native = np.linalg.norm(d.wrist_acc, axis=1)
    wrist_acc_mag_1hz = block_average(wrist_acc_mag_native, FS_WRIST_ACC, FS_TARGET)

    n = min(len(hr_1hz), len(eda_tonic_1hz), len(resp_rate_1hz), len(chest_acc_mag_1hz),
            len(label_1hz), len(wrist_eda_1hz), len(wrist_temp_1hz), len(wrist_acc_mag_1hz))

    out = dict(
        hr_1hz=hr_1hz[:n],
        eda_tonic_1hz=eda_tonic_1hz[:n],
        eda_phasic_1hz=eda_phasic_1hz[:n],
        resp_rate_1hz=resp_rate_1hz[:n],
        chest_acc_mag_1hz=chest_acc_mag_1hz[:n],
        label_1hz=label_1hz[:n],
        wrist_eda_1hz=wrist_eda_1hz[:n],
        wrist_temp_1hz=wrist_temp_1hz[:n],
        wrist_acc_mag_1hz=wrist_acc_mag_1hz[:n],
        r_peak_times_s=r_peaks / FS_CHEST,
        rr_ms=rr_ms,
        scr_peak_times_s=scr_peak_times_s,
    )
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    print(f"[extract] cached {cache_path.name} ({n} s of 1Hz data)")
    return out
