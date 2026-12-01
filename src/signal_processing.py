"""Signal-processing helpers: HR from ECG, EDA tonic/phasic (cvxEDA), RESP rate,
plus a generic block-average resampler used throughout Weeks 2-4.
"""
import numpy as np
import neurokit2 as nk


def block_average(signal: np.ndarray, fs_in: float, fs_out: float = 1.0) -> np.ndarray:
    """Downsample by averaging non-overlapping blocks. Works for 1D or (N, C) arrays."""
    factor = fs_in / fs_out
    n = signal.shape[0]
    n_out = int(n / factor)
    trimmed = signal[: int(n_out * factor)]
    if signal.ndim == 1:
        return trimmed.reshape(n_out, -1).mean(axis=1)
    return trimmed.reshape(n_out, -1, signal.shape[1]).mean(axis=1)


def block_mode(labels: np.ndarray, fs_in: float, fs_out: float = 1.0) -> np.ndarray:
    """Downsample a *categorical* signal (e.g. WESAD condition labels) via
    per-block majority vote. Never average label codes: they are nominal, so
    a block straddling a transition from label 1 to label 4 can average to
    2.5 -> round to a spurious label 2 or 3 that never occurred.
    """
    factor = fs_in / fs_out
    n = len(labels)
    n_out = int(n / factor)
    block = int(factor)
    trimmed = labels[: n_out * block].astype(int).reshape(n_out, block)
    out = np.empty(n_out, dtype=int)
    for i in range(n_out):
        vals, counts = np.unique(trimmed[i], return_counts=True)
        out[i] = vals[np.argmax(counts)]
    return out


def ecg_hr_series(ecg: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (hr_at_native_fs, r_peak_sample_idx, rr_intervals_ms).

    HR is derived from R-R intervals and interpolated back to the native
    sampling rate so it lines up sample-for-sample with the other chest
    channels before downsampling.
    """
    cleaned = nk.ecg_clean(ecg, sampling_rate=fs)
    _, info = nk.ecg_peaks(cleaned, sampling_rate=fs, correct_artifacts=True)
    peaks = info["ECG_R_Peaks"]
    if len(peaks) < 3:
        hr = np.full(len(ecg), np.nan)
        return hr, peaks, np.array([])
    rr_ms = np.diff(peaks) / fs * 1000.0
    inst_hr = 60000.0 / rr_ms
    peak_times = peaks[1:]  # HR sample i is valid as of the i-th peak
    hr = np.interp(np.arange(len(ecg)), peak_times, inst_hr,
                    left=inst_hr[0], right=inst_hr[-1])
    return hr, peaks, rr_ms


def eda_tonic_phasic(eda: np.ndarray, fs: int, decomp_fs: int = 20):
    """Decompose EDA into tonic/phasic via cvxEDA, run at a reduced rate for speed.

    cvxEDA's QP solve is impractical at 700 Hz over a ~40 min recording, and the
    tonic component is slow-varying anyway, so we decimate to `decomp_fs` Hz first
    and upsample the result back to the native rate.
    """
    eda_ds = block_average(eda, fs_in=fs, fs_out=decomp_fs)
    decomposed = nk.eda_phasic(nk.eda_clean(eda_ds, sampling_rate=decomp_fs),
                                sampling_rate=decomp_fs, method="cvxeda")
    tonic_ds = decomposed["EDA_Tonic"].to_numpy()
    phasic_ds = decomposed["EDA_Phasic"].to_numpy()

    t_ds = np.arange(len(tonic_ds)) / decomp_fs
    t_native = np.arange(len(eda)) / fs
    tonic = np.interp(t_native, t_ds, tonic_ds)
    phasic = np.interp(t_native, t_ds, phasic_ds)
    return tonic, phasic


def eda_scr_peak_times(phasic: np.ndarray, fs: int) -> np.ndarray:
    """Sample times (s) of skin-conductance-response peaks in a phasic EDA signal."""
    try:
        _, info = nk.eda_peaks(phasic, sampling_rate=fs, method="neurokit")
        peaks = info["SCR_Peaks"]
    except Exception:
        peaks = np.array([], dtype=int)
    return np.asarray(peaks) / fs


def resp_rate_series(resp: np.ndarray, fs: int) -> np.ndarray:
    """Instantaneous breathing rate (breaths/min) interpolated to native fs."""
    cleaned = nk.rsp_clean(resp, sampling_rate=fs)
    _, info = nk.rsp_peaks(cleaned, sampling_rate=fs)
    peaks = info["RSP_Peaks"]
    if len(peaks) < 3:
        return np.full(len(resp), np.nan)
    breath_intervals_s = np.diff(peaks) / fs
    inst_rate = 60.0 / breath_intervals_s
    peak_times = peaks[1:]
    return np.interp(np.arange(len(resp)), peak_times, inst_rate,
                      left=inst_rate[0], right=inst_rate[-1])
