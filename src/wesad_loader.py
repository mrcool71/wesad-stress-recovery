"""Load raw WESAD per-subject pickle files into plain numpy arrays."""
import pickle
from dataclasses import dataclass

import numpy as np

from config import WESAD_DIR


@dataclass
class SubjectData:
    subject_id: str
    label: np.ndarray            # (N,) at 700 Hz
    chest_ecg: np.ndarray        # (N,)
    chest_eda: np.ndarray        # (N,)
    chest_resp: np.ndarray       # (N,)
    chest_temp: np.ndarray       # (N,)
    chest_acc: np.ndarray        # (N, 3)
    wrist_bvp: np.ndarray        # (M,) at 64 Hz
    wrist_eda: np.ndarray        # (K,) at 4 Hz
    wrist_temp: np.ndarray       # (K,) at 4 Hz
    wrist_acc: np.ndarray        # (J, 3) at 32 Hz


def load_subject(subject_id: str) -> SubjectData:
    """Read Subject folder's pickle, e.g. WESAD/S2/S2.pkl."""
    pkl_path = WESAD_DIR / subject_id / f"{subject_id}.pkl"
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f, encoding="latin1")

    chest = raw["signal"]["chest"]
    wrist = raw["signal"]["wrist"]

    return SubjectData(
        subject_id=subject_id,
        label=np.asarray(raw["label"]).ravel(),
        chest_ecg=np.asarray(chest["ECG"]).ravel(),
        chest_eda=np.asarray(chest["EDA"]).ravel(),
        chest_resp=np.asarray(chest["Resp"]).ravel(),
        chest_temp=np.asarray(chest["Temp"]).ravel(),
        chest_acc=np.asarray(chest["ACC"]),
        wrist_bvp=np.asarray(wrist["BVP"]).ravel(),
        wrist_eda=np.asarray(wrist["EDA"]).ravel(),
        wrist_temp=np.asarray(wrist["TEMP"]).ravel(),
        wrist_acc=np.asarray(wrist["ACC"]),
    )


def available_subjects() -> list[str]:
    if not WESAD_DIR.exists():
        return []
    found = []
    for p in sorted(WESAD_DIR.iterdir()):
        if p.is_dir() and (p / f"{p.name}.pkl").exists():
            found.append(p.name)
    return found
