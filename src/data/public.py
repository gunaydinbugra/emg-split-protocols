"""Loaders for the two public datasets used in this study.

STATUS: these loaders are written against each dataset's published description
and file naming, but have NOT been verified against a downloaded copy. Archive
layouts drift. Run `python -m scripts.inspect_data <dir>` first: it prints the
directory tree and a preview of one file so the parsing rules below can be
corrected in one place if they are wrong.

Both datasets are downloaded manually — see data/README.md. Nothing here
fetches anything over the network.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from .base import Recording

# --------------------------------------------------------------------------
# FORS-EMG (Rumman et al. 2024) — 8 channels, 19 subjects, 12 gestures,
# 5 trials, 3 forearm orientations, sampled at 985 Hz.
# https://www.kaggle.com/datasets/ummerummanchaity/fors-emg-a-novel-semg-dataset
# --------------------------------------------------------------------------

FORS_FS = 985.0

# Verified against a downloaded copy of the archive (2026-08-20): subject and
# orientation are NOT in the filename, they are directory components —
# <root>/.../Subject<N>/<orientation>/<gesture>-<trial>.mat. The orientation
# folder is one of pronation/supination/rest, and casing varies from one
# subject folder to the next (e.g. "pronation" vs "Pronation").
#
# "rest" is kept verbatim here rather than relabelled to "neutral" — even
# though arXiv:2409.07484's own abstract also calls it "rest" ("supination,
# rest, and pronation"), and that is almost certainly the anatomical-neutral
# middle position in the standard supination/neutral/pronation forearm-
# rotation triad (see README's Real datasets section for the citation).
# Renaming a source label inside the loader is a silent transformation that's
# hard to audit later; the interpretation belongs in documentation, not in a
# dict a future reader won't think to double-check.
_FORS_SUBJECT_DIR_PAT = re.compile(r"subject\s*(\d+)", re.IGNORECASE)
_FORS_ORIENTATIONS = {"pronation", "supination", "rest"}
_FORS_STEM_PAT = re.compile(r"^(?P<gesture>.+)-(?P<trial>\d+)$")


def _parse_fors_path(path: Path) -> tuple[str, str, str, int] | None:
    """Derive (subject, orientation, gesture, trial) from a recording's path.

    Returns None if `path` isn't inside a Subject<N>/<orientation>/ pair of
    directories with a gesture-trial.mat filename — e.g. the supplementary
    files under "Database Info" fail this and are correctly skipped.
    """
    orientation_raw = path.parent.name.strip().lower()
    orientation = orientation_raw if orientation_raw in _FORS_ORIENTATIONS else None
    sub_m = _FORS_SUBJECT_DIR_PAT.search(path.parent.parent.name) if path.parent.parent else None
    stem_m = _FORS_STEM_PAT.match(path.stem)
    if not orientation or not sub_m or not stem_m:
        return None
    return (
        f"S{int(sub_m.group(1)):02d}",
        orientation,
        stem_m.group("gesture").strip("_-").lower(),
        int(stem_m.group("trial")),
    )


def _read_signal_file(path: Path) -> np.ndarray | None:
    """Read one recording file. Returns (n_samples, n_channels) or None."""
    suffix = path.suffix.lower()
    if suffix == ".mat":
        mat = loadmat(path)
        arrays = [
            v for k, v in mat.items()
            if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == 2
        ]
        if not arrays:
            return None
        arr = max(arrays, key=lambda a: a.size)
    elif suffix in (".csv", ".txt"):
        frame = pd.read_csv(path, header=None)
        if frame.iloc[0].apply(lambda v: isinstance(v, str)).any():
            frame = pd.read_csv(path)
        arr = frame.select_dtypes(include=[np.number]).to_numpy()
    else:
        return None
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2 or min(arr.shape) == 0:
        return None
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T
    return arr


def load_fors_emg(
    root: str | Path,
    orientation: str | None = "rest",
    max_subjects: int | None = None,
) -> list[Recording]:
    """Load FORS-EMG from a directory of per-recording files.

    Args:
        orientation: Keep only this forearm orientation ("pronation",
            "supination", or "rest" — the archive's own label, believed to be
            the anatomical-neutral middle position; see the module-level
            comment above), or None for all. Mixing orientations changes the
            question being asked, so the default restricts to one.
        max_subjects: Cap subject count for a fast first run.
    """
    root = Path(root)
    files = sorted(
        p for p in root.rglob("*") if p.suffix.lower() in (".mat", ".csv", ".txt")
    )
    if not files:
        raise FileNotFoundError(f"no .mat/.csv/.txt files under {root}")

    want_orientation = orientation.strip().lower() if orientation else None

    recordings: list[Recording] = []
    unparsed: list[str] = []
    for path in files:
        parsed = _parse_fors_path(path)
        if not parsed:
            unparsed.append(path.name)
            continue
        subject, orient, gesture, trial = parsed
        if want_orientation and orient != want_orientation:
            continue
        sig = _read_signal_file(path)
        if sig is None or sig.shape[0] < 100:
            continue
        recordings.append(
            Recording(
                signal=sig,
                subject=subject,
                gesture=gesture,
                trial=trial,
                fs=FORS_FS,
                meta={"orientation": orient, "file": path.name},
            )
        )

    if unparsed:
        print(f"[fors] {len(unparsed)} filenames did not match the pattern, e.g. {unparsed[:3]}")
    if not recordings:
        raise ValueError(
            "FORS-EMG loader parsed no recordings. Run scripts/inspect_data.py and "
            "adjust _FORS_PAT to the actual filenames."
        )
    if max_subjects:
        keep = sorted({r.subject for r in recordings})[:max_subjects]
        recordings = [r for r in recordings if r.subject in keep]
    return recordings


# --------------------------------------------------------------------------
# Ozdemir et al. (2022), Data in Brief — 4 channels, 40 subjects,
# 10 gestures, 5 cycles, 2 kHz. https://data.mendeley.com/datasets/ckwc76xr2z/2
# --------------------------------------------------------------------------

MENDELEY_FS = 2000.0


def load_mendeley_semg(
    root: str | Path, max_subjects: int | None = None
) -> list[Recording]:
    """Load the 4-channel 40-subject Mendeley hand-gesture dataset.

    The published structure is one file per (subject, gesture) containing all
    five cycles concatenated. Where a cycle index is not encoded in the file,
    the recording is split into five equal contiguous segments and each is
    treated as a trial — an approximation, flagged in `meta`, and the reason
    `configs/mendeley.yaml` marks trial_holdout as approximate for this set.
    """
    root = Path(root)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".mat", ".csv", ".txt"))
    if not files:
        raise FileNotFoundError(f"no data files under {root}")

    recordings: list[Recording] = []
    for path in files:
        stem = path.stem.lower()
        sub = re.search(r"(?:s|sub|subject)[_-]?(\d+)", stem)
        ges = re.search(r"(?:g|gesture|pos)[_-]?(\d+)", stem)
        if not sub:
            continue
        sig = _read_signal_file(path)
        if sig is None or sig.shape[0] < 500:
            continue
        gesture = f"G{int(ges.group(1)):02d}" if ges else stem
        n_cycles = 5
        seg = sig.shape[0] // n_cycles
        for t in range(n_cycles):
            chunk = sig[t * seg : (t + 1) * seg]
            if chunk.shape[0] < 100:
                continue
            recordings.append(
                Recording(
                    signal=chunk,
                    subject=f"S{int(sub.group(1)):02d}",
                    gesture=gesture,
                    trial=t,
                    fs=MENDELEY_FS,
                    meta={"file": path.name, "trial_is_approximate": True},
                )
            )

    if not recordings:
        raise ValueError(
            "Mendeley loader parsed no recordings. Run scripts/inspect_data.py "
            "and adjust the filename patterns."
        )
    if max_subjects:
        keep = sorted({r.subject for r in recordings})[:max_subjects]
        recordings = [r for r in recordings if r.subject in keep]
    return recordings


LOADERS = {
    "fors_emg": load_fors_emg,
    "mendeley_semg": load_mendeley_semg,
}
