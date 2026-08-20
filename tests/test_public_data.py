"""Tests for the FORS-EMG path parser in src/data/public.py.

The archive puts subject and orientation in directory names, not filenames
(confirmed by downloading a copy — see _FORS_SUBJECT_DIR_PAT's docstring
neighbour in src/data/public.py). These tests pin that layout down so a
future archive-format change is caught here rather than by a silent drop to
zero parsed recordings.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.public import _parse_fors_path

FORS_ROOT = Path(__file__).resolve().parents[1] / "data" / "fors-emg"


def test_parses_gesture_and_trial_from_filename():
    path = Path("data/fors-emg/FORS-EMG/Subject1/pronation/Hand_Close-1.mat")
    assert _parse_fors_path(path) == ("S01", "pronation", "hand_close", 1)


def test_parses_multi_word_gesture_name():
    path = Path("data/fors-emg/FORS-EMG/Subject7/supination/Wrist_Flexion-4.mat")
    assert _parse_fors_path(path) == ("S07", "supination", "wrist_flexion", 4)


def test_rest_folder_label_is_kept_verbatim():
    # Not relabelled to "neutral" -- see the module-level comment in
    # src/data/public.py for why the raw archive label is preserved.
    path = Path("data/fors-emg/FORS-EMG/Subject19/rest/Peace-5.mat")
    assert _parse_fors_path(path) == ("S19", "rest", "peace", 5)


def test_orientation_folder_is_case_insensitive():
    path = Path("data/fors-emg/FORS-EMG/Subject5/Pronation/Index-2.mat")
    assert _parse_fors_path(path) == ("S05", "pronation", "index", 2)


def test_subject_number_is_zero_padded():
    path = Path("data/fors-emg/FORS-EMG/Subject19/rest/Index-3.mat")
    subject, *_ = _parse_fors_path(path)
    assert subject == "S19"


def test_supplementary_files_do_not_parse():
    for path in [
        Path("data/fors-emg/Database Info/Readme/readme.txt"),
        Path("data/fors-emg/Database Info/Subject and gestures info/Subject Details.csv"),
    ]:
        assert _parse_fors_path(path) is None


@pytest.mark.skipif(
    not FORS_ROOT.exists() or not any(FORS_ROOT.rglob("*.mat")),
    reason="FORS-EMG archive not downloaded locally (data/ is gitignored)",
)
def test_load_fors_emg_matches_published_counts():
    from src.data.base import describe
    from src.data.public import load_fors_emg

    recordings = load_fors_emg(FORS_ROOT, orientation=None)
    subjects = {r.subject for r in recordings}
    gestures = {r.gesture for r in recordings}
    trials = {r.trial for r in recordings}
    orientations = {r.meta["orientation"] for r in recordings}
    channels = {r.n_channels for r in recordings}

    assert len(subjects) == 19
    assert len(gestures) == 12
    assert trials == {1, 2, 3, 4, 5}
    assert orientations == {"rest", "pronation", "supination"}
    assert channels == {8}
    assert len(recordings) == 19 * 12 * 5 * 3, describe(recordings)
