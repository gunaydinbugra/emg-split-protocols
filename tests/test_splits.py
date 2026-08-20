"""Tests that each protocol separates what it claims to separate.

These are the load-bearing tests. A split protocol that quietly shares
subjects between train and test still produces a number, and that number
looks exactly like a valid one. The only defence is asserting the property
directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.synthetic import load_synthetic
from src.features import build_window_table, lag_one_autocorrelation
from src.splits import (
    audit,
    make_splits,
    random_split,
    subject_holdout_split,
    time_blocked_split,
    trial_holdout_split,
)


@pytest.fixture(scope="module")
def table():
    recs = load_synthetic(
        n_subjects=4, n_gestures=3, n_trials=3, n_channels=4, duration_s=1.0, seed=0
    )
    return build_window_table(recs, window_ms=200.0, step_ms=50.0)


def test_no_window_straddles_a_recording(table):
    for rid, group in table.groupby("recording_id"):
        assert (group["window_end"] > group["window_start"]).all()
        assert group["subject"].nunique() == 1
        assert group["gesture"].nunique() == 1
        assert group["trial"].nunique() == 1


def test_all_protocols_partition_disjointly(table):
    for protocol in ("random", "time_blocked", "trial_holdout", "subject_holdout"):
        for split in make_splits(table, protocol, n_folds=3):
            assert np.intersect1d(split.train_idx, split.test_idx).size == 0
            union = np.union1d(split.train_idx, split.test_idx)
            assert union.size <= len(table)


def test_subject_holdout_shares_no_subject(table):
    for split in subject_holdout_split(table, n_folds=3):
        assert audit(table, split)["shared_subjects"] == 0


def test_trial_holdout_shares_no_trial(table):
    for split in trial_holdout_split(table):
        report = audit(table, split)
        assert report["shared_trials"] == 0
        # Same subjects appear on both sides — that is the point of this
        # protocol, and distinguishes it from subject_holdout.
        assert report["shared_subjects"] > 0


def test_time_blocked_shares_recordings_but_not_windows(table):
    for split in time_blocked_split(table, n_folds=3):
        report = audit(table, split)
        assert report["shared_recordings"] > 0
        assert np.intersect1d(split.train_idx, split.test_idx).size == 0


def test_time_blocked_test_window_is_contiguous_per_recording(table):
    # n_folds=1 with the default (tiling) test_frac would hold out 100% of
    # every recording as "test", leaving no train partition — use the
    # explicit-fraction mode here, since contiguity is what's under test.
    split = time_blocked_split(table, n_folds=1, test_frac=0.15)[0]
    test = table.iloc[split.test_idx]
    for _, group in test.groupby("recording_id"):
        starts = np.sort(group["window_start"].to_numpy())
        gaps = np.diff(starts)
        assert len(set(gaps.tolist())) <= 1, "held-out block is not contiguous"


def test_time_blocked_folds_tile_every_window_exactly_once(table):
    n_folds = 4
    splits = time_blocked_split(table, n_folds=n_folds)
    assert len(splits) == n_folds
    counts = np.zeros(len(table), dtype=int)
    for split in splits:
        counts[split.test_idx] += 1
    assert set(counts.tolist()) == {1}, "every window must be held out in exactly one fold"


def test_every_fold_covers_all_gestures(table):
    for protocol in ("time_blocked", "trial_holdout", "subject_holdout"):
        for split in make_splits(table, protocol, n_folds=3):
            assert audit(table, split)["test_gestures"] == table["gesture"].nunique()


def test_trial_holdout_refuses_single_trial_data():
    recs = load_synthetic(
        n_subjects=3, n_gestures=3, n_trials=1, n_channels=4, duration_s=1.0, seed=1
    )
    single = build_window_table(recs, window_ms=200.0, step_ms=50.0)
    with pytest.raises(ValueError, match="at least 2 trials"):
        trial_holdout_split(single)


def test_random_split_is_reproducible(table):
    a = random_split(table, n_folds=2, seed=7)
    b = random_split(table, n_folds=2, seed=7)
    for x, y in zip(a, b):
        assert np.array_equal(x.test_idx, y.test_idx)


def test_synthetic_data_is_autocorrelated():
    recs = load_synthetic(n_subjects=2, n_gestures=2, n_trials=1, duration_s=1.0, seed=2)
    ac = lag_one_autocorrelation(recs)
    assert ac["lag1"].median() > 0.3, "synthetic signal lacks the temporal structure to test"
