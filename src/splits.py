"""Four ways to divide the same data into train and test.

This module is the point of the repository. Everything else is scaffolding.

The four protocols answer four different questions:

  random          Can the model label a window drawn from a recording it has
                  already seen most of? Adjacent windows overlap in content, so
                  near-duplicates land on both sides. Reported here as an upper
                  bound and a leakage reference, not as a performance estimate.

  time_blocked    Can the model label the *later* part of a recording after
                  training on the earlier part? Respects acquisition order.
                  Still within-recording: class identity stays confounded with
                  recording identity.

  trial_holdout   Can the model label an independently repeated attempt of the
                  same gesture by the same subject? Requires >1 trial per
                  (subject, gesture); raises otherwise rather than silently
                  degrading to something weaker.

  subject_holdout Can the model label a subject it has never seen? The only
                  protocol here that speaks to deployment on a new user.

Each function returns index arrays into the *window table* produced by
`src.features.build_window_table`, never into raw samples, so that a window
straddling a partition boundary can never appear on both sides.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PROTOCOLS = ("random", "time_blocked", "trial_holdout", "subject_holdout")


@dataclass
class Split:
    """One train/test partition, plus enough provenance to audit it."""

    train_idx: np.ndarray
    test_idx: np.ndarray
    protocol: str
    fold: int
    note: str = ""

    def __post_init__(self) -> None:
        overlap = np.intersect1d(self.train_idx, self.test_idx)
        if overlap.size:
            raise AssertionError(
                f"{self.protocol} fold {self.fold}: {overlap.size} window indices "
                f"appear in both train and test"
            )
        if self.train_idx.size == 0 or self.test_idx.size == 0:
            raise AssertionError(
                f"{self.protocol} fold {self.fold}: empty partition "
                f"(train={self.train_idx.size}, test={self.test_idx.size})"
            )


def _as_idx(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(mask).astype(np.int64)


def random_split(
    table: pd.DataFrame, test_size: float = 0.15, n_folds: int = 5, seed: int = 42
) -> list[Split]:
    """Shuffle every window into train or test, ignoring time and identity.

    This is the protocol we are arguing against. It is included so the size of
    the effect can be measured on the same data rather than asserted.
    """
    rng = np.random.default_rng(seed)
    n = len(table)
    n_test = max(1, int(round(n * test_size)))
    splits = []
    for fold in range(n_folds):
        perm = rng.permutation(n)
        splits.append(
            Split(
                train_idx=np.sort(perm[n_test:]),
                test_idx=np.sort(perm[:n_test]),
                protocol="random",
                fold=fold,
                note=f"{test_size:.0%} of windows held out at random",
            )
        )
    return splits


def time_blocked_split(
    table: pd.DataFrame, n_folds: int = 5, test_frac: float | None = None
) -> list[Split]:
    """Hold out a contiguous time block from *within each recording*.

    With the default `test_frac` (None), fold k's test block is the k-th of
    `n_folds` contiguous chunks that exactly tile every recording end to end
    — across all folds, every window is held out in exactly one fold (see
    `test_time_blocked_folds_tile_every_window_exactly_once`). Boundaries are
    computed once per recording via `linspace` rather than accumulated
    per-fold, so rounding can't drift and leave a gap or overlap between
    consecutive folds.

    Pass an explicit `test_frac` to hold out a differently-sized block per
    fold instead (e.g. small blocks across many folds) — that mode does not
    guarantee gap-free or overlap-free coverage across folds, since the block
    size is then decoupled from `n_folds`.

    Windows are already non-overlapping across the boundary because
    `build_window_table` never emits a window that straddles two blocks — see
    `window_start`/`window_end`.
    """
    splits = []
    for fold in range(n_folds):
        test_mask = np.zeros(len(table), dtype=bool)
        for _, group in table.groupby("recording_id", sort=False):
            order = group.sort_values("window_start").index.to_numpy()
            n = len(order)
            if test_frac is None:
                bounds = np.round(np.linspace(0, n, n_folds + 1)).astype(int)
                start, end = bounds[fold], bounds[fold + 1]
            else:
                n_test = max(1, int(round(n * test_frac)))
                start = min(int(round(fold * n * test_frac)), n - n_test)
                end = start + n_test
            test_mask[order[start:end]] = True
        splits.append(
            Split(
                train_idx=_as_idx(~test_mask),
                test_idx=_as_idx(test_mask),
                protocol="time_blocked",
                fold=fold,
                note=(
                    f"contiguous block {fold + 1}/{n_folds} per recording (exact tiling)"
                    if test_frac is None
                    else f"contiguous {test_frac:.0%} block per recording, offset {fold}"
                ),
            )
        )
    return splits


def trial_holdout_split(table: pd.DataFrame, n_folds: int | None = None) -> list[Split]:
    """Hold out entire trials. Leave-one-trial-out across all subjects.

    Raises if the dataset has only one trial per (subject, gesture): in that
    case this question simply cannot be asked of the data, and returning a
    degraded split would produce a number that looks like an answer.
    """
    trials = sorted(table["trial"].unique())
    if len(trials) < 2:
        raise ValueError(
            "trial_holdout needs at least 2 trials per gesture; this dataset has "
            f"{len(trials)}. Nothing to hold out — this is exactly the limitation "
            "that motivates the comparison."
        )
    folds = trials if n_folds is None else trials[:n_folds]
    splits = []
    for fold, trial in enumerate(folds):
        test_mask = (table["trial"] == trial).to_numpy()
        splits.append(
            Split(
                train_idx=_as_idx(~test_mask),
                test_idx=_as_idx(test_mask),
                protocol="trial_holdout",
                fold=fold,
                note=f"trial {trial} held out entirely",
            )
        )
    return splits


def subject_holdout_split(
    table: pd.DataFrame, n_folds: int | None = None, seed: int = 42
) -> list[Split]:
    """Hold out entire subjects. Leave-one-subject-out, capped at n_folds."""
    subjects = sorted(table["subject"].unique())
    if len(subjects) < 2:
        raise ValueError(
            f"subject_holdout needs at least 2 subjects; this dataset has {len(subjects)}."
        )
    if n_folds is not None and n_folds < len(subjects):
        rng = np.random.default_rng(seed)
        subjects = sorted(rng.choice(subjects, size=n_folds, replace=False).tolist())
    splits = []
    for fold, subject in enumerate(subjects):
        test_mask = (table["subject"] == subject).to_numpy()
        splits.append(
            Split(
                train_idx=_as_idx(~test_mask),
                test_idx=_as_idx(test_mask),
                protocol="subject_holdout",
                fold=fold,
                note=f"subject {subject} held out entirely",
            )
        )
    return splits


def make_splits(
    table: pd.DataFrame, protocol: str, n_folds: int = 5, seed: int = 42
) -> list[Split]:
    if protocol == "random":
        return random_split(table, n_folds=n_folds, seed=seed)
    if protocol == "time_blocked":
        return time_blocked_split(table, n_folds=n_folds)
    if protocol == "trial_holdout":
        return trial_holdout_split(table, n_folds=n_folds)
    if protocol == "subject_holdout":
        return subject_holdout_split(table, n_folds=n_folds, seed=seed)
    raise ValueError(f"unknown protocol {protocol!r}; expected one of {PROTOCOLS}")


def audit(table: pd.DataFrame, split: Split) -> dict[str, object]:
    """Report what a split actually separated. Printed alongside every result.

    A protocol claiming to hold out subjects should share zero subjects between
    train and test; if it shares any, the number it produces is not the number
    it claims to be.
    """
    tr, te = table.iloc[split.train_idx], table.iloc[split.test_idx]
    return {
        "protocol": split.protocol,
        "fold": split.fold,
        "n_train": len(tr),
        "n_test": len(te),
        "shared_subjects": len(set(tr["subject"]) & set(te["subject"])),
        "shared_recordings": len(set(tr["recording_id"]) & set(te["recording_id"])),
        "shared_trials": len(set(tr["trial"]) & set(te["trial"])),
        "test_gestures": te["gesture"].nunique(),
    }
