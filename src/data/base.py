"""Common data model.

Every dataset is normalised into a list of `Recording` objects. A Recording is
one continuous acquisition of one gesture by one subject. Keeping `subject`,
`gesture` and `trial` as explicit fields is what makes the split protocols in
`src.splits` possible: each protocol partitions along a different one of them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Recording:
    """One continuous single-gesture acquisition.

    Attributes:
        signal: (n_samples, n_channels) float array, in acquisition order.
            Row order is meaningful — the time-blocked split depends on it.
        subject: Subject identifier.
        gesture: Gesture / class label.
        trial: Repetition index of this gesture for this subject. Datasets with
            a single repetition per gesture should use 0 for all recordings;
            `trial_holdout` will then correctly refuse to run.
        fs: Sampling rate in Hz.
        meta: Free-form extras (forearm orientation, electrode position, ...).
    """

    signal: np.ndarray
    subject: str
    gesture: str
    trial: int
    fs: float
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.signal.ndim != 2:
            raise ValueError(
                f"signal must be (n_samples, n_channels), got shape {self.signal.shape}"
            )
        if self.signal.shape[0] < self.signal.shape[1]:
            raise ValueError(
                f"signal has {self.signal.shape[0]} samples and "
                f"{self.signal.shape[1]} channels — axes are probably transposed"
            )
        self.signal = np.asarray(self.signal, dtype=np.float64)

    @property
    def n_samples(self) -> int:
        return self.signal.shape[0]

    @property
    def n_channels(self) -> int:
        return self.signal.shape[1]

    @property
    def key(self) -> tuple[str, str, int]:
        """Identity of this recording. Unique within a dataset."""
        return (self.subject, self.gesture, self.trial)


def describe(recordings: list[Recording]) -> str:
    """One-paragraph summary, printed at the top of every experiment run."""
    subjects = sorted({r.subject for r in recordings})
    gestures = sorted({r.gesture for r in recordings})
    trials = sorted({r.trial for r in recordings})
    fs = sorted({r.fs for r in recordings})
    total = sum(r.n_samples for r in recordings)
    chans = sorted({r.n_channels for r in recordings})
    return (
        f"{len(recordings)} recordings | {len(subjects)} subjects | "
        f"{len(gestures)} gestures | {len(trials)} trials per gesture | "
        f"{chans} channels | {fs} Hz | {total:,} raw samples"
    )
