"""A synthetic sEMG-like dataset with the two properties that matter.

It exists so the pipeline can be run, tested and demonstrated before any real
data is downloaded — and so the split-protocol effect can be shown on data
whose generating process is known rather than assumed.

Two properties are built in deliberately:

  1. Strong temporal autocorrelation. Envelopes are low-pass filtered noise, so
     adjacent windows are near-copies. This is what a random split exploits.

  2. Subject-specific gain and offset per channel. Gestures are separable
     within a subject but shift between subjects, so subject-held-out accuracy
     falls below trial-held-out accuracy — the same ordering seen on real data.

The numbers this produces are not a result about EMG. They are a test that the
measurement apparatus responds the way it should.
"""

from __future__ import annotations

import numpy as np

from .base import Recording


def _ar1(n: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    """First-order autoregressive noise; rho controls lag-1 autocorrelation."""
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = rho * x[t - 1] + np.sqrt(1 - rho**2) * e[t]
    return x


def load_synthetic(
    n_subjects: int = 8,
    n_gestures: int = 6,
    n_trials: int = 4,
    n_channels: int = 8,
    fs: float = 1000.0,
    duration_s: float = 3.0,
    rho: float = 0.995,
    subject_shift: float = 0.35,
    trial_jitter: float = 0.12,
    seed: int = 0,
) -> list[Recording]:
    """Generate a full synthetic dataset.

    Args:
        rho: Lag-1 autocorrelation of the envelope. Higher means a random split
            leaks more.
        subject_shift: Size of the per-subject channel gain/offset shift.
            Raising it widens the gap between trial- and subject-held-out.
        trial_jitter: Trial-to-trial variation within a subject.
    """
    rng = np.random.default_rng(seed)
    n = int(fs * duration_s)

    # Each gesture is a fixed activation pattern across channels.
    patterns = rng.uniform(0.2, 1.0, size=(n_gestures, n_channels))
    # Each subject rescales and offsets every channel.
    gains = 1.0 + subject_shift * rng.standard_normal((n_subjects, n_channels))
    offsets = subject_shift * rng.standard_normal((n_subjects, n_channels))

    recordings: list[Recording] = []
    for s in range(n_subjects):
        for g in range(n_gestures):
            for t in range(n_trials):
                jitter = 1.0 + trial_jitter * rng.standard_normal(n_channels)
                level = patterns[g] * gains[s] * jitter + offsets[s]
                sig = np.empty((n, n_channels))
                for c in range(n_channels):
                    envelope = np.abs(level[c]) * (1.0 + 0.25 * _ar1(n, rho, rng))
                    sig[:, c] = envelope * _ar1(n, 0.6, rng)
                recordings.append(
                    Recording(
                        signal=sig,
                        subject=f"S{s:02d}",
                        gesture=f"G{g:02d}",
                        trial=t,
                        fs=fs,
                        meta={"source": "synthetic"},
                    )
                )
    return recordings
