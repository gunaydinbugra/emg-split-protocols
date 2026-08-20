"""Windowing and classical time-domain sEMG features.

Feature choice is deliberately conventional (MAV, RMS, WL, ZC, SSC, VAR) so
that the comparison across split protocols is not confounded by an unusual
representation. The claim under test is about evaluation, not features.

One detail matters for correctness: windows never straddle a recording
boundary, and `window_start` is preserved so `time_blocked_split` can order
them. Overlapping windows within a recording are allowed — that overlap is
precisely the mechanism the random split exploits, and hiding it would remove
the effect we are trying to measure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data.base import Recording

FEATURE_NAMES = ("mav", "rms", "wl", "zc", "ssc", "var")


def _zero_crossings(w: np.ndarray, threshold: float) -> np.ndarray:
    a, b = w[:-1], w[1:]
    return np.sum((a * b < 0) & (np.abs(a - b) > threshold), axis=0)


def _slope_sign_changes(w: np.ndarray, threshold: float) -> np.ndarray:
    d1 = w[1:-1] - w[:-2]
    d2 = w[1:-1] - w[2:]
    return np.sum((d1 * d2 > 0) & ((np.abs(d1) > threshold) | (np.abs(d2) > threshold)), axis=0)


def window_features(w: np.ndarray, threshold: float = 1e-6) -> np.ndarray:
    """Features for one window. `w` is (n_samples, n_channels).

    Returns a flat vector ordered feature-major: all channels' MAV, then all
    channels' RMS, and so on, matching `feature_columns`.
    """
    return np.concatenate(
        [
            np.mean(np.abs(w), axis=0),
            np.sqrt(np.mean(w**2, axis=0)),
            np.sum(np.abs(np.diff(w, axis=0)), axis=0),
            _zero_crossings(w, threshold).astype(float),
            _slope_sign_changes(w, threshold).astype(float),
            np.var(w, axis=0),
        ]
    )


def feature_columns(n_channels: int) -> list[str]:
    return [f"{f}_ch{c}" for f in FEATURE_NAMES for c in range(n_channels)]


def build_window_table(
    recordings: list[Recording],
    window_ms: float = 200.0,
    step_ms: float = 50.0,
    min_windows: int = 2,
) -> pd.DataFrame:
    """Slice every recording into overlapping windows and featurise each one.

    Returns one row per window: identity columns (subject, gesture, trial,
    recording_id, window_start, window_end) followed by the feature columns.
    Recordings too short to yield `min_windows` windows are dropped and
    reported, rather than silently padded.
    """
    rows, feats, dropped = [], [], []
    for rec in recordings:
        wlen = int(round(window_ms * rec.fs / 1000.0))
        step = int(round(step_ms * rec.fs / 1000.0))
        if wlen < 2 or step < 1:
            raise ValueError(f"window_ms/step_ms too small for fs={rec.fs}")
        starts = list(range(0, rec.n_samples - wlen + 1, step))
        if len(starts) < min_windows:
            dropped.append((rec.key, rec.n_samples))
            continue
        rid = f"{rec.subject}|{rec.gesture}|{rec.trial}"
        for s in starts:
            feats.append(window_features(rec.signal[s : s + wlen]))
            rows.append(
                {
                    "subject": rec.subject,
                    "gesture": rec.gesture,
                    "trial": rec.trial,
                    "recording_id": rid,
                    "window_start": s,
                    "window_end": s + wlen,
                }
            )

    if not rows:
        raise ValueError("no windows produced — check window_ms against recording lengths")
    if dropped:
        print(f"[features] dropped {len(dropped)} recordings shorter than {min_windows} windows")

    ident = pd.DataFrame(rows)
    X = pd.DataFrame(np.vstack(feats), columns=feature_columns(recordings[0].n_channels))
    return pd.concat([ident, X], axis=1).reset_index(drop=True)


def lag_one_autocorrelation(recordings: list[Recording]) -> pd.DataFrame:
    """Per-channel lag-1 autocorrelation of the raw signal.

    This is the diagnostic that justifies the whole exercise: the closer this
    sits to 1.0, the more a randomly split test set is made of near-copies of
    the training set.
    """
    out = []
    for rec in recordings:
        for c in range(rec.n_channels):
            x = rec.signal[:, c]
            x = x - x.mean()
            denom = np.sum(x**2)
            r1 = float(np.sum(x[:-1] * x[1:]) / denom) if denom > 0 else np.nan
            out.append(
                {"subject": rec.subject, "gesture": rec.gesture, "channel": c, "lag1": r1}
            )
    return pd.DataFrame(out)
