"""Models, metrics, and the permutation control.

Standardisation is fitted on the training partition only, inside every fold.
Fitting it on the full table before splitting would leak test statistics into
training and quietly shrink the very gap this repository measures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import feature_columns
from .splits import Split, audit

MODELS = ("lda", "svm", "mlp")


def make_model(name: str, seed: int = 42) -> Pipeline:
    if name == "lda":
        clf = LinearDiscriminantAnalysis()
    elif name == "svm":
        clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=seed)
    elif name == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(64, 64, 64),
            activation="relu",
            alpha=1e-4,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=1000,
            early_stopping=False,
            random_state=seed,
        )
    else:
        raise ValueError(f"unknown model {name!r}; expected one of {MODELS}")
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def _xy(table: pd.DataFrame, n_channels: int) -> tuple[np.ndarray, np.ndarray]:
    cols = feature_columns(n_channels)
    return table[cols].to_numpy(), table["gesture"].to_numpy()


def run_fold(
    table: pd.DataFrame, split: Split, model_name: str, n_channels: int, seed: int = 42
) -> dict[str, object]:
    X, y = _xy(table, n_channels)
    model = make_model(model_name, seed=seed)
    model.fit(X[split.train_idx], y[split.train_idx])
    pred = model.predict(X[split.test_idx])
    true = y[split.test_idx]
    return {
        **audit(table, split),
        "model": model_name,
        "accuracy": float(accuracy_score(true, pred)),
        "macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(true, pred)),
    }


def permutation_null(
    table: pd.DataFrame,
    split: Split,
    model_name: str,
    n_channels: int,
    n_permutations: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    """Retrain on shuffled training labels to build an empirical null.

    A sanity check for one fixed dataset, not a population-level significance
    test: the shuffle destroys the label mapping but preserves the temporal
    dependence that the random split exploits.
    """
    X, y = _xy(table, n_channels)
    rng = np.random.default_rng(seed)
    observed = run_fold(table, split, model_name, n_channels, seed)["accuracy"]
    null = np.empty(n_permutations)
    for i in range(n_permutations):
        y_perm = y.copy()
        y_perm[split.train_idx] = rng.permutation(y_perm[split.train_idx])
        model = make_model(model_name, seed=seed)
        model.fit(X[split.train_idx], y_perm[split.train_idx])
        null[i] = accuracy_score(y[split.test_idx], model.predict(X[split.test_idx]))
    p = (np.sum(null >= observed) + 1) / (n_permutations + 1)
    return {
        "observed": float(observed),
        "null_mean": float(null.mean()),
        "null_std": float(null.std()),
        "null_max": float(null.max()),
        "p_value": float(p),
    }


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread per (protocol, model), ordered weakest claim last."""
    order = {"random": 0, "time_blocked": 1, "trial_holdout": 2, "subject_holdout": 3}
    out = (
        results.groupby(["protocol", "model"])
        .agg(
            folds=("accuracy", "size"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            shared_recordings=("shared_recordings", "max"),
            shared_subjects=("shared_subjects", "max"),
        )
        .reset_index()
    )
    out["_o"] = out["protocol"].map(order)
    return out.sort_values(["_o", "model"]).drop(columns="_o").reset_index(drop=True)
