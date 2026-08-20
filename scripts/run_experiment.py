"""Run every split protocol against every model on one dataset.

    python scripts/run_experiment.py --dataset synthetic
    python scripts/run_experiment.py --dataset fors_emg --root data/fors-emg
    python scripts/run_experiment.py --dataset mendeley_semg --root data/mendeley

Writes results/<dataset>/{folds,summary,autocorrelation,permutation}.csv and
prints the summary table. Protocols the dataset cannot support (for example
trial_holdout on a single-trial dataset) are skipped with the reason printed,
never silently substituted.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import describe, load_synthetic  # noqa: E402
from src.data.base import Recording  # noqa: E402
from src.data.public import LOADERS  # noqa: E402
from src.evaluate import MODELS, permutation_null, run_fold, summarise  # noqa: E402
from src.features import build_window_table, lag_one_autocorrelation  # noqa: E402
from src.splits import PROTOCOLS, make_splits  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="synthetic",
                   choices=["synthetic", *LOADERS.keys()])
    p.add_argument("--root", type=Path, default=None,
                   help="Data directory (required for real datasets)")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    p.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=PROTOCOLS)
    p.add_argument("--window-ms", type=float, default=200.0)
    p.add_argument("--step-ms", type=float, default=50.0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-subjects", type=int, default=None)
    p.add_argument("--permutations", type=int, default=0,
                   help="Permutation-null draws per protocol (0 to skip; 200 is a "
                        "reasonable check, and it is slow)")
    p.add_argument("--drop-onset", type=float, default=0.0,
                   help="Discard this leading fraction of every recording before "
                        "windowing, applied identically to every class (0 to skip, "
                        "the default). For checking whether a fold's difficulty "
                        "is an acquisition-onset artefact — not a knob to tune "
                        "until an effect appears.")
    p.add_argument("--out", type=Path, default=Path("results"))
    return p.parse_args()


def drop_onset(recordings: list[Recording], frac: float) -> list[Recording]:
    if not frac:
        return recordings
    if not 0.0 < frac < 1.0:
        raise SystemExit(f"--drop-onset must be in (0, 1), got {frac}")
    out = []
    for rec in recordings:
        cut = int(round(frac * rec.n_samples))
        out.append(
            Recording(
                signal=rec.signal[cut:],
                subject=rec.subject,
                gesture=rec.gesture,
                trial=rec.trial,
                fs=rec.fs,
                meta=rec.meta,
            )
        )
    return out


def load(args: argparse.Namespace):
    if args.dataset == "synthetic":
        return load_synthetic(seed=args.seed)
    if args.root is None:
        raise SystemExit(f"--root is required for --dataset {args.dataset}")
    return LOADERS[args.dataset](args.root, max_subjects=args.max_subjects)


def main() -> None:
    args = parse_args()
    t0 = time.time()

    recordings = load(args)
    print(f"[data] {describe(recordings)}")
    if args.drop_onset:
        recordings = drop_onset(recordings, args.drop_onset)
        print(f"[data] dropped leading {args.drop_onset:.0%} of every recording "
              f"({describe(recordings)})")
    n_channels = recordings[0].n_channels

    ac = lag_one_autocorrelation(recordings)
    print(f"[data] lag-1 autocorrelation: median {ac['lag1'].median():.4f}, "
          f"range {ac['lag1'].min():.4f}–{ac['lag1'].max():.4f}")

    table = build_window_table(recordings, window_ms=args.window_ms, step_ms=args.step_ms)
    print(f"[features] {len(table):,} windows x {n_channels * 6} features")

    rows, skipped = [], {}
    for protocol in args.protocols:
        try:
            splits = make_splits(table, protocol, n_folds=args.folds, seed=args.seed)
        except ValueError as exc:
            skipped[protocol] = str(exc)
            print(f"[skip] {protocol}: {exc}")
            continue
        for model in args.models:
            for split in splits:
                rows.append(run_fold(table, split, model, n_channels, seed=args.seed))
            done = [r for r in rows if r["protocol"] == protocol and r["model"] == model]
            mean = sum(r["accuracy"] for r in done) / len(done)
            print(f"[run] {protocol:16s} {model:4s} acc={mean:.4f} ({len(done)} folds)")

    results = pd.DataFrame(rows)
    summary = summarise(results)

    perm = pd.DataFrame()
    if args.permutations:
        best = args.models[-1]
        perm_rows = []
        for protocol in summary["protocol"].unique():
            split = make_splits(table, protocol, n_folds=args.folds, seed=args.seed)[0]
            perm_rows.append(
                {"protocol": protocol, "model": best,
                 **permutation_null(table, split, best, n_channels,
                                    n_permutations=args.permutations, seed=args.seed)}
            )
            print(f"[perm] {protocol}: p={perm_rows[-1]['p_value']:.4f}")
        perm = pd.DataFrame(perm_rows)

    out = args.out / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "folds.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    ac.to_csv(out / "autocorrelation.csv", index=False)
    if not perm.empty:
        perm.to_csv(out / "permutation.csv", index=False)

    tb_folds = results[results["protocol"] == "time_blocked"].sort_values(["model", "fold"])
    if not tb_folds.empty:
        tb_folds[["protocol", "model", "fold", "accuracy", "macro_f1"]].to_csv(
            out / "time_blocked_folds.csv", index=False
        )

    (out / "run.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(args).items()},
         "skipped": skipped,
         "n_windows": len(table),
         "seconds": round(time.time() - t0, 1)}, indent=2))

    print("\n" + summary.to_string(index=False))
    if not tb_folds.empty:
        # A mean-and-std pair hides fold-to-fold structure a reader should
        # see directly: e.g. the earliest block behaving very differently
        # from later ones. Print every fold's number, not just the summary.
        print("\ntime_blocked, per fold (mean/std above can hide this):")
        print(tb_folds[["model", "fold", "accuracy", "macro_f1"]].to_string(index=False))
    print(f"\n[done] {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
