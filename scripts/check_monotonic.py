"""Assert that accuracy does not increase as the held-out question gets harder.

This is the repository's headline claim, checked in CI rather than left to the
reader's trust in a figure. If a refactor silently breaks a split — say
`subject_holdout` starts leaking subjects — the ladder flattens and this exits
non-zero.

    python scripts/check_monotonic.py results/synthetic/summary.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ORDER = ["random", "time_blocked", "trial_holdout", "subject_holdout"]

# Fold-to-fold noise is real, especially for subject_holdout on few subjects,
# so a small increase is not treated as a failure. A large one is.
TOLERANCE = 0.02


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("--tolerance", type=float, default=TOLERANCE)
    args = p.parse_args()

    summary = pd.read_csv(args.summary)
    failures = []

    for model, group in summary.groupby("model"):
        row = group.set_index("protocol")
        present = [p_ for p_ in ORDER if p_ in row.index]
        accs = [(p_, float(row.loc[p_, "accuracy_mean"])) for p_ in present]

        print(f"\n{model.upper()}")
        for name, acc in accs:
            print(f"  {name:16s} {acc:.4f}")

        for (n0, a0), (n1, a1) in zip(accs, accs[1:]):
            if a1 > a0 + args.tolerance:
                failures.append(
                    f"{model}: {n1} ({a1:.4f}) exceeds {n0} ({a0:.4f}) by more "
                    f"than {args.tolerance:.2f} — the harder question should not "
                    f"be answered better; check the split for leakage"
                )

    # An audit failure is unconditional: a protocol that shares what it claims
    # to hold out is broken regardless of the accuracy it produces.
    for _, r in summary.iterrows():
        if r["protocol"] == "subject_holdout" and r["shared_subjects"] > 0:
            failures.append(f"subject_holdout shared {r['shared_subjects']} subjects")
        if r["protocol"] == "trial_holdout" and r["shared_recordings"] > 0:
            failures.append(f"trial_holdout shared {r['shared_recordings']} recordings")

    if failures:
        print("\nFAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("\nLadder is monotonic within tolerance and no split leaked its own unit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
