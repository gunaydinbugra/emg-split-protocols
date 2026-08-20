"""Build the figures from a finished run.

    python scripts/make_figures.py --results results/synthetic

Produces figures/<dataset>/:
    protocol_ladder.png     accuracy per protocol, per model — the headline
    autocorrelation.png     lag-1 autocorrelation, the reason the ladder exists
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ORDER = ["random", "time_blocked", "trial_holdout", "subject_holdout"]
LABELS = {
    "random": "Random\n(windows shuffled)",
    "time_blocked": "Time-blocked\n(within recording)",
    "trial_holdout": "Trial held out\n(same subject)",
    "subject_holdout": "Subject held out\n(unseen user)",
}
QUESTION = {
    "random": "seen most of this recording already",
    "time_blocked": "later part of a seen recording",
    "trial_holdout": "an independently repeated attempt",
    "subject_holdout": "a user the model has never seen",
}


def ladder(summary: pd.DataFrame, out: Path, title: str) -> None:
    present = [p for p in ORDER if p in set(summary["protocol"])]
    models = sorted(summary["model"].unique())
    fig, ax = plt.subplots(figsize=(9, 5.2))

    width = 0.8 / max(len(models), 1)
    for i, model in enumerate(models):
        sub = summary[summary["model"] == model].set_index("protocol").reindex(present)
        xs = [j + i * width - 0.4 + width / 2 for j in range(len(present))]
        ax.bar(
            xs,
            sub["accuracy_mean"],
            width=width * 0.92,
            yerr=sub["accuracy_std"].fillna(0),
            capsize=3,
            label=model.upper(),
        )

    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([LABELS[p] for p in present], fontsize=9)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.02)
    ax.axhline(1.0, color="0.85", lw=0.8, zorder=0)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=11, loc="left")
    ax.legend(frameon=False, ncols=len(models), loc="upper center",
              bbox_to_anchor=(0.5, -0.13))
    fig.text(
        0.01, -0.10,
        "Same data, same features, same models. Only the train/test partition differs.",
        fontsize=8.5, color="0.35",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def time_blocked_per_fold(folds: pd.DataFrame, out: Path, title: str) -> None:
    """Per-fold time_blocked accuracy, one line per model.

    The ladder figure's mean+std bar for time_blocked can hide large
    fold-to-fold swings (e.g. the earliest block of every recording scoring
    far below the rest) -- this plots every fold so that structure is visible
    directly instead of being averaged away.
    """
    tb = folds[folds["protocol"] == "time_blocked"].sort_values(["model", "fold"])
    if tb.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for model in sorted(tb["model"].unique()):
        sub = tb[tb["model"] == model]
        ax.plot(sub["fold"], sub["accuracy"], marker="o", label=model.upper())
    ax.set_xlabel("Fold (k-th contiguous block of each recording, in order)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.02)
    n_folds = tb["fold"].nunique()
    ax.set_xticks(sorted(tb["fold"].unique()))
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.text(
        0.01, -0.06,
        f"Each fold holds out a different 1/{n_folds} block of every recording -- "
        "the mean hides this if folds disagree.",
        fontsize=8.5, color="0.35",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


def autocorr(ac: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(ac["lag1"].dropna(), bins=40, color="#3b6ea5", edgecolor="white")
    median = ac["lag1"].median()
    ax.axvline(median, color="#b03030", lw=1.6, label=f"median {median:.3f}")
    ax.set_xlabel("Lag-1 autocorrelation of the raw signal")
    ax.set_ylabel("Channels")
    ax.set_title(
        "Adjacent samples are near-copies of each other —\n"
        "which is why a random split leaks.",
        fontsize=10, loc="left",
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    out = args.out or Path("figures") / args.results.name
    out.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(args.results / "summary.csv")
    ladder(summary, out / "protocol_ladder.png",
           f"What each accuracy figure actually answers — {args.results.name}")

    folds_path = args.results / "folds.csv"
    if folds_path.exists():
        time_blocked_per_fold(
            pd.read_csv(folds_path), out / "time_blocked_per_fold.png",
            f"time_blocked accuracy per fold — {args.results.name}",
        )

    ac_path = args.results / "autocorrelation.csv"
    if ac_path.exists():
        autocorr(pd.read_csv(ac_path), out / "autocorrelation.png")

    best = summary.sort_values("accuracy_mean", ascending=False).iloc[0]["model"]
    rows = summary[summary["model"] == best].set_index("protocol")
    print(f"\n{best.upper()} — what each number answers:\n")
    for proto in ORDER:
        if proto in rows.index:
            print(f"  {rows.loc[proto, 'accuracy_mean']:.4f}  can label {QUESTION[proto]}")
    print(f"\n[done] -> {out}")


if __name__ == "__main__":
    main()
