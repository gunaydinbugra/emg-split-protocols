"""Print the layout of a downloaded dataset directory.

Run this before the first real-data experiment. The loaders in
src/data/public.py are written against each dataset's published description,
not against a verified copy, so this is the tool for checking whether the
filename patterns match reality.

    python scripts/inspect_data.py data/fors-emg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--max-files", type=int, default=15)
    args = p.parse_args()

    files = sorted(q for q in args.root.rglob("*") if q.is_file())
    if not files:
        raise SystemExit(f"nothing under {args.root}")

    exts: dict[str, int] = {}
    for q in files:
        exts[q.suffix.lower()] = exts.get(q.suffix.lower(), 0) + 1
    print(f"{len(files)} files under {args.root}")
    print("extensions:", ", ".join(f"{k or '(none)'}={v}" for k, v in sorted(exts.items())))

    print(f"\nfirst {args.max_files} paths, relative:")
    for q in files[: args.max_files]:
        print("  ", q.relative_to(args.root))

    sample = next((q for q in files if q.suffix.lower() in (".mat", ".csv", ".txt")), None)
    if sample is None:
        return
    print(f"\npreview of {sample.name}:")
    if sample.suffix.lower() == ".mat":
        from scipy.io import loadmat
        mat = loadmat(sample)
        for k, v in mat.items():
            if not k.startswith("__"):
                shape = getattr(v, "shape", type(v).__name__)
                print(f"   {k}: {shape}")
    else:
        with sample.open() as fh:
            for i, line in enumerate(fh):
                if i >= 5:
                    break
                print("   ", line.rstrip()[:120])


if __name__ == "__main__":
    main()
