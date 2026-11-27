#!/usr/bin/env python
"""Evaluate a trained run on the held-out test days.

python scripts/evaluate.py --run results/v4_full
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twotower.evaluate import evaluate_run  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--no-ann", action="store_true")
    args = p.parse_args()
    evaluate_run(args.run, with_ann=not args.no_ann)


if __name__ == "__main__":
    main()
