#!/usr/bin/env python
"""Generate the synthetic ad-click log.

Examples
--------
python scripts/generate_data.py --out data            # default 20M impressions
python scripts/generate_data.py --out data --small    # tiny world for a quick look
python scripts/generate_data.py --out data --n-impressions 5000000 --seed 7
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twotower.data.synthetic import SyntheticConfig, generate  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--small", action="store_true", help="use the tiny test configuration")
    for f in fields(SyntheticConfig):
        p.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), default=None)
    args = p.parse_args()

    overrides = {
        f.name: getattr(args, f.name)
        for f in fields(SyntheticConfig)
        if getattr(args, f.name) is not None
    }
    cfg = SyntheticConfig.small(**overrides) if args.small else SyntheticConfig(**overrides)
    t0 = time.time()
    generate(cfg, args.out)
    print(f"done in {time.time() - t0:.1f}s → {args.out}")


if __name__ == "__main__":
    main()
