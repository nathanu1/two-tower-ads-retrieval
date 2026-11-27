#!/usr/bin/env python
"""Train (and by default evaluate) one experiment.

python scripts/train.py --config configs/base.yaml
python scripts/train.py --config configs/base.yaml --set name=quick train.epochs=2 train.max_train_events=50000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twotower.config import ExperimentConfig  # noqa: E402
from twotower.evaluate import evaluate_run  # noqa: E402
from twotower.train import train  # noqa: E402


def parse_overrides(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    p.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.lr=0.0005")
    p.add_argument("--no-eval", action="store_true")
    args = p.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config).override(**parse_overrides(args.set))
    result = train(cfg)
    print(
        f"best val hit@50 = {result['best_val_hit@50']:.4f} (epoch {result['best_epoch']}) → {result['run_dir']}"
    )
    if not args.no_eval:
        print("test evaluation:")
        evaluate_run(result["run_dir"])


if __name__ == "__main__":
    main()
