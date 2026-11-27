#!/usr/bin/env python
"""Run the evaluative ladder v0 → v4 plus ablations, then regenerate docs/experiments.md.

Each run shares the same generated dataset and seed, so differences are attributable to
the single change named in its description. Runs with an existing eval.json are skipped
unless --force is given.

python scripts/run_ablations.py                 # everything
python scripts/run_ablations.py --only v2_logq v4_full
python scripts/run_ablations.py --report-only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twotower.config import ExperimentConfig  # noqa: E402
from twotower.evaluate import evaluate_run  # noqa: E402
from twotower.report import write_report  # noqa: E402
from twotower.train import train  # noqa: E402

NO_HISTORY = {"features.use_history": False, "model.share_ad_id_embedding": False}
NO_TRICKS = {"train.mixed_negatives": 0, "train.ad_id_dropout": 0.0}

LADDER: list[tuple[str, str, dict]] = [
    (
        "v0_mf_ids_only",
        "user_id × ad_id only (matrix factorisation), in-batch softmax, no correction",
        {
            **NO_HISTORY,
            **NO_TRICKS,
            "features.use_demographics": False,
            "features.use_context": False,
            "features.use_user_numeric": False,
            "features.use_ad_hierarchy": False,
            "features.use_ad_content": False,
            "features.use_ad_numeric": False,
            "train.logq_correction": False,
        },
    ),
    (
        "v1_content",
        "+ demographics, context, ad hierarchy, content and performance features",
        {**NO_HISTORY, **NO_TRICKS, "train.logq_correction": False},
    ),
    ("v2_logq", "+ logQ sampling-bias correction", {**NO_HISTORY, **NO_TRICKS}),
    (
        "v3_history",
        "+ user click history (last 20 ad ids + categories, shared ad-id table)",
        {**NO_TRICKS},
    ),
    ("v4_full", "+ ad-id dropout 0.1 and 512 mixed uniform negatives", {}),
    (
        "v5_cold_sim",
        "+ id-dropout also masks the ad's performance stats (dropped rows look like brand-new ads)",
        {"train.ad_id_dropout_mode": "id_and_stats"},
    ),
    # ---- ablations around v4_full
    (
        "abl_mixed_day_batches",
        "v4 with ordinary shuffled batches that mix as-of days (the ADR-0005 shortcut)",
        {"train.batch_by_day": False},
    ),
    ("abl_no_logq", "v4 without logQ correction", {"train.logq_correction": False}),
    ("abl_no_mns", "v4 without mixed negatives", {"train.mixed_negatives": 0}),
    ("abl_no_id_dropout", "v4 without ad-id dropout", {"train.ad_id_dropout": 0.0}),
    (
        "abl_bpr",
        "v4 features, BPR pairwise loss instead of softmax",
        {"train.loss": "bpr", "train.mixed_negatives": 0},
    ),
    ("abl_temp_0.1", "v4 with temperature 0.10 (default 0.05)", {"model.temperature": 0.1}),
    ("abl_temp_learnable", "v4 with learnable temperature", {"model.learnable_temperature": True}),
    (
        "abl_no_shared_ad_emb",
        "v4 with separate ad-id tables for history and ad tower",
        {"model.share_ad_id_embedding": False},
    ),
]


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()

    base = ExperimentConfig.from_yaml(args.config)
    if not args.report_only:
        for name, desc, overrides in LADDER:
            if args.only and name not in args.only:
                continue
            cfg = base.override(name=name, description=desc, **overrides)
            run_dir = Path(cfg.out_dir) / name
            if (run_dir / "eval.json").exists() and not args.force:
                print(f"[skip] {name} (eval.json exists)")
                continue
            t0 = time.time()
            print(f"\n=== {name}: {desc}")
            train(cfg)
            evaluate_run(run_dir)
            print(f"=== {name} done in {time.time() - t0:.0f}s")
    write_report(Path(base.out_dir), Path("docs/experiments.md"), Path("assets"))
    print("report written")


if __name__ == "__main__":
    main()
