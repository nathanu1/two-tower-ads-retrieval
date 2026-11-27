"""Temporal train/validation/test split (ADR-0004)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    val_day: int
    test_start_day: int

    def summary(self) -> dict:
        return {
            "train_events": len(self.train),
            "val_events": len(self.val),
            "test_events": len(self.test),
            "train_days": f"[0, {self.val_day})",
            "val_day": self.val_day,
            "test_days": f"[{self.test_start_day}, {int(self.test['day'].max())}]",
        }


def temporal_split(clicks: pd.DataFrame, val_day: int, test_start_day: int) -> Split:
    """Split by day: train < val_day, val == val_day, test >= test_start_day.

    Days strictly between val_day and test_start_day (if any) are dropped, which creates a
    gap that mimics the delay between training and deployment.
    """
    if not (0 < val_day < test_start_day):
        raise ValueError("need 0 < val_day < test_start_day")
    day = clicks["day"]
    train = clicks[day < val_day]
    val = clicks[day == val_day]
    test = clicks[day >= test_start_day]
    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        raise ValueError("empty split; check val_day / test_start_day against the data")
    assert train["ts"].max() < val["ts"].min() <= test["ts"].min(), "temporal order violated"
    return Split(
        train=train.reset_index(drop=True),
        val=val.reset_index(drop=True),
        test=test.reset_index(drop=True),
        val_day=val_day,
        test_start_day=test_start_day,
    )
