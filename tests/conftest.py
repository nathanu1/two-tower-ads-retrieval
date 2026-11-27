import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twotower.config import ExperimentConfig  # noqa: E402
from twotower.data.features import FeatureSpace, add_history_columns  # noqa: E402
from twotower.data.split import temporal_split  # noqa: E402
from twotower.data.synthetic import SyntheticConfig, generate  # noqa: E402


@pytest.fixture(scope="session")
def small_data(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("data")
    generate(SyntheticConfig.small(), out, verbose=False)
    return out


@pytest.fixture(scope="session")
def raw(small_data):
    return {
        "clicks": pd.read_parquet(small_data / "clicks.parquet"),
        "users": pd.read_parquet(small_data / "users.parquet"),
        "ads": pd.read_parquet(small_data / "ads.parquet"),
        "stats": pd.read_parquet(small_data / "ad_daily_stats.parquet"),
    }


@pytest.fixture(scope="session")
def cfg(small_data) -> ExperimentConfig:
    c = ExperimentConfig()
    c.data.data_dir = str(small_data)
    c.features.history_len = 5
    c.train.epochs = 2
    c.train.batch_size = 128
    return c


@pytest.fixture(scope="session")
def fitted(raw, cfg):
    clicks = add_history_columns(raw["clicks"], cfg.features.history_len)
    split = temporal_split(clicks, cfg.data.val_day, cfg.data.test_start_day)
    fs = FeatureSpace.fit(
        split.train,
        raw["users"],
        raw["ads"],
        raw["stats"],
        pd.concat([split.train, split.val]),
        cfg.features,
        fit_end_day=cfg.data.test_start_day,
    )
    return split, fs
