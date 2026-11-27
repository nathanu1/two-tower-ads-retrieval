import json

import numpy as np

from twotower.data.synthetic import GroundTruth, SyntheticConfig, click_logit_rows


def test_ctr_is_calibrated(small_data):
    s = json.loads((small_data / "summary.json").read_text())
    assert 0.02 <= s["ctr"] <= 0.045
    assert s["clicks"] > 1000


def test_click_log_schema(raw):
    clicks = raw["clicks"]
    for c in (
        "user_id",
        "ad_id",
        "day",
        "hour",
        "hour_f",
        "dow",
        "device",
        "region",
        "position",
        "ts",
    ):
        assert c in clicks.columns
    assert clicks["ts"].is_monotonic_increasing
    assert clicks["hour"].between(0, 23).all()
    assert clicks["dow"].between(0, 6).all()
    assert (clicks["dow"] == clicks["day"] % 7).all()


def test_oracle_matches_rowwise_formula(small_data, raw):
    gt = GroundTruth.load(small_data / "ground_truth.npz")
    s = raw["clicks"].sample(40, random_state=1)
    z = gt.oracle_logits(
        s.user_id.values,
        s.hour_f.values,
        s.device.values,
        s.region.values,
        s.dow.values,
        s.day.values,
    )
    row = click_logit_rows(
        gt,
        s.user_id.values,
        s.ad_id.values,
        s.hour_f.values,
        s.device.values,
        s.region.values,
        s.dow.values,
        np.zeros(len(s), dtype=int),
    )
    np.testing.assert_allclose(z[np.arange(len(s)), s.ad_id.values], row, atol=1e-4)
    assert not np.isinf(z[np.arange(len(s)), s.ad_id.values]).any(), "clicked ads must be active"


def test_oracle_masks_unlaunched_ads(small_data):
    gt = GroundTruth.load(small_data / "ground_truth.npz")
    cold = np.flatnonzero(gt.ad_start_day >= 12)
    assert len(cold) > 0
    z = gt.oracle_logits(
        np.array([0]), np.array([12.0]), np.array([1]), np.array([0]), np.array([0]), np.array([0])
    )
    assert np.isinf(z[0, cold]).all()
    zl = gt.oracle_logged_logits(
        np.array([0]), np.array([12.0]), np.array([1]), np.array([0]), np.array([0]), np.array([0])
    )
    assert np.isinf(zl[0, cold]).all() and np.isfinite(zl[0, gt.ad_start_day == 0]).all()


def test_cold_start_ads_never_appear_before_launch(small_data, raw):
    gt = GroundTruth.load(small_data / "ground_truth.npz")
    clicks, stats = raw["clicks"], raw["stats"]
    first_click = clicks.groupby("ad_id")["day"].min()
    start = gt.ad_start_day[first_click.index.to_numpy()]
    assert (first_click.to_numpy() >= start).all()
    before = stats[stats["day"] < stats["ad_id"].map(lambda a: gt.ad_start_day[a])]
    assert (before["impressions"] == 0).all()


def test_generation_is_deterministic(tmp_path):
    from twotower.data.synthetic import generate

    cfg = SyntheticConfig.small(n_impressions=20_000, chunk_size=10_000)
    a = generate(cfg, tmp_path / "a", verbose=False)
    b = generate(cfg, tmp_path / "b", verbose=False)
    import pandas as pd

    pd.testing.assert_frame_equal(pd.read_parquet(a["clicks"]), pd.read_parquet(b["clicks"]))
