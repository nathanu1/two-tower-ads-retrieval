import numpy as np
import pytest

from twotower.data.features import PAD, UNK, FeatureSpace, Vocab, add_history_columns
from twotower.data.split import temporal_split


def test_vocab_unk_and_pad():
    v = Vocab([9, 3, 5])
    assert v.size == 5
    np.testing.assert_array_equal(v.encode([3, 5, 9, 4, -1]), [2, 3, 4, UNK, UNK])
    enc = v.encode_padded(np.array([[3, -1], [7, 9]]))
    np.testing.assert_array_equal(enc, [[2, PAD], [UNK, 4]])
    assert Vocab.from_list(v.to_list()).encode([5])[0] == 3


def test_vocab_empty_input():
    assert Vocab([1, 2]).encode(np.array([], dtype=np.int64)).shape == (0,)


def test_temporal_split_is_ordered(raw):
    sp = temporal_split(raw["clicks"], 11, 12)
    assert sp.train["day"].max() < 11
    assert (sp.val["day"] == 11).all()
    assert sp.test["day"].min() >= 12
    assert sp.train["ts"].max() < sp.val["ts"].min() < sp.test["ts"].min()
    with pytest.raises(ValueError):
        temporal_split(raw["clicks"], 12, 11)


def test_history_is_strictly_past_and_ordered(raw):
    h = 4
    df = add_history_columns(raw["clicks"], h)
    assert list(df.index) == list(raw["clicks"].index), "row order must be preserved"
    # brute-force check on a few users
    for uid in df["user_id"].drop_duplicates().head(15):
        g = df[df["user_id"] == uid].sort_values("ts")
        ads = g["ad_id"].tolist()
        for i in range(len(g)):
            expect = ads[max(0, i - h) : i][::-1]
            expect = expect + [-1] * (h - len(expect))
            got = [int(g.iloc[i][f"hist_{k}"]) for k in range(h)]
            assert got == expect


def test_point_in_time_tables(fitted, raw):
    split, fs = fitted
    stats = raw["stats"]
    for d in (0, 3, 11):
        expect = (
            stats[stats["day"] < d]
            .groupby("ad_id")["clicks"]
            .sum()
            .reindex(range(fs.n_ads), fill_value=0)
        )
        np.testing.assert_array_equal(fs.ad_cum_clicks[d], expect.to_numpy())
    # row 0 is all zeros: nothing is known before day 0
    assert fs.ad_cum_imps[0].sum() == 0 and fs.user_cum_clicks[0].sum() == 0
    # the table ends at the test boundary; looking further is an error
    with pytest.raises(ValueError):
        fs._ad_numeric_raw(np.array([0]), np.array([fs.fit_end_day + 1]))


def test_fit_refuses_future_clicks(raw, cfg):
    clicks = add_history_columns(raw["clicks"], cfg.features.history_len)
    sp = temporal_split(clicks, 11, 12)
    with pytest.raises(AssertionError):
        FeatureSpace.fit(
            sp.train, raw["users"], raw["ads"], raw["stats"], clicks, cfg.features, fit_end_day=12
        )


def test_cold_ads_encode_to_unk_and_user_vocab_is_train_only(fitted):
    split, fs = fitted
    cold = np.flatnonzero(fs.ad_meta["start_day"] >= 12)
    assert len(cold) > 0
    assert (fs.vocabs["ad_id"].encode(cold) == UNK).all()
    test_only_users = set(split.test["user_id"]) - set(split.train["user_id"])
    if test_only_users:
        assert (fs.vocabs["user_id"].encode(np.array(sorted(test_only_users))) == UNK).all()


def test_encode_events_shapes_and_types(fitted, cfg):
    split, fs = fitted
    enc = fs.encode_events(split.train)
    n = len(split.train)
    assert enc["user"]["hist_ad_ids"].shape == (n, cfg.features.history_len)
    assert enc["user_num"].shape == (n, 1) and enc["ad_num"].shape == (n, 3)
    assert enc["ad"]["keywords"].shape == (n, cfg.features.max_keywords)
    for v in list(enc["user"].values()) + list(enc["ad"].values()):
        assert v.dtype == np.int64 and v.min() >= 0
    # standardised numerics have ~zero mean on the training events
    assert abs(enc["ad_num"].mean()) < 0.05 and abs(enc["user_num"].mean()) < 0.05


def test_test_encoding_uses_snapshot_day(fitted, cfg):
    split, fs = fitted
    enc = fs.encode_events(split.test, as_of_day=cfg.data.test_start_day)
    assert len(enc["ad_idx"]) == len(split.test)
    with pytest.raises(ValueError):
        fs.encode_events(split.test)  # day 13 is beyond the horizon without a snapshot


def test_catalog_encoding_and_active_mask(fitted):
    split, fs = fitted
    cat = fs.encode_catalog(12)
    assert cat["ad"]["ad_id"].shape == (fs.n_ads,)
    assert fs.active_mask(0).sum() < fs.active_mask(13).sum() == fs.n_ads


def test_feature_space_roundtrip(fitted):
    split, fs = fitted
    fs2 = FeatureSpace.from_state(fs.state())
    a = fs.encode_events(split.val)
    b = fs2.encode_events(split.val)
    for k in a["user"]:
        np.testing.assert_array_equal(a["user"][k], b["user"][k])
    np.testing.assert_allclose(a["ad_num"], b["ad_num"])


def test_cold_ad_numeric_matches_launch_day_profile(fitted):
    split, fs = fitted
    launched_day0 = np.flatnonzero(fs.ad_meta["start_day"] == 0)[:20]
    # on day 0 nothing has been shown yet, so the point-in-time stats equal the cold profile
    expect = fs._standardise(fs._ad_numeric_raw(launched_day0, np.zeros(20, np.int64)), "ad")
    np.testing.assert_allclose(fs.cold_ad_numeric(launched_day0), expect, atol=1e-6)
