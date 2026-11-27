import numpy as np

from twotower.model.metrics import (
    catalog_coverage,
    metrics_from_ranks,
    new_item_share,
    popularity_bias,
    rank_by_day,
    rank_positives,
    slice_metrics,
)


def test_metrics_from_known_ranks():
    ranks = np.array([0, 4, 60, 150])
    m = metrics_from_ranks(ranks)
    assert m["hit@10"] == 0.5 and m["hit@50"] == 0.5 and m["hit@100"] == 0.75
    assert np.isclose(m["ndcg@10"], (1.0 + 1.0 / np.log2(6)) / 4)
    assert np.isclose(m["mrr@100"], (1.0 + 1.0 / 5 + 1.0 / 61) / 4)
    assert m["median_rank"] == 32.0


def test_rank_positives_matches_argsort_and_respects_active_mask():
    rng = np.random.default_rng(0)
    q, n = 50, 200
    scores = rng.random((q, n)).astype(np.float32)
    pos = rng.integers(0, 150, q)  # positives always active
    active = np.arange(n) < 150
    ranks, topk = rank_positives(lambda s, e: scores[s:e], q, pos, active, k_list=20, chunk=16)
    masked = scores.copy()
    masked[:, ~active] = -np.inf
    order = np.argsort(-masked, axis=1)
    expect = np.array([np.flatnonzero(order[i] == pos[i])[0] for i in range(q)])
    np.testing.assert_array_equal(ranks, expect)
    np.testing.assert_array_equal(topk, order[:, :20])
    assert not np.isin(topk, np.flatnonzero(~active)).any()


def test_ties_are_pessimistic():
    scores = np.array([[1.0, 1.0, 0.5]], dtype=np.float32)
    ranks, _ = rank_positives(
        lambda s, e: scores[s:e], 1, np.array([1]), np.ones(3, bool), k_list=2
    )
    assert ranks[0] == 1  # the tied item counts as ranked above


def test_rank_by_day_uses_per_day_candidates():
    scores = np.tile(np.array([[3.0, 2.0, 1.0]], dtype=np.float32), (4, 1))
    days = np.array([0, 0, 1, 1])
    pos = np.array([1, 1, 1, 1])
    active = {0: np.array([False, True, True]), 1: np.array([True, True, True])}
    ranks, topk = rank_by_day(lambda qi: scores[qi], days, pos, lambda d: active[d], k_list=2)
    np.testing.assert_array_equal(ranks, [0, 0, 1, 1])
    assert topk.shape == (4, 2)


def test_coverage_and_popularity_bias():
    topk = np.array([[0, 1], [0, 1], [0, 2]])
    assert catalog_coverage(topk, 10) == 0.3
    counts = np.array([100.0, 50.0, 1.0, 0.0, 0.0])
    pb = popularity_bias(topk, np.array([2, 3, 4]), counts)
    assert pb["pop_lift"] > 1.0
    assert 0.0 <= pb["tail_share@k"] <= 1.0


def test_slice_metrics_skips_empty():
    ranks = np.array([0, 5, 20, 80])
    out = slice_metrics(ranks, {"a": np.array([1, 1, 0, 0], bool), "empty": np.zeros(4, bool)})
    assert "empty" not in out and out["a"]["n"] == 2 and out["a"]["hit@10"] == 1.0


def test_new_item_share():
    counts = np.array([10.0, 0.0, 3.0, 0.0])
    assert new_item_share(np.array([[1, 3], [0, 2]]), counts) == 0.5
