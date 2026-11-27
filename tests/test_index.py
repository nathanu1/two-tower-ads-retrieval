import numpy as np

from twotower.index import ann_recall, build_index, load_index, parity_report, save_index, search


def _unit(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_flat_index_is_exact(tmp_path):
    rng = np.random.default_rng(0)
    ads, q = _unit(rng.normal(size=(500, 16))), _unit(rng.normal(size=(20, 16)))
    idx = build_index(ads, "flat")
    _, ids = search(idx, q, 10)
    expect = np.argsort(-(q @ ads.T), axis=1)[:, :10]
    np.testing.assert_array_equal(ids, expect)
    save_index(idx, tmp_path / "i.faiss")
    _, ids2 = search(load_index(tmp_path / "i.faiss"), q, 10)
    np.testing.assert_array_equal(ids, ids2)


def test_hnsw_recall_is_high():
    rng = np.random.default_rng(1)
    ads, q = _unit(rng.normal(size=(3000, 32))), _unit(rng.normal(size=(100, 32)))
    rep = parity_report(ads, q, k=20)
    assert rep["hnsw_recall_vs_exact"] > 0.9
    assert rep["hnsw_latency"]["p99_ms"] > 0
    assert ann_recall(np.array([[1, 2, 3]]), np.array([[3, 4, 1]])) == 2 / 3
