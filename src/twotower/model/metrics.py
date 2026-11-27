"""Full-corpus ranking metrics (ADR-0004).

Each query has exactly one relevant item (the clicked ad). We compute the exact rank of
that item among all *active* candidates by counting how many candidates score strictly
higher, which is O(Q·N) but needs no sort. Top-K lists are materialised only for the
coverage / popularity diagnostics.
"""

from __future__ import annotations

import numpy as np

DEFAULT_KS = (10, 50, 100)


def rank_positives(
    scores_fn,
    n_queries: int,
    pos_idx: np.ndarray,
    active_mask: np.ndarray,
    k_list: int = 50,
    chunk: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 0-based ranks of the positives and the top-``k_list`` items per query.

    ``scores_fn(start, end) -> (end-start, N)`` yields raw scores for a block of queries.
    Inactive candidates are excluded. Ties are broken pessimistically (rank counts items
    scoring >= the positive, minus the positive itself).
    """
    ranks = np.empty(n_queries, dtype=np.int64)
    topk = np.empty((n_queries, k_list), dtype=np.int64)
    neg_inf = np.float32(-np.inf)
    for s in range(0, n_queries, chunk):
        e = min(s + chunk, n_queries)
        sc = np.array(scores_fn(s, e), dtype=np.float32, copy=True)
        sc[:, ~active_mask] = neg_inf
        pos = pos_idx[s:e]
        pos_scores = sc[np.arange(e - s), pos]
        ranks[s:e] = (sc >= pos_scores[:, None]).sum(1) - 1
        part = np.argpartition(-sc, k_list - 1, axis=1)[:, :k_list]
        part_scores = np.take_along_axis(sc, part, axis=1)
        order = np.argsort(-part_scores, axis=1, kind="stable")
        topk[s:e] = np.take_along_axis(part, order, axis=1)
    return ranks, topk


def metrics_from_ranks(ranks: np.ndarray, ks=DEFAULT_KS) -> dict[str, float]:
    out: dict[str, float] = {}
    r = ranks.astype(np.float64)
    for k in ks:
        out[f"hit@{k}"] = float((r < k).mean())
    out["ndcg@10"] = float(np.where(r < 10, 1.0 / np.log2(r + 2.0), 0.0).mean())
    out["mrr@100"] = float(np.where(r < 100, 1.0 / (r + 1.0), 0.0).mean())
    out["mean_rank"] = float(r.mean())
    out["median_rank"] = float(np.median(r))
    return out


def catalog_coverage(topk: np.ndarray, n_active: int) -> float:
    return float(len(np.unique(topk)) / max(n_active, 1))


def popularity_bias(
    topk: np.ndarray, pos_idx: np.ndarray, train_counts: np.ndarray
) -> dict[str, float]:
    """How much more popular are recommended items than the items users actually clicked?

    ``pop_lift`` > 1 means the model over-recommends popular items relative to the test
    positives; ``tail_share`` is the fraction of recommendations drawn from the 80% least
    popular items (by training clicks).
    """
    lp = np.log1p(train_counts)
    rec_pop = lp[topk].mean()
    pos_pop = lp[pos_idx].mean()
    thresh = np.quantile(train_counts, 0.8)
    tail_share = float((train_counts[topk] <= thresh).mean())
    return {
        "rec_log_pop": float(rec_pop),
        "pos_log_pop": float(pos_pop),
        "pop_lift": float(rec_pop / max(pos_pop, 1e-9)),
        "tail_share@k": tail_share,
    }


def new_item_share(topk: np.ndarray, train_counts: np.ndarray) -> float:
    """Fraction of recommended slots occupied by items with zero training clicks.

    A model that over-scores items without history looks fine on a validation day with few
    new items and floods its top-K on a deployment day with many (the "new-ad flood").
    """
    return float((train_counts[topk] == 0).mean())


def full_corpus_metrics(
    scores_fn,
    n_queries: int,
    pos_idx: np.ndarray,
    active_mask: np.ndarray,
    train_counts: np.ndarray | None = None,
    ks=DEFAULT_KS,
    k_list: int = 50,
) -> tuple[dict[str, float], np.ndarray]:
    """Aggregate metrics plus per-query ranks (so callers can slice)."""
    ranks, topk = rank_positives(scores_fn, n_queries, pos_idx, active_mask, k_list=k_list)
    m = metrics_from_ranks(ranks, ks)
    m[f"coverage@{k_list}"] = catalog_coverage(topk, int(active_mask.sum()))
    if train_counts is not None:
        m.update(popularity_bias(topk, pos_idx, train_counts))
        m[f"new_item_share@{k_list}"] = new_item_share(topk, train_counts)
    return m, ranks


def dot_scores_fn(user_emb: np.ndarray, ad_emb: np.ndarray):
    """Return a ``scores_fn`` computing dot products for a block of users."""
    ad_t = np.ascontiguousarray(ad_emb.T, dtype=np.float32)
    u = np.asarray(user_emb, dtype=np.float32)

    def fn(s: int, e: int) -> np.ndarray:
        return u[s:e] @ ad_t

    return fn


def rank_by_day(
    score_fn,
    days: np.ndarray,
    pos_idx: np.ndarray,
    active_fn,
    k_list: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Rank positives day by day so each query only competes against ads live that day.

    ``score_fn(query_idx) -> (len(query_idx), N)``; ``active_fn(day) -> (N,) bool``.
    """
    n = len(days)
    ranks = np.empty(n, dtype=np.int64)
    topk = np.empty((n, k_list), dtype=np.int64)
    for d in np.unique(days):
        idx = np.flatnonzero(days == d)
        r, t = rank_positives(
            lambda s, e, idx=idx: score_fn(idx[s:e]),
            len(idx),
            pos_idx[idx],
            active_fn(int(d)),
            k_list=k_list,
        )
        ranks[idx] = r
        topk[idx] = t
    return ranks, topk


def slice_metrics(
    ranks: np.ndarray, slices: dict[str, np.ndarray], ks=DEFAULT_KS
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for name, mask in slices.items():
        if mask.sum() == 0:
            continue
        m = metrics_from_ranks(ranks[mask], ks)
        out[name] = {
            "n": int(mask.sum()),
            **{k: m[k] for k in (*[f"hit@{k}" for k in ks], "ndcg@10")},
        }
    return out
