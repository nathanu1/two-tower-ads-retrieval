"""Non-learned reference scorers used in every evaluation report."""

from __future__ import annotations

import numpy as np


def popularity_scores(train_counts: np.ndarray):
    pop = train_counts.astype(np.float32)

    def fn(query_idx: np.ndarray) -> np.ndarray:
        return np.tile(pop, (len(query_idx), 1))

    return fn


def random_scores(n_ads: int, seed: int = 0):
    rng = np.random.default_rng(seed)

    def fn(query_idx: np.ndarray) -> np.ndarray:
        return rng.random((len(query_idx), n_ads), dtype=np.float32)

    return fn


def embedding_scores(user_emb: np.ndarray, ad_emb: np.ndarray):
    ad_t = np.ascontiguousarray(ad_emb.T, dtype=np.float32)
    u = np.asarray(user_emb, dtype=np.float32)

    def fn(query_idx: np.ndarray) -> np.ndarray:
        return u[query_idx] @ ad_t

    return fn
