"""FAISS indices over ad embeddings and ANN-vs-exact parity measurement (ADR-0003)."""

from __future__ import annotations

import time
from pathlib import Path

import faiss
import numpy as np


def build_index(
    emb: np.ndarray,
    kind: str = "hnsw",
    hnsw_m: int = 32,
    ef_construction: int = 200,
    ef_search: int = 128,
) -> faiss.Index:
    """Inner-product index over unit-norm embeddings. ``kind`` ∈ {"flat", "hnsw"}."""
    x = np.ascontiguousarray(emb, dtype=np.float32)
    d = x.shape[1]
    if kind == "flat":
        index = faiss.IndexFlatIP(d)
    elif kind == "hnsw":
        index = faiss.IndexHNSWFlat(d, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = ef_construction
        index.hnsw.efSearch = ef_search
    else:
        raise ValueError(f"unknown index kind: {kind}")
    index.add(x)
    return index


def search(index: faiss.Index, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    q = np.ascontiguousarray(queries, dtype=np.float32)
    scores, ids = index.search(q, k)
    return scores, ids


def ann_recall(approx_ids: np.ndarray, exact_ids: np.ndarray) -> float:
    """Mean fraction of the exact top-K that the approximate top-K recovered."""
    hits = [
        len(np.intersect1d(a, e, assume_unique=False))
        for a, e in zip(approx_ids, exact_ids, strict=True)
    ]
    return float(np.mean(hits) / exact_ids.shape[1])


def benchmark_latency(
    index: faiss.Index, queries: np.ndarray, k: int, n_queries: int = 2000
) -> dict[str, float]:
    """Single-query latency (the serving pattern), in milliseconds."""
    q = np.ascontiguousarray(queries[:n_queries], dtype=np.float32)
    times = np.empty(len(q))
    for i in range(len(q)):
        t0 = time.perf_counter()
        index.search(q[i : i + 1], k)
        times[i] = (time.perf_counter() - t0) * 1e3
    return {
        "mean_ms": float(times.mean()),
        "p50_ms": float(np.percentile(times, 50)),
        "p99_ms": float(np.percentile(times, 99)),
        "n_queries": int(len(q)),
    }


def parity_report(ad_emb: np.ndarray, user_emb: np.ndarray, k: int = 100, **hnsw_kwargs) -> dict:
    """Build flat + HNSW, compare top-K overlap and latency."""
    flat = build_index(ad_emb, "flat")
    hnsw = build_index(ad_emb, "hnsw", **hnsw_kwargs)
    n = min(len(user_emb), 5000)
    q = user_emb[:n]
    _, exact_ids = search(flat, q, k)
    _, approx_ids = search(hnsw, q, k)
    return {
        "k": k,
        "n_items": int(ad_emb.shape[0]),
        "hnsw_recall_vs_exact": ann_recall(approx_ids, exact_ids),
        "flat_latency": benchmark_latency(flat, q, k),
        "hnsw_latency": benchmark_latency(hnsw, q, k),
    }


def save_index(index: faiss.Index, path: str | Path) -> None:
    faiss.write_index(index, str(path))


def load_index(path: str | Path) -> faiss.Index:
    return faiss.read_index(str(path))
