"""Offline evaluation report: full-corpus metrics, baselines, oracles, slices, ANN parity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from twotower.baselines import embedding_scores, popularity_scores, random_scores
from twotower.data.dataset import tensorize
from twotower.data.features import add_history_columns
from twotower.data.split import temporal_split
from twotower.data.synthetic import GroundTruth
from twotower.index import parity_report
from twotower.model.metrics import (
    catalog_coverage,
    metrics_from_ranks,
    new_item_share,
    popularity_bias,
    rank_by_day,
    slice_metrics,
)
from twotower.train import embed_catalog, embed_users, load_raw, load_run


def _oracle_scorer(gt: GroundTruth, test: pd.DataFrame, logged: bool):
    cols = {c: test[c].to_numpy() for c in ("user_id", "hour_f", "device", "region", "dow", "day")}
    fn = gt.oracle_logged_logits if logged else gt.oracle_logits

    def scorer(qi: np.ndarray) -> np.ndarray:
        return fn(*(cols[c][qi] for c in ("user_id", "hour_f", "device", "region", "dow", "day")))

    return scorer


def expected_ctr_at_k(
    gt: GroundTruth, test: pd.DataFrame, topk: np.ndarray, k: int = 10, chunk: int = 4096
) -> float:
    """Mean *true* click probability of the top-k recommended ads under the generator's model.

    Unlike HitRate on logged positives, this does not depend on what the logging policy
    chose to show, so it measures relevance quality free of exposure bias. Only possible
    because the data is synthetic — in production this is what an online A/B test answers.
    """
    cols = {c: test[c].to_numpy() for c in ("user_id", "hour_f", "device", "region", "dow", "day")}
    n = len(test)
    out = np.empty(n, dtype=np.float64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        z = gt.oracle_logits(
            *(cols[c][s:e] for c in ("user_id", "hour_f", "device", "region", "dow", "day"))
        )
        zk = np.take_along_axis(z, topk[s:e, :k], axis=1)
        with np.errstate(over="ignore"):
            p = 1.0 / (1.0 + np.exp(-zk))  # -inf (inactive) → 0
        out[s:e] = p.mean(1)
    return float(out.mean())


def bootstrap_ci(hits: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI of a mean over per-query binary outcomes."""
    rng = np.random.default_rng(seed)
    n = len(hits)
    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = hits[rng.integers(0, n, n)].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def build_slices(
    test: pd.DataFrame, fs, train_counts: np.ndarray, val_day: int, test_start_day: int
) -> dict[str, np.ndarray]:
    pos = test["ad_id"].to_numpy()
    start = fs.ad_meta["start_day"][pos]
    uclicks = fs.user_cum_clicks[
        val_day, test["user_id"].to_numpy()
    ]  # clicks in the training window
    head_thresh = np.quantile(train_counts[train_counts > 0], 0.8)
    return {
        "ads_established": start == 0,
        "ads_warm_new": (start > 0) & (start < val_day),
        "ads_cold_start": start >= test_start_day,
        "pos_head_20pct": train_counts[pos] >= head_thresh,
        "pos_tail_80pct": train_counts[pos] < head_thresh,
        "users_new": uclicks == 0,
        "users_light_1_5": (uclicks >= 1) & (uclicks <= 5),
        "users_medium_6_20": (uclicks >= 6) & (uclicks <= 20),
        "users_heavy_21plus": uclicks > 20,
    }


def evaluate_run(run_dir: str | Path, with_ann: bool = True, verbose: bool = True) -> dict:
    run_dir = Path(run_dir)
    model, fs, cfg = load_run(run_dir)
    raw = load_raw(cfg.data.data_dir)
    clicks = add_history_columns(raw["clicks"], cfg.features.history_len)
    split = temporal_split(clicks, cfg.data.val_day, cfg.data.test_start_day)
    test = split.test
    te = tensorize(fs.encode_events(test, as_of_day=cfg.data.test_start_day))

    ad_emb = embed_catalog(model, fs, cfg.data.test_start_day)
    user_emb = embed_users(model, te)
    train_counts = fs.train_item_counts(split.train)
    days = test["day"].to_numpy()
    pos = test["ad_id"].to_numpy()

    scorers = {
        "model": embedding_scores(user_emb, ad_emb),
        "popularity": popularity_scores(train_counts),
        "random": random_scores(fs.n_ads, seed=0),
    }
    gt_path = Path(cfg.data.data_dir) / "ground_truth.npz"
    gt = GroundTruth.load(gt_path) if gt_path.exists() else None
    if gt is not None:
        scorers["oracle_relevance"] = _oracle_scorer(gt, test, logged=False)
        scorers["oracle_logged"] = _oracle_scorer(gt, test, logged=True)

    slices = build_slices(test, fs, train_counts, cfg.data.val_day, cfg.data.test_start_day)
    report: dict = {
        "run": run_dir.name,
        "config": cfg.to_dict(),
        "test_events": int(len(test)),
        "n_ads": int(fs.n_ads),
        "n_active_ads_test_start": int(fs.active_mask(cfg.data.test_start_day).sum()),
        "metrics": {},
        "slices": {},
    }
    for name, fn in scorers.items():
        ranks, topk = rank_by_day(fn, days, pos, fs.active_mask, k_list=50)
        m = metrics_from_ranks(ranks)
        m["coverage@50"] = catalog_coverage(topk, int(fs.active_mask(int(days.max())).sum()))
        m.update(popularity_bias(topk, pos, train_counts))
        m["new_item_share@50"] = new_item_share(topk, train_counts)
        if gt is not None:
            m["exp_ctr@10"] = expected_ctr_at_k(gt, test, topk, k=10)
        if name == "model":
            m["hit@50_ci95"] = bootstrap_ci((ranks < 50).astype(np.float64))
            np.save(run_dir / "test_ranks.npy", ranks)
        report["metrics"][name] = m
        report["slices"][name] = slice_metrics(ranks, slices)
        if verbose:
            extra = f" expCTR@10={m['exp_ctr@10']:.4f}" if "exp_ctr@10" in m else ""
            print(
                f"  {name:18s} hit@10={m['hit@10']:.4f} hit@50={m['hit@50']:.4f} hit@100={m['hit@100']:.4f} "
                f"ndcg@10={m['ndcg@10']:.4f} cov@50={m['coverage@50']:.3f} pop_lift={m['pop_lift']:.2f}{extra}"
            )
    report["slice_sizes"] = {k: int(v.sum()) for k, v in slices.items()}

    if with_ann:
        active = fs.active_mask(int(days.max()))
        report["ann"] = parity_report(ad_emb[active], user_emb, k=100)
        if verbose:
            a = report["ann"]
            print(
                f"  ANN: hnsw recall@100 vs exact = {a['hnsw_recall_vs_exact']:.4f}; "
                f"latency flat p50 {a['flat_latency']['p50_ms']:.3f} ms, hnsw p50 {a['hnsw_latency']['p50_ms']:.3f} ms"
            )

    train_json = run_dir / "train.json"
    if train_json.exists():
        report["training"] = json.loads(train_json.read_text())
    (run_dir / "eval.json").write_text(json.dumps(report, indent=2))
    np.save(run_dir / "ad_embeddings.npy", ad_emb)
    return report
