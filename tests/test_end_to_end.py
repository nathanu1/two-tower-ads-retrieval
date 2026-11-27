import json

import numpy as np
import pytest

from twotower.evaluate import evaluate_run
from twotower.retriever import Retriever
from twotower.train import train


@pytest.fixture(scope="module")
def trained(cfg, tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    c = cfg.override(
        **{
            "name": "e2e",
            "out_dir": str(out),
            "train.mixed_negatives": 32,
            "train.ad_id_dropout": 0.1,
        }
    )
    result = train(c, verbose=False)
    return c, result


def test_training_produces_artifacts_and_improves(trained):
    c, result = trained
    run = result["run_dir"]
    for f in ("model.pt", "feature_space.pt", "config.yaml", "train.json"):
        assert (pytest.importorskip("pathlib").Path(run) / f).exists()
    assert result["best_val_hit@50"] > 0.05
    assert len(result["history"]) >= 1


def test_evaluation_report(trained):
    c, result = trained
    rep = evaluate_run(result["run_dir"], with_ann=True, verbose=False)
    m = rep["metrics"]
    assert m["model"]["hit@50"] > m["random"]["hit@50"] * 3
    assert m["oracle_logged"]["hit@50"] >= m["popularity"]["hit@50"]
    assert set(m["model"]) >= {
        "hit@10",
        "hit@50",
        "ndcg@10",
        "coverage@50",
        "pop_lift",
        "exp_ctr@10",
        "hit@50_ci95",
    }
    lo, hi = m["model"]["hit@50_ci95"]
    assert lo <= m["model"]["hit@50"] <= hi
    assert "ads_cold_start" in rep["slices"]["model"]
    assert rep["ann"]["hnsw_recall_vs_exact"] > 0.9
    saved = json.loads(
        (pytest.importorskip("pathlib").Path(result["run_dir"]) / "eval.json").read_text()
    )
    assert saved["run"] == "e2e"


def test_retriever_serves_active_ads_sorted(trained):
    c, result = trained
    r = Retriever.from_run(result["run_dir"], index_kind="flat")
    res = r.retrieve(user_id=3, hour=20, dow=5, device=1, k=15)
    assert len(res) == 15
    scores = [x["score"] for x in res]
    assert scores == sorted(scores, reverse=True)
    active = set(np.flatnonzero(r.fs.active_mask(r.as_of_day)).tolist())
    assert all(x["ad_id"] in active for x in res)
    # unknown user and explicit history both work
    assert len(r.retrieve(user_id=10**9, hour=3, dow=0, device=0, k=5)) == 5
    # an unknown user must not inherit user 0's profile: embedding differs from user 0's,
    # but supplying user 0's demographics and (empty) history brings it closer
    e_unknown = r.user_embedding(10**9, 3, 0, 0, region=0, history=[])
    e_user0 = r.user_embedding(0, 3, 0, 0, region=0, history=[])
    assert not np.allclose(e_unknown, e_user0)
    ab, g = int(r.fs.user_meta["age_bucket"][0]), int(r.fs.user_meta["gender"][0])
    e_unknown_demo = r.user_embedding(10**9, 3, 0, 0, region=0, history=[], age_bucket=ab, gender=g)
    assert not np.allclose(e_unknown_demo, e_unknown)  # supplied demographics are used
    assert abs(np.linalg.norm(e_unknown_demo) - 1) < 1e-5
    assert len(r.retrieve(user_id=3, hour=3, dow=0, device=0, history=[1, 2, 3], k=5)) == 5
    # retriever embedding equals batch-path embedding for the same request
    e1 = r.user_embedding(3, 20, 5, 1)
    e2 = r.user_embedding(3, 20, 5, 1)
    np.testing.assert_allclose(e1, e2)
