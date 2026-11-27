#!/usr/bin/env python
"""Minimal retrieval service (FastAPI). Install extras: pip install -e ".[serve]"

uvicorn scripts.serve:app --reload      # or: python scripts/serve.py --run results/v4_full
GET /retrieve?user_id=42&hour=20&dow=5&device=1&k=20
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twotower.retriever import Retriever  # noqa: E402

try:
    from fastapi import FastAPI, Query
except ImportError as e:  # pragma: no cover
    raise SystemExit("pip install -e '.[serve]' to run the service") from e

RUN_DIR = os.environ.get("TWOTOWER_RUN", "results/v4_full")
app = FastAPI(title="two-tower ad retrieval")
_retriever: Retriever | None = None


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever.from_run(RUN_DIR)
    return _retriever


@app.get("/health")
def health() -> dict:
    r = get_retriever()
    return {
        "status": "ok",
        "run": RUN_DIR,
        "indexed_ads": int(len(r.ad_ids)),
        "as_of_day": r.as_of_day,
    }


@app.get("/retrieve")
def retrieve(
    user_id: int,
    hour: int = Query(ge=0, le=23),
    dow: int = Query(ge=0, le=6),
    device: int = Query(ge=0, le=1),
    region: int | None = None,
    k: int = Query(50, ge=1, le=500),
) -> dict:
    r = get_retriever()
    return {"user_id": user_id, "results": r.retrieve(user_id, hour, dow, device, region, k=k)}


if __name__ == "__main__":
    import uvicorn

    p = argparse.ArgumentParser()
    p.add_argument("--run", default=RUN_DIR)
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    os.environ["TWOTOWER_RUN"] = a.run
    RUN_DIR = a.run
    uvicorn.run(app, host="0.0.0.0", port=a.port)
