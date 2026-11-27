"""Online retrieval path: request features → user tower → ANN index → top-K ads.

This is the piece that would run inside the ad server. Everything the ad tower produced
is frozen into the index; only the user tower executes per request.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from twotower.data.features import UNK, FeatureSpace
from twotower.index import build_index, search
from twotower.model.towers import TwoTowerModel
from twotower.train import embed_catalog, load_raw, load_run


class Retriever:
    def __init__(
        self,
        model: TwoTowerModel,
        fs: FeatureSpace,
        ad_emb: np.ndarray,
        as_of_day: int,
        history_store: dict[int, list[int]],
        index_kind: str = "hnsw",
    ) -> None:
        self.model = model.eval()
        self.fs = fs
        self.as_of_day = as_of_day
        self.history_store = history_store
        self.ad_ids = np.flatnonzero(fs.active_mask(as_of_day))
        self.ad_emb = ad_emb[self.ad_ids]
        self.index = build_index(self.ad_emb, index_kind)

    # ------------------------------------------------------------------ build
    @classmethod
    def from_run(
        cls, run_dir: str | Path, as_of_day: int | None = None, index_kind: str = "hnsw"
    ) -> Retriever:
        model, fs, cfg = load_run(run_dir)
        as_of_day = cfg.data.test_start_day if as_of_day is None else as_of_day
        clicks = load_raw(cfg.data.data_dir)["clicks"]
        past = clicks[clicks["day"] < as_of_day].sort_values("ts")
        h = cfg.features.history_len
        store = {
            int(u): g["ad_id"].to_numpy()[::-1][:h].tolist()
            for u, g in past.groupby("user_id", sort=False)
        }
        ad_emb = embed_catalog(model, fs, as_of_day)
        return cls(model, fs, ad_emb, as_of_day, store, index_kind)

    # ------------------------------------------------------------------ encode
    def _known(self, user_id: int) -> bool:
        return 0 <= user_id < self.fs.n_users

    def _request_frame(
        self,
        user_id: int,
        hour: int,
        dow: int,
        device: int,
        region: int | None,
        history: list[int] | None,
    ) -> pd.DataFrame:
        known = self._known(user_id)
        if region is None:
            region = int(self.fs.user_meta["region"][user_id]) if known else -1
        if history is None:
            history = self.history_store.get(int(user_id), []) if known else []
        h = self.fs.cfg.history_len
        hist = (list(history) + [-1] * h)[:h]
        row = {
            "user_id": int(user_id)
            if known
            else 0,  # placeholder; overridden below for unknown users
            "day": self.as_of_day,
            "hour": int(hour),
            "dow": int(dow),
            "device": int(device),
            "region": int(region),
            **{f"hist_{k}": hist[k] for k in range(h)},
        }
        return pd.DataFrame([row])

    @torch.no_grad()
    def user_embedding(
        self,
        user_id: int,
        hour: int,
        dow: int,
        device: int,
        region: int | None = None,
        history: list[int] | None = None,
        age_bucket: int | None = None,
        gender: int | None = None,
    ) -> np.ndarray:
        """Embed one request. Unknown users get UNK id/demographics (unless supplied) and a
        zero click count, instead of silently borrowing another user's profile."""
        df = self._request_frame(user_id, hour, dow, device, region, history)
        feats, num = self.fs.encode_user_side(df, self.as_of_day)
        if not self._known(user_id):
            for k in ("user_id", "age_bucket", "gender"):
                if k in feats:
                    feats[k][:] = UNK
            if num.shape[1]:
                num = self.fs._standardise(np.zeros((1, 1), np.float32), "user")  # log1p(0 clicks)
        if age_bucket is not None and "age_bucket" in feats:
            feats["age_bucket"] = self.fs.vocabs["age_bucket"].encode(np.array([age_bucket]))
        if gender is not None and "gender" in feats:
            feats["gender"] = self.fs.vocabs["gender"].encode(np.array([gender]))
        emb = self.model.encode_users(
            {k: torch.from_numpy(v) for k, v in feats.items()}, torch.from_numpy(num)
        )
        return emb.numpy()[0]

    # ------------------------------------------------------------------ serve
    def retrieve(
        self,
        user_id: int,
        hour: int,
        dow: int,
        device: int,
        region: int | None = None,
        history: list[int] | None = None,
        k: int = 50,
        age_bucket: int | None = None,
        gender: int | None = None,
    ) -> list[dict]:
        q = self.user_embedding(user_id, hour, dow, device, region, history, age_bucket, gender)[
            None, :
        ]
        scores, pos = search(self.index, q, k)
        return [
            {"ad_id": int(self.ad_ids[p]), "score": float(s)}
            for s, p in zip(scores[0], pos[0], strict=True)
            if p >= 0
        ]
