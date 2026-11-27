"""Feature pipeline: train-only vocabularies, point-in-time numeric stats, leak-free history.

Design rules (ADR-0002, ADR-0004):

* Every id feature goes through a ``Vocab`` fitted on the **training** split with
  ``UNK = 0`` for anything unseen and ``PAD = 1`` for empty slots.
* Numeric features that depend on behaviour (historical CTR, impression counts, user
  click counts) are read from cumulative tables indexed by *as-of day*, so an event on
  day ``d`` only ever sees statistics from days ``< d``. The tables are built only up to
  the test boundary, so a future day cannot be looked up even by mistake.
* History features are the user's last ``H`` clicks strictly before the event, computed
  with a group-wise shift over the full timeline so test events can use their own
  (earlier) test-day clicks exactly as a production history store would.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from twotower.config import FeatureConfig

UNK = 0
PAD = 1

USER_CAT = ("user_id", "age_bucket", "gender", "region", "device", "hour", "dow")
USER_MULTI = ("hist_ad_ids", "hist_cats")
AD_CAT = ("ad_id", "campaign_id", "advertiser_id", "category", "creative_format")
AD_MULTI = ("keywords",)


class Vocab:
    """Sorted-array vocabulary with vectorised encode. Index 0 = UNK, 1 = PAD."""

    def __init__(self, values) -> None:
        self.keys = np.unique(np.asarray(values, dtype=np.int64))

    @property
    def size(self) -> int:
        return len(self.keys) + 2

    def encode(self, arr) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.int64)
        if arr.size == 0:
            return np.zeros(arr.shape, dtype=np.int64)
        pos = np.searchsorted(self.keys, arr)
        pos_c = np.clip(pos, 0, len(self.keys) - 1)
        found = self.keys[pos_c] == arr
        return np.where(found, pos_c + 2, UNK).astype(np.int64)

    def encode_padded(self, arr, missing_value: int = -1) -> np.ndarray:
        """Encode a padded 2-D array; cells equal to ``missing_value`` become PAD."""
        arr = np.asarray(arr, dtype=np.int64)
        out = self.encode(np.where(arr == missing_value, 0, arr))
        out[arr == missing_value] = PAD
        return out

    def to_list(self) -> list[int]:
        return self.keys.tolist()

    @classmethod
    def from_list(cls, keys: list[int]) -> Vocab:
        return cls(np.asarray(keys, dtype=np.int64))


def add_history_columns(clicks: pd.DataFrame, history_len: int) -> pd.DataFrame:
    """Append ``hist_0..hist_{H-1}``: the user's previous H clicked ad ids (-1 = none).

    ``hist_0`` is the most recent earlier click. Uses only events strictly earlier in time
    for the same user (sorted by ``ts``; ties broken by original order).
    """
    df = clicks.sort_values(["user_id", "ts"], kind="stable")
    g = df.groupby("user_id", sort=False)["ad_id"]
    cols = {}
    for k in range(1, history_len + 1):
        cols[f"hist_{k - 1}"] = g.shift(k).fillna(-1).astype(np.int64)
    out = pd.concat([df, pd.DataFrame(cols, index=df.index)], axis=1)
    return out.sort_index()  # restore the caller's row order


def history_matrix(events: pd.DataFrame, history_len: int) -> np.ndarray:
    cols = [f"hist_{k}" for k in range(history_len)]
    missing = [c for c in cols if c not in events.columns]
    if missing:
        raise KeyError(
            f"events lack history columns {missing[:3]}…; call add_history_columns first"
        )
    return events[cols].to_numpy(dtype=np.int64)


def parse_keywords(ads: pd.DataFrame, max_keywords: int) -> np.ndarray:
    """(n_ads, K) raw keyword ids, -1 padded, in ``ads`` row order."""
    out = np.full((len(ads), max_keywords), -1, dtype=np.int64)
    for i, s in enumerate(ads["keywords"].to_numpy()):
        if not s:
            continue
        toks = np.fromstring(s, dtype=np.int64, sep=" ")[:max_keywords]
        out[i, : len(toks)] = toks
    return out


@dataclass
class TowerSpec:
    cat: dict[str, int] = field(default_factory=dict)  # feature → vocab size
    multi: dict[str, int] = field(default_factory=dict)
    n_num: int = 0


@dataclass
class FeatureSpace:
    """Fitted feature transformer. Build with :meth:`fit`, then encode events/catalog."""

    cfg: FeatureConfig
    vocabs: dict[str, Vocab]
    n_users: int
    n_ads: int
    fit_end_day: int  # cumulative tables cover days < fit_end_day
    ad_cum_imps: np.ndarray  # (fit_end_day + 1, n_ads): impressions on days < d
    ad_cum_clicks: np.ndarray
    user_cum_clicks: np.ndarray  # (fit_end_day + 1, n_users)
    log_bid: np.ndarray  # (n_ads,)
    ad_meta: dict[str, np.ndarray]  # raw per-ad arrays indexed by ad_id
    user_meta: dict[str, np.ndarray]  # raw per-user arrays indexed by user_id
    keywords_raw: np.ndarray  # (n_ads, K) raw keyword ids, -1 padded
    ctr_prior: float
    ctr_smoothing: float
    num_stats: dict[str, tuple[np.ndarray, np.ndarray]]  # "user"/"ad" → (mean, std)

    # ------------------------------------------------------------------ fit
    @classmethod
    def fit(
        cls,
        train: pd.DataFrame,
        users: pd.DataFrame,
        ads: pd.DataFrame,
        ad_daily_stats: pd.DataFrame,
        all_clicks_before_test: pd.DataFrame,
        cfg: FeatureConfig,
        fit_end_day: int,
        ctr_smoothing: float = 20.0,
    ) -> FeatureSpace:
        """Fit vocabularies on ``train`` and cumulative tables on days < ``fit_end_day``.

        ``all_clicks_before_test`` (train + validation) feeds the user click-count table so
        that test-time features can use the validation day, which is legitimately in the
        past at test time. Vocabularies use **train only**.
        """
        users = users.sort_values("user_id").reset_index(drop=True)
        ads = ads.sort_values("ad_id").reset_index(drop=True)
        n_users, n_ads = len(users), len(ads)
        assert (users["user_id"].to_numpy() == np.arange(n_users)).all(), "user ids must be 0..n-1"
        assert (ads["ad_id"].to_numpy() == np.arange(n_ads)).all(), "ad ids must be 0..n-1"
        assert all_clicks_before_test["day"].max() < fit_end_day, "future data passed to fit()"

        vocabs = {
            "user_id": Vocab(train["user_id"]),
            "age_bucket": Vocab(users["age_bucket"]),
            "gender": Vocab(users["gender"]),
            "region": Vocab(users["region"]),
            "device": Vocab(train["device"]),
            "hour": Vocab(np.arange(24)),
            "dow": Vocab(np.arange(7)),
            "ad_id": Vocab(train["ad_id"]),
            "campaign_id": Vocab(ads.loc[ads["ad_id"].isin(train["ad_id"]), "campaign_id"]),
            "advertiser_id": Vocab(ads.loc[ads["ad_id"].isin(train["ad_id"]), "advertiser_id"]),
            "category": Vocab(ads["category"]),
            "creative_format": Vocab(ads["creative_format"]),
        }
        keywords_raw = parse_keywords(ads, cfg.max_keywords)
        vocabs["keywords"] = Vocab(keywords_raw[keywords_raw >= 0])

        # cumulative point-in-time tables: row d holds totals over days < d
        stats = ad_daily_stats[ad_daily_stats["day"] < fit_end_day]
        imps = np.zeros((fit_end_day, n_ads), dtype=np.int64)
        clks = np.zeros((fit_end_day, n_ads), dtype=np.int64)
        imps[stats["day"].to_numpy(), stats["ad_id"].to_numpy()] = stats["impressions"].to_numpy()
        clks[stats["day"].to_numpy(), stats["ad_id"].to_numpy()] = stats["clicks"].to_numpy()
        ad_cum_imps = np.vstack([np.zeros((1, n_ads), np.int64), imps.cumsum(0)])
        ad_cum_clicks = np.vstack([np.zeros((1, n_ads), np.int64), clks.cumsum(0)])

        uc = np.zeros((fit_end_day, n_users), dtype=np.int64)
        per_day = all_clicks_before_test.groupby(["day", "user_id"]).size()
        d_idx = per_day.index.get_level_values(0).to_numpy()
        u_idx = per_day.index.get_level_values(1).to_numpy()
        uc[d_idx, u_idx] = per_day.to_numpy()
        user_cum_clicks = np.vstack([np.zeros((1, n_users), np.int64), uc.cumsum(0)])

        train_days = train["day"].max() + 1
        ctr_prior = float(ad_cum_clicks[train_days].sum() / max(ad_cum_imps[train_days].sum(), 1))

        fs = cls(
            cfg=cfg,
            vocabs=vocabs,
            n_users=n_users,
            n_ads=n_ads,
            fit_end_day=fit_end_day,
            ad_cum_imps=ad_cum_imps,
            ad_cum_clicks=ad_cum_clicks,
            user_cum_clicks=user_cum_clicks,
            log_bid=np.log(ads["bid"].to_numpy(dtype=np.float32)),
            ad_meta={
                k: ads[k].to_numpy(dtype=np.int64)
                for k in (
                    "campaign_id",
                    "advertiser_id",
                    "category",
                    "creative_format",
                    "start_day",
                )
            },
            user_meta={
                k: users[k].to_numpy(dtype=np.int64) for k in ("age_bucket", "gender", "region")
            },
            keywords_raw=keywords_raw,
            ctr_prior=ctr_prior,
            ctr_smoothing=ctr_smoothing,
            num_stats={},
        )
        # standardisation statistics from the training events only
        u_num = fs._user_numeric_raw(train["user_id"].to_numpy(), train["day"].to_numpy())
        a_num = fs._ad_numeric_raw(train["ad_id"].to_numpy(), train["day"].to_numpy())
        fs.num_stats = {
            "user": (u_num.mean(0), u_num.std(0) + 1e-6),
            "ad": (a_num.mean(0), a_num.std(0) + 1e-6),
        }
        return fs

    # ------------------------------------------------------------------ specs
    def user_spec(self) -> TowerSpec:
        c, cfg = self.cfg, self.cfg
        cat: dict[str, int] = {}
        if cfg.use_user_id:
            cat["user_id"] = self.vocabs["user_id"].size
        if cfg.use_demographics:
            cat["age_bucket"] = self.vocabs["age_bucket"].size
            cat["gender"] = self.vocabs["gender"].size
        if cfg.use_context:
            for k in ("region", "device", "hour", "dow"):
                cat[k] = self.vocabs[k].size
        multi: dict[str, int] = {}
        if cfg.use_history:
            multi["hist_ad_ids"] = self.vocabs["ad_id"].size
            multi["hist_cats"] = self.vocabs["category"].size
        n_num = 1 if c.use_user_numeric else 0
        return TowerSpec(cat=cat, multi=multi, n_num=n_num)

    def ad_spec(self) -> TowerSpec:
        cfg = self.cfg
        cat: dict[str, int] = {}
        if cfg.use_ad_id:
            cat["ad_id"] = self.vocabs["ad_id"].size
        if cfg.use_ad_hierarchy:
            cat["campaign_id"] = self.vocabs["campaign_id"].size
            cat["advertiser_id"] = self.vocabs["advertiser_id"].size
        if cfg.use_ad_content:
            cat["category"] = self.vocabs["category"].size
            cat["creative_format"] = self.vocabs["creative_format"].size
        multi: dict[str, int] = {}
        if cfg.use_ad_content:
            multi["keywords"] = self.vocabs["keywords"].size
        n_num = 3 if cfg.use_ad_numeric else 0
        return TowerSpec(cat=cat, multi=multi, n_num=n_num)

    # ------------------------------------------------------------------ numerics
    def _check_day(self, day: np.ndarray) -> None:
        if day.max() > self.fit_end_day:
            raise ValueError(
                f"as-of day {int(day.max())} is beyond the fitted horizon {self.fit_end_day}; "
                "refusing to look into the future"
            )

    def _user_numeric_raw(self, user_id: np.ndarray, day: np.ndarray) -> np.ndarray:
        self._check_day(day)
        n = self.user_cum_clicks[day, user_id]
        return np.log1p(n).astype(np.float32)[:, None]

    def _ad_numeric_raw(self, ad_id: np.ndarray, day: np.ndarray) -> np.ndarray:
        self._check_day(day)
        imps = self.ad_cum_imps[day, ad_id].astype(np.float32)
        clks = self.ad_cum_clicks[day, ad_id].astype(np.float32)
        ctr = (clks + self.ctr_prior * self.ctr_smoothing) / (imps + self.ctr_smoothing)
        return np.stack([ctr, np.log1p(imps), self.log_bid[ad_id]], 1).astype(np.float32)

    def cold_ad_numeric(self, ad_id: np.ndarray) -> np.ndarray:
        """Standardised ad numerics as a *brand-new* ad would have them (no impressions yet)."""
        ad_id = np.asarray(ad_id, dtype=np.int64)
        n = len(ad_id)
        raw = np.stack(
            [np.full(n, self.ctr_prior, np.float32), np.zeros(n, np.float32), self.log_bid[ad_id]],
            1,
        )
        return self._standardise(raw, "ad")

    def _standardise(self, x: np.ndarray, key: str) -> np.ndarray:
        mean, std = self.num_stats[key]
        return ((x - mean) / std).astype(np.float32)

    # ------------------------------------------------------------------ encode
    def encode_user_side(
        self, events: pd.DataFrame, as_of_day: int | None = None
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """User-tower inputs for each event row. Returns (categorical dict, numeric array).

        ``as_of_day`` pins the point-in-time statistics to one snapshot (what a deployed
        feature store would hold); ``None`` uses each event's own day (training).
        """
        cfg = self.cfg
        uid = events["user_id"].to_numpy(dtype=np.int64)
        day = events["day"].to_numpy(dtype=np.int64)
        if as_of_day is not None:
            day = np.full_like(day, as_of_day)
        feats: dict[str, np.ndarray] = {}
        if cfg.use_user_id:
            feats["user_id"] = self.vocabs["user_id"].encode(uid)
        if cfg.use_demographics:
            feats["age_bucket"] = self.vocabs["age_bucket"].encode(
                self.user_meta["age_bucket"][uid]
            )
            feats["gender"] = self.vocabs["gender"].encode(self.user_meta["gender"][uid])
        if cfg.use_context:
            for k in ("region", "device", "hour", "dow"):
                feats[k] = self.vocabs[k].encode(events[k].to_numpy(dtype=np.int64))
        if cfg.use_history:
            hist = history_matrix(events, cfg.history_len)
            feats["hist_ad_ids"] = self.vocabs["ad_id"].encode_padded(hist)
            cats = np.where(hist >= 0, self.ad_meta["category"][np.maximum(hist, 0)], -1)
            feats["hist_cats"] = self.vocabs["category"].encode_padded(cats)
        num = (
            self._standardise(self._user_numeric_raw(uid, day), "user")
            if cfg.use_user_numeric
            else np.zeros((len(events), 0), np.float32)
        )
        return feats, num

    def encode_ad_side(
        self, ad_id: np.ndarray, as_of_day: np.ndarray
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Ad-tower inputs for arrays of ad ids with per-row as-of days."""
        cfg = self.cfg
        ad_id = np.asarray(ad_id, dtype=np.int64)
        as_of_day = np.broadcast_to(np.asarray(as_of_day, dtype=np.int64), ad_id.shape)
        feats: dict[str, np.ndarray] = {}
        if cfg.use_ad_id:
            feats["ad_id"] = self.vocabs["ad_id"].encode(ad_id)
        if cfg.use_ad_hierarchy:
            feats["campaign_id"] = self.vocabs["campaign_id"].encode(
                self.ad_meta["campaign_id"][ad_id]
            )
            feats["advertiser_id"] = self.vocabs["advertiser_id"].encode(
                self.ad_meta["advertiser_id"][ad_id]
            )
        if cfg.use_ad_content:
            feats["category"] = self.vocabs["category"].encode(self.ad_meta["category"][ad_id])
            feats["creative_format"] = self.vocabs["creative_format"].encode(
                self.ad_meta["creative_format"][ad_id]
            )
            feats["keywords"] = self.vocabs["keywords"].encode_padded(self.keywords_raw[ad_id])
        num = (
            self._standardise(self._ad_numeric_raw(ad_id, as_of_day), "ad")
            if cfg.use_ad_numeric
            else np.zeros((len(ad_id), 0), np.float32)
        )
        return feats, num

    def encode_events(self, events: pd.DataFrame, as_of_day: int | None = None) -> dict:
        """Full (user, ad) encoding of a split.

        Training/validation: ``as_of_day=None`` → per-event point-in-time stats.
        Test: pass ``as_of_day=test_start_day`` so every query uses the snapshot that
        existed when the index was built (ADR-0004).
        """
        day = events["day"].to_numpy(dtype=np.int64)
        if as_of_day is not None:
            day = np.full_like(day, as_of_day)
        u_feats, u_num = self.encode_user_side(events, as_of_day)
        a_feats, a_num = self.encode_ad_side(events["ad_id"].to_numpy(), day)
        return {
            "user": u_feats,
            "user_num": u_num,
            "ad": a_feats,
            "ad_num": a_num,
            "ad_idx": events["ad_id"].to_numpy(dtype=np.int64),
            "day": events["day"].to_numpy(dtype=np.int64),
        }

    def encode_catalog(self, as_of_day: int) -> dict:
        """Ad-tower inputs for every ad in the catalog with statistics as of ``as_of_day``."""
        ids = np.arange(self.n_ads)
        feats, num = self.encode_ad_side(ids, np.full(self.n_ads, as_of_day))
        return {"ad": feats, "ad_num": num, "ad_idx": ids}

    def active_mask(self, day: int) -> np.ndarray:
        """Ads that have launched on or before ``day`` (the retrievable candidate set)."""
        return self.ad_meta["start_day"] <= day

    def train_item_counts(self, train: pd.DataFrame) -> np.ndarray:
        return np.bincount(train["ad_id"].to_numpy(), minlength=self.n_ads).astype(np.float64)

    # ------------------------------------------------------------------ io
    def state(self) -> dict:
        return {
            "cfg": self.cfg.__dict__,
            "vocabs": {k: v.to_list() for k, v in self.vocabs.items()},
            "n_users": self.n_users,
            "n_ads": self.n_ads,
            "fit_end_day": self.fit_end_day,
            "ad_cum_imps": self.ad_cum_imps,
            "ad_cum_clicks": self.ad_cum_clicks,
            "user_cum_clicks": self.user_cum_clicks,
            "log_bid": self.log_bid,
            "ad_meta": self.ad_meta,
            "user_meta": self.user_meta,
            "keywords_raw": self.keywords_raw,
            "ctr_prior": self.ctr_prior,
            "ctr_smoothing": self.ctr_smoothing,
            "num_stats": self.num_stats,
        }

    @classmethod
    def from_state(cls, s: dict) -> FeatureSpace:
        s = dict(s)
        s["cfg"] = FeatureConfig(**s["cfg"])
        s["vocabs"] = {k: Vocab.from_list(v) for k, v in s["vocabs"].items()}
        return cls(**s)
