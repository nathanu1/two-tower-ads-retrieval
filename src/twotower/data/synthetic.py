"""Synthetic ad-click log generator with a known ground-truth click model.

Why synthetic: there is no public dataset with user demographics, ad hierarchy, content
metadata, pricing signals *and* timestamps. Generating the world from a latent model also
gives two things real logs cannot: an **oracle** ranking (the true click probability over
the whole corpus) and a clean **cold-start** slice (ads that launch after training ends).

The generator is deliberately adversarial to naive models:

* exposure follows a heavy-tailed, bid- and quality-weighted **logging policy** with
  relevance-aware targeting, so positives are popularity- and policy-biased;
* demographics, context (hour, device, region, weekday) and ad content (category,
  advertiser, keywords, creative format) all carry real signal;
* user activity is log-normal, so most users are light and a few are very heavy;
* ~10% of ads launch during training ("warm") and ~10% launch only in the test window
  ("cold").

Everything is vectorised with numpy; 20M impressions take about a minute on 4 cores.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

AGE_BUCKETS = 6  # 18-24, 25-34, 35-44, 45-54, 55-64, 65+
GENDERS = 3  # 0, 1, undisclosed
DEVICES = 2  # 0 desktop, 1 mobile
FORMATS = 4  # image, video, carousel, text
POSITIONS = 4
POSITION_EFFECT = np.array([0.0, -0.3, -0.5, -0.7], dtype=np.float32)
POSITION_PROBS = np.array([0.4, 0.3, 0.2, 0.1])
FORMAT_EFFECT = np.array([0.0, 0.15, 0.05, -0.2], dtype=np.float32)


@dataclass
class SyntheticConfig:
    n_users: int = 20_000
    n_ads: int = 5_000
    n_categories: int = 20
    n_advertisers: int = 300
    n_campaigns: int = 1_000
    n_keywords: int = 500
    n_regions: int = 10
    n_days: int = 14
    n_impressions: int = 20_000_000
    latent_dim: int = 16
    target_ctr: float = 0.03
    affinity_weight: float = 3.0  # beta: how much true affinity drives clicks
    targeting_weight: float = 3.0  # how relevance-aware the logging policy is
    exposure_skew: float = 1.2  # log-normal sigma of the per-ad exposure prior
    candidates_per_auction: int = 20
    late_launch_frac: float = 0.10  # launch during training window (warm)
    cold_launch_frac: float = 0.10  # launch in the last two days (cold-start)
    negative_sample_rate: float = 0.02  # fraction of non-clicked impressions to keep
    chunk_size: int = 200_000
    seed: int = 42

    @classmethod
    def small(cls, **overrides) -> SyntheticConfig:
        """A tiny world for tests and CI (runs in ~2 s)."""
        base = dict(
            n_users=600,
            n_ads=200,
            n_categories=8,
            n_advertisers=30,
            n_campaigns=60,
            n_keywords=80,
            n_regions=4,
            n_days=14,
            n_impressions=150_000,
            chunk_size=50_000,
        )
        base.update(overrides)
        return cls(**base)


@dataclass
class GroundTruth:
    """Latent parameters of the click model. Enough to compute the oracle ranking."""

    cfg: SyntheticConfig
    alpha: float
    theta: np.ndarray  # (n_users, d) unit vectors
    user_bias: np.ndarray  # (n_users,)
    user_region: np.ndarray  # (n_users,)
    phi: np.ndarray  # (n_ads, d) unit vectors
    quality: np.ndarray  # (n_ads,)
    ad_cat: np.ndarray  # (n_ads,)
    ad_fmt: np.ndarray  # (n_ads,)
    ad_start_day: np.ndarray  # (n_ads,)
    bid: np.ndarray  # (n_ads,)
    base_pop: np.ndarray  # (n_ads,) exposure prior of the logging policy
    cat_hour_center: np.ndarray  # (n_cat,)
    cat_hour_amp: np.ndarray  # (n_cat,)
    cat_device: np.ndarray  # (n_cat, DEVICES)
    cat_weekend: np.ndarray  # (n_cat,)
    region_cat: np.ndarray  # (n_regions, n_cat)
    fmt_device: np.ndarray  # (FORMATS, DEVICES)

    def save(self, path: Path) -> None:
        path = Path(path)
        arrays = {k: v for k, v in asdict(self).items() if isinstance(v, np.ndarray)}
        np.savez_compressed(path, **arrays)
        meta = {"alpha": float(self.alpha), "cfg": asdict(self.cfg)}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: Path) -> GroundTruth:
        path = Path(path)
        z = np.load(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        return cls(
            cfg=SyntheticConfig(**meta["cfg"]), alpha=meta["alpha"], **{k: z[k] for k in z.files}
        )

    # ------------------------------------------------------------------ oracle
    def oracle_logits(
        self,
        user_idx: np.ndarray,
        hour: np.ndarray,
        device: np.ndarray,
        region: np.ndarray,
        dow: np.ndarray,
        day: np.ndarray,
    ) -> np.ndarray:
        """True click logit (position 0) of every ad for each query. Shape (Q, n_ads).

        Ads not yet launched on the query day are masked to -inf so they cannot be
        retrieved — the same candidate set the model is evaluated against.
        """
        q = len(user_idx)
        aff = self.theta[user_idx] @ self.phi.T  # (Q, n_ads)
        c = self.ad_cat  # (n_ads,)
        hour_eff = self.cat_hour_amp[c][None, :] * np.cos(
            2 * np.pi * (hour[:, None] - self.cat_hour_center[c][None, :]) / 24.0
        )
        device_eff = self.cat_device[c][:, :].T[device]  # (Q, n_ads)
        fmt_dev_eff = self.fmt_device[self.ad_fmt].T[device]  # (Q, n_ads)
        region_eff = self.region_cat[region][:, c]  # (Q, n_ads)
        weekend_eff = (dow[:, None] >= 5) * self.cat_weekend[c][None, :]
        z = (
            self.alpha
            + self.cfg.affinity_weight * aff
            + self.quality[None, :]
            + self.user_bias[user_idx][:, None]
            + hour_eff
            + device_eff
            + FORMAT_EFFECT[self.ad_fmt][None, :]
            + fmt_dev_eff
            + region_eff
            + weekend_eff
        ).astype(np.float32)
        inactive = self.ad_start_day[None, :] > day[:, None]
        z[inactive] = -np.inf
        assert z.shape == (q, self.cfg.n_ads)
        return z

    def oracle_logged_logits(
        self,
        user_idx: np.ndarray,
        hour: np.ndarray,
        device: np.ndarray,
        region: np.ndarray,
        dow: np.ndarray,
        day: np.ndarray,
    ) -> np.ndarray:
        """Approximate log-probability that (user, ad) is *logged as a positive*.

        A logged positive requires the ad to be shown by the logging policy **and**
        clicked. Ranking by relevance alone (:meth:`oracle_logits`) ignores exposure, so it
        is not the ceiling of a metric computed on logged positives. This oracle adds the
        policy's exposure prior and targeting score:

            log P(shown | u, a) ≈ log p_exp(a) + targeting(u, a)      (Gumbel-max ⇒ softmax)
            log P(click | shown) = log σ(click_logit)

        It is an approximation (the finite candidate set is ignored) but it is the right
        reference for "how well could any model do on this metric".
        """
        z = self.oracle_logits(user_idx, hour, device, region, dow, day)
        log_p_exp = np.log(self.bid) + 0.5 * self.quality + np.log(self.base_pop)
        targeting = (
            self.cfg.targeting_weight * (self.theta[user_idx] @ self.phi.T)
            + np.log(self.bid)[None, :]
        )
        with np.errstate(over="ignore", invalid="ignore"):
            log_click = -np.logaddexp(0.0, -z)  # log sigmoid, stays -inf where z is -inf
        out = (log_p_exp[None, :] + targeting + log_click).astype(np.float32)
        out[~np.isfinite(z)] = -np.inf
        return out


# ---------------------------------------------------------------------------- helpers
def _unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------- world
def build_world(cfg: SyntheticConfig, rng: np.random.Generator):
    """Create users, ads and the latent click model (alpha is calibrated later)."""
    d, nc = cfg.latent_dim, cfg.n_categories

    # --- categories: latent anchors and an uneven global prior
    cat_latent = _unit(rng.normal(size=(nc, d)))
    cat_logit = rng.normal(0, 0.7, nc)

    # --- users
    age = rng.integers(0, AGE_BUCKETS, cfg.n_users)
    gender = rng.choice(GENDERS, cfg.n_users, p=[0.48, 0.48, 0.04])
    region_prior = rng.dirichlet(np.full(cfg.n_regions, 2.0))
    user_region = rng.choice(cfg.n_regions, cfg.n_users, p=region_prior)
    mobile_pref = rng.beta(2.0, 2.0, cfg.n_users)
    activity = rng.lognormal(0.0, 1.0, cfg.n_users)
    activity /= activity.sum()
    peak_hour = rng.uniform(0, 24, cfg.n_users)
    user_bias = rng.normal(0, 0.3, cfg.n_users)

    # demographics shape which categories a user prefers (and shift the latent vector)
    age_cat_logit = rng.normal(0, 0.8, (AGE_BUCKETS, nc))
    gender_cat_logit = rng.normal(0, 0.4, (GENDERS, nc))
    age_shift = rng.normal(0, 0.35, (AGE_BUCKETS, d))
    gender_shift = rng.normal(0, 0.2, (GENDERS, d))

    pref_logits = cat_logit[None, :] + age_cat_logit[age] + gender_cat_logit[gender]
    gumbel = rng.gumbel(size=(cfg.n_users, nc))
    top3 = np.argsort(-(pref_logits + gumbel), axis=1)[:, :3]  # Gumbel-top-k sampling
    n_pref = rng.choice([1, 2, 3], cfg.n_users, p=[0.3, 0.5, 0.2])
    w = rng.dirichlet(np.ones(3), cfg.n_users)
    w[np.arange(3)[None, :] >= n_pref[:, None]] = 0.0
    theta = (w[:, :, None] * cat_latent[top3]).sum(1)
    theta += age_shift[age] + gender_shift[gender] + 0.3 * rng.normal(size=(cfg.n_users, d))
    theta = _unit(theta).astype(np.float32)

    # --- advertisers → campaigns → ads
    adv_main_cat = rng.choice(nc, cfg.n_advertisers, p=_softmax(cat_logit))
    adv_offset = rng.normal(0, 0.35, (cfg.n_advertisers, d))
    adv_size = rng.pareto(1.5, cfg.n_advertisers) + 1
    camp_adv = np.concatenate(
        [
            np.arange(cfg.n_advertisers),
            rng.choice(
                cfg.n_advertisers, cfg.n_campaigns - cfg.n_advertisers, p=adv_size / adv_size.sum()
            ),
        ]
    )
    camp_size = rng.pareto(1.5, cfg.n_campaigns) + 1
    ad_camp = np.concatenate(
        [
            np.arange(cfg.n_campaigns),
            rng.choice(cfg.n_campaigns, cfg.n_ads - cfg.n_campaigns, p=camp_size / camp_size.sum()),
        ]
    )
    rng.shuffle(ad_camp)
    ad_adv = camp_adv[ad_camp]
    ad_cat = adv_main_cat[ad_adv].copy()
    secondary = rng.uniform(size=cfg.n_ads) < 0.15  # some advertisers run off-category ads
    ad_cat[secondary] = rng.integers(0, nc, secondary.sum())

    # keywords: each keyword has a home category; ads draw mostly from their own pool
    kw_home = np.arange(cfg.n_keywords) % nc
    kw_latent = 0.25 * rng.normal(size=(cfg.n_keywords, d))
    n_kw = rng.integers(3, 9, cfg.n_ads)
    ad_keywords: list[np.ndarray] = []
    kw_mean = np.zeros((cfg.n_ads, d))
    for a in range(cfg.n_ads):
        own = np.flatnonzero(kw_home == ad_cat[a])
        k_own = int(round(0.7 * n_kw[a]))
        picks = [rng.choice(own, min(k_own, len(own)), replace=False)]
        picks.append(rng.choice(cfg.n_keywords, n_kw[a] - len(picks[0]), replace=False))
        kws = np.unique(np.concatenate(picks))
        ad_keywords.append(kws)
        kw_mean[a] = kw_latent[kws].mean(0)

    phi = cat_latent[ad_cat] + adv_offset[ad_adv] + kw_mean + 0.2 * rng.normal(size=(cfg.n_ads, d))
    phi = _unit(phi).astype(np.float32)
    quality = rng.normal(0, 0.4, cfg.n_ads).astype(np.float32)
    ad_fmt = rng.choice(FORMATS, cfg.n_ads, p=[0.45, 0.25, 0.15, 0.15])
    bid = rng.lognormal(0.0, 0.5, cfg.n_ads).astype(np.float32)
    base_pop = rng.lognormal(0.0, cfg.exposure_skew, cfg.n_ads).astype(
        np.float32
    )  # skewed exposure prior

    u = rng.uniform(size=cfg.n_ads)
    start_day = np.zeros(cfg.n_ads, dtype=np.int64)
    late = u < cfg.late_launch_frac
    cold = (u >= cfg.late_launch_frac) & (u < cfg.late_launch_frac + cfg.cold_launch_frac)
    start_day[late] = rng.integers(1, cfg.n_days - 2, late.sum())
    start_day[cold] = rng.integers(cfg.n_days - 2, cfg.n_days, cold.sum())

    # --- context effects
    cat_hour_center = rng.uniform(0, 24, nc).astype(np.float32)
    cat_hour_amp = rng.uniform(0, 0.5, nc).astype(np.float32)
    cat_device = rng.normal(0, 0.3, (nc, DEVICES)).astype(np.float32)
    cat_weekend = rng.normal(0, 0.2, nc).astype(np.float32)
    region_cat = rng.normal(0, 0.25, (cfg.n_regions, nc)).astype(np.float32)
    fmt_device = rng.normal(0, 0.15, (FORMATS, DEVICES)).astype(np.float32)
    fmt_device[1, 1] += 0.3  # video performs better on mobile

    users = pd.DataFrame(
        {
            "user_id": np.arange(cfg.n_users),
            "age_bucket": age,
            "gender": gender,
            "region": user_region,
        }
    )
    ads = pd.DataFrame(
        {
            "ad_id": np.arange(cfg.n_ads),
            "campaign_id": ad_camp,
            "advertiser_id": ad_adv,
            "category": ad_cat,
            "creative_format": ad_fmt,
            "keywords": [" ".join(map(str, k)) for k in ad_keywords],
            "bid": bid,
            "start_day": start_day,
        }
    )
    gt = GroundTruth(
        cfg=cfg,
        alpha=0.0,
        theta=theta,
        user_bias=user_bias.astype(np.float32),
        user_region=user_region,
        phi=phi,
        quality=quality,
        ad_cat=ad_cat,
        ad_fmt=ad_fmt,
        ad_start_day=start_day,
        bid=bid,
        base_pop=base_pop,
        cat_hour_center=cat_hour_center,
        cat_hour_amp=cat_hour_amp,
        cat_device=cat_device,
        cat_weekend=cat_weekend,
        region_cat=region_cat,
        fmt_device=fmt_device,
    )
    latent = {
        "activity": activity,
        "mobile_pref": mobile_pref,
        "peak_hour": peak_hour,
        "bid": bid,
        "base_pop": base_pop,
    }
    return gt, users, ads, latent


def click_logit_rows(
    gt: GroundTruth,
    u: np.ndarray,
    a: np.ndarray,
    hour: np.ndarray,
    device: np.ndarray,
    region: np.ndarray,
    dow: np.ndarray,
    position: np.ndarray,
) -> np.ndarray:
    """Click logit for aligned arrays of impressions (same formula as oracle_logits)."""
    c = gt.ad_cat[a]
    f = gt.ad_fmt[a]
    aff = np.einsum("nd,nd->n", gt.theta[u], gt.phi[a])
    z = (
        gt.alpha
        + gt.cfg.affinity_weight * aff
        + gt.quality[a]
        + gt.user_bias[u]
        + gt.cat_hour_amp[c] * np.cos(2 * np.pi * (hour - gt.cat_hour_center[c]) / 24.0)
        + gt.cat_device[c, device]
        + FORMAT_EFFECT[f]
        + gt.fmt_device[f, device]
        + gt.region_cat[region, c]
        + (dow >= 5) * gt.cat_weekend[c]
        + POSITION_EFFECT[position]
    )
    return z.astype(np.float32)


# ---------------------------------------------------------------------------- logging policy
def _sample_impressions(
    gt: GroundTruth,
    latent: dict,
    rng: np.random.Generator,
    day: int,
    n: int,
) -> dict[str, np.ndarray]:
    """Sample n impressions for one day under the logging policy (no click yet)."""
    cfg = gt.cfg
    eligible = np.flatnonzero(gt.ad_start_day <= day)
    exposure = (
        latent["bid"][eligible] * np.exp(0.5 * gt.quality[eligible]) * latent["base_pop"][eligible]
    )
    p_exp = exposure / exposure.sum()

    u = rng.choice(cfg.n_users, n, p=latent["activity"])
    hour_f = (latent["peak_hour"][u] + rng.vonmises(0.0, 2.0, n) * (24 / (2 * np.pi))) % 24.0
    device = (rng.uniform(size=n) < latent["mobile_pref"][u]).astype(np.int64)
    region = gt.user_region[u]
    dow = np.full(n, day % 7, dtype=np.int64)

    # auction-like policy: draw C candidates from the exposure prior, pick the best by a
    # noisy relevance × bid score → positives are both popularity- and relevance-biased
    cands = eligible[rng.choice(len(eligible), (n, cfg.candidates_per_auction), p=p_exp)]
    aff = np.einsum("nd,ncd->nc", gt.theta[u], gt.phi[cands])
    targeting = (
        cfg.targeting_weight * aff + np.log(latent["bid"][cands]) + rng.gumbel(size=aff.shape)
    )
    a = cands[np.arange(n), targeting.argmax(1)]
    position = rng.choice(POSITIONS, n, p=POSITION_PROBS)
    return {
        "user_id": u,
        "ad_id": a,
        "day": np.full(n, day, dtype=np.int64),
        "hour_f": hour_f.astype(np.float32),
        "hour": hour_f.astype(np.int64),
        "dow": dow,
        "device": device,
        "region": region,
        "position": position,
    }


def _calibrate_alpha(gt: GroundTruth, latent: dict, rng: np.random.Generator) -> float:
    """Bisection on the intercept so that the pilot CTR matches the target."""
    pilot = _sample_impressions(gt, latent, rng, day=0, n=min(200_000, gt.cfg.n_impressions))
    z = click_logit_rows(
        gt,
        pilot["user_id"],
        pilot["ad_id"],
        pilot["hour_f"],
        pilot["device"],
        pilot["region"],
        pilot["dow"],
        pilot["position"],
    )
    lo, hi = -12.0, 4.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _sigmoid(z + mid).mean() > gt.cfg.target_ctr:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def generate(cfg: SyntheticConfig, out_dir: Path, verbose: bool = True) -> dict[str, Path]:
    """Generate the world and the click log; write parquet + ground truth to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)

    gt, users, ads, latent = build_world(cfg, rng)
    gt.alpha = float(_calibrate_alpha(gt, latent, rng))

    # impressions per day: slight weekend bump
    day_w = np.array([1.15 if (d % 7) >= 5 else 1.0 for d in range(cfg.n_days)])
    day_n = np.round(cfg.n_impressions * day_w / day_w.sum()).astype(int)

    click_frames, neg_frames, stats = [], [], []
    total_imp = total_clk = 0
    for day in range(cfg.n_days):
        imp_count = np.zeros(cfg.n_ads, dtype=np.int64)
        clk_count = np.zeros(cfg.n_ads, dtype=np.int64)
        remaining = int(day_n[day])
        while remaining > 0:
            n = min(cfg.chunk_size, remaining)
            remaining -= n
            imp = _sample_impressions(gt, latent, rng, day, n)
            z = click_logit_rows(
                gt,
                imp["user_id"],
                imp["ad_id"],
                imp["hour_f"],
                imp["device"],
                imp["region"],
                imp["dow"],
                imp["position"],
            )
            clicked = rng.uniform(size=n) < _sigmoid(z)
            imp_count += np.bincount(imp["ad_id"], minlength=cfg.n_ads)
            clk_count += np.bincount(imp["ad_id"][clicked], minlength=cfg.n_ads)
            df = pd.DataFrame(imp)
            df["ts"] = df["day"] * 86400.0 + df["hour_f"] * 3600.0
            click_frames.append(df[clicked])
            keep_neg = (~clicked) & (rng.uniform(size=n) < cfg.negative_sample_rate)
            neg_frames.append(df[keep_neg])
            total_imp += n
            total_clk += int(clicked.sum())
        stats.append(
            pd.DataFrame(
                {
                    "ad_id": np.arange(cfg.n_ads),
                    "day": day,
                    "impressions": imp_count,
                    "clicks": clk_count,
                }
            )
        )
        if verbose:
            print(
                f"day {day:2d}: impressions={day_n[day]:>9,}  cum_ctr={total_clk / max(total_imp, 1):.4f}"
            )

    clicks = (
        pd.concat(click_frames, ignore_index=True)
        .sort_values("ts", kind="stable")
        .reset_index(drop=True)
    )
    negs = (
        pd.concat(neg_frames, ignore_index=True)
        .sort_values("ts", kind="stable")
        .reset_index(drop=True)
    )
    ad_stats = pd.concat(stats, ignore_index=True)

    paths = {
        "users": out_dir / "users.parquet",
        "ads": out_dir / "ads.parquet",
        "clicks": out_dir / "clicks.parquet",
        "impressions_sample": out_dir / "impressions_sample.parquet",
        "ad_daily_stats": out_dir / "ad_daily_stats.parquet",
        "ground_truth": out_dir / "ground_truth.npz",
    }
    users.to_parquet(paths["users"], index=False)
    ads.to_parquet(paths["ads"], index=False)
    clicks.to_parquet(paths["clicks"], index=False)
    negs.to_parquet(paths["impressions_sample"], index=False)
    ad_stats.to_parquet(paths["ad_daily_stats"], index=False)
    gt.save(paths["ground_truth"])

    summary = {
        "impressions": int(total_imp),
        "clicks": int(total_clk),
        "ctr": total_clk / max(total_imp, 1),
        "users_with_clicks": int(clicks["user_id"].nunique()),
        "ads_with_clicks": int(clicks["ad_id"].nunique()),
        "cold_start_ads": int((gt.ad_start_day >= cfg.n_days - 2).sum()),
        "alpha": gt.alpha,
    }
    (out_dir / "summary.json").write_text(json.dumps({**summary, "cfg": asdict(cfg)}, indent=2))
    if verbose:
        print(json.dumps(summary, indent=2))
    return paths
