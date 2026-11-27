"""Training loop with validation-based early stopping and artifact export."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from twotower.config import ExperimentConfig
from twotower.data.dataset import EventTensors, iterate_batches, tensorize, tensorize_catalog
from twotower.data.features import UNK, FeatureSpace, add_history_columns
from twotower.data.split import Split, temporal_split
from twotower.model.losses import bpr_loss, in_batch_softmax_loss, item_log_q, mixture_log_q
from twotower.model.metrics import metrics_from_ranks, rank_by_day
from twotower.model.towers import TwoTowerModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_raw(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    d = Path(data_dir)
    return {
        "clicks": pd.read_parquet(d / "clicks.parquet"),
        "users": pd.read_parquet(d / "users.parquet"),
        "ads": pd.read_parquet(d / "ads.parquet"),
        "stats": pd.read_parquet(d / "ad_daily_stats.parquet"),
    }


@dataclass
class Prepared:
    cfg: ExperimentConfig
    split: Split
    fs: FeatureSpace
    train_df: pd.DataFrame
    train: EventTensors
    val: EventTensors
    train_counts: np.ndarray


def prepare(cfg: ExperimentConfig, raw: dict[str, pd.DataFrame] | None = None) -> Prepared:
    raw = raw or load_raw(cfg.data.data_dir)
    clicks = add_history_columns(raw["clicks"], cfg.features.history_len)
    split = temporal_split(clicks, cfg.data.val_day, cfg.data.test_start_day)
    train_df = split.train
    if cfg.train.max_train_events and len(train_df) > cfg.train.max_train_events:
        train_df = train_df.sample(
            cfg.train.max_train_events, random_state=cfg.train.seed
        ).sort_values("ts")
        train_df = train_df.reset_index(drop=True)
    fs = FeatureSpace.fit(
        train_df,
        raw["users"],
        raw["ads"],
        raw["stats"],
        pd.concat([split.train, split.val]),
        cfg.features,
        fit_end_day=cfg.data.test_start_day,
    )
    return Prepared(
        cfg=cfg,
        split=split,
        fs=fs,
        train_df=train_df,
        train=tensorize(fs.encode_events(train_df)),
        val=tensorize(fs.encode_events(split.val)),
        train_counts=fs.train_item_counts(train_df),
    )


@torch.no_grad()
def embed_catalog(
    model: TwoTowerModel, fs: FeatureSpace, as_of_day: int, batch: int = 8192
) -> np.ndarray:
    model.eval()
    feats, num = tensorize_catalog(fs.encode_catalog(as_of_day))
    out = []
    for s in range(0, fs.n_ads, batch):
        out.append(
            model.encode_ads({k: v[s : s + batch] for k, v in feats.items()}, num[s : s + batch])
        )
    return torch.cat(out).numpy()


@torch.no_grad()
def embed_users(model: TwoTowerModel, ev: EventTensors, batch: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(ev), batch):
        b = ev.select(torch.arange(s, min(s + batch, len(ev))))
        out.append(model.encode_users(b.user, b.user_num))
    return torch.cat(out).numpy()


def quick_eval(
    model: TwoTowerModel, fs: FeatureSpace, ev: EventTensors, as_of_day: int
) -> dict[str, float]:
    """Full-corpus HitRate on a split (used for validation each epoch)."""
    ad_emb = embed_catalog(model, fs, as_of_day)
    user_emb = embed_users(model, ev)
    ad_t = np.ascontiguousarray(ad_emb.T)
    ranks, _ = rank_by_day(
        lambda qi: user_emb[qi] @ ad_t,
        ev.day.numpy(),
        ev.ad_idx.numpy(),
        fs.active_mask,
        k_list=10,
    )
    return metrics_from_ranks(ranks)


def _ad_feats_with_id_dropout(
    ad: dict[str, torch.Tensor],
    ad_num: torch.Tensor,
    p: float,
    gen: torch.Generator,
    cold_num: torch.Tensor | None = None,
    ad_idx: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Randomly turn positives into look-alike cold-start ads (DropoutNet-style).

    With ``cold_num`` given, the dropped rows also take a new ad's behavioural stats, so
    the tower sees (UNK id, prior CTR, zero impressions, real content) — exactly the
    input a never-shown ad produces at serving time.
    """
    if p <= 0 or "ad_id" not in ad:
        return ad, ad_num
    drop = torch.rand(ad["ad_id"].shape, generator=gen) < p
    feats = {**ad, "ad_id": torch.where(drop, torch.full_like(ad["ad_id"], UNK), ad["ad_id"])}
    if cold_num is not None and ad_idx is not None and ad_num.shape[1]:
        ad_num = torch.where(drop[:, None], cold_num[ad_idx], ad_num)
    return feats, ad_num


def train(cfg: ExperimentConfig, prepared: Prepared | None = None, verbose: bool = True) -> dict:
    """Train a model from ``cfg``; write artifacts to ``<out_dir>/<name>/``; return a summary."""
    set_seed(cfg.train.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    log = print if verbose else (lambda *a, **k: None)

    t_prep = time.time()
    p = prepared or prepare(cfg)
    fs, tcfg = p.fs, cfg.train
    log(f"[{cfg.name}] data ready in {time.time() - t_prep:.1f}s: {p.split.summary()}")

    model = TwoTowerModel(fs.user_spec(), fs.ad_spec(), cfg.model)
    log(f"[{cfg.name}] params={model.num_parameters():,} user={fs.user_spec()} ad={fs.ad_spec()}")
    opt = torch.optim.Adam(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)

    counts_t = torch.tensor(p.train_counts, dtype=torch.float32)
    if tcfg.mixed_negatives > 0:
        log_q = mixture_log_q(counts_t, tcfg.batch_size, tcfg.mixed_negatives)
    else:
        log_q = item_log_q(counts_t)
    # negatives (MNS / BPR) are drawn uniformly from ads that had launched during training
    eligible_neg = np.flatnonzero(fs.ad_meta["start_day"] < cfg.data.val_day)
    rng = np.random.default_rng(tcfg.seed)
    gen = torch.Generator().manual_seed(tcfg.seed)
    cold_num = None
    if tcfg.ad_id_dropout > 0 and tcfg.ad_id_dropout_mode == "id_and_stats":
        cold_num = torch.from_numpy(fs.cold_ad_numeric(np.arange(fs.n_ads)))
    elif tcfg.ad_id_dropout_mode not in ("id", "id_and_stats"):
        raise ValueError(f"unknown ad_id_dropout_mode {tcfg.ad_id_dropout_mode}")

    history: list[dict] = []
    best_metric, best_state, best_epoch, bad_epochs = -1.0, None, -1, 0
    for epoch in range(tcfg.epochs):
        model.train()
        t0 = time.time()
        tot_loss, n_batches, diag_acc = 0.0, 0, 0.0
        for b in iterate_batches(
            p.train, tcfg.batch_size, shuffle=True, generator=gen, by_day=tcfg.batch_by_day
        ):
            ad_feats, ad_num = _ad_feats_with_id_dropout(
                b.ad, b.ad_num, tcfg.ad_id_dropout, gen, cold_num, b.ad_idx
            )
            u, a = model(b.user, b.user_num, ad_feats, ad_num)
            if tcfg.loss == "in_batch_softmax":
                lq = log_q[b.ad_idx] if tcfg.logq_correction else None
                extra_a = extra_idx = extra_lq = None
                if tcfg.mixed_negatives > 0:
                    neg_ids = rng.choice(eligible_neg, tcfg.mixed_negatives)
                    neg_days = b.day[
                        torch.randint(len(b), (tcfg.mixed_negatives,), generator=gen)
                    ].numpy()
                    nf, nn_ = fs.encode_ad_side(neg_ids, neg_days)
                    nf_t = {k: torch.from_numpy(v) for k, v in nf.items()}
                    extra_a = model.encode_ads(nf_t, torch.from_numpy(nn_))
                    extra_idx = torch.from_numpy(neg_ids)
                    extra_lq = log_q[extra_idx] if tcfg.logq_correction else None
                loss, diag = in_batch_softmax_loss(
                    u, a, b.ad_idx, model.temperature, lq, extra_a, extra_idx, extra_lq
                )
            elif tcfg.loss == "bpr":
                neg_ids = rng.choice(eligible_neg, len(b))
                nf, nn_ = fs.encode_ad_side(neg_ids, b.day.numpy())
                a_neg = model.encode_ads(
                    {k: torch.from_numpy(v) for k, v in nf.items()}, torch.from_numpy(nn_)
                )
                loss, diag = bpr_loss(u, a, a_neg, model.temperature)
            else:
                raise ValueError(f"unknown loss {tcfg.loss}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_loss += loss.item()
            diag_acc += next(iter(diag.values()))
            n_batches += 1
        train_time = time.time() - t0

        val = quick_eval(model, fs, p.val, as_of_day=cfg.data.val_day)
        rec = {
            "epoch": epoch,
            "train_loss": tot_loss / max(n_batches, 1),
            "train_batch_acc": diag_acc / max(n_batches, 1),
            "val_hit@10": val["hit@10"],
            "val_hit@50": val["hit@50"],
            "val_hit@100": val["hit@100"],
            "val_ndcg@10": val["ndcg@10"],
            "temperature": model.temperature.detach().item(),
            "train_seconds": train_time,
        }
        history.append(rec)
        log(
            f"[{cfg.name}] epoch {epoch:2d} loss={rec['train_loss']:.4f} acc={rec['train_batch_acc']:.3f} "
            f"val hit@10={val['hit@10']:.4f} hit@50={val['hit@50']:.4f} ({train_time:.0f}s)"
        )
        if val["hit@50"] > best_metric + 1e-5:
            best_metric, best_epoch, bad_epochs = val["hit@50"], epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= tcfg.patience:
                log(f"[{cfg.name}] early stop at epoch {epoch} (best epoch {best_epoch})")
                break

    assert best_state is not None
    model.load_state_dict(best_state)

    run_dir = Path(cfg.out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "user_spec": fs.user_spec().__dict__,
            "ad_spec": fs.ad_spec().__dict__,
            "model_cfg": cfg.model.__dict__,
        },
        run_dir / "model.pt",
    )
    torch.save(fs.state(), run_dir / "feature_space.pt")
    cfg.save_yaml(run_dir / "config.yaml")
    summary = {
        "name": cfg.name,
        "best_epoch": best_epoch,
        "best_val_hit@50": best_metric,
        "n_params": model.num_parameters(),
        "train_events": len(p.train),
        "history": history,
        "split": p.split.summary(),
    }
    (run_dir / "train.json").write_text(json.dumps(summary, indent=2))
    return {**summary, "run_dir": str(run_dir)}


def load_run(run_dir: str | Path) -> tuple[TwoTowerModel, FeatureSpace, ExperimentConfig]:
    from twotower.data.features import TowerSpec

    run_dir = Path(run_dir)
    cfg = ExperimentConfig.from_yaml(run_dir / "config.yaml")
    fs = FeatureSpace.from_state(torch.load(run_dir / "feature_space.pt", weights_only=False))
    ck = torch.load(run_dir / "model.pt", weights_only=False)
    model = TwoTowerModel(TowerSpec(**ck["user_spec"]), TowerSpec(**ck["ad_spec"]), cfg.model)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, fs, cfg
