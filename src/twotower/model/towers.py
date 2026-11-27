"""User and ad towers.

Each tower embeds its categorical features (single- and multi-valued), projects its
numeric features, concatenates, layer-normalises, runs an MLP and L2-normalises the output.
The score is a scaled dot product, so ad embeddings can be pre-computed and indexed.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from twotower.config import ModelConfig
from twotower.data.features import PAD, TowerSpec


def masked_mean(emb: torch.Tensor, ids: torch.Tensor, pad_idx: int = PAD) -> torch.Tensor:
    """Mean over the sequence axis ignoring PAD slots. emb: (B, L, D), ids: (B, L)."""
    mask = (ids != pad_idx).unsqueeze(-1).to(emb.dtype)
    return (emb * mask).sum(1) / mask.sum(1).clamp(min=1.0)


class Embedder(nn.Module):
    def __init__(
        self, spec: TowerSpec, embed_dim: int, shared: dict[str, nn.Embedding] | None = None
    ):
        super().__init__()
        shared = shared or {}
        self.cat_names = list(spec.cat)
        self.multi_names = list(spec.multi)
        self.cat_emb = nn.ModuleDict()
        for name, size in spec.cat.items():
            self.cat_emb[name] = shared.get(name) or _embedding(size, embed_dim)
        self.multi_emb = nn.ModuleDict()
        for name, size in spec.multi.items():
            self.multi_emb[name] = shared.get(name) or _embedding(size, embed_dim)
        self.n_num = spec.n_num
        self.num_proj = nn.Linear(spec.n_num, embed_dim) if spec.n_num else None
        n_blocks = len(self.cat_names) + len(self.multi_names) + (1 if spec.n_num else 0)
        if n_blocks == 0:
            raise ValueError("tower has no input features")
        self.out_dim = n_blocks * embed_dim

    def forward(self, feats: dict[str, torch.Tensor], num: torch.Tensor) -> torch.Tensor:
        parts = [self.cat_emb[n](feats[n]) for n in self.cat_names]
        parts += [masked_mean(self.multi_emb[n](feats[n]), feats[n]) for n in self.multi_names]
        if self.num_proj is not None:
            parts.append(self.num_proj(num))
        return torch.cat(parts, dim=-1)


def _embedding(size: int, dim: int) -> nn.Embedding:
    emb = nn.Embedding(size, dim, padding_idx=PAD)
    nn.init.normal_(emb.weight, std=1.0 / math.sqrt(dim))
    with torch.no_grad():
        emb.weight[PAD].zero_()
    return emb


class Tower(nn.Module):
    def __init__(
        self, spec: TowerSpec, cfg: ModelConfig, shared: dict[str, nn.Embedding] | None = None
    ):
        super().__init__()
        self.embedder = Embedder(spec, cfg.embed_dim, shared)
        self.norm = nn.LayerNorm(self.embedder.out_dim)
        layers: list[nn.Module] = []
        d = self.embedder.out_dim
        for h in cfg.hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(cfg.dropout)]
            d = h
        layers.append(nn.Linear(d, cfg.out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, feats: dict[str, torch.Tensor], num: torch.Tensor) -> torch.Tensor:
        x = self.norm(self.embedder(feats, num))
        return F.normalize(self.mlp(x), dim=-1)


class TwoTowerModel(nn.Module):
    def __init__(self, user_spec: TowerSpec, ad_spec: TowerSpec, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        shared_user: dict[str, nn.Embedding] = {}
        shared_ad: dict[str, nn.Embedding] = {}
        self.shares_ad_id = (
            cfg.share_ad_id_embedding
            and "ad_id" in ad_spec.cat
            and "hist_ad_ids" in user_spec.multi
        )
        if self.shares_ad_id:
            if ad_spec.cat["ad_id"] != user_spec.multi["hist_ad_ids"]:
                raise ValueError("ad_id vocab sizes differ between towers; cannot share")
            table = _embedding(ad_spec.cat["ad_id"], cfg.embed_dim)
            shared_user["hist_ad_ids"] = table
            shared_ad["ad_id"] = table
        self.user_tower = Tower(user_spec, cfg, shared_user)
        self.ad_tower = Tower(ad_spec, cfg, shared_ad)
        log_t = torch.tensor(math.log(cfg.temperature))
        if cfg.learnable_temperature:
            self.log_temperature = nn.Parameter(log_t)
        else:
            self.register_buffer("log_temperature", log_t)

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp().clamp(min=1e-3, max=1.0)

    def encode_users(self, feats: dict[str, torch.Tensor], num: torch.Tensor) -> torch.Tensor:
        return self.user_tower(feats, num)

    def encode_ads(self, feats: dict[str, torch.Tensor], num: torch.Tensor) -> torch.Tensor:
        return self.ad_tower(feats, num)

    def forward(self, user_feats, user_num, ad_feats, ad_num) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_users(user_feats, user_num), self.encode_ads(ad_feats, ad_num)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
