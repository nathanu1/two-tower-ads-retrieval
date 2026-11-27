"""Experiment configuration: dataclasses with YAML round-tripping."""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    data_dir: str = "data"
    val_day: int = 11
    test_start_day: int = 12


@dataclass
class FeatureConfig:
    # user tower
    use_user_id: bool = True
    use_demographics: bool = True  # age bucket, gender
    use_context: bool = True  # region, device, hour, day-of-week
    use_history: bool = True  # last-H clicked ad ids + categories
    use_user_numeric: bool = True  # log click count as of the event day
    history_len: int = 20
    # ad tower
    use_ad_id: bool = True
    use_ad_hierarchy: bool = True  # campaign, advertiser
    use_ad_content: bool = True  # category, creative format, keywords
    use_ad_numeric: bool = True  # smoothed historical CTR, log impressions, log bid
    max_keywords: int = 8


@dataclass
class ModelConfig:
    embed_dim: int = 32  # per categorical feature
    hidden: list[int] = field(default_factory=lambda: [256, 128])
    out_dim: int = 64
    dropout: float = 0.1
    share_ad_id_embedding: bool = True
    temperature: float = 0.05
    learnable_temperature: bool = False


@dataclass
class TrainConfig:
    loss: str = "in_batch_softmax"  # in_batch_softmax | bpr
    logq_correction: bool = True
    mixed_negatives: int = 0  # extra uniformly sampled ads per batch (MNS)
    ad_id_dropout: float = 0.0  # replace ad_id with UNK with this prob (cold-start robustness)
    # "id": only the id is dropped. "id_and_stats": the ad's behavioural stats (hist CTR,
    # impressions) are also replaced by a brand-new ad's profile, so the dropped example
    # looks exactly like a cold-start ad would at serving time.
    ad_id_dropout_mode: str = "id"
    batch_size: int = 1024
    # Build each batch from a single day so point-in-time features cannot leak the event
    # day into in-batch negatives (ADR-0005). False reproduces the shortcut.
    batch_by_day: bool = True
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-6
    patience: int = 2  # early stopping on validation HitRate@50
    seed: int = 0
    max_train_events: int | None = None  # subsample for quick runs


@dataclass
class ExperimentConfig:
    name: str = "baseline"
    description: str = ""
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    out_dir: str = "results"

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExperimentConfig:
        d = dict(d)
        for name, sub in (
            ("data", DataConfig),
            ("features", FeatureConfig),
            ("model", ModelConfig),
            ("train", TrainConfig),
        ):
            if name in d and isinstance(d[name], dict):
                d[name] = _build(sub, d[name])
        return cls(**d)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def save_yaml(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    def override(self, **dotted: Any) -> ExperimentConfig:
        """Return a copy with dotted overrides applied, e.g. override(**{"train.lr": 3e-4})."""
        d = self.to_dict()
        for key, value in dotted.items():
            node = d
            parts = key.split(".")
            for p in parts[:-1]:
                node = node[p]
            if parts[-1] not in node:
                raise KeyError(f"unknown config key: {key}")
            node[parts[-1]] = value
        return ExperimentConfig.from_dict(d)


def _build(cls, d: dict[str, Any]):
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise KeyError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**d)
