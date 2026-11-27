"""Tensorised event batches. The whole split lives in memory as tensors (no DataLoader)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class EventTensors:
    user: dict[str, torch.Tensor]
    user_num: torch.Tensor
    ad: dict[str, torch.Tensor]
    ad_num: torch.Tensor
    ad_idx: torch.Tensor  # raw ad ids (for logQ lookup and accidental-hit masking)
    day: torch.Tensor

    def __len__(self) -> int:
        return int(self.ad_idx.shape[0])

    def select(self, idx: torch.Tensor) -> EventTensors:
        return EventTensors(
            user={k: v[idx] for k, v in self.user.items()},
            user_num=self.user_num[idx],
            ad={k: v[idx] for k, v in self.ad.items()},
            ad_num=self.ad_num[idx],
            ad_idx=self.ad_idx[idx],
            day=self.day[idx],
        )

    def to(self, device: torch.device | str) -> EventTensors:
        return EventTensors(
            user={k: v.to(device) for k, v in self.user.items()},
            user_num=self.user_num.to(device),
            ad={k: v.to(device) for k, v in self.ad.items()},
            ad_num=self.ad_num.to(device),
            ad_idx=self.ad_idx.to(device),
            day=self.day.to(device),
        )


def _t(x: np.ndarray) -> torch.Tensor:
    x = np.ascontiguousarray(x)
    if not x.flags.writeable:
        x = x.copy()
    return torch.from_numpy(x)


def tensorize(encoded: dict) -> EventTensors:
    return EventTensors(
        user={k: _t(v) for k, v in encoded["user"].items()},
        user_num=_t(encoded["user_num"]),
        ad={k: _t(v) for k, v in encoded["ad"].items()},
        ad_num=_t(encoded["ad_num"]),
        ad_idx=_t(encoded["ad_idx"]),
        day=_t(encoded["day"]),
    )


def tensorize_catalog(encoded: dict) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    return {k: _t(v) for k, v in encoded["ad"].items()}, _t(encoded["ad_num"])


def iterate_batches(
    ev: EventTensors,
    batch_size: int,
    shuffle: bool,
    generator: torch.Generator | None = None,
    by_day: bool = False,
):
    """Yield mini-batches.

    ``by_day=True`` builds every batch from events of a **single day** (ADR-0005). Point-in-
    time features (click counts, cumulative impressions) encode the event day on both
    towers, so in a mixed-day batch the positive is the only candidate whose snapshot
    matches the user's — a shortcut that in-batch negatives let the model exploit and that
    does not exist at serving time, where all ads share one snapshot.
    """
    n = len(ev)
    min_batch = batch_size // 2  # in-batch negatives need a reasonably full batch
    if not by_day:
        order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            if shuffle and len(idx) < min_batch:
                break
            yield ev.select(idx)
        return

    batches: list[torch.Tensor] = []
    for d in torch.unique(ev.day):
        idx = torch.nonzero(ev.day == d, as_tuple=False).squeeze(1)
        if shuffle:
            idx = idx[torch.randperm(len(idx), generator=generator)]
        for start in range(0, len(idx), batch_size):
            chunk = idx[start : start + batch_size]
            if shuffle and len(chunk) < min_batch:
                continue
            batches.append(chunk)
    order = (
        torch.randperm(len(batches), generator=generator) if shuffle else torch.arange(len(batches))
    )
    for i in order.tolist():
        yield ev.select(batches[i])
