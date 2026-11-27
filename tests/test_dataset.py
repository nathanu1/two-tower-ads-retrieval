import numpy as np
import torch

from twotower.data.dataset import EventTensors, iterate_batches


def _events(n=1000, n_days=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    day = torch.randint(0, n_days, (n,), generator=g)
    return EventTensors(
        user={"user_id": torch.arange(n)},
        user_num=torch.zeros(n, 1),
        ad={"ad_id": torch.arange(n)},
        ad_num=torch.zeros(n, 3),
        ad_idx=torch.arange(n),
        day=day,
    )


def test_day_batches_contain_a_single_day_and_cover_all_events():
    ev = _events()
    seen = []
    for b in iterate_batches(ev, 64, shuffle=False, by_day=True):
        assert len(torch.unique(b.day)) == 1
        seen.append(b.ad_idx)
    seen = torch.cat(seen)
    assert len(seen) == len(ev) and len(torch.unique(seen)) == len(ev)


def test_day_batches_shuffle_is_deterministic_and_drops_tiny_tails():
    ev = _events()
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    b1 = [b.ad_idx for b in iterate_batches(ev, 64, shuffle=True, generator=g1, by_day=True)]
    b2 = [b.ad_idx for b in iterate_batches(ev, 64, shuffle=True, generator=g2, by_day=True)]
    assert all(torch.equal(x, y) for x, y in zip(b1, b2, strict=True))
    assert all(len(x) >= 32 for x in b1)
    # consecutive batches come from different days most of the time (batch order shuffled)
    days = np.array([int(ev.day[x[0]]) for x in b1])
    assert (days[1:] != days[:-1]).mean() > 0.5


def test_mixed_batches_mix_days():
    ev = _events()
    b = next(iterate_batches(ev, 256, shuffle=True, generator=torch.Generator().manual_seed(0)))
    assert len(torch.unique(b.day)) > 1
