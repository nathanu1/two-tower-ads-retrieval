import math

import numpy as np
import torch
import torch.nn.functional as F

from twotower.config import ModelConfig
from twotower.data.features import PAD, TowerSpec
from twotower.model.losses import bpr_loss, in_batch_softmax_loss, item_log_q, mixture_log_q
from twotower.model.towers import TwoTowerModel, masked_mean


def _specs():
    user = TowerSpec(
        cat={"user_id": 50, "hour": 26}, multi={"hist_ad_ids": 40, "hist_cats": 10}, n_num=1
    )
    ad = TowerSpec(cat={"ad_id": 40, "category": 10}, multi={"keywords": 30}, n_num=3)
    return user, ad


def _batch(b=6, h=4, k=3):
    g = torch.Generator().manual_seed(0)
    user = {
        "user_id": torch.randint(0, 50, (b,), generator=g),
        "hour": torch.randint(0, 26, (b,), generator=g),
        "hist_ad_ids": torch.randint(0, 40, (b, h), generator=g),
        "hist_cats": torch.randint(0, 10, (b, h), generator=g),
    }
    ad = {
        "ad_id": torch.randint(0, 40, (b,), generator=g),
        "category": torch.randint(0, 10, (b,), generator=g),
        "keywords": torch.randint(0, 30, (b, k), generator=g),
    }
    return user, torch.randn(b, 1, generator=g), ad, torch.randn(b, 3, generator=g)


def test_towers_output_unit_vectors():
    user, ad = _specs()
    m = TwoTowerModel(user, ad, ModelConfig(out_dim=16))
    u, a = m(*_batch())
    assert u.shape == (6, 16) and a.shape == (6, 16)
    assert torch.allclose(u.norm(dim=1), torch.ones(6), atol=1e-5)
    assert torch.allclose(a.norm(dim=1), torch.ones(6), atol=1e-5)


def test_ad_id_table_is_shared_between_towers():
    user, ad = _specs()
    m = TwoTowerModel(user, ad, ModelConfig(share_ad_id_embedding=True))
    assert m.shares_ad_id
    assert m.ad_tower.embedder.cat_emb["ad_id"] is m.user_tower.embedder.multi_emb["hist_ad_ids"]
    m2 = TwoTowerModel(user, ad, ModelConfig(share_ad_id_embedding=False))
    assert not m2.shares_ad_id


def test_masked_mean_ignores_pad():
    emb = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
    ids = torch.tensor([[5, 6, PAD]])
    torch.testing.assert_close(masked_mean(emb, ids), torch.tensor([[2.0, 2.0]]))
    torch.testing.assert_close(masked_mean(emb, torch.tensor([[PAD, PAD, PAD]])), torch.zeros(1, 2))


def test_in_batch_softmax_matches_manual_computation():
    g = torch.Generator().manual_seed(1)
    u = F.normalize(torch.randn(4, 8, generator=g), dim=1)
    a = F.normalize(torch.randn(4, 8, generator=g), dim=1)
    ids = torch.tensor([1, 2, 3, 4])
    log_q = torch.log(torch.tensor([0.4, 0.3, 0.2, 0.1]))
    loss, diag = in_batch_softmax_loss(u, a, ids, 0.1, log_q)
    logits = (u @ a.T) / 0.1 - log_q[None, :]
    manual = -(logits.diag() - torch.logsumexp(logits, dim=1)).mean()
    torch.testing.assert_close(loss, manual)
    assert "in_batch_acc" in diag


def test_accidental_hits_are_masked():
    g = torch.Generator().manual_seed(2)
    u = F.normalize(torch.randn(3, 8, generator=g), dim=1)
    a = F.normalize(torch.randn(3, 8, generator=g), dim=1)
    a[2] = a[0]  # same ad embedded twice
    ids = torch.tensor([7, 8, 7])
    loss, _ = in_batch_softmax_loss(u, a, ids, 0.1)
    logits = (u @ a.T) / 0.1
    logits[0, 2] = logits[2, 0] = -math.inf  # duplicate positives removed from negatives
    manual = -(logits.diag() - torch.logsumexp(logits, dim=1)).mean()
    torch.testing.assert_close(loss, manual)


def test_logq_correction_penalises_popular_items_less():
    g = torch.Generator().manual_seed(3)
    u = F.normalize(torch.randn(5, 8, generator=g), dim=1)
    a = F.normalize(torch.randn(5, 8, generator=g), dim=1)
    ids = torch.arange(5)
    no_corr, _ = in_batch_softmax_loss(u, a, ids, 0.1)
    uniform_q = torch.full((5,), math.log(0.2))
    corr_uniform, _ = in_batch_softmax_loss(u, a, ids, 0.1, uniform_q)
    torch.testing.assert_close(
        no_corr, corr_uniform
    )  # uniform q is a constant shift → identical loss
    skewed = torch.log(torch.tensor([0.9, 0.025, 0.025, 0.025, 0.025]))
    corr_skewed, _ = in_batch_softmax_loss(u, a, ids, 0.1, skewed)
    assert not torch.isclose(corr_skewed, no_corr)


def test_extra_negatives_extend_the_softmax():
    g = torch.Generator().manual_seed(4)
    u = F.normalize(torch.randn(4, 8, generator=g), dim=1)
    a = F.normalize(torch.randn(4, 8, generator=g), dim=1)
    extra = F.normalize(torch.randn(6, 8, generator=g), dim=1)
    ids = torch.arange(4)
    extra_ids = torch.tensor([10, 11, 12, 13, 14, 2])  # last one duplicates positive of row 2
    loss, _ = in_batch_softmax_loss(u, a, ids, 0.1, None, extra, extra_ids, None)
    logits = torch.cat([(u @ a.T), (u @ extra.T)], dim=1) / 0.1
    logits[2, 4 + 5] = -math.inf
    manual = -(logits[torch.arange(4), torch.arange(4)] - torch.logsumexp(logits, dim=1)).mean()
    torch.testing.assert_close(loss, manual)


def test_log_q_tables():
    counts = torch.tensor([30.0, 10.0, 0.0])
    lq = item_log_q(counts)
    torch.testing.assert_close(lq[:2].exp(), torch.tensor([0.75, 0.25]))
    assert torch.isinf(lq[2])
    mix = mixture_log_q(counts, batch_size=8, n_uniform=4)
    torch.testing.assert_close(mix.exp().sum(), torch.tensor(1.0))
    assert torch.isfinite(mix).all()


def test_bpr_prefers_positive():
    u = F.normalize(torch.tensor([[1.0, 0.0]]), dim=1)
    pos = F.normalize(torch.tensor([[1.0, 0.1]]), dim=1)
    neg = F.normalize(torch.tensor([[-1.0, 0.0]]), dim=1)
    good, diag = bpr_loss(u, pos, neg, 0.1)
    bad, _ = bpr_loss(u, neg, pos, 0.1)
    assert good < bad and diag["pairwise_acc"] == 1.0


def test_training_step_reduces_loss():
    user, ad = _specs()
    m = TwoTowerModel(user, ad, ModelConfig(out_dim=16, dropout=0.0))
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    uf, un, af, an = _batch(b=32)
    ids = torch.arange(32)
    losses = []
    for _ in range(60):
        u, a = m(uf, un, af, an)
        loss, _ = in_batch_softmax_loss(u, a, ids, 0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.7


def test_learnable_temperature_is_a_parameter():
    user, ad = _specs()
    m = TwoTowerModel(user, ad, ModelConfig(learnable_temperature=True, temperature=0.07))
    names = {n for n, _ in m.named_parameters()}
    assert "log_temperature" in names
    assert abs(m.temperature.detach().item() - 0.07) < 1e-6
    m2 = TwoTowerModel(user, ad, ModelConfig(learnable_temperature=False))
    assert "log_temperature" not in {n for n, _ in m2.named_parameters()}
    assert np.isclose(m2.temperature.detach().item(), 0.05)


def test_id_dropout_with_stats_replaces_both():
    from twotower.train import _ad_feats_with_id_dropout

    ad = {"ad_id": torch.arange(2, 12), "category": torch.ones(10, dtype=torch.long)}
    num = torch.ones(10, 3)
    cold = torch.full((100, 3), -5.0)
    idx = torch.arange(10)
    gen = torch.Generator().manual_seed(0)
    feats, out = _ad_feats_with_id_dropout(ad, num, 1.0, gen, cold, idx)
    assert (feats["ad_id"] == 0).all() and torch.equal(feats["category"], ad["category"])
    assert (out == -5.0).all()
    feats2, out2 = _ad_feats_with_id_dropout(ad, num, 1.0, gen)  # id-only mode keeps stats
    assert (feats2["ad_id"] == 0).all() and torch.equal(out2, num)
    feats3, out3 = _ad_feats_with_id_dropout(ad, num, 0.0, gen, cold, idx)
    assert torch.equal(feats3["ad_id"], ad["ad_id"]) and torch.equal(out3, num)
