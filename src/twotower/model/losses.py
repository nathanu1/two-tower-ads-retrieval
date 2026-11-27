"""Training objectives for two-tower retrieval (ADR-0001).

All losses take **unit-norm** embeddings and a temperature. ``ad_idx`` holds raw ad ids
so that accidental positives (the same ad appearing twice in a batch) are removed from the
negative set rather than being penalised.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def item_log_q(train_counts: torch.Tensor) -> torch.Tensor:
    """log sampling probability of each item under in-batch sampling: log(count / total).

    Items with zero training count get -inf; they never appear as in-batch items, and the
    mixed-negative path uses :func:`mixture_log_q` which handles them.
    """
    total = train_counts.sum()
    return torch.where(
        train_counts > 0, torch.log(train_counts / total), torch.full_like(train_counts, -math.inf)
    )


def mixture_log_q(train_counts: torch.Tensor, batch_size: int, n_uniform: int) -> torch.Tensor:
    """log sampling probability under mixed negative sampling (Yang et al., 2020).

    Expected count of item j among B in-batch + M uniform negatives is
    ``B * q(j) + M / N``; normalising by (B + M) gives the mixture probability.
    """
    n_items = train_counts.shape[0]
    q = train_counts / train_counts.sum().clamp(min=1.0)
    mix = (batch_size * q + n_uniform / n_items) / (batch_size + n_uniform)
    return torch.log(mix)


def in_batch_softmax_loss(
    u: torch.Tensor,
    a: torch.Tensor,
    ad_idx: torch.Tensor,
    temperature: torch.Tensor | float,
    log_q: torch.Tensor | None = None,
    extra_a: torch.Tensor | None = None,
    extra_idx: torch.Tensor | None = None,
    extra_log_q: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sampled softmax over in-batch negatives (+ optional extra uniform negatives).

    Args:
        u, a: (B, D) user / positive-ad embeddings.
        ad_idx: (B,) raw ad ids of the positives.
        temperature: softmax temperature.
        log_q: (B,) log sampling prob of each in-batch item; ``None`` disables correction.
        extra_a: (M, D) embeddings of extra negatives; extra_idx: (M,) their raw ids;
        extra_log_q: (M,) their log sampling prob.
    Returns:
        (loss, diagnostics) where diagnostics has in-batch top-1 accuracy.
    """
    b = u.shape[0]
    logits = (u @ a.T) / temperature  # (B, B)
    if log_q is not None:
        logits = logits - log_q[None, :]
    same = ad_idx[:, None] == ad_idx[None, :]
    eye = torch.eye(b, dtype=torch.bool, device=u.device)
    logits = logits.masked_fill(same & ~eye, float("-inf"))

    if extra_a is not None:
        extra = (u @ extra_a.T) / temperature  # (B, M)
        if extra_log_q is not None:
            extra = extra - extra_log_q[None, :]
        if extra_idx is not None:
            extra = extra.masked_fill(ad_idx[:, None] == extra_idx[None, :], float("-inf"))
        logits = torch.cat([logits, extra], dim=1)

    target = torch.arange(b, device=u.device)
    loss = F.cross_entropy(logits, target)
    with torch.no_grad():
        acc = (logits.argmax(1) == target).float().mean().item()
    return loss, {"in_batch_acc": acc}


def bpr_loss(
    u: torch.Tensor,
    a_pos: torch.Tensor,
    a_neg: torch.Tensor,
    temperature: torch.Tensor | float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Bayesian personalised ranking with one sampled negative per positive."""
    s_pos = (u * a_pos).sum(-1) / temperature
    s_neg = (u * a_neg).sum(-1) / temperature
    loss = F.softplus(-(s_pos - s_neg)).mean()
    with torch.no_grad():
        acc = (s_pos > s_neg).float().mean().item()
    return loss, {"pairwise_acc": acc}
