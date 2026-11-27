# ADR-0001: Training objective and negative sampling

**Status:** Accepted
**Date:** 2026-11-27
**Deciders:** project owner

## Context

The logs contain only positive events (clicks). A retrieval model must learn to rank
the clicked ad above the ~N−1 ads that were *not* clicked, but those negatives are never
observed. The choice of how to manufacture negatives and which loss to apply to them is
the single most consequential modelling decision in a two-tower system: it determines
convergence speed, popularity bias, and whether the model generalises to rare items.

Forces:
- Corpus is large (10^6+ in production), so anything O(N) per training step is out.
- In-batch items are drawn from the click distribution, which is heavily skewed
  (Zipfian). Popular items therefore appear as negatives far more often than uniform
  sampling would produce.
- The serving-time task is full-corpus top-K, so the training objective should
  approximate a softmax over the full corpus as closely as possible.

## Decision

Use **in-batch sampled softmax with logQ correction** as the default objective, with
**mixed negative sampling (MNS)** as an ablated extension. Keep BPR as a baseline
implementation for comparison only.

## Options considered

### Option A: In-batch softmax, no correction

| Dimension | Assessment |
|-----------|------------|
| Complexity | Low — one matmul per batch |
| Cost | Free negatives; no extra ad-tower forward |
| Bias | High — popular items are over-penalised as negatives, so the model under-recommends them *and* under-learns rare items |
| Team familiarity | High |

**Pros:** simplest, fastest, strong baseline.
**Cons:** systematic popularity miscalibration; results depend on batch size in a way that is hard to reason about.

### Option B: In-batch softmax with logQ correction (Yi et al., RecSys 2019)

| Dimension | Assessment |
|-----------|------------|
| Complexity | Low — subtract `log q(item)` from each logit |
| Cost | Needs an item-frequency estimate (exact counts here; streaming sketch in production) |
| Bias | Corrected in expectation: recovers the full-softmax gradient |
| Team familiarity | Medium — well known in industry (YouTube, Google Play) |

**Pros:** principled, cheap, directly addresses the dominant bias.
**Cons:** frequency estimate becomes a dependency; correction is only as good as the estimate; still no uniform coverage of the long tail.

### Option C: Mixed negative sampling — in-batch + uniform random items (Yang et al., WWW 2020)

| Dimension | Assessment |
|-----------|------------|
| Complexity | Medium — an extra ad-tower forward on M random ads per step; corrected with the mixture sampling probability |
| Cost | +M/B relative compute |
| Bias | Lower — long-tail items appear as negatives, so the model learns to push them down too |
| Team familiarity | Medium |

**Pros:** complements logQ; known to help cold/rare items.
**Cons:** more compute; another hyper-parameter (M).

### Option D: BPR pairwise (one sampled negative per positive)

| Dimension | Assessment |
|-----------|------------|
| Complexity | Low |
| Cost | One extra ad-tower forward per positive |
| Bias | Uniform negatives → no popularity bias, but each step carries one bit of ranking information |
| Team familiarity | High (classic MF) |

**Pros:** simple, unbiased sampling.
**Cons:** far lower sample efficiency than softmax over B−1 negatives; slow convergence on large corpora.

### Option E: Full softmax over the corpus

Rejected without ablation: O(N) ad-tower forwards per step is infeasible at production
scale, and at demo scale it would make results non-transferable.

## Trade-off analysis

The core tension is *sample efficiency* (softmax over many negatives) versus *sampling
bias* (those negatives come from the skewed click distribution). Option B resolves most
of the bias at zero extra compute, which is why it is the default. Option C spends extra
compute to cover the long tail; it is kept behind a flag and judged by the ablation.
BPR is retained only as a sanity baseline so the report can show *why* softmax is used.

## Consequences

- Training requires an item-frequency table built from the training split. In production this becomes a streaming estimator keyed by hashed id.
- Accidental positives (the same ad appearing twice in a batch) must be masked out of the negative set; the loss implementation does this explicitly.
- Temperature `τ` interacts with the correction: logQ shifts logits by up to ~log(N), so `τ` is tuned *with* correction on, not separately.

## Action items

1. [x] Implement `in_batch_softmax_loss(u, a, ad_ids, temperature, log_q, extra_neg=None)`
2. [x] Implement `bpr_loss` baseline
3. [x] Ablate: none / logQ / logQ+MNS / BPR on identical data and report full-corpus HitRate@50 and coverage (see `docs/experiments.md`)
