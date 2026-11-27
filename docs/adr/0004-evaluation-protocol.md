# ADR-0004: Evaluation protocol

**Status:** Accepted (amended 2026-11-27 after the first results — see §"Amendment")
**Date:** 2026-11-27
**Deciders:** project owner

## Context

Offline metrics for retrieval are easy to inflate: random train/test splits leak future
behaviour, sampled-negative metrics reorder model comparisons (Krichene & Rendle, KDD
2020), and reporting only an aggregate hides collapse on cold items or light users. The
project's purpose is to *evaluate and improve* a design, so the protocol has to be hard
to fool.

## Decision

1. **Temporal split**: train on days `[0, 11)`, validate on day 11, test on days 12–13.
2. **Full-corpus ranking**: every test click is a query; candidates are all ads active on that day. No negative sampling in metrics.
3. **Metrics**: HitRate@{10,50,100} (= Recall@K for a single positive), NDCG@10, MRR@100, catalog coverage@50, popularity-bias index (mean log-popularity of recommended vs clicked items).
4. **Slices**: cold-start ads (first click on/after test start), heavy vs light users (train click count tercile), hour-of-day buckets.
5. **Baselines**: random, popularity, ID-only two tower (v0), and two **oracles** (see Amendment): one ranking by true relevance, one ranking by the probability of being *logged as a positive*.
8. **Exposure-free metric**: `exp_ctr@10`, the mean true click probability of the top-10 under the generator's click model. Only possible with synthetic data; it answers "what CTR would we get if we served this list?" independently of what the logging policy chose to show.
9. **Uncertainty**: 95% bootstrap CI on the headline hit@50 (per-query resampling).
10. **New-item share@50** (added after the ablations): the fraction of recommended slots
    taken by items with no training clicks. Two ablations passed validation and collapsed
    on test because freshly launched ads flooded their top-K; the validation day had too
    few launches to show it. See `docs/experiments.md` §Ablations.
6. **ANN parity**: report approximate-index recall against exact search.
7. **Model selection** on validation HitRate@50 only; test is read once per experiment.

## Options considered

| Option | Why not |
|--------|---------|
| Random 80/20 split | Leaks the user's future into training; history features become trivially predictive |
| Leave-one-out per user | Ignores time; inflates history-based models |
| Sampled negatives (1 positive + 99 random) | Known to be inconsistent with full ranking; cheaper but misleading |
| AUC / log-loss | Pointwise metrics for a ranking task; do not reflect top-K retrieval quality |

## Trade-off analysis

Full-corpus ranking is O(Q·N) but with N=5k and Q≈100k it is a few seconds on CPU. In
production you would subsample queries, not candidates. The oracle is only possible
because the data is synthetic; it turns "HitRate@50 = 0.31" into "0.31 of an achievable
0.58", which is what makes the number interpretable.

## Consequences

- Experiments are comparable only if they share the same generated dataset (`seed` is in every result JSON).
- Reported gains must move the *test* metric; validation is used for early stopping only.
- Slices are first-class outputs so a regression on cold ads cannot hide behind a better aggregate.

## Amendment: two oracles, and why the metric is policy-bounded

The first smoke run exposed a flaw in the original protocol. The "oracle" that ranked ads
by true click probability scored **below the popularity baseline** on hit@K. That is not a
bug: the test positives are clicks on ads the *logging policy chose to show*, and that
policy is exposure-biased (bid × quality × a heavy-tailed popularity prior, then a noisy
relevance-aware auction). A perfectly relevant ad that the policy never showed cannot be
a logged positive. So hit@K on logged positives is bounded by the policy, and the proper
ceiling is an oracle that ranks by P(shown) × P(click | shown) — the **logged-positive
oracle**. Both are reported:

| oracle | ranks by | answers |
|---|---|---|
| `oracle_relevance` | true P(click \| shown) | how good could a list be *for the user* |
| `oracle_logged` | ≈ P(shown by policy) × P(click \| shown) | the ceiling of hit@K on logged positives |

Two consequences for the design:

1. **Report both the policy-conditional metric and an exposure-free one.** A model that
   wins hit@K by imitating the logging policy may be *worse* for users. `exp_ctr@10`
   catches that.
2. **The generator's exposure skew is a modelling choice with teeth.** A Pareto(1.2)
   prior made logged positives almost pure popularity (relevance oracle hit@50 = 0.13
   vs popularity 0.34). It was moderated to a log-normal prior (σ = 1.2, top-10% of ads
   ≈ 63% of impressions) and a more relevance-aware auction, which leaves genuine
   headroom between popularity and the logged-positive ceiling. The parameters are in
   `SyntheticConfig` and are part of every result's provenance.

This is the same gap real systems face between offline replay metrics and online A/B
results; the synthetic setup just makes it measurable.

## Action items

1. [x] `split.temporal_split`
2. [x] `metrics.full_corpus_metrics` with coverage and popularity bias
3. [x] `evaluate.py` emitting one JSON per run with slices, both oracles, `exp_ctr@10`, bootstrap CI and ANN parity
4. [x] `scripts/run_ablations.py` → `docs/experiments.md`
