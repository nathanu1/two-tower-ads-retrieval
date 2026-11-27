# System Design: Two-Tower Ad Retrieval

> Status: living document. Decisions with real trade-offs are captured as ADRs in `docs/adr/`
> (0001 objective, 0002 id encoding, 0003 ANN index, 0004 evaluation, 0005 day-stratified batches).
> Experimental evidence behind the design is in `docs/experiments.md`.

## 1. Problem statement

Given a user and the request context (device, time, location), return the top-K ads
from a corpus of N candidates that the user is most likely to click. This is the
**retrieval** (candidate generation) stage of an ad-serving funnel. A heavier ranking
model and the auction consume its output; both are out of scope here.

Training signal: historical user–ad interaction logs. Only **positive events** (clicks)
are used as supervision. Negatives are not logged explicitly; they are sampled.

### Functional requirements

| # | Requirement |
|---|-------------|
| F1 | Score any (user, context) against the full ad corpus and return top-K ad ids with scores |
| F2 | Consume user features (id, demographics, behavioural history, context) and ad features (id hierarchy, content, performance signals) |
| F3 | Train from click logs only, with no explicit negatives |
| F4 | Handle ads never seen in training (cold-start) without a code change |
| F5 | Refresh ad embeddings independently of user-side serving |

### Non-functional requirements (production target, not demo scale)

| Dimension | Target | Why it shapes the design |
|-----------|--------|--------------------------|
| Corpus size | 10^6 – 10^7 active ads | Rules out scoring every candidate with a cross model; forces a factorised score and an ANN index |
| Retrieval latency | p99 < 20 ms end-to-end | User tower forward + ANN lookup must both be a few ms |
| QPS | 10^4 – 10^5 | Ad tower must run **offline**; only the user tower runs per request |
| Freshness | New ads retrievable within ~1 h | Ad embeddings are a batch/stream job that rebuilds the index, not a retrain |
| Training data | 10^8 – 10^9 clicks/day | In-batch negatives (no separate negative pass); streaming frequency estimation for logQ |

### Constraints for this repository

Single machine, CPU only, no proprietary data. So the project uses a **synthetic log
generator with a known ground-truth click model**. That is a deliberate choice, not a
shortcut: it lets the evaluation report an *oracle* upper bound and a *cold-start* slice
that real logs rarely let you isolate (see ADR-0004).

## 2. High-level design

```
 OFFLINE                                                     ONLINE (per request)
 ──────────────────────────────────────────────────────      ────────────────────────────────
                                                             request: user_id, demographics,
  click logs ──► temporal split ──► feature pipeline            device, hour, region
  (positives)    train/val/test     (vocabs, buckets,                     │
                                     history windows)                    ▼
                         │                                   ┌────────────────────┐
                         ▼                                   │ feature lookup     │
              ┌─────────────────────┐                        │  (history store,   │
              │  TRAINING           │                        │   user profile)    │
              │  user tower  ad tower                        └─────────┬──────────┘
              │      │          │    │                                 ▼
              │      └── dot ───┘    │                       ┌────────────────────┐
              │  in-batch softmax    │                       │ USER TOWER (torch) │  ~1 ms
              │  + logQ correction   │                       │  → 64-d unit vec   │
              └──────────┬──────────┘                        └─────────┬──────────┘
                         │ checkpoint + vocabs                          │
                         ▼                                              ▼
              ┌─────────────────────┐   ad embeddings      ┌────────────────────┐
              │ AD EMBEDDING JOB    │ ───────────────────►  │ ANN INDEX (FAISS)  │  ~1 ms
              │ ad tower over corpus│   rebuilt hourly      │  inner product     │
              └─────────────────────┘                       └─────────┬──────────┘
                                                                      ▼
                                                             top-K ad ids + scores
                                                                      │
                                                                      ▼
                                                             ranker / auction (out of scope)
```

**Why two towers.** The score is `s(u, a) = <f(u, ctx), g(a)>`. Because `g(a)` does not
depend on the user, all N ad embeddings are computed once offline and indexed. At
request time only `f` runs, and the top-K search is a maximum-inner-product search over
the index. A cross-feature model (`h(u, a)`) would be more expressive but costs O(N)
forward passes per request, which is infeasible at 10^6 candidates and 20 ms.

**What a two tower cannot do.** It cannot model user×ad feature crosses (e.g. "this user
clicks *this advertiser* only on mobile"). That is accepted: retrieval optimises recall
of a few hundred candidates; the downstream ranker models the crosses.

## 3. Components

### 3.1 Data layer (`twotower.data`)

| Module | Responsibility |
|--------|----------------|
| `synthetic.py` | Generates users, ads, and a 14-day impression→click log (20M impressions, ~3% CTR) from a known latent click model. The logging policy is an auction: 20 candidates drawn from a log-normal exposure prior (bid × quality × popularity), winner by noisy relevance × bid. Emits the latent parameters so the evaluator can compute both oracles. |
| `split.py` | **Temporal** split: train on days `[0, T_val)`, validate on day `T_val`, test on `[T_val+1, end]`. Random splits leak future behaviour into training and overstate every metric. |
| `features.py` | Vocab building (train-only) with explicit `UNK=0` / `PAD=1`; bucketisation of numerics; leak-free history windows (last H clicked ads strictly before each event). |
| `dataset.py` | Tensorises a split into padded batches. |

### 3.2 Feature schema

**User tower input**

| Group | Feature | Encoding |
|-------|---------|----------|
| identity | `user_id` | vocab embedding, UNK for unseen |
| demographics | `age_bucket`, `gender` | embedding |
| context | `region`, `device`, `hour_of_day`, `day_of_week` | embedding (hour is cyclic; bucketed to 24) |
| behaviour | last-H clicked `ad_id`s | shared ad-id table, masked mean pool |
| behaviour | last-H clicked `category`s | embedding, masked mean pool |
| behaviour | `user_click_count_log` (train window) | numeric, standardised |

**Ad tower input**

| Group | Feature | Encoding |
|-------|---------|----------|
| hierarchy | `ad_id`, `campaign_id`, `advertiser_id` | vocab embeddings; ad_id shared with user history |
| content | `category`, `creative_format` | embedding |
| content | `keywords` (multi-hot, ≤ 8) | embedding, masked mean pool |
| performance | `hist_ctr`, `log_bid`, `age_days` | numeric, standardised |

All numeric features are computed from the **training window only** and frozen, so test
events never see statistics computed on test clicks.

### 3.3 Model (`twotower.model.towers`)

```
Tower(x) = L2normalize( MLP( concat( Emb_1(x_1), …, Pool(Emb_k(x_k)), Norm(x_num) ) ) )
MLP: 256 → 128 → 64, ReLU, dropout 0.1
score(u, a) = <Tower_u(u), Tower_a(a)> / τ,     τ = 0.05 (ablated; see experiments)
```

L2 normalisation bounds the logits and makes the temperature the single knob
controlling softmax sharpness; without it the towers learn to inflate norms of popular
items. The ad-id embedding table is **shared** between the ad tower and the user
history pooler so that the history signal lives in the same space as the candidates.

### 3.4 Training objective (`twotower.model.losses`) — see ADR-0001

In-batch sampled softmax. For a batch of B positive pairs, every other ad in the batch
is a negative for a given user. Because in-batch items are drawn from the click
distribution, popular ads are over-sampled as negatives and the model learns to
suppress them. The **logQ correction** subtracts `log q(a_j)` (the item's sampling
probability) from each logit, recovering an unbiased estimate of the full softmax.

Options implemented and ablated: no correction, logQ, logQ + mixed uniform negatives
(MNS), BPR pairwise.

### 3.5 Evaluation (`twotower.evaluate`) — see ADR-0004

Every test click is a query `(user, context) → clicked ad`. Candidates are **the full
corpus** active on the test day (no sampled-negative metrics, which are known to be
inconsistent with full ranking). Reported: HitRate@{10,50,100}, NDCG@10, MRR@100,
catalog coverage@50, popularity-bias index, an exposure-free `exp_ctr@10` (true click
probability of the top-10 under the generator), and a bootstrap CI on hit@50; plus
slices: cold-start / warm / established ads, new / light / medium / heavy users, head vs
tail positives. Baselines: random, popularity, ID-only MF (the v0 two tower), a relevance
oracle and a logged-positive oracle (the true ceiling of the logged metric).

### 3.6 Index and serving (`twotower.index`, `twotower.retriever`) — see ADR-0003

Ad embeddings → FAISS. `IndexFlatIP` is the exact reference; `IndexHNSWFlat` is the
production-shaped option. The harness measures ANN recall against exact search and
per-query latency. `Retriever` bundles the model, vocabs, and index into a single
`retrieve(user_features, k)` call; `scripts/serve.py` wraps it in FastAPI.

## 4. Data flow in detail

```
users.parquet  ads.parquet  clicks.parquet (user_id, ad_id, ts, device, region, hour, dow, day)
      │              │               │
      └──────────────┴───────────────┘
                     │  temporal split
          ┌──────────┼──────────┐
        train       val        test
          │          │           │
   build vocabs ─────┼───────────┤   (train only; UNK for anything else)
   build stats  ─────┼───────────┤   (hist_ctr, click counts: train only)
   history windows ──┴───────────┘   (strictly earlier events; test uses full train history)
          │
   batches of (user_feats, ad_feats, ad_id) ──► model ──► loss
```

## 5. Scale and reliability (what changes beyond the demo)

| Concern | Demo | Production |
|---------|------|------------|
| Id encoding | vocab + UNK (clean cold-start measurement) | feature hashing, 2^20–2^24 buckets, multiple hashes (ADR-0002) |
| logQ estimate | exact train frequencies | streaming frequency estimation keyed by hash (Yi et al. 2019) |
| Ad embeddings | one forward pass, in memory | hourly Spark/Beam job → versioned index artifact; blue/green index swap |
| Index | FAISS HNSW in-process | sharded IVF-PQ or ScaNN behind a gRPC service; replicated per region |
| User features | computed from parquet | online feature store with point-in-time correctness guarantees |
| Monitoring | eval JSON per run | embedding drift (cosine to previous version), index recall vs exact on a canary set, online CTR by cohort |
| Retraining | manual | daily full + hourly ad-embedding refresh; champion/challenger on held-out day |

**Failure modes and mitigations**

- *Index stale after ad launch* → ad tower refresh is decoupled from retraining; cold ads get content-only embeddings immediately.
- *Popularity collapse* (model recommends the same 100 ads to everyone) → logQ correction, coverage metric gates the deploy.
- *Train/serve skew in history features* → one code path (`features.add_history_columns`) used for both; test asserts parity.
- *Event-day shortcut through point-in-time features* (the positive is the only in-batch candidate whose snapshot matches the user's) → day-stratified batches (ADR-0005); the mixed-day ablation documents the collapse.
- *Embedding version mismatch* (user tower v2, index v1) → index artifact carries the model hash; retriever refuses to load mismatched pairs.

## 6. Trade-offs made explicit

| Decision | Chosen | Alternative | Why |
|----------|--------|-------------|-----|
| Objective | in-batch softmax + logQ | BPR, full softmax | full softmax is O(N) per step; BPR converges slower and ignores the popularity bias of in-batch sampling |
| Score | dot product on unit vectors with temperature | raw dot, cosine without τ, MLP head | MLP head breaks ANN; unit-norm + τ is stable and index-friendly |
| Ids | vocab + UNK, dropout masks id **and** stats | hashing | hashing makes cold-start untestable (collisions); id-only dropout leaves cold-start at zero (ADR-0002 amendment) |
| History pooling | masked mean | attention / GRU | history itself adds ~0 on this data (v3 = v2 within CI); sequence modelling is a flagged extension once history carries signal |
| Evaluation | full-corpus ranking, temporal split | sampled negatives, random split | both alternatives inflate metrics and reorder model comparisons |
| Index | FAISS HNSW | IVF-PQ, ScaNN | HNSW has the best recall/latency at 10^5–10^6; PQ needed only when memory-bound |

## 7. What to revisit as the system grows

1. **Hard negatives.** Once a ranker exists, its low-scored impressions are better negatives than uniform samples. Requires logging impressions.
2. **Multi-task towers.** Clicks and conversions share towers with task-specific heads; conversion-weighted retrieval changes the loss weights.
3. **Sequence model for history.** Mean pooling ignores order; a small transformer over the last 50 events is the standard next step.
4. **Position bias.** Real logs have position effects; an inverse-propensity weight on the positives corrects it. The synthetic generator exposes a `position` field for this reason.
5. **Hashing + collision-aware embeddings** once the ad corpus exceeds a few million.
