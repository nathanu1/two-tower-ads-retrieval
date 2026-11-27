# Two-Tower Ad Retrieval

_Prototype Learning Practice_ — a personal project built to show, end to end, how a production-style retrieval model is designed, evaluated and improved.

A complete, evaluated two-tower retrieval system for ad recommendation: a **user tower**
(id, demographics, context, click history) and an **ad tower** (id hierarchy, content,
performance signals) trained on click logs with in-batch sampled softmax and logQ
correction, served through a FAISS index, and measured with an evaluation harness that is
deliberately hard to fool.

The point of the project is not just that the model works, but **showing how you would
know**: temporal splits, full-corpus ranking, two oracles that bound the metric, an
exposure-free relevance metric, cold-start and user-activity slices, bootstrap confidence
intervals, and an ablation ladder where every step changes exactly one thing. Two of the
most useful results came from the evaluation catching problems: a relevance oracle that
scored below popularity (the metric is bounded by the logging policy) and a day-leak
shortcut that collapsed every content model below random until batches were stratified
by day.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ladder_hit50_dark.png">
  <img alt="Model ladder: test hit@50 for v0 (ids only) through v5 (cold-start simulation), with popularity and logged-positive-oracle reference lines" src="assets/ladder_hit50.png" width="820">
</picture>

**Headline.** On full-corpus ranking over ~4,700 live ads, the logQ-corrected two-tower
(v2) reaches **hit@50 = 0.361** (95% CI 0.358–0.364) against 0.277 for the popularity
baseline and a logged-positive ceiling of 0.429, with 12× popularity's catalog
coverage and 1.8× its exposure-free expected CTR. The two uncorrected models sit *below*
popularity: in-batch softmax without the correction ranks by pointwise mutual information
and suppresses popular ads. Click history, mixed negatives and id-dropout add nothing on
this metric (v3 and v4 are inside v2's interval). Masking an ad's performance statistics
during id-dropout (v5) is the only change that moves **cold-start** ads off zero
(0.000 → 0.057), for 0.8 points of aggregate recall. On ads that existed before
training the model is within 2.4 points of the ceiling (0.405 vs 0.429); the remaining
headroom is almost entirely new ads and tail items.

## Why a two-tower model

Ad serving has to pick a few hundred candidates out of millions in under ~20 ms. A model
that looks at the user and the ad *together* (a cross model) would need one forward pass
per candidate. A two-tower model factorises the score:

```
score(user, ad) = ⟨ f(user, context) , g(ad) ⟩
```

`g(ad)` does not depend on the user, so every ad embedding is computed **offline** and
indexed. At request time only `f` runs, and top-K is a maximum-inner-product search over
the index. That is the entire reason this architecture exists; everything else in the
repo is about making `f` and `g` good and proving it.

```
 OFFLINE                                               ONLINE (per request)
 click logs ─► temporal split ─► features ─► train      request (user, device, hour, …)
                                              │                      │
                                   checkpoint + vocabs          user tower  ~1 ms
                                              │                      │
                               ad tower over catalog ─► FAISS ◄── top-K search  ~1 ms
                                              (rebuilt hourly)       │
                                                              candidates → ranker/auction
```

Full design, trade-offs and what changes at production scale: [`docs/architecture.md`](docs/architecture.md).
Decision records: [`docs/adr/`](docs/adr/) (objective, id encoding, ANN index, evaluation protocol, day-stratified batches).

## What is in the box

| Area | Where | Notes |
|---|---|---|
| Synthetic click logs with ground truth | `src/twotower/data/synthetic.py` | 20k users, 5k ads, 14 days, 20M impressions → ~625k clicks under an exposure-biased auction policy; the latent click model is saved so the evaluator can compute oracles |
| Leak-free feature pipeline | `src/twotower/data/features.py` | train-only vocabs with `UNK`/`PAD`, point-in-time stat tables that *refuse* to read past the fitted horizon, history windows strictly before each event |
| Towers | `src/twotower/model/towers.py` | embeddings + masked mean pooling + MLP → unit vectors; shared ad-id table between the ad tower and the user's history |
| Losses | `src/twotower/model/losses.py` | in-batch sampled softmax, logQ correction, mixed uniform negatives (MNS), accidental-hit masking, BPR baseline |
| Metrics | `src/twotower/model/metrics.py` | exact-rank full-corpus hit@K / NDCG / MRR, coverage, popularity bias, per-day candidate sets, slices |
| Training / evaluation | `src/twotower/train.py`, `evaluate.py` | day-stratified batches, early stopping on validation hit@50; report with baselines, two oracles, `exp_ctr@10`, bootstrap CI, slices, ANN parity |
| Serving | `src/twotower/index.py`, `retriever.py`, `scripts/serve.py` | FAISS flat / HNSW, `Retriever.retrieve(user, context, k)`, FastAPI wrapper |
| Experiments | `scripts/run_ablations.py`, `src/twotower/report.py` | the v0→v5 ladder + ablations → [`docs/experiments.md`](docs/experiments.md) and the charts in `assets/` |
| Tests + CI | `tests/`, `.github/workflows/ci.yml` | 45 tests: leakage guards, loss vs. manual math, metrics vs. argsort, FAISS parity, end-to-end train/eval/retrieve |

### Features

**User tower** — `user_id`, `age_bucket`, `gender`, `region`, `device`, `hour`, `day_of_week`,
last-20 clicked `ad_id`s and their `category`s (masked mean pooled), log click count as of
the event day.

**Ad tower** — `ad_id`, `campaign_id`, `advertiser_id`, `category`, `creative_format`,
up to 8 `keywords` (pooled), smoothed historical CTR, log impressions, log bid — all
"as of" the event day for training and as of the deployment day for serving.

## How it is evaluated (the part that matters)

| Choice | Why |
|---|---|
| **Temporal split**: train days 0–10, validate day 11, test days 12–13 | random splits leak the user's future into training and make history features trivially predictive |
| **Full-corpus ranking** per test click, candidates = ads live that day | sampled-negative metrics (1 positive + 99 random) are known to reorder model comparisons |
| **Two oracles** | the logging policy only shows some ads, so a *relevance* oracle scores below popularity on logged positives; the *logged-positive* oracle (P(shown)·P(click)) is the true ceiling of the metric |
| **`exp_ctr@10`**: true click probability of the top-10 under the generator | exposure-free: catches a model that "wins" by imitating the logging policy |
| **Slices**: cold-start / warm / established ads; new / light / medium / heavy users; head / tail positives | an aggregate can hide collapse on exactly the items a retrieval model exists to find |
| **Bootstrap 95% CI** on hit@50 | so a 0.3-point gain is not mistaken for a result |
| **Coverage@50 and popularity lift** | a model can raise hit@K by recommending the same 100 ads to everyone |
| **Day-stratified batches** | point-in-time features leak the event day into in-batch negatives otherwise ([ADR-0005](docs/adr/0005-day-stratified-batches.md)) |
| **New-item share@50** | a model that over-scores items without history passes a validation day with few launches and floods its top-K when a launch wave arrives; BPR put cold ads in 54% of its slots |
| **ANN parity**: HNSW recall vs exact, single-query latency | approximation cost is a number, not an assumption |

See [ADR-0004](docs/adr/0004-evaluation-protocol.md), including the amendment written
after the first results exposed the oracle problem.

## Results

Test days 12–13, 87,225 test clicks, each ranked against all ads live that day. Full
narrative, slices, ablations, confidence intervals and ANN parity: [`docs/experiments.md`](docs/experiments.md).

| run | what changed | hit@50 | coverage@50 | pop. lift | exp. CTR@10 | cold-start hit@50 |
|---|---|---|---|---|---|---|
| **v0_mf_ids_only** | user_id × ad_id only (matrix factorisation), in-batch softmax, no correction | 0.076 | 0.944 | 0.60 | 0.055 | 0.000 |
| **v1_content** | + demographics, context, ad hierarchy, content and performance features | 0.087 | 0.640 | 0.63 | 0.083 | 0.050 |
| **v2_logq** | + logQ sampling-bias correction | 0.361 | 0.121 | 1.28 | 0.090 | 0.003 |
| **v3_history** | + user click history (last 20 ad ids + categories, shared ad-id table) | 0.361 | 0.127 | 1.28 | 0.092 | 0.001 |
| **v4_full** | + ad-id dropout 0.1 and 512 mixed uniform negatives | 0.361 | 0.110 | 1.28 | 0.090 | 0.000 |
| **v5_cold_sim** | + id-dropout also masks the ad's performance stats (dropped rows look like brand-new ads) | 0.353 | 0.121 | 1.23 | 0.088 | 0.057 |
| _popularity_ | most-clicked ads in training | 0.277 | 0.010 | 1.39 | 0.051 | 0.000 |
| _oracle_logged_ | ceiling: true P(shown)·P(click) | 0.429 | 0.315 | 1.12 | 0.110 | 0.391 |
| _oracle_relevance_ | true P(click given shown), ignores exposure | 0.167 | 0.710 | 0.74 | 0.213 | 0.154 |

**What each step taught.** Uncorrected softmax (v0, v1) learns an anti-popularity ranking;
v1 still doubles exposure-free CTR and is the first to find cold ads, because PMI does
not punish ads without history. The logQ correction (v2) is the single large lever and
also the step that buries cold ads. History (v3) and mixed negatives + id-dropout (v4)
are null results on this metric. Masking the ad's statistics together with its id (v5)
is what makes a dropped positive look like a genuinely new ad, and it is the only step
that moves cold-start recall — a trade of 0.8 aggregate points for 5.7 points on new inventory.

**What the first full run taught.** With ordinary shuffled batches, every content-feature
model collapsed *below random* while its training loss improved. Point-in-time statistics
(click counts, cumulative impressions) encode the event day on both towers, so inside a
mixed-day batch the positive was the only candidate whose snapshot matched the user's.
Day-stratified batches removed the shortcut; the diagnosis and measurements are in
[ADR-0005](docs/adr/0005-day-stratified-batches.md), and the collapsed runs are archived
under `results/_archive_mixed_day_batches/` as evidence.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/popularity_lift_dark.png">
  <img alt="Popularity lift per ladder step: uncorrected models recommend rarer ads than users click; logQ restores the balance" src="assets/popularity_lift.png" width="820">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/slices_hit50_dark.png">
  <img alt="hit@50 by slice for the latest ladder step, the ids-only model and popularity" src="assets/slices_hit50.png" width="820">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy_vs_coverage_dark.png">
  <img alt="Accuracy vs catalog coverage for every run and reference" src="assets/accuracy_vs_coverage.png" width="760">
</picture>

**Ablations around the full model.** Removing the logQ correction costs 16 points
(0.361 → 0.200) even with every other feature in place, although that model has the best
exposure-free CTR and real cold-start recall, which makes exploitation versus exploration
an explicit choice. Mixed negatives, temperature (0.05, 0.10, learned 0.055) change
nothing; the shared ad-id table and id-dropout each add about half a point. BPR and
mixed-day batches pass validation (0.33–0.35) and collapse on test (0.06, 0.05) because
cold ads flood their top-50 (54% and 33% of slots), which is why `new_item_share@50` is
now a standard metric. Full tables: [`docs/experiments.md`](docs/experiments.md).

## Quickstart

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

```bash
python scripts/generate_data.py --out data            # ~80 s, 20M impressions
```

```bash
python scripts/train.py --config configs/serving.yaml # recommended model (v5), then test evaluation
```

```bash
python scripts/run_ablations.py                       # the whole ladder + ablations + report
```

```bash
pytest -q
```

Serve the trained model (optional extra):

```bash
pip install -e ".[serve]"
```

```bash
python scripts/serve.py --run results/v5_cold_sim
```

```bash
curl "http://localhost:8000/retrieve?user_id=42&hour=20&dow=5&device=1&k=10"
```

Or from Python:

```python
from twotower.retriever import Retriever
r = Retriever.from_run("results/v5_cold_sim")
r.retrieve(user_id=42, hour=20, dow=5, device=1, k=10)
# [{'ad_id': 1187, 'score': 0.71}, ...]
```

Any config key can be overridden from the command line, e.g.
`--set train.logq_correction=false model.temperature=0.1`.

## Repository layout

```
configs/            base.yaml (ladder base = v4) · serving.yaml (recommended = v5); ablations are overrides in scripts/run_ablations.py
docs/architecture.md, docs/adr/, docs/experiments.md
src/twotower/
  data/             synthetic.py · split.py · features.py · dataset.py
  model/            towers.py · losses.py · metrics.py
  train.py · evaluate.py · index.py · retriever.py · baselines.py · report.py · config.py
scripts/            generate_data.py · train.py · evaluate.py · run_ablations.py · serve.py
tests/              45 tests, ~40 s on CPU
assets/             charts (light + dark)
results/<run>/      config.yaml · train.json · eval.json (checkpoints are git-ignored)
```

## What would change in production

Covered in detail in [`docs/architecture.md`](docs/architecture.md) §5; the short version:
vocab tables become feature hashing (ADR-0002), exact logQ counts become a streaming
frequency estimator, the ad-embedding job runs hourly into a versioned index with
blue/green swap, user features move to a point-in-time-correct feature store, and the
retriever becomes a service with embedding-drift and index-recall monitors.

## Roadmap

- Hard negatives from the logged non-clicked impressions (already generated, with a `position` field for propensity weighting)
- Does history substitute for `user_id` on new users? (ablation: drop the id, keep history)
- Multi-task towers (click + conversion heads)
- A small transformer over the click sequence instead of mean pooling
- ANN recall/latency curves at 10⁶ items, where the index choice actually matters

## References

- Yi et al., *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*, RecSys 2019 — logQ correction
- Yang et al., *Mixed Negative Sampling for Learning Two-tower Neural Networks in Recommendations*, WWW 2020
- Krichene & Rendle, *On Sampled Metrics for Item Recommendation*, KDD 2020
- Covington, Adams & Sargin, *Deep Neural Networks for YouTube Recommendations*, RecSys 2016
- Volkovs, Yu & Poutanen, *DropoutNet: Addressing Cold Start in Recommender Systems*, NeurIPS 2017 — id dropout
- Johnson, Douze & Jégou, *Billion-scale similarity search with GPUs* — FAISS

## License

MIT
