# ADR-0005: Day-stratified batches for point-in-time features

**Status:** Accepted
**Date:** 2026-11-27
**Deciders:** project owner

## Context

The feature pipeline computes behavioural statistics **as of the event day** (user click
count before day *d*; an ad's cumulative impressions and smoothed CTR before day *d*),
which is the correct way to avoid looking into the future (ADR-0002, ADR-0004).

The first full-data ladder run exposed a side effect. With ordinary shuffled batches,
`v1_content`, `v2_logq` and `v3_history` all collapsed to **below-random** full-corpus
recall (hit@50 of 0.004, 0.003 and 0.019 against 0.011 for random and 0.277 for
popularity), while their *training* loss fell faster and their in-batch accuracy rose
higher than the ids-only baseline. The same configurations trained on a 100k-event
subsample were fine (hit@50 ≈ 0.32). A model that fits training better and ranks worse
has found a shortcut.

### Diagnosis

Point-in-time statistics grow with the day. A linear probe predicts the event day from the
user numerics with R² = 0.41 and from the ad numerics with R² = 0.35. In a shuffled batch
every candidate ad carries the snapshot of *its own* event day, so the positive is the only
candidate whose as-of day matches the user's. Matching days eliminates roughly 10 of 11
in-batch negatives without learning anything about users or ads. At serving time every ad
shares one snapshot, so the shortcut is worthless, and the representations it warps are
harmful.

Measured on the trained `v2_logq` model (20 batches of 1024 training events):

| batches | in-batch accuracy | loss |
|---|---|---|
| shuffled, mixed days | 0.035 | 5.13 |
| single-day | 0.011 | 6.81 |
| mixed days, ad stats frozen to one snapshot | 0.003 | 9.58 (worse than random, ln 1024 = 6.93) |

Removing the day signal from the ad side destroys the model's in-batch performance: that is
what it had learned.

## Decision

**Build every training batch from events of a single day** (`train.batch_by_day: true`,
the default). Batch order is shuffled across days; events are shuffled within a day. The
mixed-day behaviour is kept behind the flag so the ablation `abl_mixed_day_batches` can
reproduce the collapse as evidence.

## Options considered

| Option | Assessment |
|---|---|
| **A. Day-stratified batches** (chosen) | Removes the shortcut exactly; point-in-time semantics preserved; no feature lost; mirrors training on daily shards in production. Cost: mild gradient correlation within a batch. |
| B. Freeze ad statistics to one end-of-window snapshot for training | Also removes the shortcut, but introduces mild target leakage (an event's own click is in its ad's statistics) and a train/serve skew in feature semantics. |
| C. Drop the day-correlated numerics (click counts, impressions) | Loses genuinely useful popularity and activity signals; cold-start detection relies on "zero impressions". |
| D. Normalise numerics per day | Removes the trend but not the within-day residual; more machinery, less certain. |

## Consequences

- Every ladder and ablation result was re-run with day-stratified batches; the collapsed
  mixed-day runs are archived under `results/_archive_mixed_day_batches/` for reference.
- The lesson generalises: *any* feature that is computed relative to the example's own
  timestamp (recency, counts, time-since) is a potential in-batch shortcut for sampled
  softmax objectives. Stratify or snapshot; never mix.
- A regression test asserts that day-stratified batches contain exactly one day and cover
  every event.

## Action items

1. [x] `iterate_batches(by_day=True)` + `TrainConfig.batch_by_day`
2. [x] `abl_mixed_day_batches` in the ladder
3. [x] Re-run the full ladder; update `docs/experiments.md`
