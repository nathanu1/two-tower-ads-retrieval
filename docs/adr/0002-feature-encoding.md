# ADR-0002: Feature encoding — vocab tables with UNK vs. feature hashing

**Status:** Accepted (with a stated production reversal; amended after the ladder results)
**Date:** 2026-11-27
**Deciders:** project owner

## Context

Both towers consume high-cardinality categorical ids (user, ad, campaign, advertiser,
keyword). Two standard encodings exist: a learned vocabulary mapping each id to an
embedding row, or hashing ids into a fixed number of buckets. The choice affects memory,
cold-start behaviour, and — critically for this project — *whether cold-start
performance can be measured honestly*.

## Decision

Use **train-only vocabularies with an explicit `UNK=0` row** for every id feature.
Apply **id-dropout** (randomly replace `ad_id` with UNK during training, p≈0.1) so the
ad tower learns a useful content-only representation. Document that production at
10^7+ ads should switch to multi-hash feature hashing.

## Options considered

### Option A: Vocab + UNK

| Dimension | Assessment |
|-----------|------------|
| Complexity | Low; one dict per feature |
| Memory | O(#unique ids in train) — fine to ~10^6 |
| Cold-start | Unseen ids map deterministically to UNK → the model *must* use content features; measurable |
| Train/serve skew | Vocab artifact shipped with the model; mismatched versions fail loudly |

### Option B: Feature hashing (single hash)

| Dimension | Assessment |
|-----------|------------|
| Complexity | Low; no artifact |
| Memory | Fixed, independent of cardinality |
| Cold-start | Unseen id lands in a bucket already trained for *other* ids → random, un-measurable noise |
| Train/serve skew | None (stateless) |

### Option C: Multi-hash with learned combination (e.g. QR / compositional embeddings)

| Dimension | Assessment |
|-----------|------------|
| Complexity | Medium |
| Memory | Sub-linear in cardinality |
| Cold-start | Same noise issue as B, mitigated by averaging |
| Train/serve skew | None |

## Trade-off analysis

Hashing is operationally superior (stateless, bounded memory) and is what every
production system at scale uses. But it makes the cold-start slice of the evaluation
meaningless: a new ad's hash collisions give it a non-zero, arbitrary id signal. Since a
central claim of this project is "content features carry cold ads", the encoding must
let that claim be tested. Vocab + UNK does; hashing does not. At demo cardinalities the
memory argument for hashing is moot.

Id-dropout is included because a vocab model with abundant ids will otherwise ignore
content features entirely for seen ads and then collapse on UNK at serving time
(classic DropoutNet observation). It costs nothing and is ablated.

## Consequences

- `features.Vocab` is a first-class artifact saved next to the checkpoint.
- Numeric features (hist CTR, bid, click counts) use training-window statistics, frozen at train time, to avoid target leakage.
- The production reversal is explicit: swap `Vocab.encode` for `hash(id) % B` and drop the artifact; the tower code does not change.

## Amendment: id-dropout alone does not fix cold-start

The ladder showed that dropping the id (v4) left cold-start hit@50 at exactly 0.000 on
6,359 queries. The tower still saw the ad's point-in-time statistics, and "many
impressions + UNK id" is not what a new ad looks like at serving time; the model had
learned that zero impressions means never clicked. Replacing the statistics with a new
ad's profile as well (`ad_id_dropout_mode: id_and_stats`, v5) gives 0.057 at a cost of
0.8 points of aggregate hit@50. The recommended serving configuration
(`configs/serving.yaml`) uses it. See `docs/experiments.md` §4.

## Action items

1. [x] `Vocab` with `UNK=0`, `PAD=1`, train-only fit
2. [x] `ad_id` dropout flag in the training loop
3. [x] Cold-start slice in evaluation (ads whose first click is on/after the test day)
