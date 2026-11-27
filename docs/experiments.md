# Experiments

All runs share one generated dataset (`SyntheticConfig` defaults, seed 42: 20,000 users,
5,000 ads, 14 days, 20M impressions, 625k clicks) and one training seed. Train = days 0–10
(480k clicks), validation = day 11 (42k), test = days 12–13 (87k). Every test click is
ranked against all ads live on its day (4,733 at the start of the test window). Each
ladder step changes exactly one thing relative to the step before it; the ablations change
one thing relative to `v4_full`. Numbers are test-set; model selection used validation
hit@50 only. One run takes 2–4 minutes on 4 CPU cores.

## Reading the ladder

**1. Uncorrected in-batch softmax ranks by pointwise mutual information (v0, v1).**
With in-batch negatives drawn from the click distribution and no correction, the optimum
of the softmax is `log P(ad | user) − log P(ad)`, so popular ads are actively suppressed.
Both uncorrected models recommend ads that are *less* popular than the ones users clicked
(popularity lift 0.60 and 0.63; two thirds of their top-50 are tail items) and land far
below the popularity baseline on logged positives (0.076 and 0.088 vs 0.277). Adding
content features (v1) hardly changes that number, yet it is not useless: exposure-free
expected CTR@10 rises from 0.055 to 0.083, and v1 is the first model to retrieve any
cold-start ads (hit@50 0.050), precisely *because* the PMI objective does not penalise
ads with no history.

**2. The logQ correction is the one large lever (v2).** Subtracting `log q(ad)` from each
logit turns the objective back into an estimate of the full softmax. Hit@50 goes from
0.088 to **0.361** (95% bootstrap CI 0.358–0.364), above popularity (0.277) and most of
the way to the logged-positive ceiling (0.429). Coverage falls from 0.64 to 0.12 and the
popularity lift flips to 1.28: the model now concentrates on head items, as the logged
positives do (73% of test clicks are on the top-20% of ads). Cold-start recall collapses
to 0.003: once the model has learned that popularity predicts clicks, an ad with zero
impressions is buried.

**3. Null results are results (v3, v4).** Adding the user's last-20 clicked ads and
categories (v3) changes hit@50 by −0.0004; adding id-dropout and 512 mixed uniform
negatives (v4) changes it by +0.0000. Both are inside v2's confidence interval. History
does raise exposure-free CTR slightly (0.0900 → 0.0917) and helps the few users with no
training clicks (n = 133) not at all beyond what context already gives. In this synthetic
world user interests are stationary, so a trained `user_id` embedding already carries what
a 20-click history would add; the production question — does history substitute for the
id on *new* users — is one the roadmap flags for a follow-up ablation.

**4. Cold-start needs the statistics masked, not just the id (v5).** Id-dropout (v4)
replaces `ad_id` with UNK but leaves the ad's point-in-time stats intact, and a positive
with many impressions and a UNK id does not look like a new ad. Masking the stats too, so
dropped positives carry (UNK id, prior CTR, zero impressions, real content), is the only
change in the ladder that moves cold-start recall: **0.000 → 0.057** on 6,359 cold
queries. The cost is 0.8 points of aggregate hit@50 (0.361 → 0.353; the intervals do not
overlap, so it is real) and 2 points on ads launched mid-training. The dropout rate is a
knob between established and new inventory; 0.1 is a defensible default for ads, where
new creatives are the business.

**5. Where the remaining headroom is.** Against the logged-positive oracle by slice:

| slice | v2_logq | oracle | gap |
|---|---|---|---|
| ads launched before training (81%) | 0.405 | 0.429 | 2.4 pts |
| ads launched mid-training (10%) | 0.256 | 0.415 | 16 pts |
| cold-start ads (7%) | 0.003 | 0.391 | 39 pts |
| tail-80% positives (27%) | 0.026 | 0.160 | 13 pts |

On the inventory it has seen enough of, the model is close to the ceiling. The gap is
new ads and tail items — exactly where the logging policy gives the least signal and
where hard negatives, exploration, or content pre-training would have to do the work.

**6. The two metrics disagree, and that is the point.** The relevance oracle (true click
probability, ignoring exposure) scores *below popularity* on logged positives (0.167 vs
0.277) while having by far the best expected CTR (0.213 vs 0.051). Logged positives
reward imitating the logging policy; expected CTR rewards finding what users would click.
The ladder models get ~0.09 on expected CTR — 1.8× popularity but less than half the
relevance ceiling — which is the honest statement of how much of the policy's bias they
inherit. In production this is the offline-replay vs. online-A/B gap; here it is
measurable.

## The shortcut we found first

The first full-data run used ordinary shuffled batches, and every content-feature model
collapsed *below random* (hit@50 of 0.004, 0.003, 0.019 for v1–v3 vs 0.011 random) while
training loss fell and in-batch accuracy rose. Point-in-time features encode the event
day on both towers (a linear probe recovers the day with R² 0.41 from the user numerics
and 0.35 from the ad numerics), so in a mixed-day batch the positive was the only candidate
whose snapshot matched the user's. Freezing the ad statistics to one snapshot dropped the
trained model's in-batch accuracy from 0.035 to 0.003. Day-stratified batches fixed it;
the diagnosis, the alternatives and the measurements are in
[ADR-0005](adr/0005-day-stratified-batches.md), the collapsed runs are archived under
`results/_archive_mixed_day_batches/`, and `abl_mixed_day_batches` reproduces the effect
on demand.

## Ablations around the full model

Each ablation changes one thing relative to `v4_full` (hit@50 0.361, CI 0.358–0.364).

| ablation | hit@50 | Δ | what it says |
|---|---|---|---|
| no logQ correction | 0.200 | −0.161 | the one change that matters; see below |
| BPR loss (1 uniform negative) | 0.057 | −0.304 | validation 0.335, test collapse: new-ad flood (54% of top-50 slots are cold ads) |
| mixed-day batches | 0.047 | −0.314 | reproduces the ADR-0005 shortcut; 33% of slots are cold ads; snapshot day is not the cause |
| no id-dropout | 0.356 | −0.005 | id-dropout helps slightly even without stats masking |
| no shared ad-id table | 0.357 | −0.004 | sharing the table between history pooling and the ad tower is worth half a point |
| no mixed negatives | 0.361 | −0.000 | 512 uniform negatives do nothing here |
| temperature 0.10 | 0.362 | +0.001 | flat between 0.05 and 0.10 |
| learnable temperature | 0.361 | −0.000 | learns τ = 0.055 and stays there |

**logQ is the whole story on logged positives, but not on relevance.** Without the
correction, and with every other feature and trick in place, hit@50 drops 16 points to
0.200. Yet that model has the highest exposure-free expected CTR of any trained model
(0.103 vs 0.090), five times the coverage (0.50 vs 0.11), and real cold-start recall
(0.075). It inherits less of the logging policy's bias and is less able to reproduce the
policy's choices. Which one you ship is a product decision about exploitation versus
exploration, and the two metrics are what make that decision explicit.

**Two runs pass validation and fail the test: the new-ad flood.** BPR reaches validation
hit@50 of 0.335; mixed-day batches reach 0.348. On the test days both score below 0.06.
The mechanism is visible in the top-50 composition: cold-start ads (10.6% of the catalog)
occupy 54% and 33% of recommended slots respectively, against 0% for v4 and 4.8% for v5.
Counting every item with no training clicks (cold launches plus inventory that was live
but never clicked), the shares are 99% and 93% against 0.3% for v4 and 5.1% for v5; that
broader share is what `new_item_share@50` reports in the tables below.
Positives clicked on their launch day carry zero cumulative impressions; the uniform
negatives BPR samples from ads already live almost never do; so "no history" becomes a
positive cue. Softmax with logQ learns a popularity term that dominates that cue; BPR with
one uniform negative learns no popularity term at all. The validation day has only a
handful of zero-history ads, so the flood cannot show there; the test window launches
532. Re-evaluating both models with the day-11 snapshot leaves them at 0.099 and 0.046,
so it is not snapshot extrapolation. Two consequences went back into the harness:
`new_item_share@50` is now a standard metric (healthy is a few percent; 0 is exclusion,
30%+ is a flood), and validation days should be chosen to include a launch wave.

**Everything else is noise or half a point.** Mixed negatives, temperature in
[0.05, 0.10] and learnable temperature are indistinguishable from the base within the
confidence interval. The shared ad-id table and id-dropout are each worth about half a
point and are kept because they are free.

## Serving

HNSW (M = 32, efSearch = 128) recovers 99.8% of the exact top-100 over the 5,000-ad
catalog at 0.06 ms per query against 0.07 ms for brute force. At this size the measurement
validates the pipeline, not the trade-off; the index choice starts to matter around 10⁵–10⁶
items (ADR-0003).

## Tables

<!-- AUTO:BEGIN -->
### Main ladder (test days 12–13, full-corpus ranking)
| run | what changed | hit@10 | hit@50 | hit@100 | ndcg@10 | coverage@50 | pop_lift | exp_ctr@10 | best epoch |
|---|---|---|---|---|---|---|---|---|---|
| **v0_mf_ids_only** | user_id × ad_id only (matrix factorisation), in-batch softmax, no correction | 0.0346 | 0.0757 | 0.1112 | 0.0226 | 0.944 | 0.598 | 0.0552 | 3 |
| **v1_content** | + demographics, context, ad hierarchy, content and performance features | 0.0333 | 0.0875 | 0.1361 | 0.0192 | 0.640 | 0.627 | 0.0830 | 0 |
| **v2_logq** | + logQ sampling-bias correction | 0.1768 | 0.3610 | 0.4602 | 0.1039 | 0.121 | 1.282 | 0.0900 | 4 |
| **v3_history** | + user click history (last 20 ad ids + categories, shared ad-id table) | 0.1781 | 0.3606 | 0.4611 | 0.1052 | 0.127 | 1.278 | 0.0917 | 4 |
| **v4_full** | + ad-id dropout 0.1 and 512 mixed uniform negatives | 0.1790 | 0.3610 | 0.4626 | 0.1053 | 0.110 | 1.285 | 0.0903 | 3 |
| **v5_cold_sim** | + id-dropout also masks the ad's performance stats (dropped rows look like brand-new ads) | 0.1778 | 0.3531 | 0.4550 | 0.1050 | 0.121 | 1.234 | 0.0882 | 3 |
| _random_ | reference | 0.0020 | 0.0107 | 0.0210 | 0.0009 | 1.000 | 0.514 | 0.0226 | – |
| _popularity_ | reference | 0.1304 | 0.2766 | 0.3711 | 0.0706 | 0.010 | 1.392 | 0.0506 | – |
| _oracle_relevance_ | reference | 0.0578 | 0.1673 | 0.2552 | 0.0312 | 0.710 | 0.737 | 0.2130 | – |
| _oracle_logged_ | reference | 0.2206 | 0.4285 | 0.5424 | 0.1304 | 0.315 | 1.123 | 0.1096 | – |

`v4_full` hit@50 (95% bootstrap CI 0.3579–0.3643). `exp_ctr@10` is the mean *true* click probability of the top-10 under the generator's click model (exposure-free); `pop_lift` > 1 means recommendations are more popular than what users actually clicked.

### Ablations around the full model
| run | change vs v4_full | hit@10 | hit@50 | hit@100 | coverage@50 | pop_lift | exp_ctr@10 | Δ hit@50 |
|---|---|---|---|---|---|---|---|---|
| **v4_full** | – | 0.1790 | 0.3610 | 0.4626 | 0.110 | 1.285 | 0.0903 | – |
| abl_bpr | v4 features, BPR pairwise loss instead of softmax | 0.0115 | 0.0568 | 0.2143 | 0.028 | 0.013 | 0.0288 | -0.3042 |
| abl_mixed_day_batches | v4 with ordinary shuffled batches that mix as-of days (the ADR-0005 shortcut) | 0.0123 | 0.0468 | 0.0839 | 0.172 | 0.059 | 0.0347 | -0.3142 |
| abl_no_id_dropout | v4 without ad-id dropout | 0.1781 | 0.3558 | 0.4552 | 0.128 | 1.284 | 0.0897 | -0.0052 |
| abl_no_logq | v4 without logQ correction | 0.0796 | 0.2003 | 0.2904 | 0.503 | 0.876 | 0.1026 | -0.1607 |
| abl_no_mns | v4 without mixed negatives | 0.1773 | 0.3609 | 0.4609 | 0.144 | 1.274 | 0.0903 | -0.0001 |
| abl_no_shared_ad_emb | v4 with separate ad-id tables for history and ad tower | 0.1797 | 0.3567 | 0.4605 | 0.117 | 1.292 | 0.0891 | -0.0044 |
| abl_temp_0.1 | v4 with temperature 0.10 (default 0.05) | 0.1787 | 0.3622 | 0.4619 | 0.115 | 1.282 | 0.0898 | +0.0012 |
| abl_temp_learnable | v4 with learnable temperature | 0.1788 | 0.3610 | 0.4621 | 0.109 | 1.284 | 0.0900 | -0.0000 |

### Slices (hit@50)
| slice | n | v0_mf_ids_only | v2_logq | v4_full | v5_cold_sim | popularity | oracle_logged |
|---|---|---|---|---|---|---|---|
| ads_established | 70,902 | 0.0867 | 0.4052 | 0.4035 | 0.3981 | 0.3206 | 0.4290 |
| ads_warm_new | 8,423 | 0.0537 | 0.2562 | 0.2769 | 0.2547 | 0.1659 | 0.4145 |
| ads_cold_start | 6,359 | 0.0000 | 0.0025 | 0.0000 | 0.0571 | 0.0000 | 0.3913 |
| pos_head_20pct | 63,652 | 0.0968 | 0.4852 | 0.4861 | 0.4772 | 0.3790 | 0.5282 |
| pos_tail_80pct | 23,573 | 0.0187 | 0.0257 | 0.0232 | 0.0180 | 0.0000 | 0.1596 |
| users_new | 133 | 0.0301 | 0.2707 | 0.2556 | 0.2632 | 0.2180 | 0.3759 |
| users_light_1_5 | 3,360 | 0.0470 | 0.3545 | 0.3530 | 0.3426 | 0.2801 | 0.4470 |
| users_medium_6_20 | 19,987 | 0.0635 | 0.3548 | 0.3543 | 0.3469 | 0.2760 | 0.4289 |
| users_heavy_21plus | 63,745 | 0.0811 | 0.3635 | 0.3638 | 0.3558 | 0.2767 | 0.4276 |

### ANN parity (ad embeddings of the full model)
| index | items | recall@100 vs exact | p50 latency | p99 latency |
|---|---|---|---|---|
| IndexFlatIP (exact) | 5,000 | 1.000 | 0.060 ms | 0.083 ms |
| IndexHNSWFlat (M=32, efSearch=128) | 5,000 | 0.9986 | 0.058 ms | 0.085 ms |

<!-- AUTO:END -->

## Reproduce

```bash
python scripts/generate_data.py --out data
python scripts/run_ablations.py            # all runs + this file's tables + charts
python scripts/run_ablations.py --only v2_logq --force
```
