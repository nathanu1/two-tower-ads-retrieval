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
_no ablation runs found_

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
| IndexFlatIP (exact) | 5,000 | 1.000 | 0.060 ms | 0.102 ms |
| IndexHNSWFlat (M=32, efSearch=128) | 5,000 | 0.9986 | 0.056 ms | 0.088 ms |
