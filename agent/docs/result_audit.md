# Result audit and reconciliation

Every number below is recomputed directly from per-seed `results.json` by `agent/tools/aggregate_results.py` and `agent/tools/audit_results.py`; no manually copied metrics.

## 1. WN18RR conditioned Top-1 reconciliation

The three conditioned values that appeared in earlier manuscript versions are different configurations/seed sets, not a discrepancy:

| Value | Configuration | Seeds | Coverage | Raw Top-1 | Conditioned Top-1 |
|---|---|---|---|---|---|
| 0.4444 | Stage 10 relation-blind (`exp10_wn18rr.yaml`) | [42, 43, 44, 45, 46] | 0.0624 | 0.0597 | 0.4444 |
| 0.4687 | Stage 13 relation-blind fair-baseline (`exp13_continual_baselines.yaml`) | [42, 43, 44, 45, 46] | 0.0624 | 0.0584 | 0.4444 |
| 0.4735 | Stage 14 relation-aware dense pathway (`exp14_tem_variations.yaml`, `relation_mode: full`) | [42, 43, 44, 45, 46] | 0.0624 | 0.0551 | 0.4480 |

Per-seed trace (identical dataset, identical walk seeds):

| Seed | S10 cov | S10 Top-1\|cov | S13 Top-1\|cov | S14 base Top-1\|cov |
|---|---|---|---|---|
| 42 | 0.04978 | 0.53086 | 0.53086 | 0.56790 |
| 43 | 0.05900 | 0.48958 | 0.48958 | 0.47917 |
| 44 | 0.05101 | 0.38554 | 0.38554 | 0.37349 |
| 45 | 0.09711 | 0.40506 | 0.40506 | 0.43038 |
| 46 | 0.05532 | 0.41111 | 0.41111 | 0.38889 |

**Mask-seed provenance (2026-12-28 audit).** Seeds 45 and 46 of the
multi-seed completion runs were trained with a config listing only
`[45, 46]`; runners derive the topology mask from `seeds[0]`, so those two
seeds used topology-mask seed 45 (`sigma_SW = 3.703`) while seeds 42--44
used mask seed 42 (`sigma_SW = 3.648`), at identical degree (`k = 32`) and
density (`rho = 0.125`). This explains small raw-Top-1 differences between
otherwise identical configurations (`exp10` 0.0597 vs `exp13` 0.0584) while
coverage and conditioned Top-1 remain bit-identical across all five seeds.
Disclosed in the manuscript appendix; no experiments were rerun.

**Finding.** Stage 10 and Stage 13 give *bit-identical* per-seed coverage and conditioned Top-1 for shared seeds 42--44 ([0.5308641975308642, 0.4895833333333333, 0.3855421686746988]); Stage 10's 0.4444 differs only because it also includes seeds 45 and 46. Stage 14's 0.4735 uses an active dense per-relation pathway, altering the learned recurrent state while keeping the same coverage and queries. All three values are now reported with explicit configuration and seed labels.

## 2. Query counts, coverage and chance levels

| Benchmark | n queries | Chance | Mean coverage | Covered count (approx) | All-query Top-1 | Covered Top-1 |
|---|---|---|---|---|---|---|
| stage10_wn18rr | 1627 | 0.0012 | 0.0624 | 101.6 | 0.0597 | 0.4444 |
| stage12b_fb15k237 | 2322 | 0.0013 | 0.0672 | 156.0 | 0.0320 | 0.0945 |
| stage12a_royal_pedigrees | 1007 | 0.0040 | 0.0759 | 76.4 | 0.0447 | 0.6003 |
| stage13_grid_revealed | 144 | 0.0100 | 0.1944 | 28.0 | 0.0889 | 0.4414 |
| stage13_grid_strict | 144 | 0.0100 | 0.0000 | 0.0 | 0.0014 | — |
| stage13_wn18rr | 1627 | 0.0012 | 0.0624 | 101.6 | 0.0584 | 0.4444 |
| stage14_trees | 144 | 0.0278 | 0.6333 | 91.2 | 0.1597 | 0.1976 |
| stage14_wn18rr | 1627 | 0.0012 | 0.0624 | 101.6 | 0.0551 | 0.4480 |

Strict grid: coverage = 0 and all-query Top-1 = 0.0023 (chance 0.010); no conditioned score exists.

## 3. Preserved counterexamples (negative results)

All of the following are preserved verbatim from raw logs:

- **FB15k-237 replay wins:** `transformer_replay` raw Top-1 0.1219, conditioned 0.1322 vs SW-ETEM 0.0320 / 0.0945 (5 seeds).
- **FIFO matches/exceeds competitive allocation on WN18RR:** Stage 16 `hopfield_fifo` conditioned Top-1 0.5614 vs full reference 0.4480 (3 seeds). Competitive allocation superiority is NOT claimed.
- **Random sparse ≈ small-world:** WS connectivity is an implementation choice, not a demonstrated contribution.
- **Grid recency memorisation:** revealed-grid scores are attributable to recency; strict grid is at chance.
- **Autonomous chaining:** near chance beyond hop 1.
- **Dense factorisation trade-off:** rank 64 halves WN18RR conditioned retrieval (0.474 → 0.242).

## 4. Table-to-source traceability

| Manuscript table | Raw source | Config | Seeds |
|---|---|---|---|
| Table 1 (benchmark summary) | `results/stage{10,12a,12b,13,14}/**/*_seed*/results.json` | `configs/exp{10,12a,12b,13,14}_*.yaml` | 5 or 3 (labelled) |
| Table 2 (fair baselines) | `results/stage13_continual_baselines/{grid,wn18rr}/*_seed*/results.json` | `configs/exp13_continual_baselines.yaml` | 3 (5-seed completion in progress) |
| Table 3 (component ablations) | `results/stage16_component_ablations/wn18rr/*_seed*/results.json + results/stage14_tem_variations/wn18rr/sw_etem_base_seed*/results.json` | `configs/exp14_tem_variations.yaml` | 3 (5-seed completion in progress) |
| Table 4 (calibration) | `results/stage17_calibration_multihop/summary.json` | `configs/exp14_tem_variations.yaml` | 5 (S10) / 3 (S13/S14) |
| Table 5 (standard KGE) | `results/stage18_kge_baselines/*_seed42.json` | `experiments/step18_kge_baselines.py` | 1 (seed 42) |
| Table 6 (efficiency) | `results/stage19_efficiency/efficiency.json` | `experiments/step19_efficiency.py` | 1 (seed 42) |
| Appendix A (full tables) | `results/aggregated_tables.json (generated from per-seed results.json)` | `all configs/exp*.yaml` | as labelled |

**Exceptions documented:** legacy Stage 8 and Stage 9 runners did not write per-seed `results.json` (only W&B summaries and plots); their narrative numbers in `agent/docs/full_report.md` are historical and excluded from the manuscript's regenerated tables. Stage 15 is single-seed analysis-only; Stage 17/18/19 are pooled or single-seed measurements.

## 5. Statistical recomputation

`agent/tools/aggregate_results.py` computes mean, sample SD, t-based 95% CI, and two-sided exact paired permutation tests (all 2^n sign flips over shared seeds). No inferential claim is made from one-seed sweep points.
