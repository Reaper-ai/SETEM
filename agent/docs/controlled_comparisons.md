# Controlled comparisons (memory policy & sparsity)

Verified against per-seed raw `results.json` via `results/aggregated_tables.json`. All arms below share the same dataset split, context length, query count, and seed set unless explicitly noted.

## Phase 3B: memory-policy comparison (WN18RR relation-aware)

Identical float budget (81,920 floats = 256 slots × 320), identical training data, seeds, and evaluation.

| Policy / arm | Seeds | Memory floats | Active params | Queries | Raw Top-1 | Coverage | Top-1\|cov | ACC | BWT |
|---|---|---|---|---|---|---|---|---|---|
| `no_memory` | 5 | --- | 229,378 | 1,627 | 0.0296 | 0.0624 | 0.0394 | 0.0234 | -0.0409 |
| `budget_hebbian` | 5 | 81,920 | 229,378 | 1,627 | 0.0300 | 0.0624 | 0.0394 | 0.0237 | -0.0416 |
| `hopfield_fifo` | 5 | 81,920 | 229,378 | 1,627 | 0.0953 | 0.0624 | 0.5614 | 0.0944 | +0.0083 |
| `hopfield_all_slots` | 5 | 81,920 | 229,378 | 1,627 | 0.0572 | 0.0624 | 0.4714 | 0.0502 | -0.0080 |
| `cosine_top1` | 5 | 81,920 | 229,378 | 1,627 | 0.0535 | 0.0624 | 0.4726 | 0.0472 | -0.0042 |
| `no_gate_additive` | 5 | 81,920 | 229,378 | 1,627 | 0.0329 | 0.0624 | 0.1003 | 0.0261 | -0.0368 |
| `no_scale_match` | 5 | 81,920 | 229,378 | 1,627 | 0.0450 | 0.0624 | 0.0533 | 0.0344 | -0.0510 |
| `reference_full` | 5 | 81,920 | 229,378 | 1,627 | 0.0551 | 0.0624 | 0.4495 | 0.0479 | -0.0111 |

**Result to report.** FIFO episodic memory matches or exceeds competitive allocation on WN18RR; competitive allocation is *not* established as superior. No-memory and budget-matched Hebbian arms perform near chance on covered queries, supporting the bounded episodic-memory claim rather than the specific competitive-allocation claim.

## Phase 3C: sparsity comparison

Matched recurrent dimension (`n_g=256`), training protocol, seed set, and evaluation.

**WN18RR (relation-blind, 5 seeds)**

| Arm | Seeds | Memory floats | Active params | Queries | Raw Top-1 | Coverage | Top-1\|cov | ACC | BWT |
|---|---|---|---|---|---|---|---|---|---|
| `vanilla_tem` | 5 | --- | 98,306 | 1,627 | 0.0323 | 0.0624 | 0.0495 | 0.0275 | -0.0306 |
| `sw_tem` | 5 | --- | 40,962 | 1,627 | 0.0309 | 0.0624 | 0.0623 | 0.0262 | -0.0303 |
| `random_sparse_tem` | 5 | --- | 41,018 | 1,627 | 0.0313 | 0.0624 | 0.0623 | 0.0260 | -0.0311 |
| `engram_tem` | 5 | --- | 98,306 | 1,627 | 0.0572 | 0.0624 | 0.4117 | 0.0502 | -0.0109 |
| `sw_etem` | 5 | --- | 40,962 | 1,627 | 0.0597 | 0.0624 | 0.4444 | 0.0523 | -0.0089 |
| `random_sparse_etem` | 5 | --- | 41,018 | 1,627 | 0.0573 | 0.0624 | 0.4416 | 0.0505 | -0.0061 |

**FB15k-237 (5 seeds)**

| Arm | Seeds | Memory floats | Active params | Queries | Raw Top-1 | Coverage | Top-1\|cov | ACC | BWT |
|---|---|---|---|---|---|---|---|---|---|
| `vanilla_tem` | 5 | 16,384 | 161,474 | 2,322 | 0.0538 | 0.0672 | 0.0686 | 0.0555 | -0.0397 |
| `sw_etem` | 5 | 81,920 | 104,130 | 2,322 | 0.0320 | 0.0672 | 0.0945 | 0.0315 | -0.0461 |
| `random_sparse_etem` | 5 | 81,920 | 104,186 | 2,322 | 0.0274 | 0.0672 | 0.1125 | 0.0270 | -0.0563 |
| `engram_tem` | 5 | 81,920 | 161,474 | 2,322 | 0.0326 | 0.0672 | 0.1294 | 0.0320 | -0.0509 |
| `sw_etem_full` | 5 | 81,920 | 3,932,162 | 2,322 | 0.0279 | 0.0672 | 0.1429 | 0.0282 | -0.0589 |

**Result to report.** Sparse connectivity (both Watts--Strogatz and density-matched Erd\H{o}s--R'{e}nyi) reduces active parameters relative to dense TEM while retaining retrieval; WS shows no consistent advantage over random sparse.
