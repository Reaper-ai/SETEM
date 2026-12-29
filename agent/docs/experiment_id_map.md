# Internal experiment identifiers and manuscript descriptions

Internal traceability map only. The published manuscript refers to scientific
conditions and ablations, not to internal stage/step numbers, configuration
filenames, or run-directory identifiers. All numeric values in the manuscript
are generated from the same raw per-seed `results.json` files listed in
`experiment_registry.csv`.

## Experiment blocks

| Internal key / config | Scientific description in manuscript |
|---|---|
| `stage10_wn18rr` / `exp10_wn18rr.yaml` | WN18RR relation-blind retrieval and sparsity/topology control |
| `stage11_complex_grid_object` / `exp11_complex_grid.yaml` | Four-room doorway grid, object-location queries |
| `stage11_complex_grid_doorway` / `exp11_complex_grid.yaml` | Four-room doorway grid, revealed-walk doorway queries |
| `stage11_complex_grid_doorway_strict` / `exp11_complex_grid.yaml` | Four-room doorway grid, strict-walk doorway queries |
| `stage12a_royal_pedigrees` / `exp12a_royal_pedigrees.yaml` | Royal pedigrees continual relational retrieval |
| `stage12b_fb15k237` / `exp12b_fb15k237.yaml` | FB15k-237 guided-path continual retrieval and sparsity control |
| `stage13_grid_revealed`, `stage13_grid_strict` / `exp13_continual_baselines.yaml` | $10\times10$ grid revealed/strict continual-learning baseline suite |
| `stage13_wn18rr` / `exp13_continual_baselines.yaml` | WN18RR relation-blind fair continual-learning baseline suite |
| `stage14_trees` / `exp14_tem_variations.yaml` | Hierarchical family-tree relation-aware architectural variants |
| `stage14_wn18rr` / `exp14_tem_variations.yaml` | WN18RR relation-aware architectural variants |
| `stage15_interpretability` / `exp15_interpretability.yaml` | Checkpoint-only diagnostic analyses (appendix diagnostic figure only) |
| `stage16_component_ablations` | WN18RR relation-aware controlled memory-policy and capacity/rank ablations |
| `stage17_calibration_multihop` | Five-seed calibration and guided/autonomous path-depth analysis |
| `stage18_kge_baselines` | Standard filtered knowledge-graph embedding baselines (separate protocol) |
| `stage19_efficiency` | Five-seed measured storage, FLOPs, latency and throughput |

## Arm labels

| Internal arm identifier | Manuscript description |
|---|---|
| `vanilla_tem` | Dense TEM (Hebbian) |
| `sw_tem` | Sparse TEM (Hebbian) |
| `random_sparse_tem` | Random-sparse TEM (Hebbian) |
| `engram_tem` | Dense TEM + episodic memory |
| `sw_etem` | SE-TEM (sparse + episodic, relation-blind) |
| `random_sparse_etem` | Random-sparse recurrent + episodic memory |
| `sw_etem_base` | SE-TEM (relation-aware reference) |
| `sw_etem_full` | SE-TEM (full relation matrices) |
| `sw_etem_attractor2`, `sw_etem_attractor3` | SE-TEM + 2 / 3 attractor cleanup steps |
| `sw_etem_factorized` | SE-TEM + low-rank relation pathway |
| `sw_etem_gk_sparse` | SE-TEM + sparse recurrent state |
| `sw_etem_combined` | SE-TEM + combined architectural variants |
| `gru`, `gru_ewc` | GRU; GRU + elastic weight consolidation |
| `transformer`, `transformer_replay`, `hopfield_transformer` | Transformer; Transformer + budget-matched replay; Hopfield Transformer |
| `reference_full` | Episodic memory (competitive allocation, reference) |
| `no_memory` | No episodic memory |
| `budget_hebbian` | Budget-matched Hebbian memory |
| `hopfield_fifo` | Episodic memory (FIFO allocation) |
| `hopfield_all_slots` | Episodic memory (all-slot Hopfield readout) |
| `cosine_top1` | Episodic memory (cosine top-1 readout) |
| `no_gate_additive` | No confidence gate (fixed additive blend) |
| `no_scale_match` | No scale matching |
| `fixed_blend_0.5` | Fixed blend weight 0.5 |
| `rank_8`, `rank_16`, `rank_32`, `rank_128` | Low-rank relation pathway (rank 8 / 16 / 32 / 128) |
| `slots_64`, `slots_128`, `slots_512` | Episodic bank with 64 / 128 / 512 slots |
| `cap_slots_{64,128,256,512,1024}` | Episodic capacity sweep (64–1024 slots) |
| `dense_engram_tem`, `dense_vanilla_tem` | Dense TEM + episodic; Dense TEM (Hebbian) |
| `rel_full`, `rel_factorized_r{8,16,32,64,128}`, `rel_factorized_r64_random` | Full relation pathway; low-rank relation pathway (rank r); random low-rank (r = 64) |
| `transe`, `complex`, `rotate` | TransE, ComplEx, RotatE (filtered KGE protocol) |

Calibration rows labelled internally `S10`, `S13`, `S14` are rendered as
`relation-blind primary`, `relation-blind fair-baseline suite`, and
`relation-aware reference suite` respectively; identical configurations share
identical per-seed statistics.
