# Experiment registry

Code version: `50d26dd`. Intended primary seed standard: [42, 43, 44, 45, 46] (five seeds).

Generated from raw per-seed `results.json` by `agent/tools/build_experiment_registry.py`. Full row-level manifest: `experiment_registry.csv`.

## Seed coverage by experiment / benchmark / arm

| Experiment | Benchmark | Arm | Valid seeds | Missing vs 5-seed | Status |
|---|---|---|---|---|---|
| stage10_wn18rr | wn18rr | engram_tem | 42,43,44,45,46 | — | complete |
| stage10_wn18rr | wn18rr | gru | 42,43,44,45,46 | — | complete |
| stage10_wn18rr | wn18rr | random_sparse_etem | 42,43,44,45,46 | — | complete |
| stage10_wn18rr | wn18rr | random_sparse_tem | 42,43,44,45,46 | — | complete |
| stage10_wn18rr | wn18rr | sw_etem | 42,43,44,45,46 | — | complete |
| stage10_wn18rr | wn18rr | sw_tem | 42,43,44,45,46 | — | complete |
| stage10_wn18rr | wn18rr | transformer | 42,43,44,45,46 | — | complete |
| stage10_wn18rr | wn18rr | vanilla_tem | 42,43,44,45,46 | — | complete |
| stage11_complex_grid | complex_grid | engram_tem | 42,43,44 | 45,46 | needs 45,46 |
| stage11_complex_grid | complex_grid | gru_ewc | 42,43,44 | 45,46 | needs 45,46 |
| stage11_complex_grid | complex_grid | hopfield_transformer | 42,43,44 | 45,46 | needs 45,46 |
| stage11_complex_grid | complex_grid | random_sparse_etem | 42,43,44 | 45,46 | needs 45,46 |
| stage11_complex_grid | complex_grid | sw_etem | 42,43,44 | 45,46 | needs 45,46 |
| stage11_complex_grid | complex_grid | transformer_replay | 42,43,44 | 45,46 | needs 45,46 |
| stage11_complex_grid | complex_grid | vanilla_tem | 42,43,44 | 45,46 | needs 45,46 |
| stage12a_royal_pedigrees | royal_pedigrees | engram_tem | 42,43,44 | 45,46 | needs 45,46 |
| stage12a_royal_pedigrees | royal_pedigrees | gru_ewc | 42,43,44 | 45,46 | needs 45,46 |
| stage12a_royal_pedigrees | royal_pedigrees | hopfield_transformer | 42,43,44 | 45,46 | needs 45,46 |
| stage12a_royal_pedigrees | royal_pedigrees | random_sparse_etem | 42,43,44 | 45,46 | needs 45,46 |
| stage12a_royal_pedigrees | royal_pedigrees | sw_etem | 42,43,44 | 45,46 | needs 45,46 |
| stage12a_royal_pedigrees | royal_pedigrees | transformer_replay | 42,43,44 | 45,46 | needs 45,46 |
| stage12a_royal_pedigrees | royal_pedigrees | vanilla_tem | 42,43,44 | 45,46 | needs 45,46 |
| stage12b_fb15k237 | fb15k237 | engram_tem | 42,43,44,45,46 | — | complete |
| stage12b_fb15k237 | fb15k237 | gru_ewc | 42,43,44,45,46 | — | complete |
| stage12b_fb15k237 | fb15k237 | hopfield_transformer | 42,43,44,45,46 | — | complete |
| stage12b_fb15k237 | fb15k237 | random_sparse_etem | 42,43,44,45,46 | — | complete |
| stage12b_fb15k237 | fb15k237 | sw_etem | 42,43,44,45,46 | — | complete |
| stage12b_fb15k237 | fb15k237 | sw_etem_full | 42,43,44,45,46 | — | complete |
| stage12b_fb15k237 | fb15k237 | transformer_replay | 42,43,44,45,46 | — | complete |
| stage12b_fb15k237 | fb15k237 | vanilla_tem | 42,43,44,45,46 | — | complete |
| stage13_continual_baselines | grid | engram_tem | 42,43,44 | 45,46 | needs 45,46 |
| stage13_continual_baselines | grid | gru | 42,43,44 | 45,46 | needs 45,46 |
| stage13_continual_baselines | grid | gru_ewc | 42,43,44 | 45,46 | needs 45,46 |
| stage13_continual_baselines | grid | hopfield_transformer | 42,43,44 | 45,46 | needs 45,46 |
| stage13_continual_baselines | grid | sw_etem | 42,43,44 | 45,46 | needs 45,46 |
| stage13_continual_baselines | grid | transformer | 42,43,44 | 45,46 | needs 45,46 |
| stage13_continual_baselines | grid | transformer_replay | 42,43,44 | 45,46 | needs 45,46 |
| stage13_continual_baselines | wn18rr | engram_tem | 42,43,44 | 45,46 | needs 45,46 |
| stage13_continual_baselines | wn18rr | gru | 42,43,44 | 45,46 | needs 45,46 |
| stage13_continual_baselines | wn18rr | gru_ewc | 42,43,44 | 45,46 | needs 45,46 |
| stage13_continual_baselines | wn18rr | hopfield_transformer | 42,43,44 | 45,46 | needs 45,46 |
| stage13_continual_baselines | wn18rr | sw_etem | 42,43,44 | 45,46 | needs 45,46 |
| stage13_continual_baselines | wn18rr | transformer | 42,43,44 | 45,46 | needs 45,46 |
| stage13_continual_baselines | wn18rr | transformer_replay | 42,43,44 | 45,46 | needs 45,46 |
| stage14_tem_variations | trees | sw_etem_attractor2 | 42,43,44 | 45,46 | needs 45,46 |
| stage14_tem_variations | trees | sw_etem_attractor3 | 42,43,44 | 45,46 | needs 45,46 |
| stage14_tem_variations | trees | sw_etem_base | 42,43,44 | 45,46 | needs 45,46 |
| stage14_tem_variations | trees | sw_etem_combined | 42,43,44 | 45,46 | needs 45,46 |
| stage14_tem_variations | trees | sw_etem_factorized | 42,43,44 | 45,46 | needs 45,46 |
| stage14_tem_variations | trees | sw_etem_gk_sparse | 42,43,44 | 45,46 | needs 45,46 |
| stage14_tem_variations | wn18rr | sw_etem_attractor2 | 42,43,44 | 45,46 | needs 45,46 |
| stage14_tem_variations | wn18rr | sw_etem_attractor3 | 42,43,44 | 45,46 | needs 45,46 |
| stage14_tem_variations | wn18rr | sw_etem_base | 42,43,44 | 45,46 | needs 45,46 |
| stage14_tem_variations | wn18rr | sw_etem_combined | 42,43,44 | 45,46 | needs 45,46 |
| stage14_tem_variations | wn18rr | sw_etem_factorized | 42,43,44 | 45,46 | needs 45,46 |
| stage14_tem_variations | wn18rr | sw_etem_gk_sparse | 42,43,44 | 45,46 | needs 45,46 |
| stage16_component_ablations | wn18rr | budget_hebbian | 42,43,44 | 45,46 | needs 45,46 |
| stage16_component_ablations | wn18rr | cosine_top1 | 42,43,44 | 45,46 | needs 45,46 |
| stage16_component_ablations | wn18rr | fixed_blend_0.5 | 42 | 43,44,45,46 | needs 43,44,45,46 |
| stage16_component_ablations | wn18rr | hopfield_all_slots | 42,43,44 | 45,46 | needs 45,46 |
| stage16_component_ablations | wn18rr | hopfield_fifo | 42,43,44 | 45,46 | needs 45,46 |
| stage16_component_ablations | wn18rr | no_gate_additive | 42,43,44 | 45,46 | needs 45,46 |
| stage16_component_ablations | wn18rr | no_memory | 42,43,44 | 45,46 | needs 45,46 |
| stage16_component_ablations | wn18rr | no_scale_match | 42,43,44 | 45,46 | needs 45,46 |
| stage16_component_ablations | wn18rr | rank_128 | 42 | 43,44,45,46 | needs 43,44,45,46 |
| stage16_component_ablations | wn18rr | rank_16 | 42 | 43,44,45,46 | needs 43,44,45,46 |
| stage16_component_ablations | wn18rr | rank_32 | 42 | 43,44,45,46 | needs 43,44,45,46 |
| stage16_component_ablations | wn18rr | rank_8 | 42 | 43,44,45,46 | needs 43,44,45,46 |
| stage16_component_ablations | wn18rr | slots_128 | 42 | 43,44,45,46 | needs 43,44,45,46 |
| stage16_component_ablations | wn18rr | slots_512 | 42 | 43,44,45,46 | needs 43,44,45,46 |
| stage16_component_ablations | wn18rr | slots_64 | 42 | 43,44,45,46 | needs 43,44,45,46 |

Total valid experiment-seed runs: 229; arms with missing seeds: 55

## Notes

- `stage15_interpretability` is seed-42 analysis-only.
- `stage17/18/19` are pooled/single-seed analyses, not multi-seed training experiments.
- One-seed capacity/rank/constant-blend arms in `stage16_component_ablations` are explicitly exploratory; seeds 45/46 are only required for multi-seed primary arms.
- Demo runs (`*_demo`) are excluded from the registry.
