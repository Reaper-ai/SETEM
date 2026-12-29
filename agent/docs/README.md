# SW-ETEM Documentation

## Overview
SW-ETEM unifies three neurobiological mechanisms for zero-shot structural generalization:
1. **TEM** — factorizes relational structure from sensory observations
2. **Small-World Topology** — sparse recurrent connectivity via Watts-Strogatz
3. **Sparse Engram Memory** — k-WTA + Modern Hopfield for continual learning

## Aggregate Reports
- [Full Project Report](full_report.md) — comprehensive co-author report (all stages, protocols, results, reproducibility)
- [arXiv Paper](../../paper/paper.tex) · [PDF](../../paper/paper.pdf)
- [Generated Result Tables](generated_tables.md) — regenerated from per-seed raw logs
- [Auto-generated Paper Tables (TeX)](../../paper/tables/paper_tables.tex) — manuscript tables from raw aggregates
- [Experiment Registry](experiment_registry.md) / [CSV manifest](experiment_registry.csv) — seed coverage and run status
- [Experiment Changelog](experiment_changelog.md) — run batches, corrections, manuscript changes

## Audits (REVISION_v2)
- [Protocol Audit](protocol_audit.md) — data-flow, worked example, covered/uncovered counts
- [Result Audit](result_audit.md) — WN18RR reconciliation, query/coverage/chance checks, traceability
- [Controlled Comparisons](controlled_comparisons.md) — memory-policy and sparsity audits
- [Efficiency Report](efficiency_report.md) — measured costs vs capacity metrics
- [Related Work Draft](related_work_draft.md) — SE-TEM manuscript section

## Stage Documentation
- [Stage 1: Grid World](stage1_grid_world.md)
- [Stage 2: Small-World Topology](stage2_small_world.md)
- [Stage 3a: Hebbian Memory](stage3a_hebbian.md)
- [Stage 3b: Engram Memory](stage3b_engram.md)
- [Stage 4: TEM Core](stage4_tem_core.md)
- [Stage 5: Baselines](stage5_baselines.md)
- [Stage 6: Recipe Ablation](stage6_ablation.md)
- [Stage 7: Zero-Shot & Continual Protocol](stage7_zeroshot_continual.md)
- [Stage 7b: Gated Readout](stage7b_gated_readout.md)
- [Stage 8: 10×10 Grid Scale-Up](stage8_grid10x10.md)
- [Stage 9: Family Trees](stage9_family_trees.md)
- [Stage 10: WN18RR](stage10_wn18rr.md)
- [Stage 11: Complex 4-Room Grid](stage11_complex_grid.md)
- [Stage 12a: Royal Pedigrees](stage12a_royal_pedigrees.md)
- [Stage 12b: FB15k-237](stage12b_fb15k237.md)
- [Stage 12c: GPU Migration](stage12c_gpu_migration.md)
- [Stage 13: Continual Baselines](stage13_continual_baselines.md)
- [Stage 14: TEM Variations](stage14_tem_variations.md)
- [Stage 15: Interpretability](stage15_interpretability.md)

## Instructions & Tracking
- [Agent Memory & Instructions](../instructions/MEMORY.md)
- [Code Conventions & Style Guide](../instructions/CONVENTIONS.md)
- [Changelog](../updates/CHANGELOG.md)
