# Reproducibility package (SE-TEM / REVISION_v2)

## Environment
```bash
source /home/gaurav/Programming/TEM/.venv/bin/activate
export PYTHONPATH=results
```
Runtime source tree is `results/src/` (the tracked copy; W&B telemetry
module `results/src/utils/tracking.py` is force-tracked in git). Heavy
experiment chains run **strictly sequentially**, one process at a time, with
`OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10`.

## Canonical registry and seeds
- `agent/docs/experiment_registry.csv` — every experiment/benchmark/arm/seed
  with config, code version (git HEAD), dataset split, checkpoint presence,
  validation status, and result path.
- Primary standard: **five seeds 42, 43, 44, 45, 46**. One-seed
  capacity/rank/constant-blend sweep points are labelled exploratory;
  Stage 15 is seed-42 analysis-only; Stage 17/18/19 are pooled or
  single-seed measurements.
- Demo smoke runs (`*_demo`) are excluded from the registry.

## Configs and runners
| Benchmark / stage | Config | Runner |
|---|---|---|
| Grid $10{\times}10$ | `configs/exp8_grid10x10.yaml` | `experiments/step8_grid10x10_scale.py` |
| Family trees | `configs/exp9_family_trees.yaml` | `experiments/step9_family_trees.py` |
| WN18RR (relation-blind) | `configs/exp10_wn18rr.yaml` | `experiments/step10_wn18rr.py` |
| Complex 4-room grid | `configs/exp11_complex_grid.yaml` | `experiments/step11_complex_grid.py` |
| Royal pedigrees | `configs/exp12a_royal_pedigrees.yaml` | `experiments/step12a_royal_pedigrees.py` |
| FB15k-237 | `configs/exp12b_fb15k237.yaml` | `experiments/step12b_fb15k237.py` |
| Fair continual baselines | `configs/exp13_continual_baselines.yaml` | `experiments/step13_continual_baselines.py` |
| Architectural ablation | `configs/exp14_tem_variations.yaml` | `experiments/step14_tem_variations.py` |
| Component ablations | `configs/exp14_tem_variations.yaml` | `experiments/step16_component_ablations.py --arm A --seed S` |
| Calibration / path length | `configs/exp14_tem_variations.yaml` | `experiments/step17_calibration_multihop.py` |
| Standard KGE baselines | standalone | `experiments/step18_kge_baselines.py --all` |
| Efficiency | standalone | `experiments/step19_efficiency.py` |

Missing-seed completion: `python agent/tools/run_missing_seeds.py --batch priority|rest`
(runs only seeds 45/46 for primary arms; skips completed seeds; W&B offline).

## Regenerating every table, audit, and figure
```bash
source .venv/bin/activate
python agent/tools/build_experiment_registry.py
python agent/tools/protocol_audit.py
python agent/tools/aggregate_results.py
python agent/tools/audit_results.py
python agent/tools/audit_controlled_comparisons.py
python agent/tools/generate_paper_tables.py
python agent/tools/generate_efficiency_report.py
python paper/make_figures.py
cd paper && pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper
```
- `aggregate_results.py` is the single source of truth for all metrics: it
  reads per-seed `results.json`, computes mean, sample SD, t-based 95% CI,
  and exact paired permutation tests over shared seeds.
- `generate_paper_tables.py` emits `paper/tables/paper_tables.tex` and the
  individual `paper/tables/paper_table_*.tex` blocks, which are `\input`
  directly by the manuscript — no manually edited metric values.
- `make_figures.py` generates all result figures from raw aggregates.

## W&B telemetry
`WandbTracker.log_series` + `TrainingCurveLogger` stream per-epoch train
loss/Top-1, validation MSE/cosine/Top-1, per-stage continual R accuracy,
ACC/BWT, and zero-shot metrics on a single monotonic global-epoch step axis.
Historical runs can be backfilled with
`python agent/tools/backfill_wandb_curves.py --dry-run` (then `--mode online`).

## Key audits
- `protocol_audit.md` — exact data-flow, worked example, covered/uncovered counts.
- `result_audit.md` — WN18RR value reconciliation, query/coverage/chance checks,
  table-to-source traceability.
- `controlled_comparisons.md` — memory-policy and sparsity comparisons.
- `efficiency_report.md` — measured costs vs capacity metrics.
- `experiment_changelog.md` — chronological run/manuscript log.
