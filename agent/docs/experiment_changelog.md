# Experiment changelog (REVISION_v2)

Chronological log of every run batch, correction, and manuscript change.
Raw metrics always live under `results/stage*/**/*_seed*/results.json`;
`agent/docs/experiment_registry.csv` is the canonical row-level manifest.

## 2026-12-28 — Phase 0: experiment registry
- Built `agent/tools/build_experiment_registry.py`; generated
  `agent/docs/experiment_registry.csv` (233 rows) and
  `agent/docs/experiment_registry.md`.
- Validated 229 training experiment-seed runs (zero invalid): `R` matrix,
  `stage_losses`, finite `val_mse`/`val_cos`/`acc`/`bwt`/`active_params`,
  and checkpoint presence where applicable.
- Identified 3-seed primary arms needing seeds 45/46. Target standard:
  five seeds 42--46. One-seed capacity/rank/constant-blend sweeps remain
  labelled exploratory.

## 2026-12-28 — Phase 1: protocol audit
- Audited data generation and evaluation code in `results/src/data/*.py`
  and `experiments/step*.py`; wrote `agent/tools/protocol_audit.py`,
  `agent/docs/protocol_audit.md`, `agent/docs/protocol_audit.json`.
- Verified coverage definitions against code; no evaluation-code change
  required. Covered queries have their final-hop edge in the context walk
  and are answerable by direct associative lookup from episodic memory;
  uncovered queries require learned relation-conditioned generalisation.
- Worked example generated from real WN18RR dataset (task 0, seed 42).
- Terminology narrowed to "context-conditioned retrieval of held-out
  relations".

## 2026-12-28 — Phase 2: result audit & table generation
- Wrote `agent/tools/audit_results.py` and `agent/docs/result_audit.md`.
- Reconciled WN18RR conditioned Top-1: 0.4444 (Stage 10 relation-blind,
  5 seeds), 0.4687 (Stage 10/13 relation-blind, shared seeds 42--44,
  bit-identical per-seed values), 0.4735 (Stage 14 relation-aware dense
  pathway, seeds 42--44). Coverage per seed identical across all three.
- Wrote `agent/tools/generate_paper_tables.py` emitting
  `agent/docs/paper_tables.tex` directly from
  `results/aggregated_tables.json` (no manually copied values).

## 2026-12-28 — Phase 3A: five-seed completion (in progress)
- Built `agent/tools/run_missing_seeds.py`: sequential, low-priority,
  thread-capped driver for missing seeds 45/46 only; W&B logged offline.
- Fixed driver to call `main(config_path)` directly (runners hardcode
  `CONFIG_PATH` in `__main__`, so CLI config arguments were ignored).
- Priority batch launched: `step13_continual_baselines`,
  `step14_tem_variations`, `step16_component_ablations` (7 multi-seed
  WN18RR arms). Completed seeds are skipped; no completed seed rerun.
- `step19_efficiency.py` extended with memory-capacity latency/storage
  sweep (`cap_slots_64..1024`), pending execution after training chain.
