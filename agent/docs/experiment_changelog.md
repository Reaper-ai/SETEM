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
- **Priority batch completed (66 new validated runs):** `step13_continual_baselines`
  (28), `step14_tem_variations` (24), `step16_component_ablations` (14);
  all primary WN18RR arms now have 5 valid seeds 42--46.
- Five-seed WN18RR findings: `hopfield_fifo` Top-1|cov 0.5614±0.0854 >
  `reference_full` 0.4480±0.0786 (FIFO remains stronger; no competitive-
  allocation superiority claimed); `no_memory` and `budget_hebbian`
  0.0394±0.0561, `no_scale_match` 0.0533±0.0485, `no_gate_additive`
  0.1003±0.0575. Exact paired permutation tests on 5 seeds give a minimum
  two-sided p of 0.0625; 95% CIs are reported without claiming p<0.05.
- `rest` batch (Step 11 complex grid, Step 12a royal pedigrees, 28 runs)
  launched sequentially; completed seeds skipped.
- **`rest` batch completed (28 new validated runs).** Canonical registry now
  has 323 valid experiment-seed runs; all 63 primary multi-seed arms have
  five valid seeds 42--46. Only 8 one-seed exploratory sweep arms remain
  single-seed by design.
- **Efficiency extension completed:** `step19_efficiency.py` rerun with
  memory-capacity sweep (`cap_slots_64..1024`): stored MB 0.704→1.884 while
  query latency stays 0.411--0.422 ms and retrieval 57--60 $\mu$s.
- **Manuscript promoted:** `agent/docs/se_tem_draft.tex` → `paper/paper.tex`
  (SE-TEM rename, Related Work, auto-generated main and appendix tables
  via `\input`, figures, dedicated Discussion and Limitations, 9pt
  captions). Compiled `paper/paper.pdf`: 13 pages, zero undefined refs,
  zero overfull/underfull boxes.

## 2026-12-28 — Manuscript-only fixes (second protocol/number review)
- No new experiments. Fixed protocol contradiction in abstract, evaluation
  protocol section, and appendix: explicitly distinguishes Interpretation A
  (episodic retrieval of an observed context edge) from Interpretation B
  (generalisation with target edge absent); clarifies held-out shortcut vs
  final-hop training edge that defines coverage.
- Traced Table 1/3/4/5 WN18RR rows to exact source configs (`exp10`,
  `exp13`, `exp14`); Table 1 now labels each row's source config and gives
  covered/uncovered query counts.
- Derived all footnote seed counts from aggregation metadata (Tables 2--6:
  5 seeds 42--46), fixing the stale "3 seeds (42--44)" footnotes.
- Labelled Table 7 calibration seed sets explicitly (S10 five-seed primary
  vs S13/S14 three-seed diagnostic); retained single-seed qualifications on
  Tables 8 (KGE) and 9 (efficiency).
- Documented topology-mask provenance for seeds 45--46 (mask seed 45 vs
  42 at identical degree/density) in `result_audit.md` and paper appendix.
- Recompiled `paper/paper.pdf`: 14 pages, zero warnings/errors.

## 2026-12-29 — Uniform five-seed rerun (mask seed 42 everywhere)
- User rejected the topology-mask provenance caveat; instead reran seeds
  45/46 from canonical five-seed configs so `seeds[0]=42` yields an
  identical topology mask for all five seeds.
- Verified uniform `sigma_sw` across seeds 42--46: Stage 11 `3.4278`,
  Stage 13 `3.6477`, Stage 14 `3.6477`; Stage 12a completed with the
  canonical five-seed config.
- Chain stopped cleanly after Step 14 at user request (`STOPPED AFTER STEP
  14`); resumed `--phase remaining` to complete Step 16 (7 multi-seed
  arms seeds 45/46 + 8 sweep arms seeds 42--46), five-seed calibration
  (Step 17), five-seed KGE (Step 18), and five-seed efficiency (Step 19).
- Removed the provenance caveat from `paper/paper.tex`, `paper_tables.tex`,
  and `result_audit.md`; removed the `Seeds` column from all main and
  appendix tables; all metrics now mean $\pm$ SD over five seeds 42--46.
