# SE-TEM — Sparse Episodic Tolman–Eichenbaum Machine for Continual Relational Retrieval

**Author:** Gaurav Upreti · Indian Institute of Information Technology Una

> Formerly named SW-ETEM. The research pivot narrows the claim to sparse
> recurrent relational representations plus bounded episodic memory for
> **context-conditioned retrieval under continual learning**; see
> `agent/instructions/REVISION_v2.md` and the audits in `agent/docs/`.

## General introduction

Humans and animals can answer relational questions they have never been
directed to learn: given a pedigree or a knowledge graph traversed only by
local steps, they infer a held-out multi-hop relation. A natural account is
the entorhinal–hippocampal loop, in which medial entorhinal cortex maintains
an abstract recurrent state that integrates a walk, while the hippocampus
binds that state to particular observations in sparse, competitive ensembles.
The [Tolman–Eichenbaum Machine (TEM)](https://www.cell.com/cell/fulltext/S0092-8674(20)31391-X)
formalises this as a recurrent relational state coupled to a successor-style
memory that predicts the next observation.

**SE-TEM** is a memory-efficient realisation of TEM built around one central
research question:

> *Can a fixed-budget, sparse episodic memory integrated with recurrent
> relational representations improve retrieval of unseen relations under
> continual learning?*

Biology is a source of **design inspiration, not a claim of replication**.
The architecture combines four computational ingredients:

1. **Small-world sparse recurrent state** — a Watts–Strogatz mask
   (`ρ = 0.125`) over the relation-conditioned recurrent operator, cutting
   quadratic parameter cost. Sparsity itself, rather than the specific
   small-world wiring, drives the parameter savings: density-matched
   Erdős–Rényi controls perform comparably.
2. **Fixed-budget `k`-WTA Modern-Hopfield engram memory** — competitive
   prototype allocation for pattern separation, with top-`k` Hopfield
   attention for pattern completion instead of an unstructured Hebbian
   outer-product matrix that interferes and overwrites under continual learning.
3. **Scale-matched, confidence-gated readout** — explicit norm matching
   between the structural prediction and the retrieved memory so that a
   learned gate can genuinely mix the two channels; without it the gate
   pins shut and becomes a no-op.
4. **Low-rank multi-relational pathway** —
   `W_r = S ⊙ (U diag(v_r) Vᵀ)`, reducing relation parameters dramatically
   on vocabularies with hundreds of relations (e.g. 63,168 vs 31,129,600 on
   FB15k-237, 493× fewer).

### Architecture

![SE-TEM architecture: biological circuit mapping, core computational architecture, low-rank relation factorisation, and context-conditioned held-out-relation query protocol](paper/figure/se_etem_arch.png)

*(a) Biological inspiration and circuit mapping; (b) core SE-TEM
computational architecture; (c) multi-relational low-rank factorisation;
(d) zero-shot transitive generalisation task. Full-size image:
[`paper/figure/se_etem_arch.png`](paper/figure/se_etem_arch.png).)*

## What the experiments show

Evaluated under a strict zero-shot continual protocol — held-out relations
never appear in training or context walks — across five benchmarks (grids,
family trees, Wikidata royal pedigrees, WN18RR, FB15k-237):

- **Conditioned retrieval.** Where memory coverage is nonzero, SE-TEM
  exceeds chance by 9–50× on conditioned Top-1 (`Top-1 | cov`), with
  35–58% fewer active parameters than its dense counterpart. Raw Top-1 is
  bounded by coverage (5–7% on WN18RR / FB15k-237, ~20% on revealed grids),
  so both raw and conditioned accuracy are reported alongside query counts.
- **Continual baselines.** Upgraded GRU/Transformer controls with EWC,
  budget-matched experience replay, and a memory-equipped Transformer do
  not close the retrieval gap on grids or WN18RR — though **budget-matched
  replay outperforms SE-TEM on FB15k-237**, an honest boundary result.
- **Fit ≠ retrieval.** Validation MSE and held-out relational retrieval
 dissociate consistently: the best-fitting models are often average retrievers.
- **Component ablations.** Removing memory or the gate collapses conditioned
  retrieval; scale matching is required for the gate; fixed-budget Hebbian
  memory at identical float budget performs at chance on covered queries;
  competitive allocation, not merely the budget, matters. Relation rank must
  scale with vocabulary × state size.
- **Calibration.** The confidence gate detects *memory coverage*
  (AUROC ≈ 0.80–0.85) more reliably than *prediction correctness*
  (AUROC ≈ 0.51–0.69; ECE ≈ 0.27–0.29), and is near chance with Hebbian memory.
- **Multi-hop.** Guided-prefix retrieval is substantially solved
  (0.36–0.54 on covered queries across depths 2–5+), whereas autonomous
  per-hop chaining remains weak beyond the first hop — we do not claim
  general autonomous multi-hop reasoning.
- **Absolute KG anchor.** Standard filtered KGE baselines (TransE, ComplEx,
  RotatE) on WN18RR and FB15k-237 are reported in a separate section;
  their protocol differs from the continual episodic evaluation.

## Repository layout

| Path | Contents |
|---|---|
| `paper/paper.tex`, `paper/paper.pdf` | Main manuscript and compiled PDF |
| `paper/figures/`, `paper/figure/` | Architecture and data-driven result figures (`paper/make_figures.py`) |
| `agent/docs/full_report.md` | Comprehensive co-author report (all stages, protocols, tables) |
| `agent/docs/generated_tables.md` | Tables regenerated directly from per-seed raw logs |
| `agent/docs/stage*.md` | Per-stage narrative documentation |
| `agent/tools/aggregate_results.py` | Single aggregation script (mean±SD, 95% CI, paired permutation tests) |
| `agent/instructions/`, `agent/updates/` | Agent conventions, memory, revision notes, changelog |
| `configs/` | YAML experiment configurations |
| `results/src/` | Tracked source tree used at runtime (`PYTHONPATH=results`) |
| `experiments/` | Stage runners and figure/analysis scripts |
| `results/` | Per-seed raw `results.json`, checkpoints, and aggregated tables |

## Quick start

```bash
source /home/gaurav/Programming/TEM/.venv/bin/activate
PYTHONPATH=results python experiments/<stage_runner>.py
python paper/make_figures.py
python agent/tools/aggregate_results.py
```

Heavy experiment chains should be run **sequentially** with low priority and
thread caps (`OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10`) to avoid
memory pressure.

### W&B time-series telemetry

`src/utils/tracking.py` (runtime copy: `results/src/utils/tracking.py`)
provides `WandbTracker.log_series` and `TrainingCurveLogger`, which log
**per-epoch curves** on a single monotonic global-epoch step axis:

- `train/<name>/s<seed>/loss` — training MSE per epoch
- `train/<name>/s<seed>/top1` — next-observation Top-1 accuracy per epoch
- `val/<name>/s<seed>/{mse,cos,top1}` — validation fit and accuracy per epoch
- `continual/<name>/s<seed>/R_<k>_<j>` — continual-probe accuracy per stage
- `model/<name>/s<seed>/{acc,bwt}` and `zs/<name>/s<seed>/{top1,coverage}`

Per-epoch validation uses a small deterministic trajectory subset and
snapshots/restores memory so telemetry never perturbs training. Curves are
also saved to `training_curve` in per-seed `results.json` (or
`curves/<arm>_seed<seed>.json` for aggregation-only runners). Historical runs
can be backfilled as per-stage curves with
`PYTHONPATH=results python agent/tools/backfill_wandb_curves.py --dry-run`
(then `--mode online` to upload).

## Documentation

- [Paper (TeX)](paper/paper.tex) · [Compiled PDF](paper/paper.pdf)
- [Full project report](agent/docs/full_report.md)
- [Generated result tables](agent/docs/generated_tables.md)
- [Documentation index](agent/docs/README.md)
- [Changelog](agent/updates/CHANGELOG.md)
