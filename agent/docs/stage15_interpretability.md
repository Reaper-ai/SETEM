# Stage 15 — Mechanistic Interpretability & Neural Representation Suite

Status: ✅ COMPLETE — four checkpoint-agnostic analyses run on existing
Stage 10/11/13/14 checkpoints (plus one loud fallback training), demo
4.1 s / full 82 s, flagship 2×2 + appendix figure, W&B
`floral-dream-37`.

## 1. Motivation — from *what* to *how*

Stages 8–14 established *what* SW-ETEM achieves (zero-shot retrieval,
continual retention, ablation levers). None of them opened the model.
Stage 15 answers four mechanistic questions with publication-grade
diagnostics, computed **only from already-trained checkpoints** — no
training except one documented fallback:

| # | Question | Analysis |
|---|---|---|
| 1 | Does the recurrent state `g_t` form a *spatial* representation of the environment? | per-cell rate maps, Skaggs spatial information, rotation gridness |
| 2 | How does the EngramHopfield keep 5 sequential WN18RR tasks from colliding? | per-task slot-usage histograms, slot-key cosine matrix, Jaccard overlap |
| 3 | Does the confidence gate `α_t = σ(γ(c−τ))` actually know when retrieval will succeed? | AUROC(covered vs uncovered), ECE, α\|cov vs α\|miss, α–accuracy correlation |
| 4 | How fast does model-chained inference drift away from ground truth across hops? | per-hop cosine of guided vs chained readouts, attractor {0,2,3} |

All four live in `src/utils/interpretability.py` as checkpoint-agnostic
functions (model + plain data containers in, dict out; `torch.no_grad()`,
eval mode, no weight mutation):

- `compute_spatial_rate_maps(model, env, n_walks, walk_len, seed, …)`
  seeded exploration walks → mean `g_t` per lattice cell (NaN =
  unvisited), occupancy-weighted Skaggs bits/spike (rates rectified —
  signed activations break the log term), active-state fraction
  (`|g_t[i]| ≥ 0.1·max`), and rotation-based gridness (FFT
  autocorrelation → central annulus → corr at 30…180° → r60/r120/r180 −
  r30/r90/r150; runs on CPU, works for any map ≥ 5×5).
- `compute_engram_orthogonality(model, tasks, walk_len, snapshots=None)`
  exact per-stage memory snapshots when given (Stage 13 ckpts), else
  sequential binding replay on the model (caller snapshots/restores).
  Returns per-task slot-count deltas, a task × task slot-key cosine
  matrix (diagonal = within-task, self-pairs excluded) and Jaccard
  overlap of the task slot sets. **Set membership = each task's
  most-increased slots (top quartile of its delta, capped at slots it
  touched)** — "first activated in task k" saturates after E0/E1 because
  the slot bank fills within two tasks (see §5.2), leaving later rows
  empty; the most-used set keeps every task comparable.
- `compute_gate_calibration(model, queries)` collects
  (α, confidence, covered, correct) per query; AUROC is rank-based with
  average tie ranks (no sklearn); `α = σ(γ(c−τ))` is monotone in `c`
  when γ > 0, so AUROC(α) ≡ AUROC(c). Memory contract: a query carrying
  `walk_obs` resets memory and binds it; later queries reuse it.
- `compute_rollout_drift(model, queries, max_hops)` replays the
  ground-truth prefix per depth (guided) and, separately, lets the model
  pick its own intermediates with `cleanup()` after each readout
  (chained; identity at `attractor_steps=0`) — both compared to the
  TRUE entity at depth h. Relation-aware via `prefix_rels` /
  `entry_rel` / `edge_rel` callables.

Smoke test: `uv run python src/utils/interpretability.py` — all four
analyses on synthetic data, 0.3 s CPU, asserts shapes/ranges.

## 2. Checkpoint provenance (seed 42; printed per model in stdout)

| Analysis | Source stage | Arms | Notes |
|---|---|---|---|
| rate maps, grid gate | Stage 13 `grid` | sw_etem, engram_tem, random_sparse_etem | **random_sparse_etem is NOT a Stage-13 arm → FALLBACK-TRAINED here** under the exact Stage-13 grid protocol (30 epochs/stage × 6 stages, seed 42), cached at `results/stage15_interpretability/fallback/grid10x10_random_sparse_etem/`, banner printed loudly in stdout |
| rate maps | Stage 11 `complex_grid` | sw_etem, engram_tem, random_sparse_etem | 4-room 12×12 obstacle grid, env E6 |
| WN18RR gate | Stage 10 | sw_etem, sw_tem, vanilla_tem | Hebbian contrast arms |
| WN18RR gate | Stage 13 `wn18rr` | hopfield_transformer | memory-equipped control |
| orthogonality | Stage 13 `wn18rr` | sw_etem, hopfield_transformer | exact `ckpt_stage1..5` memory snapshots (E/active/ages/counts/step) |
| rollout drift | Stage 14 `wn18rr` | sw_etem_base / _attractor2 / _attractor3 | rel-aware: `n_relations = 23` (22 directed + jump), `rel_rank 64` |
| retention curves | Stage 10 `R` matrices | sw_etem, sw_tem, vanilla_tem | 5 seeds each; final row reproduces the official Stage-10 ACC exactly (0.0523 / 0.0262 / 0.0275 → curve endpoints 0.052 / 0.026 / 0.028) |

Everything else loads the existing `ckpt_stage{N}.pt` files; `memory`
from Stage 10 is absent (never checkpointed) so those models run with
fresh Hebbian M — correct for gate/retention questions, which is why the
Hebbian rows come from Stage 10 only for gate + R-curves.

## 3. Runner — `experiments/step15_interpretability.py`

Self-contained (the step runners are single-`main()` files, not
importable): source-config loader → deterministic mask/model builders
reproducing each source stage bit-exactly → `load_arm()` with graceful
fallback → four analysis drivers → 4 stdout tables → 2 figures →
`summary.json` → W&B tables/metrics/artifacts.

- **T1** Model | Mean Spatial Info | Active g_t Frac | Gridness Top-10 Mean
  (1a grid10×10, 1b multi-room)
- **T2** Model | Within-Task Slot Cos | Cross-Task Slot Cos | Off-Diag Slot Overlap
- **T3** Model | Gate AUROC (cov vs miss) | Mean α\|cov | Mean α\|miss |
  α-Accuracy Corr (3a grid, 3b WN18RR)
- **T4** Rollout Mode | Hop-1 Cos | Hop-2 Cos | Hop-3 Cos | Hop-4+ Cos

Figures: `experiments/plots/step15_interpretability.png` (2×2: a rate
maps of the 4 most informative units, b slot-key cosine heatmap + slot
utilization inset, c α distributions split by coverage + ROC inset
sw_etem vs sw_tem, d per-hop guided/chained drift with SEM bars) and
`experiments/plots/step15_engram_vs_hebbian.png` (appendix: retention
curves E0→E4 + Jaccard overlap heatmap).

Demo: `uv run python -c "import sys; sys.path.insert(0,'.'); from
experiments.step15_interpretability import main; main(demo=True)"` —
mock WN18RR graph + synthetic 10×10 grid, random-init models, W&B
disabled, fresh demo dir, **4.1 s** (< 60 s spec), exercises every
analysis, both figure builders, all four tables and the summary writer.

Full: `uv run python experiments/step15_interpretability.py` — **82 s**
(GPU), W&B `floral-dream-37`.

## 4. Results

### 4.1 Spatial rate maps (Table 1)

| Bench | Model | Mean Spatial Info | Active g_t Frac | Gridness Top-10 |
|---|---|---|---|---|
| grid10×10 | sw_etem | 1.3870 | 0.7783 | +0.0206 |
| grid10×10 | engram_tem | 1.4055 | 0.7791 | −0.0222 |
| grid10×10 | random_sparse_etem* | 1.3949 | 0.7725 | −0.0044 |
| multi-room | sw_etem | 1.4207 | 0.7850 | −0.0400 |
| multi-room | engram_tem | 1.4195 | 0.7770 | −0.0400 |
| multi-room | random_sparse_etem | 1.4069 | 0.7762 | −0.0546 |

\* fallback-trained (§2).

### 4.2 Engram slot orthogonality (Table 2, WN18RR E0→E4, snapshots)

| Model | Within-Task Slot Cos | Cross-Task Slot Cos | Off-Diag Slot Overlap |
|---|---|---|---|
| sw_etem | 0.0036 | 0.0084 | 0.0970 |
| hopfield_transformer | 0.0369 | 0.0377 | 0.0656 |
| vanilla_tem (Hebbian) | — | — | — (no slot memory) |

Slot-bank dynamics behind those numbers (sw_etem, per-stage count
deltas): E0 touches 190 slots (8,960 bindings), E1 66, then E2–E4 only
25/34/20 — the 256-slot bank fills within E0/E1 and later tasks
**reuse** the hot set (first-activated ownership would be
[190, 66, 0, 0, 0]; final `active = 256/256`).

### 4.3 Confidence-gate calibration (Table 3, n = 144 grid / 1,627 WN18RR)

| Bench | Model | AUROC (cov vs miss) | Mean α\|cov | Mean α\|miss | α–acc corr |
|---|---|---|---|---|---|
| grid10×10 | sw_etem | 0.7666 | 0.7872 | 0.6345 | +0.2131 |
| grid10×10 | engram_tem | 0.7503 | 0.8125 | 0.6718 | +0.3750 |
| grid10×10 | random_sparse_etem* | 0.8651 | 0.7658 | 0.5432 | +0.3058 |
| wn18rr | sw_etem | **0.8082** | 0.7134 | 0.3443 | +0.1346 |
| wn18rr | sw_tem (Hebbian) | 0.5681 | 0.2476 | 0.2272 | −0.0223 |
| wn18rr | vanilla_tem (Hebbian) | 0.5297 | 0.2328 | 0.2174 | −0.0698 |
| wn18rr | hopfield_transformer | 0.7906 | 0.1565 | 0.0998 | +0.1509 |

### 4.4 Multi-hop rollout drift (Table 4, WN18RR, t_ctx = 200, 5 tasks × 150 paths)

| Rollout Mode | Hop-1 | Hop-2 | Hop-3 | Hop-4+ |
|---|---|---|---|---|
| guided (prefix replay) | 0.0284 | 0.0157 | 0.0644 | 0.0190 |
| chained, attractor=0 | 0.0284 | 0.0107 | 0.0320 | 0.0121 |
| chained, attractor=2 | 0.0858 | 0.0141 | 0.0139 | 0.0139 |
| chained, attractor=3 | 0.0837 | 0.0130 | 0.0157 | 0.0195 |

**Design check:** guided curves are bit-identical across the three
attractor arms (max |Δ| = 0.00e+00) — `cleanup()` provably runs only
inside the chained loop, so the attractor arms differ *only* where
intended.

### 4.5 Continual retention, engram vs Hebbian (appendix figure)

Mean retention ACC per stage (Stage-10 `R`, 5 seeds):

| Model | E0 | E1 | E2 | E3 | E4 |
|---|---|---|---|---|---|
| sw_etem | 0.037 | 0.045 | 0.050 | 0.030 | **0.052** |
| sw_tem | 0.065 | 0.037 | 0.030 | 0.013 | 0.026 |
| vanilla_tem | 0.080 | 0.045 | 0.032 | 0.012 | 0.028 |

E0-specific retention: sw_etem ends 0.030 (flat from 0.037), vanilla_tem
collapses 0.080 → 0.006 by E2 (recovers to 0.028 as later tasks
re-read it), sw_tem 0.065 → 0.017.

## 5. Findings

**1. `g_t` is a place-like code, not a grid-cell code.**
Every arm on both grids carries ~1.39–1.42 bits/spike of spatial
information with ~78% of state units active, but rotation gridness of
the top-10 units is ≈ 0 (−0.05…+0.02): the recurrent state tiles the
environment with informative place-like fields and shows **no**
hexagonal autocorrelation structure. The interpretability question
"are these grid cells?" gets a documented *no* — the model reinvents
place fields, and the topology mask (small-world vs ER vs dense) does
not change the spatial content (info ranges only 1.39–1.42 across all
six models).

**2. Engram retention is slot separation + hot-slot reuse, not
slot-per-task partitioning.**
Slot keys stay near-orthogonal across all task pairs (within 0.004,
cross 0.008 ≈ 0 for sw_etem; hopfield 0.037/0.038) while the slot-sets
overlap only lightly (Jaccard off-diag 0.10 / 0.07). The bank fills in
E0/E1 and later tasks *reuse* the hot slots — so retention comes from
writing new keys into shared slots without perturbing old key geometry
(no catastrophic overwrite), which is exactly the interference-free
behaviour the appendix retention curves show for the engram arms
(flat 0.037 → 0.052) against the Hebbian decay (0.080 → 0.028).

**3. The confidence gate is calibrated iff a bound memory exists — a
memory-type dissociation inside one gate formula.**
On WN18RR, engram-equipped models rank coverage well (AUROC 0.81
sw_etem, 0.79 hopfield; α separates covered/uncovered by 2.1×:
0.71 vs 0.34) while the Hebbian arms sit at chance (0.57 / 0.53,
α–accuracy correlation ≈ 0, α stuck at 0.22–0.25 regardless of
coverage). The grid arms agree (0.75–0.87). So α_t is not a generic
uncertainty number: it tracks retrieval success only when there is a
structured memory to retrieve from — the gate and the engram co-adapt.

**4. Attractor cleanup fixes the first hop but does not arrest
compounding drift.**
Chained hop-1 cosine triples with 2–3 cleanup steps (0.028 → 0.086 /
0.084) yet hops 2–4 stay at ~0.014 — cleanup pulls the readout back to
stored attractors before the argmax snap, but the *picked* node still
walks off the true path and later hops are dominated by that error.
Guided prefix replay is non-monotone (0.028 → 0.016 → 0.064 → 0.019),
i.e. path prefixes of length 3 happen to reconstruct best — drift is a
property of the model's own choices, not of depth alone. This refines
Stage 14's "+29% chained" result: the attractor gain is real but
front-loaded at hop 1.

**5. (negative, documented) No hexagonal structure anywhere; Hebbian
gate is uninformative.** Two clean negatives: neither topology nor
memory produces grid-cell-like rotation scores, and without slot
memory the confidence gate carries no coverage signal — both now have
numbers instead of assumptions.

## 6. Files

- `src/utils/interpretability.py` — the four utilities + AUROC/ECE
  (numpy, no sklearn) + CPU smoke test (< 30 s).
- `configs/exp15_interpretability.yaml` — provenance table (sources,
  arms, seeds, final stages), fallback-training spec, analysis knobs,
  plot paths.
- `experiments/step15_interpretability.py` — runner (§3).
- `experiments/plots/step15_interpretability.png` — flagship 2×2.
- `experiments/plots/step15_engram_vs_hebbian.png` — appendix figure.
- `results/stage15_interpretability/{summary.json,
  fallback/grid10x10_random_sparse_etem/}`.
- `paper/paper.tex` (Appendix) + `agent/docs/full_report.md` — Stage-15
  results added per the every-stage Build Rule.
