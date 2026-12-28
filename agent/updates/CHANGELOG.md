# SW-ETEM Changelog

All notable changes to the project.

## [Unreleased] — 2026-12-09

### Added
- Project skeleton: configs/, src/, experiments/, agent/
- Agent memory folder with instructions and conventions
- W&B tracking utility design
- Config-driven experiment pattern (no CLI args)
- uv-based package management (no requirements.txt)

### Stage 1 Complete — commit 3fb23b9
- `src/utils/tracking.py` — WandbTracker class
- `src/utils/metrics.py` — zero-shot acc, BWT, FLOPs, sigma_SW
- `src/data/tiny_grid_world.py` — multi-env grid generator with held-out edges
- `experiments/step1_explore_data.py` — config-driven experiment with W&B logging
- Configs: wandb.yaml, tiny_grid.yaml, exp1_explore_data.yaml
- Verified: 25 states, 40 edges, 8 held out, 100+20 trajectories, W&B synced

### Stage 2 Complete — 2026-12-08
- `src/topology/small_world.py` — Watts-Strogatz mask + Erdős-Rényi control + σ_SW
- `experiments/step2_explore_small_world.py` — β and k sweep with W&B
- Config: exp2_small_world.yaml
- Verified: β=0.1, k=4 → σ_SW=1.27; β=0.1, k=6 → σ_SW=1.57

### Stage 3a Complete — 2026-12-08
- `src/memory/hebbian_std.py` — standard TEM Hebbian memory M_t
- `experiments/step3_explore_engrams.py` — binding, interference, decay sweep
- Config: exp3a_hebbian.yaml
- Verified: single binding cos=1.000; 10 pairs avg=0.756; γ=0.99 retention=0.667

### Stage 3b Complete — 2026-12-08
- `src/memory/engram_hopfield.py` — k-WTA + Modern Hopfield engram memory
- `experiments/step3b_explore_engram_hopfield.py` — allocation, retrieval, continual learning
- Config: exp3b_engram.yaml
- Verified: retrieval cos=1.000; completion 0.915→1.000; Env A retained after Env B

### Stage 4 Complete — 2026-12-08
- `src/models/tem_core.py` — TEM with pluggable memory + topology
- `experiments/step4_train_vanilla_tem.py` — training loop with W&B
- Config: exp4_tem_core.yaml
- Verified: loss 1.049→0.968; σ_SW=2.15; 2048 params; gradient flows

### Stage 5 Complete — 2026-12-08
- `src/models/baselines.py` — GRU & Transformer baselines
- `experiments/step5_ablation_runner.py` — full model comparison
- Config: exp5_baselines.yaml
- Added ω metric to small-world topology
- Results: Transformer best (cos=0.514), TEM most efficient (2048 params)

### Stage 6 Complete — 2026-12-08 — Ablation study
- `experiments/step6_ablation_variants.py` — 6 TEM variants + 2 baselines,
  3 seeds each, plus analytical Bayes/linear prediction ceilings
- Config: exp6_ablation.yaml
- Doc: `agent/docs/stage6_ablation.md`
- Plot: `experiments/plots/step6_ablation.png`

#### Fixed (bug) — ω used the wrong reference
- `compute_sigma_sw` → `compute_small_world_metrics`, ω now uses
  **C_latt** (ring lattice) instead of C_rand: ω = L_rand/L − C/C_latt ∈ [−1, 1]
  (old: β=0 gave ω = −2.76, impossible; NetworkX/Telesford definition)
- Added **SWI ∈ [0, 1]** (Neal 2017): the requested 0-to-1 metric,
  SWI = [(L−L_latt)/(L_rand−L_latt)]·[(C−C_rand)/(C_latt−C_rand)]
- Added `ring_lattice_mask()` (β=0 Watts-Strogatz) as the lattice reference
- `SmallWorldResult` now carries ω, SWI, C_latt, L_latt
- step2 experiment logs/plots σ, ω, SWI vs β (2×3 figure)

#### Fixed (bug) — dataset not reproducible
- `src/data/tiny_grid_world.py`: `torch.randn` ignored `seed`, so every run
  generated different observations. Now uses a local `torch.Generator`
  seeded with `seed` → identical datasets across runs.

#### Changed — TEM prediction recipe (diagnosed cause of low cosine)
- `TEMCore` gains `bind_mode`, `memory_hint_weight`, `normalize_pred`,
  `reset_memory()`; engram uses hetero-associative `[key; value]` slots
  in successor mode
- Root causes of TEM's low cosine (all confirmed by probes):
  1. loss back-propagated only the last timestep → full-sequence loss
  2. prediction L2-normalized to ‖1‖ vs targets ‖x‖ ≈ 4 → `normalize_pred: false`
  3. memory hint retrieved x_t (cos(x_t, x_{t+1}) ≈ 0) → successor binding
- TEM val cosine 0.085 → 0.34–0.36 at unchanged 2,048 params

### Stage 7 Complete — 2026-12-09 — Zero-shot held-out edges + continual
- `configs/exp7_zeroshot_continual.yaml` — 4 envs (E0–E2 continual, E3
  novel ZS test), 3 seeds, t_ctx sweep [10, 20, 40], strict + revealed
  conditions, 7 model variants, fixed Stage-6 TEM recipe
- `experiments/step7_zeroshot_continual.py` — one sequential E0→E1→E2 run
  per model/seed (no replay) yields both evaluations: R[k][j] probe matrix →
  ACC/BWT, and ZS held-out-edge retrieval on E3. Two formatted tables
  (spec-format strict + revealed control), hit-provenance analysis, W&B
  logging, 4-panel plot
- Doc: `agent/docs/stage7_zeroshot_continual.md`
- Plot: `experiments/plots/step7_zeroshot_continual.png`

#### Added — `TEMCore.retrieve_from_memory(g_t)`
- Clean API for memory-only readout (no `W_out` term), factored out of
  `predict_observation`; used by the Stage-7 ZS query. Probe evidence: on
  covered queries pure retrieval = 2/2 correct while the trained
  `W_out·g + 0.25·mem` = 0/16 — λ=0.25 lets the learned projection drown
  the memory hint.

#### Findings — strict protocol is information-theoretic chance
- Held-out `(u→v)` appears nowhere (absent from `adj_train` in every env
  AND never traversed by the strict walk; rooms are random vectors) → all
  five TEM variants score ZS Top-1 0.000–0.021 vs chance 0.040, continual
  ACC ≈ chance, BWT ≈ 0.
- GRU (0.146) / transformer (0.083) exceed chance — but hit-provenance
  attribution shows this is a **label-space artifact, not generalization**:
  reshuffled per-env observations mean a held-out transition in E3's label
  space is often a legal trained transition in env k's label space.
  E0 (first stage) map explains **0** hits for every model; E2 (last stage,
  weight recency) explains 10 of 12 attributable baseline hits.
  Printed with every run as the `STRICT hit provenance` table.

#### Findings — revealed (online-binding) condition discriminates
- engram_tem: Top-1|covered = 0.509, ZS t40 = 0.229 (best of any model)
- Continual ACC (revealed): TEM 0.097–0.208 vs baselines 0.028–0.035 (3–6×);
  sw_etem leads at 0.208. Coverage of held-out queries = 0.396 at t_ctx=40.

#### Changed — measurement must not perturb the continual run
- R-probes reset/bind TEM memory, so `snapshot_memory`/`restore_memory`
  copy the bound memory (Hebbian `M` or Engram slots) around every probe
  batch. `deepcopy` is unusable: TEM's `g_t` carries a grad graph.

### Stage 7.5 Complete — 2026-12-10 — Confidence-gated memory readout
- `src/memory/{hebbian_std,engram_hopfield}.py` — `retrieve()` now returns
  `(value, confidence)`; confidence = peak attention `max softmax(β E q̃)`
  (Engram, 0 when empty) / `‖Mᵀĝ‖/‖M‖_F` clamped to [0,1] (Hebbian). Both
  demos assert match > mismatch (0.998 vs 0.984; 0.498 vs 0.194).
- `src/models/tem_core.py` — `readout_mode: "fixed" | "gated"` (default
  `"gated"`): `α = σ(γ_gate·(c − τ))`, `x̂ = (1−α)·W_out·g + α·mem`.
  `γ_gate`, `τ` are learnable scalars registered in **both** modes (2,050
  params; gradient only in `gated`). Metadata gains `gate_alpha`,
  `confidence`, `scale_ratio`. `scale_match: bool` rescales the memory
  term to `‖W_out·g‖` before blending (either mode). Stages 4–7 pinned to
  `readout_mode: "fixed"` so published numbers stay reproducible.
- `configs/exp7b_gated_readout.yaml` + `experiments/step7b_gated_readout.py`
  — 2×2 factorial benchmark: 4 TEM variants × {fixed, gated,
  fixed_matched, gated_matched} × 3 seeds, exact Stage-7 protocol, Tables
  A–D (headline metrics, factorial effects, ACC/BWT, achievable-gate
  curve), gate-scalar table, 9-panel plot. All 17 `retrieve()` call sites
  updated to the tuple return.
- Doc: `agent/docs/stage7b_gated_readout.md` (incl. §4.5 mechanism probes)
- Plot: `experiments/plots/step7b_gated_readout.png`

#### Findings — spec gate closes (negative result), scale-matched gate wins
- Raw blend is scale-asymmetric: ‖W_out·g‖ = 2.0–6.5 × ‖mem‖, so any
  weight < 1 leaves the readout projection-dominated (the actual dilution
  behind Stage 7's λ = 0.25 collapse).
- `gated − fixed` = **+0.000 Top-1|cov for all 4 variants**: τ learns to
  1.16–1.26, above the eval confidence range → α = 0.01–0.09. Direction is
  right though: α|cov > α|miss in every variant (~1.5×).
- Root cause (probes): training-time corr(α*, confidence) = 0.17 (stale
  accumulated memory) vs 0.43–0.90 at eval on fresh-walk memory; and
  cos(W_out·g, y) = −0.199 at eval — the fallback channel is
  anti-correlated with the target.
- **Scale matching unblocks the gate**: τ → 0.10–0.80, α → 0.07–0.86;
  gate effect at matched scale = +0.343 (engram), +0.120 (sw_etem),
  +0.056 (sw), −0.083 (vanilla).
- **engram_tem/gated_matched: Top-1|cov 0.398±0.107** (7× raw arms, above
  its own pure-mem channel 0.188), ZS Top-1 0.167 (4× chance), continual
  ACC **0.181** (= Stage 7's pure-memory ACC), BWT 0.000.
  sw_etem/gated_matched: Top-1|cov 0.269, ACC **0.188** (best in benchmark).
- Blend beats both endpoints: achievable curve — matched α=0.75 → 0.266 vs
  projection 0.069 / memory 0.286; learned gated_matched lands on its curve.

### Stage 8 Complete — 2026-12-10 — 10×10 scale-up, sparsity savings, MLP head
- `src/models/tem_core.py` — `proj_type: "linear" | "mlp"` (+ `proj_hidden`,
  default `max(n_g/2, n_x)`): the MLP **replaces** `W_out` with a compact
  2-layer GELU head `Linear(n_g,h) → GELU → Linear(h,n_x)`; a new
  `project(g_t)` helper hides the decoder difference so `predict_observation`,
  the confidence gate and the `scale_match` norm ratio are identical for both.
  New constructor args `engram_top_k`. Default stays `linear` (Stages 4–7.5
  unaffected). Demo Test 9 covers params/grads/scale_match/default guard.
- `src/memory/engram_hopfield.py` — `retrieve(cue, top_k=None)`: restrict the
  Modern-Hopfield attention to the `top_k` best-matching active slots and
  renormalize (Stage 8 uses 12 of 128 slots — a soft average over all 128
  dilutes the recall and drags confidence toward `1/N_active`). `None`
  preserves the exact Stage-3b…7.5 behaviour (guard test). `TEMCore` forwards
  the flag on both engram retrieval paths.
- `src/utils/tracking.py` — `WandbTracker.log_table()` (wandb.Table).
- `configs/exp8_grid10x10.yaml` + `experiments/step8_grid10x10_scale.py` —
  10×10 grid (100 states, 36 held-out edges → 72 directed queries, chance
  1/100), obs_dim 32, n_g 128, topology k=16 (ρ = 0.125), engram 128 slots /
  k-WTA 8 / top_k 12, 8 envs (E0–E5 continual, E6–E7 novel ZS pooled → 144
  queries), context {50,100,200} / headline 100, R probes revealed-only
  (Stage 7: strict = information-theoretic chance), budget 30 epochs × 24
  traj × 30 steps × 6 stages. **9 arms × 3 seeds** = the 7 required models
  (all `gated_matched`) + `engram_tem_mlp` / `sw_etem_mlp` (the `proj_type`
  ablation). Prints unified table, ZS sweep, gate table, MLP-delta table and
  sparsity accounting; 2×2 plot; all of it logged to W&B.
- Doc: `agent/docs/stage8_grid10x10.md`
- Plot: `experiments/plots/step8_grid10x10.png` (Pareto / ZS-vs-context /
  retention curves / gate α)
- W&B: vital-durian-22 (oovxuxmk), tags stage8/scale/10x10/sparsity/
  mlp-projection/zero-shot/continual/tem — 1,885 s (31 min) for 27 trainings

#### Findings — unified table (revealed; R t=200, ZS t=100, chance 0.010)
| Model | Active Params | ρ | Val MSE | Val Cos | ZS Top-1\|cov | ACC | BWT |
|---|---|---|---|---|---|---|---|
| vanilla_tem | 24,578 | 1.000 | 1.053±0.003 | 0.169±0.003 | 0.013±0.018 | 0.007±0.002 | −0.002 |
| random_sparse_tem | 10,314 | 0.129 | 1.014±0.003 | 0.183±0.003 | 0.000±0.000 | 0.007±0.002 | −0.006 |
| sw_tem | 10,242 | 0.125 | 1.008±0.003 | 0.186±0.004 | 0.013±0.018 | 0.007±0.002 | −0.005 |
| engram_tem | 24,578 | 1.000 | 1.039±0.007 | 0.246±0.002 | **0.518±0.016** | 0.132±0.013 | −0.009 |
| **sw_etem** | **10,242** | **0.125** | **0.974±0.007** | **0.255±0.002** | 0.492±0.050 | 0.140±0.013 | +0.001 |
| gru | 29,152 | 1.000 | 1.324±0.009 | 0.101±0.010 | 0.013±0.018 | 0.010±0.005 | +0.007 |
| transformer | 103,904 | 1.000 | **0.916±0.021** | **0.437±0.013** | 0.013±0.018 | 0.011±0.006 | +0.007 |
| engram_tem_mlp | 30,818 | 1.000 | 1.054±0.016 | 0.243±0.006 | 0.477±0.149 | **0.146±0.019** | +0.002 |
| sw_etem_mlp | 16,482 | 0.125 | 0.989±0.008 | 0.250±0.004 | 0.510±0.051 | 0.139±0.017 | +0.002 |

- **Scale holds:** engram arms Top-1|cov 0.477–0.518 (≈50× chance), ACC
  0.132–0.146 (13–15× chance), BWT ≈ 0 with flat E0→E5 retention curves;
  every Hebbian arm and both baselines at chance. Stage-7.5's 0.509 on
  covered queries reproduces as 0.518.
- **Sparsity is free (slightly better):** sw_etem banks **58.3% fewer
  active params** (10,242 vs 24,578 at ρ=0.125 → 1/8 of the W_a FLOPs)
  than dense engram_tem while *improving* Val MSE (−0.065) and Val Cos
  (+0.009), with ZS and ACC inside seed noise. random_sparse ≡ sw at
  ρ≈0.13 → being sparse is what matters, not the WS pattern.
- **MLP head is a wash:** Δ active +6,240 (+25.4%), ΔVal MSE +0.014 in
  both pairs, ΔZS Top-1|cov −0.041 / +0.018 and ΔACC +0.014 / −0.001 —
  all inside the 0.016–0.149 seed std. Linear `W_out·g` stays the default;
  the structural channel is essentially linear (Stage 6's linear ceiling).
- **Transformer fits, does not retrieve:** best Val MSE/Cos (0.916/0.437)
  yet chance ZS Top-1|cov (0.013) and ACC (0.011) — the Stage-6/7 split
  between i.i.d. fit and held-out-edge retrieval survives 4× scale.
- **Gate discriminates everywhere** (α|cov > α|miss, Δα +0.023…+0.233) but
  only the engram arms open it (α 0.60–0.71, τ 0.11–0.27). Hebbian arms
  stay shut: τ≈0.59 against c≈0.16 because the Hebbian confidence
  `‖Mᵀĝ‖/‖M‖_F` shrinks as 6 stages of bindings accumulate → readout stays
  ~90% projection, which is at chance on held-out edges.
- **Strict = chance for all models** (0.000–0.009 vs 0.010); no
  label-space-artifact hits (expected false hits ≈ 1.4 per 144 queries).
- Coverage t50/t100/t200 = 0.116/0.197/0.303; raw Top-1 tracks it
  (engram_tem 0.058 → 0.104 → 0.150) while Top-1|cov stays 0.40–0.56.
- Hebbian collapse at scale (hypothesis, not yet probed): γ=0.9 decay vs
  100–200-step walks (0.9⁵⁰ ≈ 0.005 by query time) + single-matrix
  capacity — pure-mem Top-1 0.023–0.030 vs engram 0.093–0.106.
- Val protocol change (deliberate, documented): memory reset and re-bound
  ONLINE (`bind=True`) while scoring, per trajectory, averaged over E0–E5
  (Stage 6 scored `bind=False` on an accumulating memory) so Val MSE is
  comparable to the online-binding zero-shot protocol.

### Stage 9 Complete — 2026-12-14 — family trees (non-spatial relational graphs)
- `src/data/family_tree.py` — multi-family directed kinship graphs: 8
  families (E0–E5 continual, E6–E7 novel ZS), depth 4, **36 individuals
  each** (deterministic: cross-family pairing retries the shuffle,
  best-of-64, keeping the attempt with fewest forced marry-ins; a single
  greedy order could inflate a tree to 42 and overrun the 40-vector obs
  pool). One relational algebra shared by every family; observations =
  i.i.d. pool vectors **reshuffled per family** (chance Top-1 = 1/36 =
  0.028). 10 directed relations: walked base `parent/child, spouse,
  sibling, self_stay`; **held-out transitive shortcuts**
  `grandparent/grandchild, uncle_aunt/niece_nephew, cousin` verified
  absent from the walk graph (consanguineous-marriage edge cases
  filtered). Guided-prefix queries — model receives the ground-truth
  base path and predicts the FINAL base hop: `[x, line] → parents(line)`
  (grandparent, 12/fam), `[x, line] → siblings(line)` (uncle_aunt,
  12/fam), `[x, line, s] → children(s)` (cousin, 48/fam); collision-free
  by construction (grandparent/uncle split by parity; cousin prefixes
  distinct). Trajectories generated in a **second pass** so data is
  identical regardless of trajectory budget. Demo asserts every
  invariant (30–40 nodes, self loops, prefix hops walkable, shortcuts
  held out, prefixes collision-free, distinct observations).
- `configs/exp9_family_trees.yaml` + `experiments/step9_family_trees.py` —
  Stage-8 winning TEM recipe (n_g 128, k=16 → ρ=0.125, engram 128/8/
  top_k 12, gated + scale_match, proj linear), context {50,100,200} /
  headline 100, budget 30 epochs × 24 traj × 30 × 6 stages. **8 arms × 3
  seeds = 24 trainings**: the 7 required models plus
  `random_sparse_etem` (ER + engram), an added control so `sw_etem` vs
  `random_sparse_etem` isolates the WS **pattern** at fixed memory —
  without it the headline comparison would mix memory type with mask
  pattern. Prints unified table, per-relation breakdown (grandparent /
  uncle_aunt / cousin + coverage + model-chained diagnostic + pure-mem /
  proj channels) and the 2×2 pattern×memory table; 2×2 plot (by-relation
  bars / walk scaling / retention / 4-arm comparison); W&B tables +
  artifact. A model-chained channel (model picks its own intermediate
  nodes, no ground-truth anchoring) is reported as a stricter
  composition diagnostic.
- Doc: `agent/docs/stage9_family_trees.md`
- Plot: `experiments/plots/step9_family_trees.png` (a: ZS by relation,
  b: context-walk scaling, c: retention E0→E5, d: 4-arm 2×2)
- W&B: grateful-tree-24 (juiztobk), tags stage9/family-trees/relational/
  transitive-inference/zero-shot/continual/sparsity/tem — 1,280 s (21
  min) for 24 trainings

#### Findings — unified table (ZS t=100 pooled E6+E7, R t=200, chance 0.028)
| Model | Active Params | ρ | Val MSE | Val Cos | ZS Transitive Top-1 | ACC | BWT |
|---|---|---|---|---|---|---|---|
| vanilla_tem | 24,578 | 1.000 | 1.132±0.003 | 0.098±0.003 | 0.144±0.009 | 0.088±0.003 | −0.075±0.004 |
| random_sparse_tem | 10,314 | 0.129 | 1.078±0.003 | 0.123±0.002 | 0.211±0.003 | 0.094±0.004 | −0.133±0.006 |
| sw_tem | 10,242 | 0.125 | 1.079±0.002 | 0.122±0.002 | 0.206±0.003 | 0.097±0.002 | −0.122±0.018 |
| engram_tem | 24,578 | 1.000 | 1.091±0.004 | 0.143±0.001 | 0.220±0.009 | **0.248±0.014** | **−0.016±0.030** |
| **sw_etem** | **10,242** | **0.125** | 1.053±0.003 | 0.149±0.002 | **0.252±0.026** | 0.221±0.029 | −0.037±0.062 |
| random_sparse_etem | 10,314 | 0.129 | **1.051±0.003** | **0.151±0.003** | 0.229±0.040 | 0.221±0.027 | −0.056±0.040 |
| gru | 29,152 | 1.000 | 1.464±0.014 | 0.049±0.005 | 0.111±0.015 | 0.097±0.032 | −0.069±0.019 |
| transformer | 103,904 | 1.000 | **0.129±0.094** | **0.928±0.055** | 0.109±0.017 | 0.088±0.017 | −0.169±0.026 |

- **Relational pillar holds off the plane:** every arm beats chance on
  guided-prefix transitive queries (4–9×); engram TEM leads at ZS
  0.220–0.252 and ACC 0.221–0.248 (8–9× chance). After base
  parent/sibling/spouse walks on *novel* families, models support
  grandparent/uncle_aunt/cousin targets that were never walked.
- **Sparsity still free:** sw_etem banks **58.3% fewer active params**
  than dense engram_tem (10,242 vs 24,578) with better Val MSE (−0.038)
  / Val Cos (+0.006) and the best pooled ZS (+0.032, ~1σ); ACC dips
  −0.027 (~1σ). Everything but ACC favors sparse.
- **WS pattern ≈ ER at fixed memory (deconfounded 2×2):** sw_etem vs
  random_sparse_etem ΔZS +0.023 (std 0.026/0.040), ΔACC 0.000, ΔVal MSE
  +0.002; Hebbian side ΔZS −0.005, ΔACC +0.003 — all inside noise. The
  Stage-8 "being sparse matters, the pattern doesn't" conclusion
  replicates on hub-and-cluster data, the very geometry WS mirrors.
- **Engram drives retention, not topology:** BWT engram −0.016…−0.056 vs
  Hebbian −0.122…−0.133 vs transformer −0.169; retention curves flat/rising
  E0→E5 for engram arms only.
- **Transformer fits, does not retrieve (again):** Val MSE 0.129 / Cos
  0.928 — 10× better than all arms — yet ZS 0.109, ACC 0.088, worst BWT.
  The fit-vs-retrieve split is architecture-level, not geometry-level.
- **Per-relation:** cousin easiest for all arms (0.125–0.312), uncle_aunt
  mid, grandparent hardest (Hebbian sparse = 0.000, engram 0.153–0.194);
  engram's advantage concentrates where anchoring context is thinnest.
- **Model-chained composition at chance for all 8 arms** (0.023–0.083 vs
  0.028): without the ground-truth prefix, autonomous multi-hop chaining
  collapses — the open problem this stage surfaces.
- **Context scaling flat:** a 50-step walk already covers most of a
  36-node family → ZS saturated at t=50 (0.21–0.26 engram), noise-level
  drift to t=200 (0.25–0.29); unlike the 10×10 grids, longer walks buy
  little on small families.
- Coverage t=100 = 0.618 (final hop is a base edge — far more
  supportable than Stage 8's held-out-edge protocol at 0.197).

### Stage 10 Complete — 2026-12-15 — real WN18RR knowledge graph (K=5 continual, Kaggle)

**Added**
- `src/data/wn18rr_continual.py` — WN18RR loader (HF
  `KGraph/WN18RR` → `VLyb/WN18RR` → `d1egoprog/WN18RR` fallbacks,
  offline `data/wn18rr_cache.npz` after first download), BFS frontier
  partition into K=5 **disjoint connected** 1,000-entity tasks,
  15% holdout by seeded Tarjan-bridge-constrained pair removal (both
  directed forms together; every held-out edge keeps an alternate train
  path; measured 13.5%), 22 directed relations (11 × {fwd, inv}) +
  `jump_reset` teleport walks, guided-path collision-free link queries,
  budget-independent two-pass trajectories, mock fallback
  (`use_mock_graph: true`) for <30 s demos.
- `configs/exp10_wn18rr.yaml` — n_g 256, k=32 (ρ=0.125), engram
  256/16/top_k 16 (β=0.1), gated + scale_match + linear proj, 8 arms,
  seeds [42–46], holdout 0.15, p_jump 0.15, max_prefix_len 8, HF ids.
- `experiments/step10_wn18rr_kaggle.py` — 8-arm × 5-seed sequential
  runner: per-stage checkpoints (`ckpt_stage1..5.pt` = model + optimizer
  + R) + `results.json` resumption, W&B (auto-offline on Kaggle),
  unified table + 2×2 tables + `experiments/plots/step10_wn18rr.png`,
  `summary.json`; demo mode (<60 s) asserts all 3 resume paths.
- `scripts/package_kaggle.py` + `kaggle_runner.py` →
  `dist/sw_etem_kaggle.zip` (1.1 MB: src/, configs/, runner, cache,
  README) — verified by running the demo from the extracted bundle
  (40 s).
- `uv add datasets` (HF loader).
- .gitignore: `results/`, `data/*.npz` (regenerable, never committed).

**Results** — 40 model-seeds, chance Top-1 = 0.0012, W&B
fallen-cosmos-26 (dtpym0ts), 3,722 s CPU:

| Model | Active Params | ρ | Val MSE | Val Cos | ZS Link Top-1 | ACC | BWT |
|---|---|---|---|---|---|---|---|
| vanilla_tem | 98,306 | 1.000 | 1.0250 | 0.1458 | 0.0323 | 0.0275 | −0.0306 |
| random_sparse_tem | 41,018 | 0.126 | 1.0166 | 0.1149 | 0.0313 | 0.0260 | −0.0311 |
| sw_tem | 40,962 | 0.125 | 1.0156 | 0.1167 | 0.0309 | 0.0262 | −0.0303 |
| engram_tem | 98,306 | 1.000 | 1.0219 | 0.1610 | 0.0572 | 0.0502 | −0.0109 |
| **sw_etem** | **40,962** | **0.125** | **1.0032** | 0.1438 | **0.0597** | **0.0523** | −0.0089 |
| random_sparse_etem | 41,018 | 0.126 | 1.0033 | 0.1427 | 0.0573 | 0.0505 | −0.0061 |
| gru | 33,280 | 1.000 | 1.2363 | 0.0332 | 0.0337 | 0.0284 | −0.0710 |
| transformer | 108,032 | 1.000 | 1.2120 | 0.0609 | 0.0391 | 0.0339 | −0.0509 |

(5 seeds each; ±std in `agent/docs/stage10_wn18rr.md`)

**Findings**
- **The recipe transfers to a real knowledge graph:** every arm beats
  chance 26–50×; sw_etem leads with ZS 0.0597 (50× chance) and ACC
  0.0523 (43×) using 58.3% fewer active params than dense engram_tem —
  sparsity stays free on heterogeneous multi-relational structure.
- **Supportability replicates:** Top-1 on covered queries (final hop
  observed in walk) = 0.41–0.44 for engram arms (~350× chance) vs
  0.05–0.06 Hebbian, 0.01–0.05 baselines.
- **WS pattern ≈ ER for the third stage running** (grids, family trees,
  WN18RR): ΔZS +0.0025, ΔACC +0.0017 — all ≪ seed σ. Sparse matters,
  pattern doesn't.
- **Fit-vs-retrieve split inverts → Stage-9 claim retracted as
  architecture-level:** on i.i.d. 64-dim observations the baselines fit
  *worst* (GRU Val MSE 1.236, transformer 1.212 vs TEM 1.003–1.025);
  with 16 trajs/task they memorize (train→val gap 0.55) while TEM
  generalizes (0.20). The transformer's Stage-9 dominance was a property
  of smooth relational structure, not of the architecture.
- **Context scaling separates memory types:** engram arms climb with
  t_ctx (0.0398 → 0.0597 → 0.0626 at t=100/200/400, tracking coverage
  0.023/0.062/0.114); Hebbian/baselines flat (0.031–0.041).
- **Model-chained composition clears chance for the first time**
  (Stage 9: at chance): 0.014–0.023 = 12–19× chance at t=200, still
  2–3× below guided-prefix; best chainer is vanilla_tem, not engram.
- Engram drives retention: BWT engram −0.006…−0.011 vs Hebbian −0.030
  vs transformer −0.051 vs GRU −0.071; blend beats both endpoints
  (0.0597 vs pure-mem 0.0375 vs pure-proj 0.0414).
- Checkpoint/resume verified 3 ways (full skip, eval-only from
  `ckpt_stage5` with identical R, mid-training from `ckpt_stage4` with
  optimizer state) — the Kaggle 9-hour-session story.

**Docs:** `agent/docs/stage10_wn18rr.md`, MEMORY.md Stage-10 section +
module row.

### Stage 13 Complete — 2026-12-16 — fair baseline upgrade (EWC / replay / memory control, 2 benchmarks)

**Files**
- `src/models/baselines.py` — three additions, each verified in the
  module demo (4.7 s):
  - `EWCRegularizer` + `empirical_diagonal_fisher` — diagonal-Fisher
    quadratic penalty `(λ/2)Σ F_i(θ_i−θ*_i)²` for tasks > k, terms
    accumulated across stages, `state_dict` for checkpoint resume.
    λ calibrated empirically on the full 6-stage grid schedule
    (GRU, 30 epochs/stage): λ=0 forgetting 0.287 → λ=5000 0.004 with
    ACC 1.335 → 1.003 (λ=10000+ over-regularises).
  - `ReservoirReplayBuffer` — Algorithm-R reservoir over whole
    trajectories, `capacity = max_floats // floats_per_seq` so the cap
    is expressed in the SAME unit as an engram memory (floats),
    `state_dict` with numpy RNG.
  - `HopfieldTransformer` — causal Transformer backbone + identical
    `EngramHopfield(engram_slots, k_wta, top_k)` + byte-exact
    `readout_mode="gated"` / `scale_match=True` readout from TEMCore;
    `d_model = n_g` ⇒ slot n_p = n_g + n_x ⇒ budget parity by
    construction. `bind_sequence` one-pass == step-wise loop (verified
    6.3e-7), `reset_state`/`reset_memory`/snapshot for probes,
    `bind=False` inert.
- `configs/exp13_continual_baselines.yaml` — two benchmark sections
  (grid: n_g 128, engram 128/8/12, 30 epochs; wn18rr: n_g 256, engram
  256/16/16, 20 epochs), 7 arms, seeds [42,43,44], `ewc.lambda: 5000`,
  `replay.ratio: 1 / weight 1.0`; WN18RR `chained: false` (diagnostic
  stays in Stage 10).
- `experiments/step13_continual_baselines.py` — both protocols in one
  runner (byte-compatible with Stage 8/10), unified `run_queries`
  dispatch, memory snapshot/restore around every probe, per-stage
  checkpoints carrying model + optimizer + memory + EWC/replay state +
  R, `results.json` skip/resume, unified 7-column tables + raw-ZS
  table, budget-parity assertions, 2×2 plot, W&B prefixed
  `grid/`+`wn18rr/` metrics + `table/{bench}_unified|_zeroshot` tables
  + plot artifact. Demo (1 seed, schedule [0,1], mock graph, W&B off)
  runs 14 model-seeds + 2 resume checks in 21.5 s.

**Results** — 7 arms × 3 seeds × 2 benchmarks = 42 model-seeds,
5,359 s CPU, W&B `dandy-cherry-27` (w189kqcf); shared arms reproduce
Stage-8/10 numbers exactly (protocol fidelity).

| Model | grid Val MSE | grid ZS t1\|cov | grid ACC | wn Val MSE | wn ZS t1\|cov | wn ACC | wn BWT |
|---|---|---|---|---|---|---|---|
| sw_etem | 0.9745 | **0.4922** | **0.1397** | 1.0024 | **0.4687** | 0.0535 | **−0.0113** |
| engram_tem | 1.0393 | 0.5179 | 0.1319 | 1.0218 | 0.4119 | 0.0462 | −0.0113 |
| gru | 1.3238 | 0.0128 | 0.0100 | 1.2275 | 0.0314 | 0.0296 | −0.0787 |
| gru_ewc | 0.9994 | 0.0000 | 0.0123 | 1.0558 | 0.0163 | 0.0187 | −0.0614 |
| transformer | **0.9159** | 0.0128 | 0.0108 | 1.2070 | 0.0121 | 0.0398 | −0.0513 |
| transformer_replay | **0.2070** | 0.0357 | 0.0123 | 1.1265 | 0.0303 | **0.0593** | −0.0162 |
| hopfield_transformer | 1.2506 | 0.2786 | 0.0795 | 1.2974 | 0.0477 | 0.0191 | −0.0739 |

Budget parity asserted at run time: sw_etem = engram_tem =
transformer_replay = hopfield_transformer = 20,480 (grid) / 81,920
(WN18RR) floats; stateless arms 0.

**Findings**
- **"Unfair baseline" settled:** zero-shot retrieval claim fully
  intact — no upgraded arm comes within 1.8× of sw_etem's conditioned
  Top-1 on either benchmark.
- **Replay reaches ACC parity on WN18RR** (0.0593 vs 0.0535, tie) at
  the exact engram budget, but stays 11× behind on the grid (buffer
  holds 21/144 seqs vs 42/80) — retention, not capability.
- **Fit-vs-retrieve split survives all upgrades:** replay posts the
  best grid Val MSE (0.2070, 4.7× TEM) with ZS t1|cov 0.0357; EWC
  lifts Val MSE/BWT yet collapses covered-query retrieval to 0.0000.
  Protecting weights protects fit, not retrieval.
- **hopfield_transformer isolates the residual to TEM's state:**
  memory + exact readout alone lift ZS t1|cov 22× over the raw
  transformer (grid) yet trail sw_etem 1.8×/9.8×, with near-worst
  WN18RR continual scores at 1.22M active params — the remaining gap
  is the recurrent path-integrated g_t (+ topology), not memory/readout.

**Docs:** `agent/docs/stage13_continual_baselines.md`, MEMORY.md
Stage-13 section + module row. Plot:
`experiments/plots/step13_continual_baselines.png`.

### Stage 11 Complete — 2026-12-16 — complex spatial grids (walls, doorway bottlenecks, pickable objects)

**Files**
- `src/data/complex_grid_world.py` — 4-room apartment generator:
  12×12, impassable wall row/col 6 (23 cells) with **8 single-cell
  doorway gaps** (the only cross-room passages; gaps closed in the
  *strict* training adjacency, open in *full* for revealed eval), 8
  env-specific obstacles/env rejected unless the full graph stays
  connected AND each room stays internally connected (121 passable
  full / 113 strict), 6 pickable object types one-per-type at random
  valid cells (never in a doorway), obs 48 = cell 32 (per-env perm of
  a shared table) + object 16 (SHARED unit type table + shared empty
  vector). Actions {N,S,E,W, interact, observe} with p 0.75/0.12/0.13;
  interact = **pickup** (object disappears mid-trajectory, rendered
  per step so the flip is visible in-stream: 36 pickups / 826 observes
  / 1,308 blocked stutters). Query builders: 32 directed doorway
  crossing edges/env (both sides of every gap) + multi-step cross-room
  object paths (BFS over the full graph, prefix 4…40 hops, answer =
  object TYPE at the target, chance 1/6) with `covered` flags. Demo
  (0.2 s) asserts wall impassability, gap passability, 4-component
  strict graphs, trajectory legality, in-stream pickups, E6/E7 layout
  novelty, both query sets.
- `configs/exp11_complex_grid.yaml` — n_g 128 / n_x 48, engram
  128/8/12, `proj_type: linear`, `readout_mode: gated`,
  `scale_match: true`, 30 epochs/stage, 7 arms, seeds [42,43,44],
  schedule E0→E5 (no replay), ZS context [50,100,200] headline 100
  (strict + revealed), `n_paths_per_object: 2`,
  `eval_context_length: 200`, EWC λ 5000 / replay 1/1.0 (Stage-13
  calibrations).
- `experiments/step11_complex_grid.py` — single-benchmark runner on
  the Stage-13 machinery with three extensions: (i) two query families
  per probe — `run_queries` tags rows doorway/object, R probes pool
  both on every seen env and store per-family `r_dw`/`r_obj` next to
  pooled `R` (chance 0.0487); (ii) memory-type-aware snapshot
  (engram dict vs Hebbian `M` dict — `vanilla_tem` needs it); (iii)
  gate probe — val trajectories streamed online, per-step α paired
  with whether the next cell holds an object → α_obj vs α_empty (NaN
  for the 2 ungated arms). Memory-type-aware budget assert
  (22,528 ×5 / 6,144 / 0), unified 8-column table + raw-ZS table +
  explicit SW-vs-random doorway contrast block, 2×2 plot, W&B
  `seed/…`+`model/…`+`zs/…`+`continual/…` metrics + 4 tables + plot
  artifact. Demo (1 seed, schedule [0,1]) runs 7 arms + 2 resume
  checks in **8.8 s**.

**Results** — 7 arms × 3 seeds = 21 model-seeds, ~1,200 s CPU, W&B
`lucky-haze-28` (8xq0ro97). ZS headline t=100 revealed, pooled over
novel E6/E7; chances: object 0.1667, doorway 0.0083, pooled R 0.0487.

| Model | Act Params | Mem Floats | Val MSE | ZS Obj t1\|cov | ZS Door t1\|cov | ACC | BWT |
|---|---|---|---|---|---|---|---|
| sw_etem | 14,338 | 22,528 | 0.5713 | 0.3889 | 0.3444 | 0.0961 | +0.0018 |
| engram_tem | 28,674 | 22,528 | 0.5945 | 0.2778 | **0.5333** | **0.1066** | +0.0022 |
| random_sparse_etem | 14,410 | 22,528 | 0.5728 | 0.3889 | 0.3333 | 0.0956 | −0.0080 |
| vanilla_tem | 28,674 | 6,144 | 0.5998 | 0.1667 | 0.0000 | 0.0390 | −0.0015 |
| gru_ewc | 31,216 | 0 | 0.5940 | 0.1667 | 0.0556 | 0.0402 | −0.0062 |
| transformer_replay | 105,968 | 22,528 | **0.0899** | 0.1667 | 0.0778 | 0.0429 | −0.0035 |
| hopfield_transformer | 342,962 | 22,528 | 0.7209 | **0.5556** | 0.3556 | 0.0798 | −0.0326 |
| *chance* | — | 0 | — | *0.1667* | *0.0083* | *0.0487* | *0* |

SW vs random-sparse doorway contrast: Top-1|cov 0.3444 vs 0.3333
(Δ +0.0111), strict floor 0.0000 both, R-probe doorway 0.0625 vs
0.0642 (Δ −0.0017). Budget parity asserted: 22,528 (5 engram-budget
arms) / 6,144 (Hebbian) / 0 (gru_ewc).

**Findings**
- **Doorway shortcuts = memory architecture, not topology:** all 4
  engram state arms clear the never-seen bottleneck at 41–64× chance
  (strict floor ≈0 ⇒ composed zero-shot routing), but SW ≈ its
  density-matched random control (Δ +0.011, within ±0.13 seed std) —
  inverts Stage 8's SW lead; the engram + gated readout carries it.
- **Hebbian ≪ engram:** vanilla_tem doorway Top-1 exactly 0.0000
  every seed/condition despite fine fit — transient `M` can't carry
  held-out routing; k-WTA slots can.
- **Fit-vs-retrieve, third running:** transformer_replay best Val MSE
  by 6.4× (0.0899) yet doorway 0.0778 / object at chance / ACC ≈
  chance — replay buys fit, not relational retrieval.
- **Object ZS underpowered:** coverage 0.2409 → top1_cov over ~5
  pooled covered queries (±0.4 seed std); raw object Top-1 0.15–0.20
  ≈ chance for every arm — needs t=200 headline / more paths before
  object-binding claims; doorway (64 pooled) is the solid column.
- **Gate α discriminates object vs empty targets in all 5 gated
  arms** (Δ +0.014…+0.039; hop 0.832 > engram 0.625 > sw/rs ≈0.49 >
  vanilla 0.26 — below τ, gate shut as flagged in Stage 13).

**Docs:** `agent/docs/stage11_complex_grid.md`, MEMORY.md Stage-11
section + module row. Plot:
`experiments/plots/step11_complex_grid.png`.

### Stage 12a Complete — 2026-12-18 — real European royal pedigrees (Wikidata, transitive queries)

**Added**
- `src/data/royal_pedigrees.py` — 6 real Wikidata dynasties (Habsburg,
  Windsor/Hanover, Capetian, Tudor/Stuart, Romanov, Hohenzollern),
  250 individuals each, cached to `data/royal_pedigrees_cache.npz`
  (offline after first fetch; deterministic mock fallback for demos).
  Directed walk algebra: 8 walkable kinship relations + jump_reset
  (p=0.15); held out = great_grandparent / uncle_aunt / cousin (never
  walked); guided-prefix queries with Stage-9 invariants (every prefix
  hop + final hop walkable, shortcut never walkable, prefixes
  collision-free, consanguinity shortcut targets dropped).
- `configs/exp12a_royal_pedigrees.yaml` — 7 arms × 3 seeds [42,43,44],
  E0–E3 continual + ZS on never-trained E4/E5, budget parity
  (128×(128+64) = 24,576 floats), t_ctx {50,100,200} headline 100.
- `experiments/step12a_royal_pedigrees.py` — full runner: unified
  table (8 cols), per-relation table, SW-vs-RS contrast block, 2×2
  plot, per-stage ckpts + results.json resume, demo (<60 s, mock, 1
  seed, resume-verified, W&B disabled).

**Results** — 21 model-seeds, 1,135 s CPU, W&B `restful-blaze-31`
(qkdguw62). Chance 0.0040, coverage 0.069.

| Model | Act Params | Mem | Val MSE | ZS Trans Top-1 | Top-1\|cov | ACC | BWT |
|---|---|---|---|---|---|---|---|
| sw_etem | 18,434 | 24,576 | 1.0750 | **0.0533** | **0.7564** | **0.0555** | **−0.0220** |
| engram_tem | 32,770 | 24,576 | 1.1142 | 0.0341 | 0.3418 | 0.0337 | −0.0284 |
| random_sparse_etem | 18,506 | 24,576 | 1.0730 | 0.0506 | 0.6641 | 0.0525 | −0.0325 |
| vanilla_tem | 32,770 | 8,192 | 1.1257 | 0.0166 | 0.0153 | 0.0131 | −0.0527 |
| gru_ewc | 33,280 | 0 | 1.1226 | 0.0126 | 0.0077 | 0.0218 | −0.0058 |
| transformer_replay | 108,032 | 24,576 | 1.2183 | 0.0225 | 0.0584 | 0.0208 | −0.0294 |
| hopfield_transformer | 347,074 | 24,576 | 1.3899 | 0.0467 | 0.5960 | 0.0525 | −0.0257 |
| *chance* | — | — | — | *0.0040* | — | *0.0040* | *0* |

**Findings**
- **Transitive inference transfers to real consanguineous pedigrees:**
  sw_etem 13.3× chance ZS on never-trained dynasties, Top-1|cov 0.756 —
  supportability (Stages 8–10) replicates on Wikidata.
- **Sparse + engram wins every headline column at 44% fewer active
  params** (18,434 vs 32,770) — Stage-10 recipe transfers unretuned.
- **WS ≈ ER pooled** (+0.0026, σ 0.017, 4th stage) but WS ahead on
  Top-1|cov (+0.0923), BWT (+0.0105) and cousin (+0.0139): the pattern
  only pays at retention/support edges.
- Fit-vs-retrieve split persists (hopfield 2nd ZS / worst Val MSE;
  gru_ewc best BWT / near-chance ZS); gate α tracks memory type
  (0.31 sparse engram vs 0.166 dense vs 0.004 Hebbian); blend ≈
  pure-mem, projection 6× weaker = transitive lookup is memory.
- Session-boundary kills (wandering-sun-29, fearless-monkey-30)
  abandoned; resume from ckpt_stage2 verified intact.

**Docs:** `agent/docs/stage12a_royal_pedigrees.md`, MEMORY.md
Stage-12a section + module row. Plot:
`experiments/plots/step12a_royal_pedigrees.png`.

### Stage 12b Complete — 2026-12-18 — sequential FB15k-237 + learned relation pathway (full run on local RTX 4050 GPU)

**Added**
- `src/models/tem_core.py` — `relation_mode: "full" | "factorized"`:
  full = per-relation dense `W_r[r]`; factorized = **W_r = S ⊙
  (U diag(v_r) Vᵀ)** (rank rel_rank=64, S = topology mask). Pathway
  active only when `n_relations > 0`; default configs (n_relations=0)
  allocate nothing and are **bit-identical to HEAD** (3 configs × 24
  Adam steps: identical params/preds/losses/grads/state-dict keys;
  Stages 4–13 unaffected). `update_state(x_t, rel_id)` /
  `relation_weight(rel_id)` / `relation_param_count()`; `forward` /
  `compute_loss` take optional `rel_id`; metadata `relation_mode` /
  `relation_active`. Convention: relation at step t = incoming edge of
  node t; JUMP_ID = 474 for teleports (474 directed + jump = 475).
- `src/data/fb15k237_continual.py` + `data/fb15k237_cache.npz` —
  FB15k-237 (272,115 triples) → 5 disjoint BFS tasks, 15% non-bridge
  holdout, labeled jump_reset walks (per-step directed relation ids),
  guided-path queries; mock invariants 0.1 s.
- `configs/exp12b_fb15k237.yaml` — 8 arms × 5 seeds [42–46] (7 +
  `sw_etem_full` full-vs-factorized ablation), relation_mode
  factorized/rank 64, budgets 81,920 (256×320) / 16,384 Hebbian / 0.
- `experiments/step12b_fb15k237_kaggle.py` — 7-arm suite + ablation,
  relation-aware walks/prefix replay (REL_ARMS only; baselines
  relation-blind), EWC/replay, per-stage ckpts + results.json resume,
  runtime budget + relation-param asserts, unified + 2 contrast
  tables, 2×2 plot, demo (<60 s: **19.0 s** green — 8/8 arms, asserts,
  resume test, pass 2 re-executed 0 seeds).
- `scripts/package_kaggle.py` + `kaggle_runner.py` — bundle Stage 10 +
  12b (both configs/runners, `SW_ETEM_STAGE=10|12b` selector, both
  offline caches); zip verified: 28 files extract, config parses.

**Relation params** (learned weights, reported separately from
episodic memory): factorized 63,168 vs full 31,129,600 = **492.8×**;
`active_params` subtracts dead W_a AND masked-out dense W_r entries.
Demo contrast: equal accuracy (ΔVal MSE −0.0002, ΔZS/ACC/BWT = 0) at
492.8× fewer relation params — full benchmark decides at scale.

**Status — full benchmark RUN locally on the RTX 4050 GPU (2026-12-18):**
8 arms × 5 seeds = 40 model-seeds, 3,850 s (64 min), W&B
`fine-violet-32` (1uz3w4g8), peak GPU 791 MiB / 6141, RSS 1.98 GB.
First GPU experiment in the repo (Stages 1–13 were CPU): device
placement for params/buffers/engram/Hebbian/GRU state, data moved at
the model boundary, cuDNN train-mode Fisher fix (RNN backward rejects
eval-mode forwards), device-built hopfield causal mask — all verified
**bit-identical on CPU** (state-dict keys, 24-step losses/preds,
param+memory SHA across 4 configs), so Stages 4–13 are unaffected.

**Full results** (chance 0.0013, cov 0.067; mean ± std over 5 seeds):

| Model | Act Params | Rel Params | Val MSE | ZS Top-1\|cov | ACC | BWT |
|---|---|---|---|---|---|---|
| sw_etem | 104,130 | 63,168 | 0.9975±0.0079 | 0.0320±0.0049\|0.067 | 0.0315±0.0047 | −0.0461±0.0128 |
| engram_tem | 161,474 | 63,168 | 1.0049±0.0110 | 0.0326±0.0013\|0.067 | 0.0320±0.0018 | −0.0509±0.0029 |
| random_sparse_etem | 104,186 | 63,168 | 1.0045±0.0057 | 0.0274±0.0033\|0.067 | 0.0270±0.0031 | −0.0563±0.0072 |
| vanilla_tem | 161,474 | 63,168 | 1.0095±0.0044 | 0.0538±0.0048\|0.067 | 0.0555±0.0050 | −0.0397±0.0070 |
| gru_ewc | 33,280 | 0 | 1.0264±0.0188 | 0.0593±0.0051\|0.067 | 0.0609±0.0058 | −0.1934±0.0139 |
| transformer_replay | 108,032 | 0 | 1.0363±0.0045 | **0.1219±0.0106**\|0.067 | **0.1264±0.0097** | −0.0251±0.0140 |
| hopfield_transformer | 1,218,370 | 0 | 1.2408±0.0261 | 0.0190±0.0032\|0.067 | 0.0191±0.0031 | −0.1137±0.0140 |
| sw_etem_full | 3,932,162 | 31,129,600 | **0.9974±0.0046** | 0.0279±0.0027\|0.067 | 0.0282±0.0029 | −0.0589±0.0034 |
| *chance* | — | — | — | *0.0013* | *0.0013* | *0* |

**Findings**
- Relation pathway works on a real multi-relational KB: all arms
  15–92× chance on never-walked held-out links.
- **Factorization confirmed at scale:** sw_etem (63,168 rel params)
  beats dense sw_etem_full (492.8×) on pooled ZS (+0.0041), ACC
  (+0.0033), BWT (+0.0128) at identical Val MSE; dense wins only
  coverage-conditional Top-1|cov (0.143 vs 0.095) but forgets faster.
- transformer_replay wins ZS outright (0.1219 = 92× chance) via
  relation-bearing trajectory replay — yet 2nd-worst Val MSE.
- Vanilla Hebbian is the best TEM arm (ZS 0.0538, BWT −0.0397 at 1/5
  the engram budget) — inverts every grid stage where Hebbian ≈ chance.
- gru_ewc forgets catastrophically (BWT −0.193 with λ=5000);
  hopfield_transformer collapses on relation-dense data (ZS 0.0190).
- SW vs RS, fifth running: SW ahead on 4/5 metrics, all within seed σ.

**Docs:** `agent/docs/stage12b_fb15k237.md`, MEMORY.md Stage-12b
section + module row. Plot:
`experiments/plots/step12b_fb15k237.png`.

### Stage 12c Complete — 2026-12-18 — device-aware migration (GPU support for all runners, code-only)

**Scope:** no new experiments — thread device awareness through every
runner (steps 4–13), generalizing the Stage-12b pattern. Steps 1–3
(pure exploration scripts) intentionally stay CPU.

**Files**
- `src/utils/device.py` (new) — `get_device()` (CUDA if available,
  one-line log) + `place(model, device)` (params/buffers via `.to`
  AND the plain tensor state of the non-Module engram/Hebbian memory).
- `experiments/step4..step13` (11 runners) — device select at config
  load; `place` after `build_model` (inline or `build_placed` wrapper);
  data rows moved at the model boundary (train/val seq lists,
  `obs_env`/`obs_task`, `walk_obs`, `prefix_obs`, score-fn closures);
  `torch.zeros(..., device=device)`; resume paths
  `ewc.to(device)`/`replay.to(device)` after CPU checkpoint load
  (steps 10, 11, 12a, 13; 12b had it already). CPU-only math left on
  CPU on purpose (step6 analytical ceilings, adjacency/`perms` integer
  work, `n_valid` counts). step4 plots use `.detach().cpu().numpy()`.
- `experiments/step12b_fb15k237_kaggle.py` — inline place/device block
  replaced by the shared util (behavior identical).
- `src/utils/tracking.py` — `log_artifact` falls back to the file stem
  when `run.name` is None (offline runs crashed with TypeError after
  the plot, skipping `tracker.finish()`; pre-existing bug, exposed by
  offline verification; online unaffected).

**Verification**
- CPU bit-identity: step9 demo HEAD vs migrated — full logs
  byte-identical except the new `Device: cpu` line + wall time.
- GPU demos all green: step7b (28 s), step8 (9/9 arms), step9 (32 s),
  step10 (26 s), step11 (13 s), step12a (16 s), step12b (8/8 arms +
  resume test after the util refactor).
- GPU full configs: steps 4, 5, 6, 7 completed all training,
  evaluation, tables and plots on cuda (step4 re-run end-to-end ✓
  after the offline fix).
- CPU↔GPU delta = float reduction order only (step9 transformer
  valMSE 1.145→1.147, ZS argmax flips) — same sub-seed-σ jitter
  characterized in Stage 12b; all CPU-era results remain the record.
- `dist/sw_etem_kaggle.zip` regenerated (`INCLUDE_DIRS=["src"]` globs
  `device.py`; step10/12b runners inside the bundle now GPU-ready).

**Docs:** `agent/docs/stage12c_gpu_migration.md`, MEMORY.md
Stage-12c section + module row + Phase/Active-Task refresh; stale
"full run = Kaggle" headers for 12b corrected to the local GPU run.

### Stage 12c follow-up — 2026-12-18 — Kaggle tooling removed (local-only runs)

**Scope:** all work runs locally; Kaggle-specific infrastructure deleted.

**Removed**
- `kaggle_runner.py` (SW_ETEM_STAGE entry point), `scripts/package_kaggle.py`
  (bundle builder), `dist/sw_etem_kaggle.zip`, empty `scripts/` dir.
- `/kaggle/working` + `KAGGLE_KERNEL_RUN` offline-W&B branches from the
  step10 and step12b runners (demo-mode W&B disabling unchanged); now-unused
  `import os` in both.

**Renamed** (configs, docs, reproduce commands updated)
- `experiments/step10_wn18rr_kaggle.py` → `experiments/step10_wn18rr.py`
- `experiments/step12b_fb15k237_kaggle.py` → `experiments/step12b_fb15k237.py`
- `experiment_name` in both configs: `step10_wn18rr_kaggle` → `step10_wn18rr`,
  `step12b_fb15k237_kaggle` → `step12b_fb15k237` (W&B run names for future
  runs; historical runs keep their old names).

**Docs** — runner docstrings ("Kaggle packaging" → "Checkpointing (long local
runs)"), config headers/tags/notes ("packaged for Kaggle T4/P100" → "local
runs (GPU/CPU auto-select)"), `src/data/*` docstrings ("offline Kaggle" →
"offline"), stage10/12a/12b/12c agent docs (Kaggle sections removed or
replaced with a removal note), MEMORY.md (layout block, stage bullets).

**Unchanged:** checkpoints/resume semantics, W&B online mode, demo modes,
all results. Historical CHANGELOG entries above keep the record of the
original Kaggle packaging.

**Verified:** `py_compile` all runners + no remaining `kaggle` references in
configs/src/docs; step10 demo + step12b demo green on GPU after renames.

### Stage 14 Complete — 2026-12-18 — TEM architectural variations (attractor / factorized / k-WTA, 6 arms × 3 seeds × 2 benchmarks)

**Motivation** — Stages 4–13 froze one TEM recipe while three
architectural levers sat at their defaults, unmeasured. This stage
ablates them on BOTH established protocols, all-TEMCore arms (no
baselines/EWC/replay), so every gap is attributable to a lever:

| Arm | attractor_steps | relation_mode | g_top_k |
|---|---|---|---|
| `sw_etem_base` | 0 | full | — (Stage-8/9/10 reference) |
| `sw_etem_attractor2` / `sw_etem_attractor3` | 2 / 3 | full | — |
| `sw_etem_factorized` | 0 | factorized (rank 64) | — |
| `sw_etem_gk_sparse` | 0 | full | 25% of n_g (32 / 64) |
| `sw_etem_combined` | 2 | factorized | 25% of n_g |

**Files**
- `src/models/tem_core.py` — Stage-14 flags: `attractor_steps`
  (iterative `EngramHopfield.retrieve` cleanup of the predicted sensory
  vector before each model-chained hop; 0 = bit-exact identity),
  `g_top_k` (`_g_kwta` k-WTA mask on `g_t` after the recurrent update,
  masked gradient flow, both update paths), `cleanup()` (successor cue
  `[g;0]`, empty-memory guard). Test 11 green; Stages 4–13
  bit-identical with defaults (state_dict keys + forward A/B).
- `src/data/family_tree.py` — **relation-aware trees**: `WALK_RELATIONS`
  (self_stay/parent_child/spouse/sibling), `label_walk`,
  `rel_of` on every walkable edge (shortcuts never), trajectory hop
  labels + FB15k-237 `-1` sentinel, walk-entry id → `n_relations = 5`.
  **Byte-identity A/B vs git HEAD: trajectories/obs/adjacency/shortcuts/
  queries IDENTICAL** (labeling adds no RNG) — Stage 9 reproduces.
- `src/data/wn18rr_continual.py` — module-level `_walk_labeled` shared
  by builder + dataset: `make_walk_rels(task, length, seed)` returns the
  byte-identical node walk + per-hop relation ids + trailing `-1`
  sentinel. **Bug fixed:** the old walker lacked the sentinel that
  `incoming_rels` (`[ENTRY] + rels[:-1]`) requires — the binding loop
  silently dropped the last walk node. Dataset `rel_of` (train edges),
  demo asserts.
- `configs/exp14_tem_variations.yaml` — 6 arms, `variations:
  {g_top_k_frac: 0.25, rel_rank: 64}`, seeds [42,43,44], trees + wn18rr
  sections (no hopfield/continual_methods sections).
- `experiments/step14_tem_variations.py` — runner: per-benchmark proto
  (trees entry id 4 / n_rel 5 with per-relation Table 2; WN18RR JUMP 22
  / n_rel 23), guided + chained eval with `cleanup()` ONLY in the
  chained loop, R probes guided-only with memory snapshot/restore,
  unified tables, 2×2 plot, ckpt/resume + demo resume tests, W&B.
- `paper/paper.tex` + `paper/refs.bib` — arXiv paper (key results in
  body, full tables in appendices); the comprehensive co-author report
  from this revision is now maintained at `agent/docs/full_report.md`.
  Both compiled clean with pdflatex + bibtex.

**Full run** — 36/36 model-seeds, 5,421 s (GPU), W&B
`different-plasma-33` (yqu9gb6m), plot
`experiments/plots/step14_tem_variations.png`, `results/stage14_tem_
variations/summary.json`.

**Results (headline)**
- Design verified: guided/Val/R/ACC/BWT **bit-identical across
  base/attractor arms** (trees 0.2241±0.0154, WN18RR 0.4735±0.0795 ≈
  Stage 13's 0.4687) — the lever is provably eval-only.
- Trees (chance 0.0278): factorized best guided **0.2417** (lifts
  grandparent 0.083→0.194) + best BWT **−0.0370** (3.3× better than
  base −0.122); gk_sparse best Val MSE 1.0690 but ACC −47% (0.0849);
  attractor ≈ no-op on chained (0.0509→0.0486, noise — cleanup fixes
  drift, not absence).
- WN18RR (chance 0.0012): attractor chained monotone
  0.0150→0.0172→**0.0193** (+29%); factorized active 229,378→**75,202**
  (3.05×) / rel params 44× fewer but guided halves (0.2415 — fixed
  rank 64 too small for 23 rels × n_g 256) while BWT best −0.0038;
  gk_sparse best ACC **0.0569** (+27%) + best raw ZS 0.0664; combined
  best chained **0.0223** (+49%) + best Val MSE 0.9883.
- Fit-vs-retrieve dissociation reproduced INSIDE the model family:
  k-WTA wins Val MSE on both benchmarks while splitting retention
  (trees −47% ACC, WN18RR +27%).

**Docs:** `agent/docs/stage14_tem_variations.md`, MEMORY.md Stage-14
section + module row + Phase/Active-Task refresh.

### Stage 15 Complete — 2026-12-18 — mechanistic interpretability suite (4 analyses, checkpoint-only)

**Motivation** — Stages 8–14 established *what* SW-ETEM achieves;
none opened the model. Stage 15 adds four publication-grade
diagnostics computed ONLY from already-trained Stage 10/11/13/14
checkpoints (one loud fallback training for the missing grid arm):

**Added**
- `src/utils/interpretability.py` — checkpoint-agnostic utilities:
  `compute_spatial_rate_maps` (per-cell rate maps, Skaggs bits/spike,
  CPU rotation gridness), `compute_engram_orthogonality` (exact
  per-stage memory snapshots or replay; per-task slot-count deltas,
  slot-key cosine matrix, Jaccard overlap — task sets = each task's
  top-quartile delta since first-activated saturates after E0/E1),
  `compute_gate_calibration` (numpy AUROC/ECE, no sklearn),
  `compute_rollout_drift` (guided prefix vs chained+cleanup,
  relation-aware). Smoke test 0.3 s CPU.
- `configs/exp15_interpretability.yaml` — provenance table (sources,
  arms, seeds, final stages), fallback-training spec, analysis knobs.
- `experiments/step15_interpretability.py` — runner: source-config
  loader → bit-exact mask/model builders → `load_arm` with graceful
  fallback → 4 analyses → 4 stdout tables → 2 figures → summary.json →
  W&B tables/metrics/artifacts. Demo 4.1 s (< 60 s spec), full 82 s
  GPU, W&B `floral-dream-37`.
- Figures: `experiments/plots/step15_interpretability.png` (2×2:
  rate maps / slot cosine + utilization / gate α + ROC / per-hop
  drift) + `step15_engram_vs_hebbian.png` (appendix retention).
- `agent/docs/stage15_interpretability.md`; paper/report Stage-15
  sections (Build Rule).

**Results**
- Rate maps: 6 models × 2 grids, 1.39–1.42 bits/spike, ~78% active,
  gridness ≈ 0 → place-like code, no hexagonal structure.
- Orthogonality (WN18RR E0→E4): within 0.004 / cross 0.008 slot
  cosine, Jaccard off-diag 0.097 — bank fills in E0/E1, later tasks
  REUSE hot slots (retention = new keys in shared slots).
- Gate: engram AUROC 0.81/0.79 (α 0.71 vs 0.34 covered/missed) vs
  Hebbian 0.57/0.53 ≈ chance → α tracks retrieval only when a
  structured memory exists.
- Drift: attractor triples chained hop-1 (0.028→0.086) but hops 2–4
  stay ≈0.014; guided bit-parity across arms (max|Δ| = 0.00e+00).
- Provenance: grid10x10/random_sparse_etem FALLBACK-TRAINED under the
  exact Stage-13 protocol (banner + cached ckpt).

**Docs:** `agent/docs/stage15_interpretability.md`, MEMORY.md
Stage-15 section + module row + Phase/Active-Task refresh.

### Paper revision — 2026-12-22 — neuro-inspired framing, figures, Stage-15 Results

**Added**
- `paper/figures/sw_etem_architecture.png` (resized generated 4-panel
  architecture figure: biological mapping, pipeline, factorisation,
  ZS protocol) inserted in Sec. 2.
- `paper/make_figures.py` + `paper/figures/{fig_headline,
  fig_fit_retrieve, fig_interpretability}.png` — publication-styled
  renders from verified Stage 8–15 data.
- Paper Sec. 4.1 "Mechanistic Interpretability (Stage 15)" with
  `tab:interp` + `fig:interpretability` (real completed results, not
  placeholders).
- Appendix A.5 (royal pedigrees) and A.6 (FB15k-237) converted from
  prose to standard booktabs tables from Stage 12a/12b summary.json.

**Changed**
- Abstract, introduction, method rewritten around the
  entorhinal--hippocampal analogy; method subsections labelled
  entorhinal / hippocampal / readout; explicit equations for state,
  relation factorisation (493×), Hopfield beta attention, learned gate
  and scale matching; p_WS distinguishes Watts--Strogatz rewiring from
  Hopfield beta.
- `paper/refs.bib`: replaced erroneous `george2021tem` with
  `whittington2020tem` (Whittington et al., Cell 2020,
  arXiv:1912.00807); updated cites in paper.tex and the then-current
  co-author report (now `agent/docs/full_report.md`).
- Fixed FB15k-237 SW-ETEM ZS in Table 1/discussion from 0.0538
  (vanilla_tem value) to 0.0320 (24× chance); Table 1/A.6 widths;
  Erdős--Rényi typo; anonymized author placeholder; hyperparameter
  appendix updated.
- Report display fix (0.0538 → 0.0320); both PDFs recompiled clean.

### Paper polish — 2026-12-22 — remove internal labels, formalise prose, 9pt captions

- Removed internal experiment/stage labels (including "Stage 15",
  "Stage 13", "S13"/"S11", stage-numbered appendix headings) from the
  arXiv paper and Stage-15 labels from the report; replaced with
  descriptive scientific headings.
- Rewrote informal phrasing (e.g., "What matters: sparsity yes, wiring
  pattern little" → "Sparsity and wiring pattern", "Fit≠retrieval" →
  "Fit versus retrieval", "Place-like state, not grid cells" →
  "Spatial coding", "Honest boundary" → "Limitations").
- Added `caption` package with `font=footnotesize` (9 pt vs 11 pt body)
  to both paper and report; regenerated headline figure with neutral
  "replay best" annotation.

### Paper refinement and report migration — 2026-12-25

**Changed**
- Replaced Fig. 1 with the new four-panel architecture image
  (`paper/figures/sw_etem_architecture.png`) and aligned the caption
  with its panels (MEC small-world circuitry, DG/CA3 engram binding,
  core pipeline, factorisation, zero-shot protocol).
- Corrected FB15k-237 SW-ETEM active parameter count in Table 1 from
  40,962 to 104,130 (excluding 63,168 shared low-rank relation
  parameters, now stated in the caption); updated the parameter-saving
  range to 35–58% throughout.
- Replaced Fig. 4b with the exact Stage-15 engram slot-key cosine
  heatmap over WN18RR tasks E0–E4, recomputed from Stage-13 memory
  snapshots in `paper/make_figures.py`; updated the caption to support
  the 0.004 within-task / 0.008 cross-task cosine claim.
- Added TEM-t citation (Whittington, Warren & Behrens, 2022,
  arXiv:2112.04035) and a two-sentence distinction covering the
  fixed-budget k-WTA slot bank and scale-matched confidence gate.
- Tidied Appendix D row alignment and Appendix E slot-orthogonality
  table spacing/note plus `α|cov` / `α|miss` gate-column formatting;
  fixed PDF bookmark math warning for the k-WTA subsection heading.
- Verified prior text/table fixes in compiled output: Appendix A
  thousands separators, arXiv/ComplEx/β symbols, and Table 1 Grid row
  ordering.

**Docs / cleanup**
- Migrated the comprehensive co-author report to maintained Markdown
  at `agent/docs/full_report.md`; removed `paper/report.tex` and
  `paper/report.pdf` and updated README, MEMORY, Stage-15 doc and
  CHANGELOG references.
- Recompiled `paper/paper.pdf` cleanly (14 pp, no undefined references
  or overfull/underfull boxes).

## [Unreleased] — 2026-12-26 — Stages 16–19 + paper rewrite per REVISION.md

### Stage 16 Complete — Component ablations (WN18RR relation-aware)
- `experiments/step16_component_ablations.py` — 14 arms × seeds:
  3-seed (42–44): reference, no_memory, hopfield_fifo, budget_hebbian,
  cosine_top1, no_gate_additive, no_scale_match; 1-seed (42): fixed_blend_0.5,
  slots_64/128/512, rank_8/16/32/128. All results.json on disk; no errors.
- Key results: no_memory/budget_hebbian Top-1|cov ~0.015 (gate+memory essential);
  hopfield_fifo Top-1|cov 0.520±0.044 (FIFO competitive allocation works);
  no_scale_match Top-1|cov 0.031±0.010 (scale matching required for gate);
  rank sweep: r8 0.333 / r64 0.242 / r128 0.259 Top-1|cov at
  45k/75k/109k active params (rank must scale with vocab × state).
- One-seed sweep points labelled honestly; no fabricated error bars.
- Raw tables: `results/stage16_component_ablations/wn18rr/*_seed*/results.json`.

### Stage 17 Complete — Calibration + multi-hop path length
- `experiments/step17_calibration_multihop.py` — all benches complete,
  `results/stage17_calibration_multihop/summary.json`.
- Central calibration finding: gate detects coverage more than correctness
  (AUROC_cov 0.80–0.85 vs AUROC_hit 0.51–0.69; alpha-accuracy corr
  0.00–0.14); ECE ≈0.27–0.29 (engram), Brier ≈0.17–0.19; Hebbian arms
  at chance (0.53–0.57).
- Reliability diagrams, accuracy-vs-confidence, risk-coverage curves
  in `paper/figures/fig_calibration.png`.
- Path length: guided Top-1|cov 0.36–0.54 across depth buckets 2–5+;
  autonomous chained Top-1 near chance (0.001) beyond hop 1 even with
  attractor cleanup (0.028→0.086 first hop, hops 2–4 ≈0.014).
- `paper/figures/fig_path_length.png` separates guided vs chained.

### Stage 18 Complete — Standard KGE baselines (filtered MRR/Hits@k)
- `experiments/step18_kge_baselines.py` — all six runs complete
  (WN18RR × TransE/ComplEx/RotatE, FB15k-237 × TransE/ComplEx/RotatE),
  single seed 42, separate protocol from TEM continual evaluation.
- WN18RR: TransE MRR 0.171/H@1 0.036/H@3 0.255/H@10 0.416;
  ComplEx MRR 0.389/H@1 0.375/H@3 0.394/H@10 0.416;
  RotatE MRR 0.392/H@1 0.328/H@3 0.428/H@10 0.508.
- FB15k-237: TransE MRR 0.161/H@1 0.100/H@3 0.171/H@10 0.278;
  ComplEx MRR 0.196/H@1 0.107/H@3 0.220/H@10 0.383;
  RotatE MRR 0.162/H@1 0.098/H@3 0.171/H@10 0.288.
- TransE: normalised entities + pairwise ranking; ComplEx: bilinear sigmoid;
  RotatE: complex L2 + unit-normalised entities + scale-free pairwise loss
  (initial RotatE bug fixed; validated seed-99 MRR ~0.4095).
- Raw tables: `results/stage18_kge_baselines/*_seed42.json`.

### Stage 19 Complete — Measured efficiency (RTX 4050 Laptop, seed 42)
- `experiments/step19_efficiency.py` — FLOP measurement fixed (TorchDispatchMode
  counting mm/mv/addmm/bmm/matmul + elementwise ops; analytic dense/active
  FLOPs reported separately with dense-mask caveat). Completed once.
- sw_etem: stored 0.940 MB, mem 0.315 MB, params 98,306, active 40,962,
  impl FLOPs/step 264,967, analytic 81,920, query 0.464 ms, 2,156 steps/s,
  retrieval 63.7 us, update 358.4 us, train 0.358 s/epoch.
- Factorized pathways reduce stored params/MB but materialise W_r per step
  (impl FLOPs rise with rank: r64 = 8,669,959 vs analytic 81,920).
- Raw tables: `results/stage19_efficiency/efficiency.json`.

### Paper rewrite (comprehensive, per REVISION.md)
- `paper/paper.tex` fully rewritten: central RQ ("Can a fixed-budget,
  sparse episodic memory integrated with recurrent relational representations
  improve retrieval of unseen relations under continual learning?"),
  biology as inspiration not replication, narrowed claims, raw + conditioned
  accuracy with query counts/coverage, explicit seed counts (Stage 10/12b:
  5 seeds 42–46; Stage 11/12a/13/14/16: 3 seeds 42–44; Stage 15: 1 seed 42),
  mean±SD with 95% CI in appendix, paired permutation tests on shared seeds,
  grid recency-memorisation caveat (strict = chance, separate revealed),
  KGE section separate (not comparable), efficiency section, calibration
  ECE/Brier/reliability/risk-coverage, guided vs chained separation,
  9pt captions, author Gaurav Upreti / IIT Una, no stage labels,
  formal prose.
- `paper/make_figures.py` rerun: fig_headline, fig_fit_retrieve,
  fig_interpretability, fig_calibration, fig_path_length regenerated.
- `paper/paper.pdf`: 17 pp, clean compile (no undefined refs, no
  overfull/underfull boxes).
- `agent/tools/aggregate_results.py`: Stage 16 spec + reference arm,
  Stage 18 queries column, Stage 19 query_step_ms/analytic FLOPs fields,
  Stage 16/18/19 Markdown sections regenerated.
- `agent/docs/generated_tables.md` regenerated from all per-seed raw logs.
- `agent/docs/full_report.md` updated with Stages 16–19.

### Seed coverage policy (enforced)
- Stage 10/12b: 5 seeds 42–46. Stage 11/12a/13/14/16: 3 seeds 42–44.
- Stage 15: 1 seed 42 (analysis-only). Never pool mismatched seed sets
  silently; tables report n seeds and mean±SD (95% CI in appendix);
  paired permutation tests only on shared seeds.
- Stage 10 WN18RR 5-seed relation-blind reported separately from 3-seed
  Stage 13 relation-blind and Stage 14 relation-aware.
- Stage 15 single-seed labelled seed-42 case study without inferential
  generalization; calibration claims rest on multi-seed Stage 17.

## [Unreleased] — 2026-12-27 — W&B time-series telemetry + instructions untracked

### Changed — W&B logging now records per-epoch time series
- Diagnosed: `WandbTracker.log()` was called once per run with flat summary
  scalars and no step axis; `train_stage` returned only the final epoch loss,
  so W&B charts showed isolated single numbers instead of curves.
- `results/src/utils/tracking.py`: added `TrainingCurveLogger`,
  `WandbTracker.log_series`, `top1_from_obs`, monotonic step tracking with
  per-curve offsets for shared W&B runs, W&B-safe `clean_metrics`, and
  `WANDB_MODE` env override. Summary `log()` calls now stay on the current
  curve step so they never break monotonicity.
- Patched main training runners (step8, step9, step10, step11, step12a,
  step12b, step13, step14, step16) to stream per-epoch `train/loss`,
  `train/top1`, `val/{mse,cos,top1}`, per-stage `continual/R_<k>_<j>`,
  `acc`/`bwt`, and `zs/{top1,coverage}`; per-epoch validation uses a small
  deterministic subset with memory snapshot/restore so training is untouched.
- Curves persisted in `results.json` under `training_curve` (or
  `curves/<arm>_seed<seed>.json` for step8/9). Verified with demo runs of all
  7 multi-arm runners: zero W&B step warnings, genuine multi-point curves.
- Added `agent/tools/backfill_wandb_curves.py` to replay historical per-stage
  `stage_losses` and `R` matrices as W&B curves (285 files / 2,925 points).

### Git / ignore
- Untracked `agent/instructions/` from git index and remote (`CONVENTIONS.md`,
  `MEMORY.md`) and added `agent/instructions/` to `.gitignore`; local copies
  preserved.

## [Unreleased] — 2026-12-28 — REVISION_v2 completion (SE-TEM pivot)

### Experiments
- Five-seed completion (42--46) for all 63 primary multi-seed arms: 94 new
  validated runs via `agent/tools/run_missing_seeds.py` (priority batch 66,
  rest batch 28). 323 valid experiment-seed runs total; only 8 one-seed
  exploratory sweep arms remain single-seed by design.
- Phase 3D efficiency extension: memory-capacity sweep `cap_slots_64..1024`;
  stored MB 0.704→1.884 with near-flat query latency (0.411--0.422 ms).
- Five-seed WN18RR component ablation: `hopfield_fifo` Top-1|cov
  0.5614±0.0854 > competitive reference 0.4480±0.0786; no competitive-
  allocation superiority claimed. Exact paired permutation tests at n=5
  have minimum two-sided p=0.0625; 95% CIs reported without p<0.05 claims.

### Manuscript & deliverables
- Renamed proposed model **SW-ETEM → SE-TEM** (Sparse Episodic
  Tolman--Eichenbaum Machine); topology-specific arm identifiers preserved.
- `paper/paper.tex`: narrowed research question, Related Work, controlled
  memory/sparsity comparisons, preserved negative results, dedicated
  Discussion & Limitations, auto-generated main and appendix tables via
  `\input` of `agent/docs/paper_tables.tex` and
  `agent/docs/paper_appendix_tables.tex`, SE-TEM figures. Compiles cleanly
  at 13 pages with no undefined refs or overfull/underfull boxes.
- Deliverables: `experiment_registry.csv`/`.md`, `protocol_audit.md`/`.json`,
  `result_audit.md`, `controlled_comparisons.md`, `efficiency_report.md`,
  `experiment_changelog.md`, `reproducibility.md`; single reproducible
  pipeline in `agent/tools/`.
