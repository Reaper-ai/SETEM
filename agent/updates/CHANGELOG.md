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
