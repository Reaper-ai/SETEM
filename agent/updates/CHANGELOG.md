# SW-ETEM Changelog

All notable changes to the project.

## [Unreleased] — 2026-12-08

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
