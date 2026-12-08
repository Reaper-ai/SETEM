# SW-ETEM Agent Memory & Instructions

## Project: Small-World Engram Tolman-Eichenbaum Machine (SW-ETEM)

### Current State
- **Phase:** Stage 7 — Zero-shot held-out-edge + continual benchmark ✅ COMPLETE
- **Last Updated:** 2026-12-09
- **Active Task:** Next options — raise `memory_hint_weight` / gate W_out by
  retrieval confidence (probe showed λ=0.25 drowns the memory channel),
  larger grids, nonlinear TEM readout head.

### Stage 1 Results (2026-12-08)
- Grid: 5×5 = 25 states, 40 edges, 8 held out (20%)
- 3 environments, obs_dim=16
- 100 train + 20 val trajectories (length 20)
- W&B run: prime-sea-1 (09phhebm) — synced successfully
- Plot: experiments/plots/step1_adjacency.png

### Stage 2 Results (2026-12-08, metrics corrected)
- Watts-Strogatz generator with configurable n, k, β
- Reports σ_SW (unbounded), ω ∈ [-1,1], SWI ∈ [0,1]
- β=0.1, k=4: σ_SW=1.27, ω=+0.46, SWI=0.15
- β=0.05, k=4: SWI=0.29 (best small-world regime for n=25)
- k=6, β=0.1: σ_SW=1.57, SWI=0.374 (best tested config)
- W&B run: devoted-sound-2 (4jkabjv5) + re-run after fix — synced

### Stage 3a Results (2026-12-08)
- Hebbian memory: M_t = γM_{t-1} + η·g⊗x
- Single binding: cos=1.000 (perfect)
- 10 sequential pairs: avg final cos=0.756 (interference)
- γ=0.99 retention: 0.667 after 10 bindings
- W&B run: revived-mountain-3 (2zavmnz0) — synced successfully

### Stage 3b Results (2026-12-08)
- Engram Hopfield: k-WTA + Modern Hopfield prototype slots
- 5 patterns → 5 active slots (sparse allocation)
- Retrieval: cos=1.000 for all patterns
- Pattern completion: 0.915 → 1.000 (improvement)
- Continual learning: Env A retention=1.000 after Env B (no forgetting)
- W&B run: deft-wood-4 (ow1dn8fn) — synced successfully

### Stage 4 Results (2026-12-08)
- TEM Core: pluggable memory (hebbian/engram) + topology (small-world)
- 2048 parameters
- Training: loss 1.049 → 0.968 (50 epochs)
- Small-world: σ_SW=2.15, mask density=0.125
- W&B run: swift-wood-5 (t0evgy3i) — synced successfully

### Stage 5 Results (2026-12-08)
- GRU: 27,088 params, val MSE=1.162, val cos=0.305
- Transformer: 75,472 params, val MSE=0.879, val cos=0.514
- TEM Hebbian: 2,048 params, val MSE=1.005, val cos=0.127
- TEM Engram: 2,048 params, val MSE=1.021, val cos=0.098
- Omega metric added to small-world topology
- W&B run: autumn-eon-6 (k356wrp5) — synced successfully
- Plot: experiments/plots/step5_baselines.png

### Small-World Metrics (corrected 2026-12-08)
- σ_SW = (C/C_rand) / (L/L_rand)  → > 1 = small-world
- ω = L_rand/L − C/**C_latt** ∈ [-1,1]  (Telesford 2011)
  - ω ≈ −1 lattice, ω ≈ 0 small-world, ω ≈ +1 random; region [−0.5, 0.5]
- SWI = [(L−L_latt)/(L_rand−L_latt)] · [(C−C_rand)/(C_latt−C_rand)] ∈ [0,1]
  (Neal 2017; 1 = ideal small-world, 0 = lattice or random)
- **Bug fixed:** old code used C_rand instead of C_latt → ω = −2.76 (impossible,
  outside [−1,1]). Negative ω itself is correct for lattice-like graphs.
- n=32, k=4, β=0.1: σ_SW=2.15, ω=−0.037, SWI=0.424

### Stage 6 Results (2026-12-08) — Ablation (3 seeds, mean ± std)
| Variant | Params | ρ | Val MSE | Val Cos |
|---|---|---|---|---|
| tem_legacy (stage5 recipe) | 2,048 | 1.000 | 1.027±0.002 | 0.085±0.005 |
| vanilla_tem | 2,048 | 1.000 | 0.892±0.011 | 0.340±0.016 |
| random_sparse_tem | 2,048 | 0.160 | 0.879±0.002 | 0.344±0.003 |
| sw_tem | 2,048 | 0.125 | 0.884±0.002 | 0.337±0.003 |
| engram_tem | 2,048 | 1.000 | 0.873±0.006 | 0.364±0.008 |
| **sw_etem** | 2,048 | 0.125 | **0.869±0.003** | 0.357±0.003 |
| gru | 27,088 | 1.000 | 1.242±0.039 | 0.248±0.019 |
| transformer | 75,472 | 1.000 | 0.864±0.012 | 0.492±0.006 |
| Bayes ceiling | — | — | 0.709 | 0.532 |
| Linear ceiling | — | — | 0.806 | 0.435 |

- **Cosine similarity: higher = better** (1 = same direction, 0 = orthogonal)
- TEM cosine gap was a *training* issue: last-step-only loss, unit-norm
  prediction vs ‖x‖≈4 targets, and a memory hint that retrieved x_t
  (cos(x_t,x_{t+1}) ≈ 0). Fixed recipe → TEM 0.085 → 0.35.
- Transformer reaches the Bayes ceiling (nonlinear capacity); TEM sits near
  its linear ceiling — residual gap is capacity, not optimisation.
- Sparsity is free: ρ=0.125 matches dense; engram > hebbian; SW-ETEM has
  best TEM MSE with 37× fewer params than Transformer.
- W&B run: honest-lion-7 (gameh0vc) + re-run — synced
- Plot: experiments/plots/step6_ablation.png

### Stage 7 Results (2026-12-09) — Zero-shot + continual (3 seeds, mean ± std)
Two conditions run side-by-side (user decision): **strict** = literal spec
protocol (walk on `adj_train`, held-out edge never traversed) and
**revealed** = online-binding control (walk on full adjacency).

Table 1 — STRICT, t_ctx=40 (chance Top-1 = 1/25 = 0.040):
| Model | ZS Top-1 | ZS Cos | Continual ACC | BWT |
|---|---|---|---|---|
| vanilla_tem | 0.000±0.000 | 0.043±0.048 | 0.035±0.026 | 0.010±0.015 |
| random_sparse_tem | 0.000±0.000 | 0.021±0.041 | 0.035±0.026 | 0.000±0.026 |
| sw_tem | 0.000±0.000 | 0.045±0.025 | 0.035±0.026 | −0.010±0.039 |
| engram_tem | 0.021±0.029 | 0.099±0.029 | 0.021±0.000 | 0.000±0.026 |
| sw_etem | 0.021±0.029 | 0.085±0.033 | 0.042±0.017 | 0.000±0.026 |
| gru | 0.146±0.078 | 0.043±0.060 | 0.014±0.010 | −0.021±0.015 |
| transformer | 0.083±0.078 | 0.093±0.079 | 0.042±0.000 | 0.031±0.026 |

Table 2 — REVEALED (online binding), t_ctx sweep + continual:
| Model | ZS t10 | ZS t20 | ZS t40 | Top-1\|cov | ACC | BWT |
|---|---|---|---|---|---|---|
| vanilla_tem | 0.104±0.029 | 0.042±0.029 | 0.104±0.029 | 0.259 | 0.118±0.026 | 0.083±0.053 |
| random_sparse_tem | 0.146±0.029 | 0.083±0.059 | 0.083±0.029 | 0.259 | 0.118±0.020 | 0.042±0.039 |
| sw_tem | 0.167±0.029 | 0.062±0.051 | 0.083±0.029 | 0.213 | 0.097±0.026 | 0.010±0.029 |
| engram_tem | 0.125±0.000 | 0.104±0.106 | 0.229±0.156 | **0.509** | 0.181±0.010 | −0.042±0.053 |
| sw_etem | 0.167±0.059 | 0.083±0.118 | 0.104±0.106 | 0.204 | **0.208±0.034** | 0.010±0.015 |
| gru | 0.083±0.059 | 0.083±0.029 | 0.104±0.059 | 0.093 | 0.028±0.026 | 0.000±0.026 |
| transformer | 0.125±0.088 | 0.062±0.088 | 0.104±0.078 | 0.204 | 0.035±0.020 | 0.021±0.029 |

Key findings (full reasoning in `agent/docs/stage7_zeroshot_continual.md`):
- **Strict = information-theoretic chance for TEM** (Top-1 0.000–0.021 vs
  0.040): the (u→v) transition is absent from training AND the walk, and
  rooms are random vectors → nothing to infer from.
- **Baseline above-chance strict scores are a label-space artifact, not
  generalization.** Reshuffled per-env labels mean a held-out transition in
  E3's label space can be a legal trained transition in env k's label
  space. HIT PROVENANCE (printed every run): E0 map explains **0** hits for
  all models; E2 (LAST stage) explains 10 of 12 attributable GRU/transformer
  hits → memorized vector maps + weight recency.
- **Revealed discriminates:** engram_tem Top-1|covered = 0.509 and ZS t40 =
  0.229 (best of any model); TEM continual ACC 0.097–0.208 vs baselines
  0.028–0.035 (3–6× gap). Coverage at t40 = 0.396.
- **λ=0.25 drowns the memory channel**: on covered queries pure
  `retrieve_from_memory()` is right where `W_out·g + 0.25·mem` is wrong
  (probe: 2/2 vs 0/16) → next lever is raising memory_hint_weight or
  gating W_out.
- New API: `TEMCore.retrieve_from_memory(g_t)`; R-probes snapshot/restore
  memory (`deepcopy` fails: g_t carries a grad graph).
- W&B: stage7 runs (tags stage7/zero-shot/continual/held-out-edges/tem)
- Plot: experiments/plots/step7_zeroshot_continual.png

### Build Rules
- Incremental: one module per turn, verify before moving on
- No CLI arguments — all config via YAML files
- W&B experiment tracking for every experiment
- Git commit every turn
- Each module has a `if __name__ == "__main__":` demo block
- Runs in <60s on CPU/GPU, <2 GB VRAM
- **Package management: use `uv add <package>` — NEVER create requirements.txt**

### Architecture
```
configs/          → YAML configs (global + per-experiment)
src/data/         → Stage 1: grid world generator
src/topology/     → Stage 2: Watts-Strogatz small-world mask
src/memory/       → Stage 3: Hebbian + Engram Hopfield
src/models/       → Stage 4: TEM core + Stage 5: baselines
src/utils/        → metrics + wandb tracking
experiments/      → step1..step7 scripts (config-driven)
agent/            → this folder (memory, updates, docs)
```

### TEM Prediction Recipe (fixed in stage 6, config-driven)
- `bind_mode: successor` — bind g_{t-1} ⊗ x_t (memory predicts x_{t+1});
  legacy `current` binds g_t ⊗ x_t and can only retrieve x_t
- `memory_hint_weight: 0.25` — λ in `x̂ = W_out g + λ·retrieve(g)`
- `normalize_pred: false` — targets are `randn` with ‖x‖ ≈ √n_x, not unit
- `full_sequence_loss: true` — mean loss over all timesteps, one backward
- memory state persists across sequences during training; eval uses
  `bind=False` (no validation-time updates)

### Key Hyperparameters (tiny_grid.yaml)
- grid_size: 5
- n_envs: 3
- obs_dim: 16
- heldout_frac: 0.2
- seed: 42

### W&B Config
- entity: gauravupreti232-github-indian-institute-of-information-
- project: TEM

---

## Module Status

| Stage | Module | Status | Commit |
|-------|--------|--------|--------|
| 1 | tiny_grid_world.py | ✅ Done | 3fb23b9 |
| 2 | small_world.py | ✅ Done | a0b3f5a |
| 3a | hebbian_std.py | ✅ Done | 48b88f0 |
| 3b | engram_hopfield.py | ✅ Done | 1deb818 |
| 4 | tem_core.py | ✅ Done | 46e98c0 |
| 5 | baselines.py | ✅ Done | f2043c2 |
| 6 | step6_ablation_variants.py | ✅ Done | d2d6313 |
| 7 | step7_zeroshot_continual.py | ✅ Done | (this turn) |
| utils | tracking.py | ✅ Done | 3fb23b9 |
| utils | metrics.py | ✅ Done | 3fb23b9 |
