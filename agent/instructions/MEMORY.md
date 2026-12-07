# SW-ETEM Agent Memory & Instructions

## Project: Small-World Engram Tolman-Eichenbaum Machine (SW-ETEM)

### Current State
- **Phase:** Stage 1 — Tiny Grid World Data Generator ✅ COMPLETE
- **Last Updated:** 2026-12-08
- **Active Task:** Ready for Stage 2 — Small-World Topology (`src/topology/small_world.py`)

### Stage 1 Results (2026-12-08)
- Grid: 5×5 = 25 states, 40 edges, 8 held out (20%)
- 3 environments, obs_dim=16
- 100 train + 20 val trajectories (length 20)
- W&B run: prime-sea-1 (09phhebm) — synced successfully
- All held-out edges verified absent from training adjacency
- Plot: experiments/plots/step1_adjacency.png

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
src/models/       → Stage 4: TEM core + baselines
src/utils/        → metrics + wandb tracking
experiments/      → step1..step5 scripts (config-driven)
agent/            → this folder (memory, updates, docs)
```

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
| 1 | tiny_grid_world.py | ⏳ Pending | — |
| 2 | small_world.py | ⏳ Pending | — |
| 3a | hebbian_std.py | ⏳ Pending | — |
| 3b | engram_hopfield.py | ⏳ Pending | — |
| 4 | tem_core.py | ⏳ Pending | — |
| 5 | baselines.py | ⏳ Pending | — |
| utils | tracking.py | ⏳ Pending | — |
| utils | metrics.py | ⏳ Pending | — |
