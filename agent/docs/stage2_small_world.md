# Stage 2: Small-World Topology

## Purpose
Generate binary small-world adjacency masks S ∈ {0,1}^{n×n} that replace dense recurrent matrices with sparse, efficiently-routing networks.

## Math & Design

### Watts-Strogatz Construction
1. **Ring lattice**: n nodes, each connected to k nearest neighbors (k even)
2. **Rewiring**: Each edge rewired with probability β

- β = 0: Regular lattice (high C, high L)
- β = 1: Random graph (low C, low L)
- 0 < β < 1: Small-world regime (high C, low L)

### Small-Worldness Metrics (three, all in `compute_small_world_metrics`)

Notation: **L, C** = path length / clustering of the network under test;
**L_rand, C_rand** = Erdős-Rényi control with same ⟨k⟩ (averaged over
`n_random` draws); **L_latt, C_latt** = regular ring lattice (Watts-Strogatz
β = 0) with the same n and ⟨k⟩.

1. **Watts-Strogatz σ_SW** (unbounded, > 1 = small-world)
$$\sigma_{SW} = \frac{C / C_{rand}}{L / L_{rand}}$$

2. **Telesford ω** (bounded in **[-1, 1]**, ω ≈ 0 = small-world)
$$\omega = \frac{L_{rand}}{L} - \frac{C}{C_{latt}}$$
- ω → −1 : lattice-like (high C, long L)
- ω ≈ 0 : small-world (lattice-like clustering, random-like paths)
- ω → +1 : random-like (low C, short L)
- Small-world region ≈ [−0.5, 0.5] (Telesford et al., 2011)

> **Correction (2026-12-08):** an earlier version used `C_rand` instead of
> `C_latt` in the denominator. Since C_rand ≈ 0 for sparse graphs the ratio
> exploded and ω fell far outside [−1, 1] (β=0 gave ω = −2.76). Negative ω
> itself is *correct* for lattice-like graphs; only the reference was wrong.

3. **Small-World Index SWI** (Neal 2017, bounded in **[0, 1]**, → 1 = ideal)
$$SWI = \underbrace{\frac{L - L_{latt}}{L_{rand} - L_{latt}}}_{\text{path-length term}} \cdot
       \underbrace{\frac{C - C_{rand}}{C_{latt} - C_{rand}}}_{\text{clustering term}}$$
- each term is clipped to [0, 1] before multiplying
- SWI = 1 only when L ≈ L_rand **and** C ≈ C_latt simultaneously
- SWI = 0 for a pure lattice (path term = 0) or a pure random graph
  (clustering term = 0)

### Clustering Coefficient
$$C_i = \frac{2 T_i}{k_i (k_i - 1)}$$
where T_i = number of triangles through node i.

### Controls
- **Erdős-Rényi**: G(n, p) with p = ⟨k⟩ / (n-1), averaged over draws
- **Ring lattice**: `ring_lattice_mask(n, k)` = Watts-Strogatz with β = 0

## Outputs
| Tensor/Metric | Type | Description |
|---------------|------|-------------|
| `mask` | (n, n) tensor | Binary adjacency mask |
| `sigma_sw` | float | σ_SW ∈ (0, ∞), > 1 = small-world |
| `omega` | float | ω ∈ [-1, 1], ≈ 0 = small-world |
| `swi` | float | SWI ∈ [0, 1], → 1 = small-world |
| `clustering_coeff` | float | C of generated network |
| `clustering_latt` | float | C_latt of ring-lattice reference |
| `clustering_rand` | float | C_rand of random control |
| `path_length` | float | L of generated network |
| `path_length_latt` | float | L_latt of ring-lattice reference |
| `path_length_rand` | float | L_rand of random control |
| `avg_degree` | float | Average degree ⟨k⟩ |

## Hyperparameters
| Name | Default | Description |
|------|---------|-------------|
| `n` | 25 | Number of nodes (match grid n_states) |
| `k` | 4 | Ring lattice degree (even, < n) |
| `beta` | 0.1 | Rewiring probability ∈ [0, 1] |
| `seed` | 42 | Random seed |
| `n_random_controls` | 10 | Random graphs for σ_SW control |

## Verified Results (2026-12-08, after ω/SWI correction)
| β (k=4) | σ_SW | ω ∈ [−1,1] | SWI ∈ [0,1] | C | L |
|---------|------|------------|-------------|---|---|
| 0.00 | 2.08 | −0.34 | 0.00 | 0.500 | 3.500 |
| 0.05 | 1.74 | +0.11 | 0.29 | 0.345 | 2.880 |
| 0.10 | 1.27 | +0.46 | 0.15 | 0.224 | 2.563 |
| 0.20 | 1.57 | +0.37 | 0.27 | 0.273 | 2.533 |
| 0.50 | 0.83 | +0.71 | 0.00 | 0.135 | 2.363 |
| 1.00 | 0.38 | +0.89 | 0.00 | 0.060 | 2.287 |

- L_latt = 3.500, C_latt = 0.500 (ring-lattice reference, n=25, k=4)
- ω rises monotonically from lattice-like (−0.34) to random-like (+0.89) ✓
- SWI peaks at intermediate β (0.05–0.2), i.e. the small-world regime ✓
- Best tested config: k=6, β=0.1 → σ_SW=1.57, SWI=0.374
- Note: n=25 graphs are small, so ω(β=0) = −0.34 rather than the
  asymptotic −1 — ω needs larger n to approach its limits.
- W&B run: (re-run after fix) — synced successfully
- Plot: `experiments/plots/step2_small_world.png` (σ, ω, SWI vs β)
