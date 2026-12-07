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

### Small-Worldness Metric
$$\sigma_{SW} = \frac{C / C_{rand}}{L / L_{rand}} > 1$$

where:
- C = clustering coefficient of the network
- L = average shortest path length
- C_rand, L_rand = same metrics for Erdős-Rényi control with same ⟨k⟩

### Clustering Coefficient
$$C_i = \frac{2 T_i}{k_i (k_i - 1)}$$
where T_i = number of triangles through node i.

### Erdős-Rényi Control
- G(n, p) where p = ⟨k⟩ / (n-1)
- Averages over multiple random graphs for robust control metrics

## Outputs
| Tensor/Metric | Type | Description |
|---------------|------|-------------|
| `mask` | (n, n) tensor | Binary adjacency mask |
| `sigma_sw` | float | Small-worldness metric |
| `clustering_coeff` | float | C of generated network |
| `path_length` | float | L of generated network |
| `avg_degree` | float | Average degree ⟨k⟩ |

## Hyperparameters
| Name | Default | Description |
|------|---------|-------------|
| `n` | 25 | Number of nodes (match grid n_states) |
| `k` | 4 | Ring lattice degree (even, < n) |
| `beta` | 0.1 | Rewiring probability ∈ [0, 1] |
| `seed` | 42 | Random seed |
| `n_random_controls` | 10 | Random graphs for σ_SW control |

## Verified Results (2026-12-08)
- β=0: σ_SW=2.08 (regular lattice, high C)
- β=0.1: σ_SW=1.27 (small-world regime ✓)
- β=1: σ_SW=0.38 (random graph)
- k=6, β=0.1: σ_SW=1.57 (best tested config)
