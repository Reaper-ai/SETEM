# Stage 1: Tiny Grid World Data Generator

## Purpose
Generate synthetic multi-environment grid-world datasets with shared graph geometry and reshuffled observations.

## Math & Design

### Grid Graph
- States: $V = \{0, 1, \ldots, N-1\}$ where $N = \text{grid\_size}^2$
- Edges: $E = \{(u,v) : |r_u - r_v| + |c_u - c_v| = 1\}$ (4-neighbor)
- Adjacency: $A \in \{0,1\}^{N \times N}$

### Multi-Environment Observations
- Environment $k$ has observation mapping $\phi_k: V \rightarrow \mathbb{R}^{d_{\text{obs}}}$
- Same graph topology across environments: $A_k = A \;\forall k$
- Reshuffled observations: $\phi_k = \pi_k \circ \phi_0$ where $\pi_k$ is a random permutation

### Held-Out Edges
- Randomly select fraction $\rho$ of edges: $E_{\text{heldout}} \subset E$
- Training adjacency: $A_{\text{train}} = A \setminus E_{\text{heldout}}$
- Zero-shot test: predict transitions across held-out edges

### Trajectories
- Random walks on $A_{\text{train}}$ with length $T$
- Output: state index sequences $\{(s_1, s_2, \ldots, s_T)\}$

## Outputs
| Tensor | Shape | Description |
|--------|-------|-------------|
| `adjacency` | $(N, N)$ | Full binary adjacency |
| `heldout_edges` | $(M, 2)$ | Held-out edge pairs |
| `train_trajectories` | list of $(T,)$ | State sequences |
| `observations` | $(K, N, d_{\text{obs}})$ | Per-env observations |

## Hyperparameters
| Name | Default | Description |
|------|---------|-------------|
| `grid_size` | 5 | Side length of grid |
| `n_envs` | 3 | Number of environments |
| `obs_dim` | 16 | Observation dimensionality |
| `heldout_frac` | 0.2 | Fraction of edges held out |
| `seed` | 42 | Random seed |
