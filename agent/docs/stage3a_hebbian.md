# Stage 3a: Standard TEM Hebbian Memory

## Purpose
Fast associative memory matrix M_t that binds abstract relational state (g_t) with sensory observations (x_t) via outer-product Hebbian learning.

## Math & Design

### Hebbian Update
$$M_t = \gamma M_{t-1} + \eta \cdot \mathbf{g}_t \otimes \mathbf{x}_t$$

where:
- $\mathbf{g}_t \in \mathbb{R}^{n_g}$: abstract state (grid cells)
- $\mathbf{x}_t \in \mathbb{R}^{n_x}$: sensory observation (place cells)
- $\gamma \in [0, 1)$: decay factor (forgetting)
- $\eta$: learning rate

### Retrieval (Pattern Completion)
$$\hat{\mathbf{x}}_t = \text{norm}(M_t^\top \mathbf{g}_t)$$

### Inverse Binding
$$\hat{\mathbf{g}}_t = \text{norm}(M_t \mathbf{x}_t)$$

### Key Properties
- **Transient**: overwrites as new experiences arrive (why Engram Hopfield is needed)
- **Interference**: earlier pairs degrade as more pairs are bound
- **Decay**: γ controls retention vs. forgetting tradeoff

## Outputs
| Tensor | Shape | Description |
|--------|-------|-------------|
| `M` | (n_g, n_x) | Memory matrix |
| `retrieve(g)` | (n_x,) | Retrieved observation |
| `retrieve_g(x)` | (n_g,) | Retrieved abstract state |

## Hyperparameters
| Name | Default | Description |
|------|---------|-------------|
| `n_g` | 16 | Abstract state dimensionality |
| `n_x` | 16 | Sensory observation dimensionality |
| `gamma` | 0.9 | Decay factor ∈ [0, 1) |
| `eta` | 1.0 | Learning rate |

## Verified Results (2026-12-08)
- Single binding: cos = 1.000 (perfect retrieval)
- Sequential10 pairs: avg final cos = 0.756 (interference observed)
- γ=0.99: retention = 0.667 after 10 bindings
- Inverse binding: cos = 1.000
