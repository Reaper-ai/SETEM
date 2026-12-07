# Stage 4: TEM Core

## Purpose
Minimal vanilla Tolman-Eichenbaum Machine with pluggable topology and memory modules.

## Math & Design

### State Update
$$\mathbf{g}_t = \text{norm}(W_{rec} \mathbf{g}_{t-1} + W_{in} \mathbf{x}_t)$$

where $W_{rec} = W_a \odot S$ (small-world masked recurrent weights).

### Memory Binding
- **Hebbian**: $M_t = \gamma M_{t-1} + \eta \cdot \mathbf{g}_t \otimes \mathbf{x}_t$
- **Engram**: k-WTA allocation of observations into prototype slots

### Prediction
$$\hat{\mathbf{x}}_{t+1} = \text{norm}(W_{out} \mathbf{g}_t + \alpha \cdot \text{memory\_retrieval})$$

where α = 0.5 balances learned projection and memory hint.

## Architecture
```
x_t → [W_in] → g_t → [W_out] → x_pred
              ↓
        [Memory] → retrieval hint
              ↓
        [W_a ⊙ S] → recurrent update
```

## Pluggable Components
| Component | Options | Source |
|-----------|---------|--------|
| Memory | "hebbian" or "engram" | Stage 3a / 3b |
| Topology | dense or small-world mask | Stage 2 |
| Data | grid-world sequences | Stage 1 |

## Outputs
| Tensor | Shape | Description |
|--------|-------|-------------|
| `g_t` | (n_g,) | Abstract state |
| `x_pred` | (n_x,) | Predicted observation |
| `loss` | scalar | MSE prediction loss |

## Hyperparameters
| Name | Default | Description |
|------|---------|-------------|
| `n_g` | 32 | Abstract state dimensionality |
| `n_x` | 16 | Observation dimensionality |
| `memory_type` | "hebbian" | "hebbian" or "engram" |
| `use_small_world` | true | Apply topology mask |
| `gamma` | 0.9 | Hebbian decay |
| `lr` | 0.001 | Learning rate |

## Verified Results (2026-12-08)
- 2048 parameters
- Training: loss 1.049 → 0.968 (50 epochs)
- Small-world: σ_SW=2.15, mask density=0.125
- Test MSE: 0.944, avg cosine: 0.290
- Gradient flows correctly through W_in
