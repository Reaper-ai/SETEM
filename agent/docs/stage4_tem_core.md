# Stage 4: TEM Core

## Purpose
Minimal vanilla Tolman-Eichenbaum Machine with pluggable topology and memory modules.

## Math & Design

### State Update
$$\mathbf{g}_t = \text{norm}(W_{rec} \mathbf{g}_{t-1} + W_{in} \mathbf{x}_t)$$

where $W_{rec} = W_a \odot S$ (small-world masked recurrent weights).

### Memory Binding (two modes, `bind_mode`)
- **`"current"`** (legacy): $M_t = \gamma M_{t-1} + \eta \cdot \mathbf{g}_t \otimes \mathbf{x}_t$
  — retrieval with cue $\mathbf{g}_t$ returns ≈ $\mathbf{x}_t$
- **`"successor"`** (fixed recipe): $M_t = \gamma M_{t-1} + \eta \cdot \mathbf{g}_{t-1} \otimes \mathbf{x}_t$
  — a learned successor map; retrieval estimates
  $\mathbb{E}[\mathbf{x}_{t+1} \mid \mathbf{g}_t]$
- **Hebbian**: key $\mathbf{g}$ → value $\mathbf{x}$ in matrix $M$
- **Engram**: successor mode stores hetero-associative slots
  `[normalize(g) ; normalize(x)]`, cue `[normalize(g) ; 0]`, value = second half

### Prediction
$$\hat{\mathbf{x}}_{t+1} = W_{out} \mathbf{g}_t + \lambda \cdot \text{retrieve}(\mathbf{g}_t)$$
optionally L2-normalized when `normalize_pred=True`.

| Knob | Default (legacy) | Fixed recipe (stage 6) |
|------|------------------|------------------------|
| `bind_mode` | `"current"` | `"successor"` |
| `memory_hint_weight` (λ) | 0.5 | 0.25 |
| `normalize_pred` | true | false |
| training loss | last timestep only | mean over all timesteps |

> Legacy defaults are kept so stages 4–5 remain reproducible; experiment
> configs set the fixed recipe explicitly (see `exp6_ablation.yaml`).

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
| `topology_mask` | None (dense) | (n_g, n_g) binary mask from Stage 2 |
| `bind_mode` | "current" | "current" or "successor" binding |
| `memory_hint_weight` | 0.5 | λ, memory weight in the prediction |
| `normalize_pred` | true | L2-normalize the prediction |
| `gamma` | 0.9 | Hebbian decay |
| `lr` | 0.001 | Learning rate |

## Verified Results (2026-12-08)
- 2048 parameters
- Training: loss 1.049 → 0.968 (50 epochs) — stage-4 legacy recipe
- Small-world: σ_SW=2.15, mask density=0.125
- Gradient flows correctly through W_in
- After the stage-6 recipe fix: val cosine 0.085 → 0.34–0.36
  (see `agent/docs/stage6_ablation.md`)
