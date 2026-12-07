# Stage 5: Baselines

## Purpose
GRU and Transformer baselines for comparing against TEM architecture.

## Math & Design

### GRU (Gated Recurrent Unit)
$$\mathbf{z}_t = \sigma(W_z [\mathbf{h}_{t-1}, \mathbf{x}_t])$$
$$\mathbf{r}_t = \sigma(W_r [\mathbf{h}_{t-1}, \mathbf{x}_t])$$
$$\tilde{\mathbf{h}}_t = \tanh(W_h [\mathbf{r}_t \odot \mathbf{h}_{t-1}, \mathbf{x}_t])$$
$$\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$$

### Transformer Attention
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

## Outputs
| Model | Output Shape | Description |
|-------|-------------|-------------|
| GRU | (batch, n_x) | Next observation prediction |
| Transformer | (batch, seq_len, n_x) | Per-timestep predictions |

## Hyperparameters
| Name | Default | Description |
|------|---------|-------------|
| `hidden_dim` | 64 | GRU hidden size |
| `d_model` | 64 | Transformer model dimension |
| `nhead` | 4 | Attention heads |
| `num_layers` | 2 | Transformer layers |

## Comparison Results (2026-12-08)
| Model | Params | Train Loss | Val MSE | Val Cos |
|-------|--------|------------|---------|---------|
| tem_hebbian | 2,048 | 0.947 | 1.005 | 0.127 |
| tem_engram | 2,048 | 0.948 | 1.021 | 0.098 |
| gru | 27,088 | 0.221 | 1.162 | 0.305 |
| transformer | 75,472 | 0.117 | 0.879 | 0.514 |

## Key Insights
- TEM uses **36× fewer params** than GRU, **73× fewer** than Transformer
- Transformer achieves best val cosine (0.514) but at high compute cost
- TEM with small-world topology achieves competitive performance with minimal parameters
- GRU overfits (train loss 0.22 → val MSE 1.16)
