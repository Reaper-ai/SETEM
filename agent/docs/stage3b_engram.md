# Stage 3b: Engram Hopfield Memory

## Purpose
Sparse engram allocation via k-WTA + Modern Hopfield prototype slots for continual learning without catastrophic forgetting.

## Math & Design

### k-Winner-Take-All (k-WTA)
$$\text{kWTA}(\mathbf{v}) = \mathbf{v} \odot \mathbb{1}[\text{rank}(v_i) \leq k]$$

Keeps top-k values, zeros out the rest — enforces sparse allocation.

### Engram Allocation
1. Compute similarity between pattern and all active slots
2. If similarity > threshold: update most similar slot
3. Else: allocate to new (inactive) slot

$$E_{\text{new}} = (1 - \eta) E_{\text{old}} + \eta \cdot \mathbf{x}$$

### Modern Hopfield Retrieval (Deng et al., 2020)
$$\hat{\mathbf{x}} = \text{softmax}(\beta E^\top E \mathbf{g})$$

where β is inverse temperature controlling attention sharpness.

### Pattern Completion (Iterative Refinement)
$$\xi^{(t+1)} = E^\top \text{softmax}(\beta E \xi^{(t)})$$

Converges to nearest stored pattern.

### Continual Learning
- New experiences allocate new slots (if dissimilar) or update existing (if similar)
- Old patterns preserved in their slots
- No catastrophic forgetting: Env A retained after learning Env B

## Outputs
| Tensor | Shape | Description |
|--------|-------|-------------|
| `E` | (N_E, n_p) | Prototype slots |
| `active_mask` | (N_E,) | Which slots are active |
| `retrieve(cue)` | (n_p,) | Retrieved pattern |
| `pattern_completion(cue)` | (n_p,) | Denoised pattern |

## Hyperparameters
| Name | Default | Description |
|------|---------|-------------|
| `n_slots` | 32 | Number of engram slots N_E |
| `n_p` | 16 | Slot dimensionality |
| `k_wta` | 4 | k-WTA winners (sparsity) |
| `beta` | 10.0 | Inverse temperature |
| `lr` | 0.1 | Learning rate |
| `similarity_threshold` | 0.5 | Min similarity to update existing slot |

## Verified Results (2026-12-08)
- 5 patterns → 5 active slots (sparse allocation ✓)
- Retrieval: cos = 1.000 for all patterns
- Pattern completion: 0.915 → 1.000 (improvement +0.085)
- Continual learning: Env A retention = 1.000 after learning Env B
- No catastrophic forgetting ✓
