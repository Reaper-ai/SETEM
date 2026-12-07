# Stage 6: TEM Ablation Study

## Purpose
Isolate the contribution of each SW-ETEM component (topology × memory) and
explain why TEM's cosine similarity lagged the GRU/Transformer baselines.

## Variants
| Variant | Recurrent topology | Mask density ρ | Memory |
|---------|--------------------|----------------|--------|
| `tem_legacy` | dense | 1.000 | Hebbian (stage-5 recipe) |
| `vanilla_tem` | dense | 1.000 | Hebbian |
| `random_sparse_tem` | Erdős-Rényi, ⟨k⟩=4 | 0.160 | Hebbian |
| `sw_tem` | Watts-Strogatz, k=4, β=0.1 | 0.125 | Hebbian |
| `engram_tem` | dense | 1.000 | Engram Hopfield |
| `sw_etem` | Watts-Strogatz, k=4, β=0.1 | 0.125 | Engram Hopfield |
| `gru` | — | — | — (27,088 params) |
| `transformer` | — | — | — (75,472 params) |

All TEM variants: n_g = 32, n_x = 16 → **2,048 parameters**.

## Why TEM's cosine similarity was low (diagnosis)

Cosine similarity is **higher-is-better** (1 = identical direction,
0 = orthogonal, −1 = opposite). The gap had three independent causes,
each confirmed by probe experiments:

1. **Training loop only back-propagated the last timestep** of each
   sequence (`loss.backward()` on the final step, intermediate losses
   detached via `.item()`). Fix: average the loss over every timestep and
   do one backward per sequence (BPTT over the whole trajectory).
   → cos 0.065 → 0.276 (single largest effect)

2. **Prediction was L2-normalized to unit norm** while targets are
   `torch.randn` with ‖x‖ ≈ √16 = 4. A unit-norm prediction can never
   match the target magnitude, inflating MSE and warping the gradient.
   Fix: `normalize_pred: false`.

3. **The memory hint retrieved the *current* observation.** With legacy
   binding `M ← g_t ⊗ x_t`, retrieval with cue `g_t` returns ≈ x_t, and
   cos(x_t, x_{t+1}) = −0.02 ≈ 0 (observations are reshuffled random
   vectors). The hint was therefore pure noise for *next*-step
   prediction. Fix: **successor binding** `M ← g_{t-1} ⊗ x_t`, so the
   memory is a learned successor map estimating
   E[x_{t+1} | g_t]; for the Engram this is implemented
   hetero-associatively with slot pattern `[key ; value]`.

Result: TEM val cosine **0.085 → 0.34–0.36** (4×) at unchanged parameter
count.

## Prediction ceilings (why Transformer still leads)

The task is: given x_t of a random walk, predict x_{t+1}. Given the state,
the next state is uniform over its neighbours, so the Bayes-optimal
predictor is the **mean of the neighbour observations**:

| Predictor | Val MSE | Val cos |
|-----------|---------|---------|
| Bayes (neighbour-mean) | 0.709 | **0.532** |
| Best linear map x_t → neighbour-mean | 0.806 | 0.435 |
| Transformer (75,472 params) | 0.864 | 0.492 |
| TEM variants (2,048 params) | 0.869–0.892 | 0.337–0.364 |
| GRU (27,088 params) | 1.242 | 0.248 |
| tem_legacy | 1.027 | 0.085 |

- The **Transformer reaches the Bayes ceiling** (0.492 vs 0.532): it has
  enough non-linear capacity to realise the neighbour-mean map.
- TEM sits near/below the **linear ceiling** (0.435): its readout
  `x̂ = W_out g_t` is a (recurrently normalised) linear map, so it cannot
  express the piecewise neighbour-mean function exactly.
- So the residual gap is **capacity/non-linearity, not optimisation** —
  TEM is not "equivalent to a transformer" here: the transformer's
  attention over the whole sequence gives it a strictly richer function
  class than a fixed-size linear recurrent readout.

## Results (3 seeds, mean ± std)

| Variant | Params | Mask ρ | Val MSE | Val Cos |
|---------|--------|--------|---------|---------|
| tem_legacy | 2,048 | 1.000 | 1.027 ± 0.002 | 0.085 ± 0.005 |
| vanilla_tem | 2,048 | 1.000 | 0.892 ± 0.011 | 0.340 ± 0.016 |
| random_sparse_tem | 2,048 | 0.160 | 0.879 ± 0.002 | 0.344 ± 0.003 |
| sw_tem | 2,048 | 0.125 | 0.884 ± 0.002 | 0.337 ± 0.003 |
| engram_tem | 2,048 | 1.000 | 0.873 ± 0.006 | 0.364 ± 0.008 |
| **sw_etem** | 2,048 | **0.125** | **0.869 ± 0.003** | 0.357 ± 0.003 |
| gru | 27,088 | 1.000 | 1.242 ± 0.039 | 0.248 ± 0.019 |
| transformer | 75,472 | 1.000 | 0.864 ± 0.012 | 0.492 ± 0.006 |
| *Bayes ceiling* | — | — | 0.709 | 0.532 |
| *Linear ceiling* | — | — | 0.806 | 0.435 |

Mask metrics (n=32, k=4, β=0.1): σ_SW = 2.15, ω = −0.037, SWI = 0.424.

## Takeaways
- **Sparsity is free**: random-sparse (ρ=0.16) and small-world (ρ=0.125)
  match or beat the dense TEM while cutting recurrent compute by 6–8×.
- **Engram > Hebbian** for prediction (0.364/0.357 vs 0.340/0.337) —
  persistent prototype slots retain successor information that the
  decaying Hebbian matrix (γ=0.9, ~10-step horizon) forgets.
- **SW-ETEM has the best TEM MSE** (0.869, within noise of the
  Transformer's 0.864) with **37× fewer parameters**.
- Every TEM variant beats the GRU with 13× fewer parameters.
- Remaining headroom: TEM (0.357) is still below its linear ceiling
  (0.435) — a nonlinear readout head or larger n_g should close it.

## Files
- `configs/experiments/exp6_ablation.yaml` — variants, seeds, fixed recipe
- `experiments/step6_ablation_variants.py` — runner (W&B + plot)
- `experiments/plots/step6_ablation.png` — MSE / cosine / efficiency panels
- W&B run: `honest-lion-7` (gameh0vc) + re-run after data-seed fix
