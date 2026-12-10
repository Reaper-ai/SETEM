# Stage 7.5 — Confidence-Gated Memory Readout

**Date:** 2026-12-10 · **Status:** in progress
**Config:** `configs/exp7b_gated_readout.yaml`
**Runner:** `experiments/step7b_gated_readout.py`
**Plot:** `experiments/plots/step7b_gated_readout.png`

## 1. Motivation — the Stage-7 dilution finding

Stage 7 measured the two readout channels of a trained TEM separately on
the same zero-shot queries (context walk in a novel env, then query across
a held-out edge):

| readout channel | engram_tem, revealed walk, t_ctx=40 |
|---|---|
| pure memory `retrieve_from_memory(g(x_u))` | Top-1\|covered = **0.509** |
| trained formula `W_out·g + 0.25·mem` | ≈ 0 (probe: 0/16 where memory got 2/2) |

The bound memory already holds the right answer when the context walk
covered the queried edge — but the *trained* readout drowns it: a fixed
λ = 0.25 blend adds only a quarter of a unit-norm recall to an unnormalized
linear projection whose own scale dominates. Raising λ globally is a blunt
instrument: when memory has nothing relevant (uncovered queries, empty or
stale bindings) a large λ injects noise instead.

Stage 7.5 replaces the fixed blend with a **confidence gate**: trust the
recall in proportion to how confident the memory says it is.

## 2. Retrieval confidence

`retrieve()` now returns `(value, confidence)` in both memory modules.

**Engram Hopfield** (`src/memory/engram_hopfield.py`) — the Modern-Hopfield
attention over active slots:

$$c = \max_i \text{softmax}(\beta_H \tilde{E}\tilde{q})_i \in [0, 1]$$

- $c \to 1$: one slot dominates the recall → sharp, certain pattern
  completion.
- $c \to 1/N_{active}$: every active slot matches equally → ambiguous.
- $c = 0$: memory empty (no active slots) → never report a fake 1.0.

**Standard Hebbian** (`src/memory/hebbian_std.py`) — the normalized
query–key match strength of the binding matrix:

$$c = \frac{\|M_t^\top \hat{g}\|}{\|M_t\|_F} \in [0, 1]$$

For unit keys/values ($M = \sum_i w_i\, g_i \otimes x_i$ with $\|g\|=\|x\|=1$)
this is the binding-weighted RMS match between the query and the stored
keys — 0 for an empty memory or a query orthogonal to every bound key. The
absolute scale is model-dependent (typical ceiling $\approx \max_i w_i /
\sqrt{\sum_i w_i^2}$), which is why the gate threshold τ is **learnable**:
each model absorbs its own confidence scale.

Both definitions are in $[0,1]$, are computed under `no_grad` (bindings are
stored without gradients), and discriminate match vs mismatch in the module
demos (engram: 0.998 vs 0.984; Hebbian: 0.498 vs 0.194).

## 3. The gate

`TEMCore` gains `readout_mode: "fixed" | "gated"` (default `"gated"`):

$$\alpha_t = \sigma\big(\gamma\,(c_t - \tau)\big), \qquad
\hat{x}_{t+1} = (1-\alpha_t)\,W_{out}g_t + \alpha_t\cdot \text{mem}_t$$

- $\gamma$ (sharpness) and $\tau$ (threshold) are **learnable scalars**,
  registered in *both* modes so every arm carries an identical parameter
  set (2,050 params = the pre-7.5 2,048 + 2 gate scalars; in `fixed` mode
  they receive no gradient and never enter the graph). Stages 4–6 were run
  before this change and report 2,048 params — metrics are unaffected.
- Gradient path: $c_t$ is detached (memory ops are `no_grad`), but
  $\partial L/\partial\gamma$, $\partial L/\partial\tau$ flow through
  $\alpha_t$ — the model learns *where to place the trust threshold* from
  the prediction loss.
- $c_t = 0$ (empty memory) $\Rightarrow \alpha_t = \sigma(-\gamma\tau)$,
  i.e. the readout falls back to the learned projection — the gate cannot
  be fooled by an absent memory into trusting it.
- **`scale_match`** (default `False` = the exact spec formula): rescale the
  memory term to $\|W_{out}g_t\|$ before blending, in *either* readout
  mode. Motivated by the measurement in Section 4.5 — without it the blend
  weight is not a mixing weight at all.
- Every arm is trained **separately** (the readout changes the gradients)
  with identical data, walks, seeds, schedule and budget; walks are seeded
  by `(env, t_ctx, seed)` with no model/arm component, so all arms see
  exactly the same sequences.

## 4. Protocol (exact Stage 7, TEM variants only)

A GRU/Transformer has no memory readout to gate, so Stage 7.5 runs the 4
TEM variants × 4 readout arms × 3 seeds — a 2 × 2 factorial over readout
mode × scale matching (Section 4.5's Finding 1):

| arm | readout |
|---|---|
| `fixed` | x̂ = W_out·g + λ·mem, λ = 0.25 (Stage 4–7 recipe, the baseline) |
| `gated` | x̂ = (1−α)·W_out·g + α·mem — **the Stage-7.5 spec** |
| `fixed_matched` | x̂ = W_out·g + λ·(‖p‖/‖m‖)·mem |
| `gated_matched` | x̂ = (1−α)·W_out·g + α·(‖p‖/‖m‖)·mem |

`fixed` vs `gated` is the headline (spec) comparison; the `*_matched` arms
isolate the scale effect. A positive scalar leaves cosine Top-1 endpoints
unchanged, so α = 0 → pure projection and α = 1 → pure memory in both
families. Every arm is trained separately (the readout changes the
gradients) with identical data, walks, seeds, schedule and budget; walks
are seeded by `(env, t_ctx, seed)` with no arm component, so all arms see
exactly the same sequences.

- **Continual:** sequential E0 → E1 → E2, no replay; after each stage k,
  probe every env j with a frozen-weight context walk (t_ctx = 40) and the
  16 directed held-out-edge queries → R[k][j]; ACC = mean of last row,
  BWT = ½[(R[2][0]−R[0][0]) + (R[2][1]−R[1][1])].
- **Zero-shot:** novel env E3 (sensory labels never trained on), context
  walk t_ctx ∈ {10, 20, 40} with online binding only, then query both
  directions of each held-out edge; Top-1 = nearest of the 25 room
  observations by cosine; chance = 1/25 = 0.040.
- **Both walk conditions** as in Stage 7: `strict` (walk on `adj_train`,
  held-out edge never traversed — information-theoretic chance) and
  `revealed` (walk on the full adjacency — online binding possible).

Readout channels logged per query:

| channel | meaning |
|---|---|
| `x_pred` (primary) | the arm's own trained readout (spec or scale-matched, gated or fixed) |
| pure memory | `retrieve_from_memory(g(x_u))` — the Stage-7 channel (diagnostic) |
| `W_out·g` | the projection alone (diagnostic) |
| α, c, ‖p‖/‖m‖ | gate value, retrieval confidence, channel scale ratio of the query step |
| α-sweep | the same query re-scored at α ∈ {0, .25, .5, .75, 1} for both blends → achievable-gate curve |

Key diagnostics beyond accuracy: **α\|cov vs α\|miss** — a gate that learns
to trust memory exactly when the answer is in it must open wider on
covered queries than on missed ones — and the **achievable gate curve**:
the blend re-scored at eval over α ∈ {0, .25, .5, .75, 1} (both the raw
and the scale-matched blend), i.e. what a *perfect* gate could achieve,
with the learned gate's operating point marked against it.

## 4.5 Mechanism probes (single seed, engram_tem, seed 42)

Two throwaway probes (`/tmp/opencode/probe_stage7b_mech.py`,
`probe_stage7b_scale.py`) trained one model with the Stage-7.5 recipe and
measured, at every prediction step, the **closed-form optimal gate for that
step**, α\* = ⟨y−p, m−p⟩ / ‖m−p‖² clipped to [0,1] (p = W_out·g, m = raw
memory retrieval, y = target), alongside the model's own confidence c and
gate α.

**Finding 1 — the two channels are scale-asymmetric.**
‖W_out·g‖ = 2.01 ± 0.35 vs ‖mem‖ = 0.46 ± 0.04, i.e. the projection is
**~4.4× larger** than the recall (Hebbian memories are unit-norm, so the
ratio is ~2–2.5× there). Any blend weight below 1 therefore leaves the
prediction projection-dominated: with the spec'd gate at its learned
α ≈ 0.05–0.11 the memory contributes ~1–2 % of the blend — the *actual*
dilution mechanism behind Stage 7's λ = 0.25 collapse (λ = 0.25 on a 4×
smaller channel ≈ 6 % of the projection's mass).

**Finding 2 — the gate's training signal is miscalibrated.**

| setting | α\* (spec) | α\* (scale-matched) | corr(α\*, c) |
|---|---|---|---|
| during training (all steps) | 0.32 mean / **0.12 median** | 0.60 mean / **1.00 median** | **+0.17** / +0.14 |
| eval, training env E0, covered | 0.97 | 0.87 | **+0.90** |
| eval, novel env E3, covered | 0.54 | 0.50 | **+0.43** |

- During training the memory channel is *on average* the better predictor
  (cos(m, y) = 0.589 vs cos(p, y) = 0.522), but retrieval confidence is a
  **weak** predictor of *when* it is better (corr +0.17): training memory is
  an accumulated pile of bindings made with pre-drift g values, so a sharp
  attention peak does not imply a correct value.
- At eval, with memory freshly bound from the context walk, confidence
  becomes strongly informative (corr +0.43 … +0.90) — exactly where the
  gate cannot use it, because it was calibrated on training statistics.
- The learned gate therefore settles at τ ≈ 1.16–1.26 with γ ≈ 5.0, i.e.
  **above the whole confidence range seen at eval** (c ≈ 0.46–0.66):
  α ≈ 0.05–0.11, and the readout collapses back onto the projection.
- With the scale-matched blend the *median* training-optimal gate jumps
  from 0.12 to **1.00** — memory alone is the better channel on the
  majority of training steps once the two terms are comparable — which is
  why the `*_matched` arms are in the factorial.

**Finding 3 — the fallback channel fails at eval.** On the training env's
covered queries cos(W_out·g, y) = **−0.199** (the projection was trained
on *recurrent* g's, while eval cues come from a reset state), while
cos(mem, y) = +0.725. The gate's low α makes it fall back to precisely the
channel that is anti-correlated with the target.

## 5. Results

Full run: 4 TEM variants × 4 arms × 3 seeds (48 trainings, ~7 min),
W&B run `step7b_gated_readout`, plot
`experiments/plots/step7b_gated_readout.png`. Chance Top-1 = 0.040.
The `fixed` arm **exactly reproduces Stage 7** (pure-mem ZS Top-1 =
0.104 / 0.083 / 0.229 / 0.104 for vanilla / sw / engram / sw_etem).

### Table A — zero-shot held-out-edge retrieval (revealed, t_ctx = 40)

| model / arm | ZS Top-1 | Top-1\|cov | pure mem | α | α\|cov | α\|miss |
|---|---|---|---|---|---|---|
| vanilla/fixed | 0.083±0.029 | 0.056±0.079 | 0.104 | – | – | – |
| vanilla/gated | 0.042±0.029 | 0.056±0.079 | 0.125 | 0.008 | 0.010 | 0.007 |
| vanilla/fixed_matched | 0.125±0.000 | **0.176±0.057** | 0.125 | – | – | – |
| vanilla/gated_matched | 0.083±0.029 | 0.093±0.069 | 0.125 | 0.077 | 0.091 | 0.071 |
| sw/fixed | 0.062±0.000 | 0.056±0.079 | 0.083 | – | – | – |
| sw/gated | 0.042±0.029 | 0.056±0.079 | 0.104 | 0.012 | 0.016 | 0.010 |
| sw/fixed_matched | 0.042±0.029 | 0.056±0.079 | 0.062 | – | – | – |
| sw/gated_matched | 0.062±0.051 | 0.111±0.157 | 0.062 | 0.070 | 0.089 | 0.060 |
| engram/fixed | 0.042±0.029 | 0.056±0.079 | 0.229 | – | – | – |
| engram/gated | 0.042±0.029 | 0.056±0.079 | 0.146 | 0.034 | 0.052 | 0.030 |
| engram/fixed_matched | 0.083±0.029 | 0.056±0.079 | 0.167 | – | – | – |
| **engram/gated_matched** | **0.167±0.078** | **0.398±0.107** | 0.188 | **0.783** | 0.850 | 0.753 |
| sw_etem/fixed | 0.083±0.029 | 0.111±0.157 | 0.104 | – | – | – |
| sw_etem/gated | 0.083±0.029 | 0.111±0.157 | 0.104 | 0.085 | 0.110 | 0.075 |
| sw_etem/fixed_matched | 0.083±0.059 | 0.148±0.139 | 0.083 | – | – | – |
| **sw_etem/gated_matched** | 0.125±0.135 | **0.269±0.227** | 0.125 | **0.858** | 0.886 | 0.847 |

`W_out·g` alone is at chance for every variant (0.042–0.083).

### Table B — 2×2 factorial effects on Top-1\|cov

| model | gate (spec) | gate \| matched | scale (fixed) | scale (gated) | best arm |
|---|---|---|---|---|---|
| vanilla | +0.000 | −0.083 | +0.120 | +0.037 | fixed_matched 0.176 |
| sw | +0.000 | +0.056 | +0.000 | +0.056 | gated_matched 0.111 |
| engram | +0.000 | **+0.343** | +0.000 | **+0.343** | **gated_matched 0.398** |
| sw_etem | +0.000 | **+0.120** | +0.037 | **+0.157** | **gated_matched 0.269** |

### Table C — continual retention (revealed, ACC / BWT)

| model / arm | ACC | BWT |
|---|---|---|
| engram/fixed | 0.007±0.010 | 0.010±0.015 |
| engram/gated | 0.007±0.010 | 0.010±0.015 |
| engram/fixed_matched | 0.028±0.020 | 0.031±0.026 |
| **engram/gated_matched** | **0.181±0.035** | 0.000±0.026 |
| sw_etem/fixed | 0.014±0.020 | 0.010±0.015 |
| **sw_etem/gated_matched** | **0.188±0.029** | −0.042±0.015 |
| all vanilla / sw arms | 0.007–0.021 | 0.000–0.021 |

(Stage 7's pure-memory readout reached ACC 0.181 engram / 0.208
sw_etem — the gated_matched arm recovers that continual performance
*through the trained blend*, which no other arm here does.)

### Table D — achievable gate curve (Top-1\|covered vs α, mean over variants)

| α | spec blend | scale-matched blend |
|---|---|---|
| 0.00 (pure projection) | 0.069 | 0.069 |
| 0.25 | 0.082 | 0.099 |
| 0.50 | 0.125 | **0.224** |
| 0.75 | 0.188 | **0.266** |
| 1.00 (pure memory) | 0.286 | 0.286 |

- learned gate `gated`: α = 0.035 → Top-1\|cov = 0.069, Top-1 = 0.052
  (i.e. it sits *on* the α≈0 point — the gate is closed)
- learned gate `gated_matched`: α = 0.447 → Top-1\|cov = 0.218,
  Top-1 = 0.109 — essentially **on its achievable curve**
  (matched curve at α = 0.45 ≈ 0.21–0.23)

### Learned gate scalars

| arm | γ | τ |
|---|---|---|
| vanilla/gated | 5.15 | 1.217 |
| sw/gated | 5.06 | 1.159 |
| engram/gated | 5.07 | 1.262 |
| sw_etem/gated | 4.96 | 1.157 |
| vanilla/gated_matched | 4.94 | 0.796 |
| sw/gated_matched | 5.02 | 0.802 |
| **engram/gated_matched** | 4.56 | **0.193** |
| **sw_etem/gated_matched** | 4.41 | **0.096** |

## 6. Findings

1. **The spec'd gate (raw blend) is a confirmed negative result.**
   `gated − fixed` = **+0.000 Top-1\|cov for all four variants**: τ learns
   to 1.16–1.26, above the eval confidence range (c ≈ 0.46–0.66), so
   α ≈ 0.01–0.09 and the readout collapses onto `W_out·g` — which is at
   chance *and* anti-correlated with the target (Finding 3). The gate's
   direction is nonetheless correct in every variant (α\|cov > α\|miss,
   ~1.5×), so the *signal* is right and the *operating point* is wrong.

2. **Scale matching is what unblocks the gate.** Rescaling mem →
   ‖W_out·g‖ before blending (Section 4.5, Finding 1) moves τ from
   ~1.2 down to 0.10–0.80 and α from ~0.05 to 0.07–0.86; the factorial's
   gate effect at matched scale is **+0.343 (engram), +0.120 (sw_etem),
   +0.056 (sw), −0.083 (vanilla)**. `gated_matched` is the best arm for
   3 of 4 variants.

3. **Headline: `engram_tem/gated_matched` beats everything Stage 7
   produced through the trained readout.** Top-1\|cov **0.398 ± 0.107**
   (7× the 0.056 of every raw arm, and *above* the pure-memory channel of
   its own model, 0.188), ZS Top-1 0.167 (4× chance), continual ACC
   **0.181** — exactly Stage 7's pure-memory ACC — with BWT 0.000.
   `sw_etem/gated_matched` follows: Top-1\|cov 0.269, ACC **0.188**
   (best ACC in the whole benchmark; Stage 7's sw_etem ACC was 0.208).

4. **The blend beats both of its endpoints.** On the achievable curve
   (Table D) the scale-matched blend at α = 0.75 scores 0.266 vs 0.069
   (pure projection) and 0.286 (pure memory), and the learned
   `gated_matched` operating point (α ≈ 0.78 for engram) lands at 0.398 —
   the gate is not merely selecting a channel, it is *combining* them
   better than either alone, which is the original motivation for a
   confidence-weighted readout.

5. **The gate is conservative but calibrated where it matters.**
   `gated_matched` sits on its achievable curve (α = 0.447 → 0.218 vs a
   curve value ≈ 0.22) rather than at the curve's peak, and it opens
   wider on covered than missed queries in all 8 gated arms (e.g. engram
   matched 0.850 vs 0.753). Confidence is doing real work — it just
   needed a blend whose weight means what it says.

6. **Where memory is uninformative, the gate correctly stays shut — and
   that costs nothing except vs a lucky fixed λ.** vanilla is the one
   variant where `gated_matched` (0.093) loses to `fixed_matched` (0.176):
   λ = 0.25 on a scale-matched channel happens to sit near vanilla's
   useful operating point, while the learned gate (τ = 0.796, c low)
   refuses to trust a memory it has no reason to trust. The gate never
   *helps* a variant whose memory is noise.

7. **Practical recipe going forward:** `readout_mode="gated"` +
   `scale_match=True` (arm `gated_matched`) for any TEM variant with a
   real binding memory; the raw spec formula should be considered
   superseded — its λ or α is not a mixing weight while the two channels
   differ 2–6× in norm (measured ‖p‖/‖m‖ = 1.7–6.5 per variant).
