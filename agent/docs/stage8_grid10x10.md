# Stage 8 — Scaling SW-ETEM to the 10×10 Grid

**Date:** 2026-12-10 · **Status:** complete
**Config:** `configs/exp8_grid10x10.yaml`
**Runner:** `experiments/step8_grid10x10_scale.py`
**Plot:** `experiments/plots/step8_grid10x10.png`

## 1. Motivation — three questions the 5×5 toy grid could not answer

Stages 1–7.5 all ran on a 5×5 grid (25 states, `n_g=32`, `obs_dim=16`).
Stage 8 scales every dimension of the problem by 4× and asks:

| # | Question | How it is measured |
|---|---|---|
| 1 | **Scale** — does the Stage-7.5 recipe (successor binding + engram + confidence gate) survive a 4× larger problem? | the unified table on 100 states, 6 continual stages, 2 novel envs |
| 2 | **Sparsity** — is the small-world mask still an efficiency win, and what does it actually buy? | ACTIVE parameters (dead `W_a` entries excluded) and ρ = kept entries / `n_g²` |
| 3 | **Projection** — is the structural branch better off nonlinear? | `proj_type: "linear" \| "mlp"` with two otherwise-identical arm pairs |

## 2. What changed in the code

### 2.1 `proj_type` on `TEMCore` (`src/models/tem_core.py`)

```
proj_type = "linear"   x_proj = W_out · g                      (Stages 4–7.5)
proj_type = "mlp"      x_proj = W_2 · GELU(W_1 g + b_1) + b_2  (Stage 8)
```

- The MLP **replaces** `W_out` (the two are mutually exclusive, so each arm
  carries exactly one decoder); `proj_hidden` defaults to `max(n_g/2, n_x)`
  (= 64 at `n_g=128`, `n_x=32`).
- A new `project(g_t)` helper hides the difference; `predict_observation()`
  and the `scale_match` norm ratio both go through it, so the memory
  readout, the confidence gate and scale matching are **bit-identical**
  between the two decoder types.
- Default is `linear` → Stages 4–7.5 are unaffected (regression-checked by
  the stage-3a/3b demos and `TEMCore` Test 9).

Cost of the head at this size: `W_out` = 32×128 = 4,096 vs the MLP head =
128×64 + 64 + 64×32 + 32 = **10,336** (+6,240 parameters, +152%).

### 2.2 `engram_top_k` retrieval (`src/memory/engram_hopfield.py`)

`EngramHopfield.retrieve(cue, top_k=None)` can restrict the Modern-Hopfield
attention to the `top_k` best-matching active slots and renormalize:

$$\hat{x} = \sum_{i \in \text{top-}k} \text{softmax}(\beta_H s)_i\, E_i,
\qquad c = \max_{i \in \text{top-}k} \text{softmax}(\beta_H s)_i$$

- `top_k=None` (default) is exactly the Stage-3b…7.5 behaviour (attention
  over every active slot) — verified by Test 8's default guard.
- Stage 8 uses `engram_top_k: 12` against `engram_slots: 128`: with 128
  active prototypes a soft average over all of them dilutes the recall with
  weakly-matching slots, and the confidence (max attention) collapses
  toward `1/N_active`. Restricting to the 12 best matches can only *sharpen*
  the confidence, and the demo verifies `conf(top-k) ≥ conf(all)` while the
  recall still matches the cue.
- `TEMCore` forwards `engram_top_k` into both engram retrieval paths
  (successor and legacy observation-cue); the Hebbian memory ignores it.

### 2.3 `WandbTracker.log_table()` (`src/utils/tracking.py`)

Small addition so benchmark tables land in W&B as `wandb.Table`s
(`table/unified`) instead of only stdout.

## 3. Protocol

### 3.1 Data

| | Stage 7 / 7.5 | **Stage 8** |
|---|---|---|
| grid | 5×5 = 25 states | **10×10 = 100 states** |
| edges (held out) | 40 (8) | **180 (36)** |
| directed ZS queries | 16 | **72 per env**, pooled over E6+E7 → **144** |
| chance Top-1 | 1/25 = 0.040 | **1/100 = 0.010** |
| `obs_dim` / `n_g` | 16 / 32 | **32 / 128** |
| environments | 4 (E0–E2 continual, E3 ZS) | **8 (E0–E5 continual, E6–E7 ZS)** |
| trajectories (train/val) | 20 / 5 × length 15 | **24 / 8 × length 30** |
| topology `k` | 4 (ρ = 0.125) | **16 (ρ = 0.125)** |
| engram slots / k-WTA / top-k | 32 / 4 / — | **128 / 8 / 12** |

### 3.2 Budget

`n_epochs = 30` per continual stage × 24 trajectories × 30 steps, six
stages, 9 arms × 3 seeds = **27 trainings**. Measured: one model/seed ≈
63 s → ≈ 28 min of training plus ≈ 8 min of evaluation (the run prints
`Elapsed:` at the end).

### 3.3 Arms (9 = 7 required + 2 MLP ablation)

| arm | topology | memory | `proj_type` |
|---|---|---|---|
| vanilla_tem | dense | hebbian | linear |
| random_sparse_tem | Erdős-Rényi (ρ≈0.129) | hebbian | linear |
| sw_tem | Watts-Strogatz (ρ=0.125) | hebbian | linear |
| engram_tem | dense | engram | linear |
| sw_etem | Watts-Strogatz | engram | linear |
| gru / transformer | — | — | — |
| **engram_tem_mlp** | dense | engram | **mlp** |
| **sw_etem_mlp** | Watts-Strogatz | engram | **mlp** |

Every TEM arm uses the Stage-7.5 headline readout
(`readout_mode: "gated"`, `scale_match: true`), so the two MLP arms differ
from their linear twins in exactly one thing: the decoder.

### 3.4 Evaluation

- **Continual** — E0 → E1 → … → E5, no replay. After stage *k*, probe every
  env *j* with a frozen-weight walk (`t=200`) and query the 36 held-out
  edges → `R[k][j]`; `ACC = mean_j R[5][j]`,
  `BWT = 1/(K−1) Σ_{j<K} (R[K,j] − R[j,j])`, K = 6.
  **Revealed walk only**: Stage 7 established that the strict walk is
  information-theoretic chance (1/100), so re-running it across 6 stages ×
  6 envs would only cost time. Probes snapshot/restore the bound memory, so
  measurement never perturbs training (Stage-7.5 rule).
- **Zero-shot** — novel envs **E6 and E7** (sensory labels never trained
  on), walks `t ∈ {50, 100, 200}`, **both** conditions (`strict` on
  `adjacency_train`, `revealed` on the full adjacency), pooled over the two
  envs → 144 directed queries per (t_ctx, condition). Walk seeds are
  `(env, t_ctx, seed)` with no model/arm component, so every arm sees the
  identical walk.
- **Validation (protocol change vs Stage 6)** — next-observation MSE/cosine
  on the held-out validation walks, with the memory **reset and re-bound
  online (`bind=True`) while scoring**, per trajectory, averaged over
  E0–E5. Stage 6 scored with `bind=False` on a memory that accumulated
  across trajectories; Stage 8 scores each model the way it is trained, on
  trajectories it has not seen, so Val MSE is comparable to the
  online-binding zero-shot protocol. Baselines use a single
  `forward_sequence` pass.
- **Readout channels** — primary = the trained formula
  `(1−α)·project(g) + α·(‖p‖/‖m‖)·mem`; diagnostics = pure memory
  (`retrieve_from_memory`) and pure projection (`project(g)`). The GRU
  streams the walk **once** and reuses its final hidden state for all 72
  queries (identical maths to Stage 7's per-query re-run, 1/72 of the
  work); the Transformer still recomputes `[walk, x_u]` per query because
  self-attention is global, so its positional-encoding buffer is sized
  `max_seq_len: 512` for the 201-token walks (Stage 7 used the default 100
  with 41-token walks).

### 3.5 Active parameters

```
active_params = total_params − (n_g² − entries kept by the topology mask)
ρ             = kept entries / n_g²
```

Dense arms and the baselines keep every entry → ρ = 1.0. The mask is a
fixed buffer, so `W_a * S` is a dense multiply today; the reported ρ is the
structural sparsity the mask *encodes* (the FLOP/parameter share that a
sparse kernel or a pruned checkpoint would bank), and the table labels it
`W_a FLOP share`.

## 4. Results

**W&B:** run `oovxuxmk` (vital-durian-22) · **Elapsed:** 1,885 s (31 min)
for 27 trainings + all evaluations.

### 4.1 Unified table (the Stage-8 deliverable)

Revealed walks (R probes `t=200`, ZS `t=100`), 3 seeds, mean ± std.
Chance = 1/100 = 0.010.

| Model | Active Params | ρ | Val MSE | Val Cos | ZS Top-1\|cov | Continual ACC | BWT |
|---|---|---|---|---|---|---|---|
| vanilla_tem | 24,578 | 1.000 | 1.053±0.003 | 0.169±0.003 | 0.013±0.018 | 0.007±0.002 | −0.002±0.003 |
| random_sparse_tem | 10,314 | 0.129 | 1.014±0.003 | 0.183±0.003 | 0.000±0.000 | 0.007±0.002 | −0.006±0.004 |
| sw_tem | 10,242 | 0.125 | 1.008±0.003 | 0.186±0.004 | 0.013±0.018 | 0.007±0.002 | −0.005±0.001 |
| engram_tem | 24,578 | 1.000 | 1.039±0.007 | 0.246±0.002 | **0.518±0.016** | 0.132±0.013 | −0.009±0.013 |
| **sw_etem** | **10,242** | **0.125** | **0.974±0.007** | **0.255±0.002** | 0.492±0.050 | 0.140±0.013 | 0.001±0.007 |
| gru | 29,152 | 1.000 | 1.324±0.009 | 0.101±0.010 | 0.013±0.018 | 0.010±0.005 | 0.007±0.007 |
| transformer | 103,904 | 1.000 | **0.916±0.021** | **0.437±0.013** | 0.013±0.018 | 0.011±0.006 | 0.007±0.005 |
| engram_tem_mlp | 30,818 | 1.000 | 1.054±0.016 | 0.243±0.006 | 0.477±0.149 | **0.146±0.019** | 0.002±0.026 |
| sw_etem_mlp | 16,482 | 0.125 | 0.989±0.008 | 0.250±0.004 | 0.510±0.051 | 0.139±0.017 | 0.002±0.003 |

### 4.2 Finding 1 — the Stage-7.5 recipe transfers to 100 states

The engram arms are the only models above chance on both cognitive
measures, at 4× the state count and 6 continual stages:

- **ZS Top-1|covered = 0.477–0.518** (≈ 50× chance) vs 0.000–0.013 for
  every Hebbian arm and both baselines.
- **Continual ACC = 0.132–0.146** (13–15× chance) vs 0.007–0.011.
- **BWT ≈ 0** (−0.009 … +0.002) and the retention curves are **flat across
  E0→E5** — after6 stages there is no measurable decay of the earlier
  envs (plot panel c).
- Essentially all hits come from covered queries: at t=100, coverage =
  0.197 and raw Top-1 = 0.104 (engram_tem), so
  Top-1|uncov ≈ 0.002 ≈ chance — the answers are read out of the bound
  memory, not inferred.

Compared with Stage 7 (25 states, 3 stages): Top-1|cov 0.509 → 0.518
(engram_tem), ACC 0.181 → 0.132. Accuracy on covered queries is preserved;
the lower raw ACC is the harder task (chance fell from 0.040 to 0.010 and
the schedule doubled to 6 stages).

### 4.3 Finding 2 — sparsity is free, and at this scale slightly *better*

`sw_etem` (ρ = 0.125) versus its dense twin `engram_tem` (ρ = 1.0):

| | active params | Val MSE | Val Cos | ZS Top-1\|cov | ACC |
|---|---|---|---|---|---|
| engram_tem (dense) | 24,578 | 1.039±0.007 | 0.246±0.002 | **0.518±0.016** | 0.132±0.013 |
| sw_etem (ρ=0.125) | **10,242** | **0.974±0.007** | **0.255±0.002** | 0.492±0.050 | **0.140±0.013** |

- **58.3% fewer active parameters** (14,336 of 24,578) for a *better* Val
  MSE (−0.065) and Val Cos (+0.009), statistically indistinguishable
  ZS Top-1|cov (Δ = −0.026, within the 0.050 seed std) and slightly better
  ACC (+0.008).
- The mask costs nothing on the grid-world dynamics (Stage 6's "sparsity
  is free" holds at n_g = 128) and the recurrent FLOP share drops to
  **ρ = 0.125** — 1/8 of the `W_a` products.
- `random_sparse_tem` (ρ = 0.129) tracks `sw_tem` on every metric, so at
  this size *being* sparse matters, not *which* sparse pattern — the
  small-world structure neither helps nor hurts accuracy here, it just
  buys the parameter/FLOP saving.
- vs the transformer: `sw_etem` reaches 0.974 Val MSE with **10,242 active
  params against 103,904 (10.1×)**, while the transformer is at chance on
  both cognitive measures.

### 4.4 Finding 3 — the MLP projection head buys nothing

Table 4 of the run (Δ = mlp − linear, everything else identical):

| pair | Δ active | Δ Val MSE | Δ Val Cos | Δ ZS Top-1\|cov | Δ ACC | Δ BWT |
|---|---|---|---|---|---|---|
| engram_tem → _mlp | +6,240 | +0.014 | −0.003 | −0.041 | +0.014 | +0.011 |
| sw_etem → _mlp | +6,240 | +0.014 | −0.005 | +0.018 | −0.001 | +0.001 |

- **Cost:** +6,240 parameters (+25.4% over the 24,578-param linear arm).
- **Val MSE gets slightly worse** in both pairs (+0.014; the sw_etem pair's
  seed std is 0.008, so that one is a marginal ~1.7σ effect, the engram
  pair's is within noise).
- **ZS/ACC deltas are inside the seed spread** (Top-1|cov std across seeds
  is 0.016–0.149): −0.041 for `engram_tem_mlp` is not distinguishable
  from 0 given ±0.149, and +0.018 for `sw_etem_mlp` is not distinguishable
  from 0 given ±0.051. `engram_tem_mlp` posts the single best ACC (0.146)
  and `sw_etem_mlp` the second-best Top-1|cov (0.510), but neither is
  separable from its linear twin.
- **Verdict:** a 2-layer GELU decoder is *a* valid structural branch — it
  trains, its gradients reach every weight and the gate (verified in
  `TEMCore` Test 9), and it matches the linear head within noise — but at
  +25% parameters for no measurable gain, the linear `W_out·g` stays the
  right default. The structural prediction problem here is essentially
  linear in the state code, which is consistent with Stage 6's finding
  that TEM sits at its *linear* ceiling.

### 4.5 Finding 4 — the baselines again separate fit from retrieval

- **Transformer: best i.i.d. predictor, chance at everything cognitive.**
  Val MSE 0.916 / Val Cos 0.437 (best in the table) but ZS Top-1|cov
  0.013 and ACC 0.011 — both chance. It fits next-observation prediction
  from the context window without acquiring the held-out-edge structure.
- **GRU: worst Val MSE (1.324)** and chance everywhere.
- This reproduces the Stage-6/7 split at 4× scale: validation loss and
  zero-shot/continual retrieval are different capabilities, and only the
  engram-backed TEM has both above chance (0.974 Val MSE, second-best of
  any model, plus 0.492 Top-1|cov).

### 4.6 Zero-shot sweep and coverage

Revealed walk, pooled E6+E7 (144 directed queries per cell); coverage is
the fraction of queries whose held-out edge the walk traversed.

| Model | t50 Top-1 | t50 \|cov | t100 Top-1 | t100 \|cov | t200 Top-1 | t200 \|cov | strict t100 | pure mem (t100) |
|---|---|---|---|---|---|---|---|---|
| vanilla_tem | 0.005 | 0.000 | 0.002 | 0.013 | 0.000 | 0.000 | 0.000 | 0.028 |
| random_sparse_tem | 0.007 | 0.000 | 0.007 | 0.000 | 0.007 | 0.000 | 0.007 | 0.030 |
| sw_tem | 0.005 | 0.000 | 0.009 | 0.013 | 0.007 | 0.000 | 0.007 | 0.023 |
| engram_tem | 0.058 | 0.479 | 0.104 | 0.518 | 0.150 | 0.492 | 0.007 | 0.097 |
| sw_etem | 0.067 | 0.559 | 0.102 | 0.492 | 0.123 | 0.392 | 0.002 | 0.106 |
| gru | 0.002 | 0.000 | 0.002 | 0.013 | 0.009 | 0.009 | 0.009 | 0.002 |
| transformer | 0.009 | 0.060 | 0.007 | 0.013 | 0.007 | 0.015 | 0.005 | 0.007 |
| engram_tem_mlp | 0.067 | 0.536 | 0.100 | 0.477 | 0.125 | 0.403 | 0.002 | 0.093 |
| sw_etem_mlp | 0.072 | 0.578 | 0.100 | 0.510 | 0.127 | 0.398 | 0.002 | 0.104 |
| *coverage* | — | **0.116** | — | **0.197** | — | **0.303** | — | — |

- **Raw Top-1 grows with walk length** (engram_tem 0.058 → 0.104 → 0.150)
  exactly tracking coverage (0.116 → 0.197 → 0.303).
- **Top-1|cov is flat-to-slightly-down** (0.479 → 0.518 → 0.492): as walks
  get longer the *covered* set grows to include edges traversed early and
  then decayed/blurred, so the conditional number is a slightly harder
  average. The capability per covered query is ~0.4–0.55 throughout.
- **Strict is chance for every model** (0.000–0.009 vs 0.010) — the
  Stage-7 information-theoretic result holds at 100 states, and this time
  no baseline rides above chance on label-space artifacts (at 1/100 the
  expected false-hit count over 144 queries is ≈1.4).
- **Pure memory vs pure projection:** for the engram arms the memory
  channel alone scores 0.093–0.106 while `project(g)` alone scores
  0.000–0.009 — the same channel split Stage 7 diagnosed, now at scale.

### 4.7 Gate discrimination (plot panel d)

| Model | γ | τ | α | α\|covered | α\|missed | c | Δα |
|---|---|---|---|---|---|---|---|
| vanilla_tem | 5.06±0.03 | 0.600±0.005 | 0.104±0.005 | 0.122±0.007 | 0.099±0.005 | 0.163±0.009 | +0.023 |
| random_sparse_tem | 5.69±0.04 | 0.594±0.008 | 0.089±0.007 | 0.109±0.013 | 0.085±0.005 | 0.171±0.010 | +0.024 |
| sw_tem | 5.72±0.01 | 0.588±0.004 | 0.093±0.008 | 0.114±0.014 | 0.088±0.007 | 0.174±0.012 | +0.026 |
| engram_tem | 4.63±0.10 | 0.114±0.007 | 0.713±0.019 | **0.840±0.023** | 0.682±0.021 | 0.353±0.024 | +0.158 |
| sw_etem | 4.30±0.18 | 0.210±0.040 | 0.645±0.012 | 0.805±0.026 | 0.606±0.020 | 0.391±0.041 | +0.198 |
| engram_tem_mlp | 4.33±0.06 | 0.173±0.006 | 0.649±0.029 | 0.804±0.031 | 0.611±0.030 | 0.351±0.040 | +0.193 |
| sw_etem_mlp | 4.13±0.05 | 0.272±0.011 | 0.601±0.027 | 0.788±0.041 | 0.555±0.028 | 0.414±0.046 | +0.233 |

- **The gate discriminates in every arm**: α|covered > α|missed everywhere
  (Δα = +0.023 … +0.233), and the separation is 5–9× larger for the engram
  arms than for the Hebbian ones.
- **Engram arms operate high on the gate** (α ≈ 0.60–0.71, τ = 0.11–0.27):
  the readout is a genuine blend and the memory term carries the answer.
- **Hebbian arms never open the gate** (α ≈ 0.09–0.10, τ ≈ 0.59 while
  confidence sits at c ≈ 0.16–0.17): the readout stays ~90% projection,
  and `project(g)` is at chance on held-out edges → chance ZS. Their low
  confidence is a property of the Hebbian confidence definition
  (‖Mᵀĝ‖/‖M‖_F): with 6 stages × 24 sequences × 30 steps of accumulated
  bindings the Frobenius denominator grows, so a single retrieval can never
  report high confidence. The Stage-7.5 diagnosis (scale match unlocks the
  gate) carries over; what is missing for Hebbian is *confidence*, not
  scale.
- The two MLP arms sit on the same operating points as their linear
  twins (α = 0.60–0.65 vs 0.65–0.71) — the decoder does not change how the
  gate behaves.

### 4.8 Why the Hebbian arms collapse at this scale (hypothesis)

Pure-memory Top-1 at t=100: engram 0.093–0.106 vs Hebbian 0.023–0.030.
Two mechanisms already measured elsewhere in the project:

1. **Decay vs walk length.** `γ = 0.9` per binding (Stage 3a: retention
   0.491 after 10 bindings). Stage-8 walks are 100–200 steps, so a binding
   made mid-walk has decayed to 0.9⁵⁰ ≈ 0.005 by query time; the Engram's
   slot allocation is effectively permanent, so it still recalls it.
2. **Capacity.** One (128×32) matrix absorbs every binding of a 6-stage
   run with exponential decay; the Engram spreads the same history over
   128 dedicated slots (k-WTA 8, top-12 retrieval).

Both are consistent with the observed ordering; separating them would
need a decay-sweep probe (γ ∈ {0.9, 0.99, 0.999} at fixed budget), which
is a candidate follow-up rather than a Stage-8 deliverable.

## 5. Reproduce

```bash
# smoke test: all 9 arms, tiny budget, no W&B (~10 s)
uv run python -c "import sys; sys.path.insert(0,'.'); \
  from experiments.step8_grid10x10_scale import main; \
  main('configs/exp8_grid10x10.yaml', demo=True)"

# full benchmark (27 trainings, ~31 min, W&B online)
uv run python -c "import sys; sys.path.insert(0,'.'); \
  from experiments.step8_grid10x10_scale import main; main()"
```

Outputs: stdout tables (unified, ZS sweep, gate, MLP ablation, sparsity),
`experiments/plots/step8_grid10x10.png`, W&B run with `table/unified`,
`model/*`, `zs/*`, `continual/*`, `gate/*`, `provenance/*` keys and the
plot + table artifacts.
