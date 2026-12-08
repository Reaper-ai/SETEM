# Stage 7: Zero-Shot Held-Out-Edge Retrieval + Continual Retention

## Purpose

Evaluate every Stage-6 model on the two cognitive hypotheses that i.i.d.
validation loss cannot measure:

1. **Zero-shot (ZS) held-out-edge generalization** — can the model predict
   `x_v` from `x_u` across an edge `(u, v)` it has never traversed, in a
   novel environment `E3` it has never trained on, using only a frozen-weight
   context walk of length `t_ctx ∈ {10, 20, 40}`?
2. **Continual retention** — after sequential training `E0 → E1 → E2` with
   no replay, does the model retain earlier environments? Reported as the
   final-row probe matrix `R[k][j]` → `ACC` (final-row mean) and
   `BWT = ½[(R[2][0]−R[0][0]) + (R[2][1]−R[1][1])]`.

One sequential training run per model/seed produces both evaluations.
7 models × 3 seeds (42/43/44), 50 epochs per stage, TEM recipe fixed from
Stage 6.

## Protocol

- Data: 5×5 grid, 4 envs (E0–E2 continual, E3 = ZS test), 8 held-out edges
  (20%) shared across envs, reshuffled sensory labels per env
  (`obs_k[s] = base_vec[π_k[s]]`), 20 train / 5 val trajectories of length 15.
- Queries: both directions of every held-out edge → **16 directed queries**.
- Top-1: nearest of the 25 room observations by cosine. **Chance = 1/25 = 0.04.**
- Walks are seeded per `(env, t_ctx, seed)` with no model/stage component, so
  every model and every R-matrix row sees the *same* walk → comparable.
- R-probes run with the bound memory snapshotted and restored
  (`snapshot_memory`/`restore_memory`): measurement must not perturb the
  continual run. (`deepcopy` is not usable — TEM's `g_t` carries a grad graph.)

### Two conditions, run side-by-side

| Condition | Walk on | Held-out edge `(u,v)` traversed? |
|-----------|---------|----------------------------------|
| **strict** (literal spec protocol) | `adjacency_train` | never — not in training, not in the walk |
| **revealed** (online-binding control) | full `adjacency` | may be, during the context walk |

Readout channels (per the spec's framing "online memory binding for TEM;
context window for GRU/Transformer"):

- **TEM** → pure memory retrieval `retrieve_from_memory(g(x_u))` (new API on
  `TEMCore`, factored out of `predict_observation`). The trained formula
  `x̂ = W_out·g + λ·mem` is scored too and logged as `*_direct`.
- **GRU** → prediction after streaming the walk + `x_u`.
- **Transformer** → last-position prediction over `[walk, x_u]`.

## Finding 1 — strict is information-theoretic chance (for TEM, exactly)

The target transition `(u→v)` appears **nowhere**: training used
`adj_train` (held-out edges removed in every env), the strict walk avoids
them, and rooms are random vectors with no geometric structure from which to
infer a missing edge. Any model scoring strictly must be exploiting an
artifact. Table 1 confirms this:

## Table 1 — spec protocol (STRICT), t_ctx = 40, 3 seeds

| Model | Params | ρ | ZS Top-1 Acc | ZS Cos | Continual ACC | BWT |
|---|---|---|---|---|---|---|
| vanilla_tem | 2,048 | 1.000 | 0.000 ± 0.000 | 0.043 ± 0.048 | 0.035 ± 0.026 | 0.010 ± 0.015 |
| random_sparse_tem | 2,048 | 0.160 | 0.000 ± 0.000 | 0.021 ± 0.041 | 0.035 ± 0.026 | 0.000 ± 0.026 |
| sw_tem | 2,048 | 0.125 | 0.000 ± 0.000 | 0.045 ± 0.025 | 0.035 ± 0.026 | −0.010 ± 0.039 |
| engram_tem | 2,048 | 1.000 | 0.021 ± 0.029 | 0.099 ± 0.029 | 0.021 ± 0.000 | 0.000 ± 0.026 |
| sw_etem | 2,048 | 0.125 | 0.021 ± 0.029 | 0.085 ± 0.033 | 0.042 ± 0.017 | 0.000 ± 0.026 |
| gru | 27,088 | 1.000 | **0.146 ± 0.078** | 0.043 ± 0.060 | 0.014 ± 0.010 | −0.021 ± 0.015 |
| transformer | 75,472 | 1.000 | 0.083 ± 0.078 | 0.093 ± 0.079 | 0.042 ± 0.000 | 0.031 ± 0.026 |
| *chance (1/25)* | — | — | *0.040* | *0.000* | *0.040* | *0.000* |

All five TEM variants sit at/below chance on ZS Top-1 and at chance on
continual ACC/BWT — exactly as the information-theoretic argument predicts.

## Finding 2 — the baselines' above-chance strict scores are a label-space artifact

GRU (0.146) and transformer (0.083) exceed chance on strict ZS, with hits at
cos +0.60…+0.74 on transitions never seen. This is **not** zero-shot
generalization. Because observations are reshuffled per env, a transition
forbidden in the eval env's label space can still be a perfectly legal,
heavily-trained transition in training env *k*'s label space:

```
env k trained:   base_vec[π_k[s]]  →  base_vec[π_k[s']]   for (s,s') ∈ adj_train
eval query:      base_vec[π_j[u]]  →  base_vec[π_j[v]]     (u,v) held out
same vectors ⇔   (π_k⁻¹π_j[u], π_k⁻¹π_j[v]) ∈ adj_train   ← often TRUE
```

The model has memorized vector→vector transition maps; it just applies one.
Since training is sequential `E0→E1→E2` with no replay, **weight recency**
selects which map dominates. The experiment attributes every strict hit to
the training-env map that explains it (`env_map_explains`):

**STRICT hit provenance** (t_ctx = 40, summed over 3 seeds, 48 queries/model)

| Model | hits | E0 map | E1 map | E2 map | none | queries explainable E0/E1/E2 |
|---|---|---|---|---|---|---|
| vanilla_tem | 0 | 0 | 0 | 0 | 0 | 2 / 3 / 3 |
| random_sparse_tem | 0 | 0 | 0 | 0 | 0 | 7 / 5 / 4 |
| sw_tem | 0 | 0 | 0 | 0 | 0 | 7 / 7 / 8 |
| engram_tem | 1 | 0 | 0 | 0 | 1 | 1 / 9 / 3 |
| sw_etem | 1 | 0 | 0 | 1 | 0 | 1 / 5 / 3 |
| gru | 7 | **0** | 4 | **6** | 1 | 8 / 13 / **27** |
| transformer | 4 | **0** | 1 | **4** | 0 | 6 / 12 / **25** |

- **E0 (first stage) explains 0 hits for every model.** E2 (last stage)
  explains 10 of the 12 attributable baseline hits.
- Predictions follow E2's map for 27/48 (GRU) and 25/48 (transformer)
  query-seed pairs vs 8/48 and 6/48 for E0 — a clean recency gradient.
- TEM variants almost never hit (1 hit each), because their readout routes
  through the abstract state `g`, which is env-agnostic: the conflicting
  per-env successors average out. TEM cannot even exploit the artifact.

**Conclusion:** strict-condition performance above chance measures memorized
observation-transition statistics + catastrophic-forgetting recency, not
zero-shot structural generalization. This is why the protocol was run in
both conditions rather than reporting the baseline numbers at face value.

## Finding 3 — revealed condition discriminates models (online binding works)

When the walk may traverse held-out edges, the answer can genuinely be bound
into memory during context exploration.

## Table 2 — online-binding control (REVEALED), 3 seeds

| Model | ZS t10 | ZS t20 | ZS t40 | cov t40 | Top-1 \| covered | Continual ACC | BWT |
|---|---|---|---|---|---|---|---|
| vanilla_tem | 0.104 ± 0.029 | 0.042 ± 0.029 | 0.104 ± 0.029 | 0.396 | 0.259 | 0.118 ± 0.026 | 0.083 ± 0.053 |
| random_sparse_tem | 0.146 ± 0.029 | 0.083 ± 0.059 | 0.083 ± 0.029 | 0.396 | 0.259 | 0.118 ± 0.020 | 0.042 ± 0.039 |
| sw_tem | 0.167 ± 0.029 | 0.062 ± 0.051 | 0.083 ± 0.029 | 0.396 | 0.213 | 0.097 ± 0.026 | 0.010 ± 0.029 |
| engram_tem | 0.125 ± 0.000 | 0.104 ± 0.106 | **0.229 ± 0.156** | 0.396 | **0.509** | 0.181 ± 0.010 | −0.042 ± 0.053 |
| sw_etem | 0.167 ± 0.059 | 0.083 ± 0.118 | 0.104 ± 0.106 | 0.396 | 0.204 | **0.208 ± 0.034** | 0.010 ± 0.015 |
| gru | 0.083 ± 0.059 | 0.083 ± 0.029 | 0.104 ± 0.059 | 0.396 | 0.093 | 0.028 ± 0.026 | 0.000 ± 0.026 |
| transformer | 0.125 ± 0.088 | 0.062 ± 0.088 | 0.104 ± 0.078 | 0.396 | 0.204 | 0.035 ± 0.020 | 0.021 ± 0.029 |
| *chance (1/25)* | *0.040* | *0.040* | *0.040* | — | *0.040* | *0.040* | *0.000* |

- **Coverage** of held-out queries by the walk is 0.396 at t_ctx = 40 and
  grows with walk length (a 40-step walk touches a large fraction of the
  graph).
- **Top-1 | covered** is the binding-skill measure: **engram_tem 0.509** —
  correct retrieval on half of the queries whose transition it actually
  observed — vs 0.093 for the GRU. TEM variants (0.20–0.51) beat or match
  the baselines (0.09–0.20) with 13–37× fewer parameters.
- **Continual ACC (revealed):** TEM variants 0.097–0.208 vs baselines
  0.028–0.035 — a 3–6× gap. `sw_etem` leads (0.208), then `engram_tem`
  (0.181). BWT ≈ 0 for everyone: at this scale the probe floor (chance)
  dominates, so no measurable catastrophic forgetting beyond the
  information limit.

## Probe evidence (protocol validation, run before the full experiment)

Throwaway probes in `/tmp/opencode/` (not committed), all reproduced by the
final experiment:

1. **`probe_stage7.py`** — strict protocol = chance for every model; walk
   covers ~8–9 distinct states; strict query-edge coverage exactly 0.00.
2. **`probe_stage7b.py`** — revealed coverage grows with t_ctx; revealed
   Top-1 flat without proper readout.
3. **`probe_stage7c.py`** (decisive) — on *covered* queries, TEM pure memory
   retrieval = **2/2 correct**, while `W_out·g` alone = 0/16 and the trained
   combination `x̂ = W_out·g + 0.25·mem` = 0/16: **the binding machinery
   works; the W_out term drowns the memory hint at λ = 0.25.** This is why
   the experiment reads TEM out through `retrieve_from_memory()`.
4. **`probe_stage7d.py`** — GRU strict hits are real vectors (cos
   +0.60…+0.74, 10/16 predictions are true neighbours), not noise — which
   triggered the provenance analysis.
5. **`probe_stage7e.py`** — map attribution across GRU/transformer × 3
   seeds: E2 explains 14 of 16 probe hits, E0 explains 0 → recency.

## Takeaways

- **Strict = chance for TEM, by construction and by measurement.** The
  held-out transition is unobservable; reporting it as a model score would
  be reporting an artifact.
- **Baseline above-chance strict scores are memorized cross-env vector
  transitions with weight recency** (E0 explains 0 hits; E2 explains most).
  The provenance table is printed with every run so this can never be
  mistaken for generalization.
- **When the transition is observable (revealed), TEM's engram memory is
  the best retriever**: engram_tem Top-1|covered = 0.509 and ZS t40 = 0.229
  (highest of any model), and TEM variants lead continual ACC by 3–6×.
- **λ = 0.25 under-weights the memory channel**: pure retrieval beats the
  trained combination on covered queries (probe 3). Raising
  `memory_hint_weight` or gating `W_out` by retrieval confidence is the
  obvious next experiment.
- Small n (16 queries × 3 seeds) — treat individual model differences of
  ≤0.04 as noise; the TEM-vs-baseline gaps in Table 2 are the robust part.

## Files

- `configs/exp7_zeroshot_continual.yaml` — 4 envs, 3 seeds, t_ctx sweep,
  strict+revealed conditions, fixed TEM recipe
- `experiments/step7_zeroshot_continual.py` — runner (tables, provenance,
  W&B, plot)
- `experiments/plots/step7_zeroshot_continual.png` — 4 panels: ZS vs t_ctx
  (strict / revealed / Top-1|covered dotted), continual ACC, BWT
- `src/models/tem_core.py` — new `retrieve_from_memory()` API
- W&B: project `TEM`, tags `stage7/zero-shot/continual/held-out-edges/tem`
