# SW-ETEM Agent Memory & Instructions

## Project: Small-World Engram Tolman-Eichenbaum Machine (SW-ETEM)

### Current State
- **Phase:** Stage 9 — family trees (non-spatial relational graphs) ✅ COMPLETE
- **Last Updated:** 2026-12-14
- **Active Task:** Next options — autonomous multi-hop chaining (the
  model-chained diagnostic is at chance for all 8 arms: without the
  ground-truth prefix, argmin-per-hop composition collapses — train for
  it, or add a hop-pointer readout), a decay-sweep probe to separate the
  two Hebbian-at-scale failure modes (γ=0.9 walk-length decay vs 1-matrix
  capacity), a sparse `W_a` kernel to bank the ρ=0.125 FLOPs the mask
  currently only *encodes*, calibrating Hebbian confidence so its gate
  can open (τ≈0.59 vs c≈0.16).

### Stage 1 Results (2026-12-08)
- Grid: 5×5 = 25 states, 40 edges, 8 held out (20%)
- 3 environments, obs_dim=16
- 100 train + 20 val trajectories (length 20)
- W&B run: prime-sea-1 (09phhebm) — synced successfully
- Plot: experiments/plots/step1_adjacency.png

### Stage 2 Results (2026-12-08, metrics corrected)
- Watts-Strogatz generator with configurable n, k, β
- Reports σ_SW (unbounded), ω ∈ [-1,1], SWI ∈ [0,1]
- β=0.1, k=4: σ_SW=1.27, ω=+0.46, SWI=0.15
- β=0.05, k=4: SWI=0.29 (best small-world regime for n=25)
- k=6, β=0.1: σ_SW=1.57, SWI=0.374 (best tested config)
- W&B run: devoted-sound-2 (4jkabjv5) + re-run after fix — synced

### Stage 3a Results (2026-12-08)
- Hebbian memory: M_t = γM_{t-1} + η·g⊗x
- Single binding: cos=1.000 (perfect)
- 10 sequential pairs: avg final cos=0.756 (interference)
- γ=0.99 retention: 0.667 after 10 bindings
- W&B run: revived-mountain-3 (2zavmnz0) — synced successfully

### Stage 3b Results (2026-12-08)
- Engram Hopfield: k-WTA + Modern Hopfield prototype slots
- 5 patterns → 5 active slots (sparse allocation)
- Retrieval: cos=1.000 for all patterns
- Pattern completion: 0.915 → 1.000 (improvement)
- Continual learning: Env A retention=1.000 after Env B (no forgetting)
- W&B run: deft-wood-4 (ow1dn8fn) — synced successfully

### Stage 4 Results (2026-12-08)
- TEM Core: pluggable memory (hebbian/engram) + topology (small-world)
- 2048 parameters
- Training: loss 1.049 → 0.968 (50 epochs)
- Small-world: σ_SW=2.15, mask density=0.125
- W&B run: swift-wood-5 (t0evgy3i) — synced successfully

### Stage 5 Results (2026-12-08)
- GRU: 27,088 params, val MSE=1.162, val cos=0.305
- Transformer: 75,472 params, val MSE=0.879, val cos=0.514
- TEM Hebbian: 2,048 params, val MSE=1.005, val cos=0.127
- TEM Engram: 2,048 params, val MSE=1.021, val cos=0.098
- Omega metric added to small-world topology
- W&B run: autumn-eon-6 (k356wrp5) — synced successfully
- Plot: experiments/plots/step5_baselines.png

### Small-World Metrics (corrected 2026-12-08)
- σ_SW = (C/C_rand) / (L/L_rand)  → > 1 = small-world
- ω = L_rand/L − C/**C_latt** ∈ [-1,1]  (Telesford 2011)
  - ω ≈ −1 lattice, ω ≈ 0 small-world, ω ≈ +1 random; region [−0.5, 0.5]
- SWI = [(L−L_latt)/(L_rand−L_latt)] · [(C−C_rand)/(C_latt−C_rand)] ∈ [0,1]
  (Neal 2017; 1 = ideal small-world, 0 = lattice or random)
- **Bug fixed:** old code used C_rand instead of C_latt → ω = −2.76 (impossible,
  outside [−1,1]). Negative ω itself is correct for lattice-like graphs.
- n=32, k=4, β=0.1: σ_SW=2.15, ω=−0.037, SWI=0.424

### Stage 6 Results (2026-12-08) — Ablation (3 seeds, mean ± std)
| Variant | Params | ρ | Val MSE | Val Cos |
|---|---|---|---|---|
| tem_legacy (stage5 recipe) | 2,048 | 1.000 | 1.027±0.002 | 0.085±0.005 |
| vanilla_tem | 2,048 | 1.000 | 0.892±0.011 | 0.340±0.016 |
| random_sparse_tem | 2,048 | 0.160 | 0.879±0.002 | 0.344±0.003 |
| sw_tem | 2,048 | 0.125 | 0.884±0.002 | 0.337±0.003 |
| engram_tem | 2,048 | 1.000 | 0.873±0.006 | 0.364±0.008 |
| **sw_etem** | 2,048 | 0.125 | **0.869±0.003** | 0.357±0.003 |
| gru | 27,088 | 1.000 | 1.242±0.039 | 0.248±0.019 |
| transformer | 75,472 | 1.000 | 0.864±0.012 | 0.492±0.006 |
| Bayes ceiling | — | — | 0.709 | 0.532 |
| Linear ceiling | — | — | 0.806 | 0.435 |

- **Cosine similarity: higher = better** (1 = same direction, 0 = orthogonal)
- TEM cosine gap was a *training* issue: last-step-only loss, unit-norm
  prediction vs ‖x‖≈4 targets, and a memory hint that retrieved x_t
  (cos(x_t,x_{t+1}) ≈ 0). Fixed recipe → TEM 0.085 → 0.35.
- Transformer reaches the Bayes ceiling (nonlinear capacity); TEM sits near
  its linear ceiling — residual gap is capacity, not optimisation.
- Sparsity is free: ρ=0.125 matches dense; engram > hebbian; SW-ETEM has
  best TEM MSE with 37× fewer params than Transformer.
- W&B run: honest-lion-7 (gameh0vc) + re-run — synced
- Plot: experiments/plots/step6_ablation.png

### Stage 7 Results (2026-12-09) — Zero-shot + continual (3 seeds, mean ± std)
Two conditions run side-by-side (user decision): **strict** = literal spec
protocol (walk on `adj_train`, held-out edge never traversed) and
**revealed** = online-binding control (walk on full adjacency).

Table 1 — STRICT, t_ctx=40 (chance Top-1 = 1/25 = 0.040):
| Model | ZS Top-1 | ZS Cos | Continual ACC | BWT |
|---|---|---|---|---|
| vanilla_tem | 0.000±0.000 | 0.043±0.048 | 0.035±0.026 | 0.010±0.015 |
| random_sparse_tem | 0.000±0.000 | 0.021±0.041 | 0.035±0.026 | 0.000±0.026 |
| sw_tem | 0.000±0.000 | 0.045±0.025 | 0.035±0.026 | −0.010±0.039 |
| engram_tem | 0.021±0.029 | 0.099±0.029 | 0.021±0.000 | 0.000±0.026 |
| sw_etem | 0.021±0.029 | 0.085±0.033 | 0.042±0.017 | 0.000±0.026 |
| gru | 0.146±0.078 | 0.043±0.060 | 0.014±0.010 | −0.021±0.015 |
| transformer | 0.083±0.078 | 0.093±0.079 | 0.042±0.000 | 0.031±0.026 |

Table 2 — REVEALED (online binding), t_ctx sweep + continual:
| Model | ZS t10 | ZS t20 | ZS t40 | Top-1\|cov | ACC | BWT |
|---|---|---|---|---|---|---|
| vanilla_tem | 0.104±0.029 | 0.042±0.029 | 0.104±0.029 | 0.259 | 0.118±0.026 | 0.083±0.053 |
| random_sparse_tem | 0.146±0.029 | 0.083±0.059 | 0.083±0.029 | 0.259 | 0.118±0.020 | 0.042±0.039 |
| sw_tem | 0.167±0.029 | 0.062±0.051 | 0.083±0.029 | 0.213 | 0.097±0.026 | 0.010±0.029 |
| engram_tem | 0.125±0.000 | 0.104±0.106 | 0.229±0.156 | **0.509** | 0.181±0.010 | −0.042±0.053 |
| sw_etem | 0.167±0.059 | 0.083±0.118 | 0.104±0.106 | 0.204 | **0.208±0.034** | 0.010±0.015 |
| gru | 0.083±0.059 | 0.083±0.029 | 0.104±0.059 | 0.093 | 0.028±0.026 | 0.000±0.026 |
| transformer | 0.125±0.088 | 0.062±0.088 | 0.104±0.078 | 0.204 | 0.035±0.020 | 0.021±0.029 |

Key findings (full reasoning in `agent/docs/stage7_zeroshot_continual.md`):
- **Strict = information-theoretic chance for TEM** (Top-1 0.000–0.021 vs
  0.040): the (u→v) transition is absent from training AND the walk, and
  rooms are random vectors → nothing to infer from.
- **Baseline above-chance strict scores are a label-space artifact, not
  generalization.** Reshuffled per-env labels mean a held-out transition in
  E3's label space can be a legal trained transition in env k's label
  space. HIT PROVENANCE (printed every run): E0 map explains **0** hits for
  all models; E2 (LAST stage) explains 10 of 12 attributable GRU/transformer
  hits → memorized vector maps + weight recency.
- **Revealed discriminates:** engram_tem Top-1|covered = 0.509 and ZS t40 =
  0.229 (best of any model); TEM continual ACC 0.097–0.208 vs baselines
  0.028–0.035 (3–6× gap). Coverage at t40 = 0.396.
- **λ=0.25 drowns the memory channel**: on covered queries pure
  `retrieve_from_memory()` is right where `W_out·g + 0.25·mem` is wrong
  (probe: 2/2 vs 0/16) → next lever is raising memory_hint_weight or
  gating W_out.
- New API: `TEMCore.retrieve_from_memory(g_t)`; R-probes snapshot/restore
  memory (`deepcopy` fails: g_t carries a grad graph).
- W&B: stage7 runs (tags stage7/zero-shot/continual/held-out-edges/tem)
- Plot: experiments/plots/step7_zeroshot_continual.png

### Stage 7.5 Results (2026-12-10) — Confidence-gated readout (3 seeds, mean ± std)
Spec: `retrieve()` returns `(value, confidence)`; `TEMCore` gains
`readout_mode: fixed|gated` with `α = σ(γ(c−τ))`, blend
`x̂ = (1−α)·W_out·g + α·mem`, plus a `scale_match` flag that rescales mem
to `‖W_out·g‖` first. Benchmark = exact Stage-7 protocol, 4 TEM variants
× **4 arms** (2×2 factorial: readout mode × scale matching) × 3 seeds
(48 trainings). `fixed` reproduces Stage 7 exactly (pure-mem ZS Top-1
0.104/0.083/0.229/0.104).

**Headline: the spec'd gate is a negative result; the scale-matched gate
is the win.** Raw blend is scale-asymmetric (‖W_out·g‖ ≈ 2.0–6.5 × ‖mem‖),
so any weight < 1 leaves the readout projection-dominated.

Table — revealed walk, t_ctx=40, Top-1\|cov (chance 0.040):
| variant | fixed | gated | fixed_matched | gated_matched |
|---|---|---|---|---|
| vanilla_tem | 0.056 | 0.056 | **0.176** | 0.093 |
| sw_tem | 0.056 | 0.056 | 0.056 | **0.111** |
| engram_tem | 0.056 | 0.056 | 0.056 | **0.398±0.107** |
| sw_etem | 0.111 | 0.111 | 0.148 | **0.269±0.227** |

- **Spec gate closes:** τ = 1.16–1.26 > eval confidence range →
  α = 0.01–0.09 → gated − fixed = **+0.000 for all 4 variants**. But
  α\|cov > α\|miss in every variant (~1.5×) — direction right, operating
  point wrong.
- **Scale matching unblocks it:** τ drops to 0.10–0.80, α to 0.07–0.86;
  gate effect at matched scale = +0.343 (engram), +0.120 (sw_etem),
  +0.056 (sw), −0.083 (vanilla).
- **engram_tem/gated_matched**: ZS Top-1 **0.167** (4× chance), Top-1\|cov
  **0.398** (7× raw arms, above its own pure-mem channel 0.188), continual
  ACC **0.181** = Stage 7's pure-memory ACC, BWT 0.000.
  **sw_etem/gated_matched**: Top-1\|cov 0.269, ACC **0.188** (best in
  benchmark; Stage 7 sw_etem = 0.208).
- **Blend beats both endpoints:** achievable-gate curve (blend swept over
  α at eval) — matched blend α=0.75 → 0.266 vs pure projection 0.069 and
  pure memory 0.286; learned gated_matched sits ON its curve
  (α=0.447 → 0.218).
- Gate scalars: γ ≈ 4.4–5.1; τ raw 1.16–1.26, matched 0.10–0.80.
- Mechanism probes (documented in stage doc §4.5): training-time
  corr(α\*, c) = 0.17 (stale accumulated memory) vs 0.43–0.90 at eval on
  fresh-walk memory; cos(W_out·g, y) = −0.199 at eval (projection trained
  on recurrent g's, eval cues come from reset state).
- Params: 2,050 for all arms (2,048 + γ, τ registered in both modes;
  no gradient in `fixed`). Stages 4–6 report 2,048 (pre-registration).
- W&B: stage7b runs (tags stage7b/gated-readout); final run in wandb/
- Plot: experiments/plots/step7b_gated_readout.png (9 panels incl.
  achievable-gate curve)

### Stage 8 Results (2026-12-10) — 10×10 scale-up (3 seeds, mean ± std)
**Scale:** 10×10 = 100 states, 180 edges (36 held out → 72 directed
queries, **chance 1/100 = 0.010**), obs_dim 32, n_g 128, 8 envs
(E0–E5 continual, E6–E7 novel ZS pooled → 144 queries), 6 continual
stages. Topology k=16 → **ρ = 0.125**; engram 128 slots / k-WTA 8 /
**top_k 12** retrieval. All TEM arms = Stage-7.5 headline `gated_matched`.
W&B run: vital-durian-22 (oovxuxmk) — synced, 1,885 s (31 min).

Unified table (revealed; R probes t=200, ZS t=100):
| Model | Active Params | ρ | Val MSE | Val Cos | ZS Top-1\|cov | ACC | BWT |
|---|---|---|---|---|---|---|---|
| vanilla_tem | 24,578 | 1.000 | 1.053±0.003 | 0.169±0.003 | 0.013±0.018 | 0.007±0.002 | −0.002 |
| random_sparse_tem | 10,314 | 0.129 | 1.014±0.003 | 0.183±0.003 | 0.000±0.000 | 0.007±0.002 | −0.006 |
| sw_tem | 10,242 | 0.125 | 1.008±0.003 | 0.186±0.004 | 0.013±0.018 | 0.007±0.002 | −0.005 |
| engram_tem | 24,578 | 1.000 | 1.039±0.007 | 0.246±0.002 | **0.518±0.016** | 0.132±0.013 | −0.009 |
| **sw_etem** | **10,242** | **0.125** | **0.974±0.007** | **0.255±0.002** | 0.492±0.050 | 0.140±0.013 | +0.001 |
| gru | 29,152 | 1.000 | 1.324±0.009 | 0.101±0.010 | 0.013±0.018 | 0.010±0.005 | +0.007 |
| transformer | 103,904 | 1.000 | **0.916±0.021** | **0.437±0.013** | 0.013±0.018 | 0.011±0.006 | +0.007 |
| engram_tem_mlp | 30,818 | 1.000 | 1.054±0.016 | 0.243±0.006 | 0.477±0.149 | **0.146±0.019** | +0.002 |
| sw_etem_mlp | 16,482 | 0.125 | 0.989±0.008 | 0.250±0.004 | 0.510±0.051 | 0.139±0.017 | +0.002 |

Key findings (full reasoning in `agent/docs/stage8_grid10x10.md`):
- **Recipe transfers to 4× scale:** engram arms Top-1|cov 0.477–0.518
  (≈50× chance) and ACC 0.132–0.146 (13–15× chance), BWT ≈ 0 with flat
  E0→E5 retention curves; every Hebbian arm and both baselines sit at
  chance. Stage-7.5's 0.509 → 0.518 on covered queries.
- **Sparsity is free (slightly better):** sw_etem banks **58.3% fewer
  active params** (10,242 vs 24,578, ρ=0.125) than dense engram_tem with
  better Val MSE (0.974 vs 1.039) and Val Cos (0.255 vs 0.246), ZS within
  seed noise. random_sparse ≡ sw at ρ≈0.13 → *being* sparse matters, the
  WS pattern does not (it buys the 1/8 FLOP share).
- **MLP head = no gain, +25% params:** ΔVal MSE +0.014 (both pairs, one
  marginal ~1.7σ), ΔZS Top-1|cov −0.041 / +0.018 and ΔACC +0.014 / −0.001
  all inside seed std (0.016–0.149). Linear `W_out·g` stays the default;
  the structural channel is essentially linear (consistent with Stage 6's
  linear ceiling).
- **Transformer fits but does not retrieve:** best Val MSE/Cos
  (0.916/0.437) yet chance ZS and ACC — validation loss and held-out-edge
  retrieval are different capabilities at 4× scale too.
- **Gate discriminates everywhere** (α|cov > α|miss, Δα = +0.023…+0.233),
  but only engram arms open it (α 0.60–0.71, τ 0.11–0.27). Hebbian arms
  stay shut (α 0.09–0.10: τ≈0.59 vs c≈0.16 — the Hebbian confidence
  `‖Mᵀĝ‖/‖M‖_F` shrinks as6 stages of bindings accumulate) → 90%
  projection, which is at chance. Leading hypothesis for the Hebbian
  collapse: γ=0.9 decay vs 100–200-step walks (binding from mid-walk has
  decayed to 0.9⁵⁰ ≈ 0.005 at query time) + single-matrix capacity.
- **Strict = chance for every model** (0.000–0.009 vs 0.010); no
  label-space-artifact hits this time (expected false hits ≈1.4/144).
- Coverage: t50 0.116, t100 0.197, t200 0.303 — raw Top-1 grows with it
  (engram_tem 0.058→0.104→0.150) while Top-1|cov stays ~0.4–0.55.
- New API: `TEMCore(proj_type="linear"|"mlp", proj_hidden, engram_top_k)`
  + `project(g_t)`; `EngramHopfield.retrieve(cue, top_k=None)`;
  `WandbTracker.log_table()`.
- Val protocol changed (deliberate): memory reset + **bind=True while
  scoring**, per trajectory, averaged E0–E5 (Stage 6 used bind=False on an
  accumulating memory) so Val MSE is comparable to the online-binding ZS.
- Plot: experiments/plots/step8_grid10x10.png (Pareto / ZS-vs-context /
  retention curves / gate α)

### Stage 9 Results (2026-12-14) — family trees, relational generalization (3 seeds, mean ± std)
**Scale:** 8 family trees, depth 4, **36 individuals each** (chance
1/36 = 0.028), obs_dim 32, n_g 128, one relational algebra shared by all
families; observations = i.i.d. pool vectors reshuffled per family.
Walked base relations `parent/child, spouse, sibling, self_stay`;
**transitive shortcuts held out of every walk**
(`grandparent/grandchild, uncle_aunt/niece_nephew, cousin`). Queries are
**guided-prefix**: `[x, line] → parents(line)` (grandparent 12/fam),
`[x, line] → siblings(line)` (uncle_aunt 12/fam),
`[x, line, s] → children(s)` (cousin 48/fam) = 72/fam, pooled E6+E7 →
144 (collision-free by construction: grandparent/uncle split by parity).
Topology k=16 → ρ=0.125; engram 128/8/top_k 12; gated + scale_match +
linear proj (Stage-8 recipe). **8 arms × 3 seeds = 24 trainings** — the
7 required + `random_sparse_etem` (ER + engram) to deconfound pattern vs
memory. W&B run: grateful-tree-24 (juiztobk) — synced, 1,280 s (21 min).

Unified table (ZS t=100 pooled E6+E7, R t=200):
| Model | Active Params | ρ | Val MSE | Val Cos | ZS Transitive Top-1 | ACC | BWT |
|---|---|---|---|---|---|---|---|
| vanilla_tem | 24,578 | 1.000 | 1.132±0.003 | 0.098±0.003 | 0.144±0.009 | 0.088±0.003 | −0.075±0.004 |
| random_sparse_tem | 10,314 | 0.129 | 1.078±0.003 | 0.123±0.002 | 0.211±0.003 | 0.094±0.004 | −0.133±0.006 |
| sw_tem | 10,242 | 0.125 | 1.079±0.002 | 0.122±0.002 | 0.206±0.003 | 0.097±0.002 | −0.122±0.018 |
| engram_tem | 24,578 | 1.000 | 1.091±0.004 | 0.143±0.001 | 0.220±0.009 | **0.248±0.014** | **−0.016±0.030** |
| **sw_etem** | **10,242** | **0.125** | 1.053±0.003 | 0.149±0.002 | **0.252±0.026** | 0.221±0.029 | −0.037±0.062 |
| random_sparse_etem | 10,314 | 0.129 | **1.051±0.003** | **0.151±0.003** | 0.229±0.040 | 0.221±0.027 | −0.056±0.040 |
| gru | 29,152 | 1.000 | 1.464±0.014 | 0.049±0.005 | 0.111±0.015 | 0.097±0.032 | −0.069±0.019 |
| transformer | 103,904 | 1.000 | **0.129±0.094** | **0.928±0.055** | 0.109±0.017 | 0.088±0.017 | −0.169±0.026 |

Key findings (full reasoning in `agent/docs/stage9_family_trees.md`):
- **Relational pillar holds off the plane:** every arm beats chance on
  guided-prefix transitive queries (4–9×); engram TEM leads ZS
  0.220–0.252 and ACC 0.221–0.248 (8–9× chance). Models support
  grandparent/uncle_aunt/cousin targets never walked, after only base
  parent/sibling/spouse transitions on *novel* families.
- **Sparsity still free:** sw_etem banks **58.3% fewer active params**
  than dense engram_tem (10,242 vs 24,578) with better Val MSE (−0.038)
  / Val Cos (+0.006) and best pooled ZS (+0.032, ~1σ); ACC −0.027 (~1σ).
- **WS pattern ≈ ER at fixed memory (deconfounded 2×2):** sw_etem vs
  random_sparse_etem ΔZS +0.023 (std 0.026/0.040), ΔACC 0.000; Hebbian
  side ΔZS −0.005, ΔACC +0.003 — all inside noise. Stage-8's "sparse
  matters, pattern doesn't" replicates on hub-and-cluster data.
- **Engram drives retention, not topology:** BWT engram −0.016…−0.056 vs
  Hebbian −0.122…−0.133 vs transformer −0.169; only engram retention
  curves stay flat/rising E0→E5.
- **Transformer fits, does not retrieve (again):** Val MSE 0.129 / Cos
  0.928 (10× better than all arms) yet ZS 0.109, ACC 0.088, worst BWT —
  the fit-vs-retrieve split is architecture-level, not geometry-level.
- **Per-relation:** cousin easiest (0.125–0.312), uncle_aunt mid,
  grandparent hardest (Hebbian sparse 0.000, engram 0.153–0.194); the
  engram advantage concentrates where anchoring context is thinnest.
- **Model-chained composition at chance for all 8 arms** (0.023–0.083 vs
  0.028): without the ground-truth prefix, autonomous argmin-per-hop
  chaining collapses — the open problem this stage surfaces.
- **Context scaling flat:** 50-step walks already cover most of a
  36-node family → ZS saturated at t=50, noise drift to t=200 (unlike
  the 10×10 grids where coverage climbed with t).
- Coverage t=100 = 0.618 (final hop is a base edge — vs Stage 8's 0.197
  held-out-edge protocol).
- Generator invariants (all asserted in the demo): 30–40 nodes/family,
  shortcuts verified absent from walks, prefix hops walkable, prefixes
  collision-free, observations distinct per family, data identical
  regardless of trajectory budget (two-pass generation).
- Plot: experiments/plots/step9_family_trees.png (by-relation bars /
  walk scaling / retention / 4-arm 2×2)

### Build Rules
- Incremental: one module per turn, verify before moving on
- No CLI arguments — all config via YAML files
- W&B experiment tracking for every experiment
- Git commit every turn
- Each module has a `if __name__ == "__main__":` demo block
- Runs in <60s on CPU/GPU, <2 GB VRAM
- **Package management: use `uv add <package>` — NEVER create requirements.txt**

### Architecture
```
configs/          → YAML configs (global + per-experiment)
src/data/         → Stage 1: grid world generator
src/topology/     → Stage 2: Watts-Strogatz small-world mask
src/memory/       → Stage 3: Hebbian + Engram Hopfield
src/models/       → Stage 4: TEM core + Stage 5: baselines
src/utils/        → metrics + wandb tracking
experiments/      → step1..step8 scripts (config-driven)
agent/            → this folder (memory, updates, docs)
```

### TEM Prediction Recipe (fixed in stage 6, config-driven)
- `bind_mode: successor` — bind g_{t-1} ⊗ x_t (memory predicts x_{t+1});
  legacy `current` binds g_t ⊗ x_t and can only retrieve x_t
- `memory_hint_weight: 0.25` — λ in `x̂ = W_out g + λ·retrieve(g)`
  (only used by `readout_mode="fixed"`; stages 4–7 pinned to `fixed`)
- `readout_mode` (Stage 7.5): `"gated"` (default) = α = σ(γ(c−τ)) blend;
  `"fixed"` = the λ formula above. `scale_match=True` rescales mem to
  ‖W_out·g‖ first — **use it for gated readout** (raw channels differ
  2–6× in norm, which is what drowned λ=0.25)
- `normalize_pred: false` — targets are `randn` with ‖x‖ ≈ √n_x, not unit
- `full_sequence_loss: true` — mean loss over all timesteps, one backward
- memory state persists across sequences during training; eval uses
  `bind=False` (no validation-time updates)
- `proj_type` (Stage 8): `"linear"` (default, `x_proj = W_out g`) or
  `"mlp"` (`Linear(n_g,h)-GELU-Linear(h,n_x)`, `proj_hidden` default
  `max(n_g/2, n_x)`, **replaces** `W_out`). Both go through `project(g_t)`
  so the gate / scale_match / readout are unchanged. Measured: no gain,
  +25% params → keep `linear`.
- `engram_top_k` (Stage 8): `None` = attention over all active slots
  (Stages 3b–7.5), `12` = top-12 of 128 slots (sharper confidence, no
  dilution by weakly-matching prototypes). Only affects `memory_type:
  "engram"`.

### Key Hyperparameters (tiny_grid.yaml)
- grid_size: 5
- n_envs: 3
- obs_dim: 16
- heldout_frac: 0.2
- seed: 42

### W&B Config
- entity: gauravupreti232-github-indian-institute-of-information-
- project: TEM

---

## Module Status

| Stage | Module | Status | Commit |
|-------|--------|--------|--------|
| 1 | tiny_grid_world.py | ✅ Done | 3fb23b9 |
| 2 | small_world.py | ✅ Done | a0b3f5a |
| 3a | hebbian_std.py | ✅ Done | 48b88f0 |
| 3b | engram_hopfield.py | ✅ Done | 1deb818 |
| 4 | tem_core.py | ✅ Done | 46e98c0 |
| 5 | baselines.py | ✅ Done | f2043c2 |
| 6 | step6_ablation_variants.py | ✅ Done | d2d6313 |
| 7 | step7_zeroshot_continual.py | ✅ Done | 7b8b54d |
| 7.5 | step7b_gated_readout.py | ✅ Done | 3b81f03 + 472475c |
| 8 | step8_grid10x10_scale.py | ✅ Done | 140dfa0 + 39a7d7a + 47b57e0 |
| 9 | family_tree.py | ✅ Done | 3c5515d + 0b64f51 + 141d05b |
| utils | tracking.py | ✅ Done | 3fb23b9 |
| utils | metrics.py | ✅ Done | 3fb23b9 |
