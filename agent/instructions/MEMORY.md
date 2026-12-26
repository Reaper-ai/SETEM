# SW-ETEM Agent Memory & Instructions

## Project: Small-World Engram Tolman-Eichenbaum Machine (SW-ETEM)

### Current State
- **Phase:** All stages 1–19 complete; paper rewritten per REVISION.md;
  paper.pdf 17 pp, clean compile (no undefined refs, no overfull/underfull
  boxes); comprehensive co-author report at `agent/docs/full_report.md`;
  generated tables at `agent/docs/generated_tables.md`.
- **Last Updated:** 2026-12-26
- **Active Task:** Finalize docs, compile paper.pdf, commit intended files
  only (never deleted `src/**`, modified `wandb/*`, or the video).
- **Completed since last MEMORY update:**
  - Stage 16 component ablations (WN18RR relation-aware, 3 seeds 42-44
    + 1-seed fixed_blend/slots/rank sweeps): all 14 arms finished,
    results.json on disk, aggregated into results/aggregated_tables.json
  - Stage 17 calibration + multihop: complete; ECE/Brier/reliability/
    risk-coverage; gate detects coverage more than correctness
    (AUROC_cov 0.80-0.85 vs AUROC_hit 0.51-0.69; alpha-acc corr 0.00-0.14)
  - Stage 18 KGE baselines: TransE/ComplEx/RotatE on WN18RR/FB15k-237,
    filtered MRR/Hits@k, single seed; separate protocol from TEM
  - Stage 19 efficiency: fixed FLOP measurement (TorchDispatchMode);
    stored MB, impl + analytic FLOPs/step, latency, throughput,
    retrieval/update cost, train seconds/epoch on RTX 4050 Laptop seed 42
  - paper/paper.tex comprehensively rewritten: central RQ, narrow claims,
    biology as inspiration, raw + conditioned accuracy with query counts/
    coverage, explicit seed counts, mean±SD, paired permutation tests,
    grid recency caveat, KGE section separate, efficiency section,
    calibration ECE/Brier/risk-coverage, guided vs chained separation
  - paper/make_figures.py rerun: fig_headline, fig_fit_retrieve,
    fig_interpretability, fig_calibration, fig_path_length all regenerated
  - agent/tools/aggregate_results.py: Stage 16 spec + reference arm,
    Stage 18 queries column, Stage 19 query_step_ms/analytic FLOPs fields,
    Stage 16/18/19 Markdown sections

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

### Stage 10 Results (2026-12-15) — real WN18RR knowledge graph (5 seeds, mean ± std)
**Scale:** WN18RR (VLyb mirror; 40,559 entities after7 self-loop drops,
11 relations → **22 directed + jump_reset**, 86,835 train triples), BFS
partitioned into **K=5 disjoint connected tasks × 1,000 entities**
(train edges [3134, 2178, 2482, 2228, 2632]), **13.5% holdout** via
Tarjan-bridge-constrained removal (both directed forms of a pair
together; every held-out edge keeps an alternate train path), 1,627
guided-path queries (mean prefix 3.52, 36 dropped > 8), chance Top-1 =
**0.0012**, obs_dim 64, n_g 256, k=32 → ρ=0.125, engram 256/16/top_k 16
(Stage-8 ratios), 8 arms × 5 seeds = 40 trainings, E0→E4 no replay.
Offline `data/wn18rr_cache.npz`.
W&B run: fallen-cosmos-26 (dtpym0ts) — synced, 3,722 s (62 min, CPU).

Unified table (ZS t=200 pooled over 5 tasks, R probes t=200):
| Model | Active Params | ρ | Val MSE | Val Cos | ZS Link Top-1\|cov | ACC | BWT |
|---|---|---|---|---|---|---|---|
| vanilla_tem | 98,306 | 1.000 | 1.0250±0.0016 | 0.1458±0.0008 | 0.0323±0.0033\|0.062 | 0.0275±0.0036 | −0.0306±0.0062 |
| random_sparse_tem | 41,018 | 0.126 | 1.0166±0.0013 | 0.1149±0.0017 | 0.0313±0.0044\|0.062 | 0.0260±0.0038 | −0.0311±0.0063 |
| sw_tem | 40,962 | 0.125 | 1.0156±0.0010 | 0.1167±0.0009 | 0.0309±0.0022\|0.062 | 0.0262±0.0025 | −0.0303±0.0070 |
| engram_tem | 98,306 | 1.000 | 1.0219±0.0027 | 0.1610±0.0029 | 0.0572±0.0077\|0.062 | 0.0502±0.0081 | −0.0109±0.0046 |
| **sw_etem** | **40,962** | **0.125** | **1.0032±0.0014** | 0.1438±0.0022 | **0.0597±0.0071**\|0.062 | **0.0523±0.0062** | −0.0089±0.0036 |
| random_sparse_etem | 41,018 | 0.126 | 1.0033±0.0033 | 0.1427±0.0041 | 0.0573±0.0121\|0.062 | 0.0505±0.0103 | **−0.0061±0.0036** |
| gru | 33,280 | 1.000 | 1.2363±0.0121 | 0.0332±0.0058 | 0.0337±0.0044\|0.062 | 0.0284±0.0043 | −0.0710±0.0200 |
| transformer | 108,032 | 1.000 | 1.2120±0.0147 | 0.0609±0.0068 | 0.0391±0.0112\|0.062 | 0.0339±0.0108 | −0.0509±0.0268 |

Key findings (full reasoning in `agent/docs/stage10_wn18rr.md`):
- **Recipe transfers to a real KB:** all arms 26–50× chance (0.0012);
  sw_etem leads ZS **0.0597 (50×)** and ACC **0.0523 (43×)** with 58.3%
  fewer active params than dense engram_tem (40,962 vs 98,306) and
  better Val MSE — sparsity stays free on heterogeneous multi-relational
  structure.
- **Supportability:** Top-1 on *covered* queries (final hop observed in
  the walk) = **0.41–0.44 for engram arms** (~350× chance) vs 0.05–0.06
  Hebbian, 0.01–0.05 baselines; uncovered still 0.028–0.041.
- **WS ≈ ER again (3rd stage):** ΔZS +0.0025, ΔACC +0.0017, ΔVal MSE
  −0.0001 — all ≪ σ (0.007–0.012). Sparse matters, pattern doesn't.
- **Fit-vs-retrieve split inverts — architecture-level claim
  retracted:** on i.i.d. obs the baselines fit *worst* (GRU Val MSE
  1.236, transformer 1.212 vs TEM 1.003–1.025). Train loss 0.66–0.68
  (baselines) vs 0.80 (TEM) with 16 trajs/task → baselines memorize
  (train→val gap 0.55), TEM generalizes (0.20). Stage-9's transformer
  dominance was a property of smooth relational structure.
- **Context scaling separates memory types:** engram arms climb with
  t_ctx (0.0398 → 0.0597 → 0.0626 for t=100/200/400, tracking coverage
  0.023/0.062/0.114) while Hebbian/baselines flat (0.031–0.041).
- **Chaining clears chance for the first time** (Stage 9: at chance):
  0.014–0.023 = 12–19×, though still 2–3× below guided-prefix; best
  chainer is vanilla_tem (0.0225) — weak signal at this chance level.
- Engram drives retention: BWT engram −0.006…−0.011 vs Hebbian −0.030
  vs transformer −0.051 vs GRU −0.071; gate α ≈ 0.34 (engram) vs
  0.22–0.23 (Hebbian); blend beats both endpoints (0.0597 vs pure-mem
  0.0375 vs pure-proj 0.0414).
- Protocol: coverage bit-identical across arms at every t (walks are
  seed-fixed); holdout 13.5% (bridge constraint binds before 15% on
  hierarchical WN18RR); checkpoint/resume verified 3 ways (full skip,
  eval-only from ckpt_stage5 with identical R, mid-training from
  ckpt_stage4 incl. optimizer).
- Plot: experiments/plots/step10_wn18rr.png (ZS bars / context scaling
  / retention / 4-arm 2×2)

### Stage 13 Results (2026-12-16) — fair baseline upgrade (7 arms × 3 seeds × 2 benchmarks, mean ± std)
"Unfair baseline" critique settled: added EWC (λ=5000 calibrated on the
full 6-stage grid schedule: forgetting 0.287→0.004), budget-matched
reservoir replay (cap = engram_slots×(n_g+n_x) exactly), and a
memory-equipped `HopfieldTransformer` (causal Transformer + identical
EngramHopfield + gated/scale_match readout, d_model=n_g ⇒ identical
budget). 42 model-seeds, 5,359 s CPU, W&B dandy-cherry-27 (w189kqcf).
Protocol fidelity: shared arms reproduce Stage-8/10 numbers exactly.

Grid (ZS t=100 revealed |cov, chance 0.01):
| Model | Active Params | Mem floats | Val MSE | ZS Top-1\|cov | ACC | BWT |
|---|---|---|---|---|---|---|
| sw_etem | 10,242 | 20,480 | 0.9745 | **0.4922** | **0.1397** | +0.0009 |
| engram_tem | 24,578 | 20,480 | 1.0393 | 0.5179 | 0.1319 | −0.0093 |
| gru | 29,152 | 0 | 1.3238 | 0.0128 | 0.0100 | +0.0074 |
| gru_ewc | 29,152 | 0 | 0.9994 | 0.0000 | 0.0123 | +0.0028 |
| transformer | 103,904 | 0 | 0.9159 | 0.0128 | 0.0108 | +0.0074 |
| transformer_replay | 103,904 | 20,480 | **0.2070** | 0.0357 | 0.0123 | +0.0083 |
| hopfield_transformer | 338,850 | 20,480 | 1.2506 | 0.2786 | 0.0795 | −0.0102 |

WN18RR (ZS t=200 guided |cov, chance 0.0012):
| Model | Active Params | Mem floats | Val MSE | ZS Top-1\|cov | ACC | BWT |
|---|---|---|---|---|---|---|
| sw_etem | 40,962 | 81,920 | 1.0024 | **0.4687** | 0.0535 | **−0.0113** |
| engram_tem | 98,306 | 81,920 | 1.0218 | 0.4119 | 0.0462 | −0.0113 |
| gru | 33,280 | 0 | 1.2275 | 0.0314 | 0.0296 | −0.0787 |
| gru_ewc | 33,280 | 0 | 1.0558 | 0.0163 | 0.0187 | −0.0614 |
| transformer | 108,032 | 0 | 1.2070 | 0.0121 | 0.0398 | −0.0513 |
| transformer_replay | 108,032 | 81,920 | 1.1265 | 0.0303 | **0.0593** | −0.0162 |
| hopfield_transformer | 1,218,370 | 81,920 | 1.2974 | 0.0477 | 0.0191 | −0.0739 |

Key findings (full reasoning in `agent/docs/stage13_continual_baselines.md`):
- **Critique settled:** zero-shot retrieval claim fully intact — no
  upgraded arm comes within 1.8× of sw_etem's conditioned Top-1 on
  either benchmark; budget parity asserted at run time (20,480/81,920).
- **Replay reaches ACC parity on WN18RR** (0.0593 vs sw_etem 0.0535,
  statistical tie) at exactly the engram budget — but stays 11× behind
  on the grid (buffer holds only 21/144 seqs there vs 42/80 on WN18RR).
- **Fit-vs-retrieve split survives every upgrade:** transformer_replay
  posts the best grid Val MSE (0.2070, 4.7× better than TEM) yet ZS
  top1_cov 0.0357; EWC lifts Val MSE (1.32→1.00 grid, 1.23→1.06 WN18RR)
  and BWT but collapses covered-query retrieval (grid 0.0000) and is
  flat/worse on ACC. Protecting weights protects fit, not retrieval.
- **hopfield_transformer isolates the residual to TEM's state:**
  memory + TEM's exact readout alone lift ZS top1_cov 22× over the raw
  transformer (grid 0.0128→0.2786) but still trail sw_etem 1.8×/9.8×;
  WN18RR continual metrics near-worst (ACC 0.0191, BWT −0.0739) at
  1.22M active params (29.7× sw_etem). Residual gap = recurrent
  path-integrated g_t (+ topology), not memory or readout.
- EWC caveat: weight-protection can't stop interference on reshuffled
  per-env labels (grid top1_cov → 0); GRU EWC arm never learns ZS.
- Plot: experiments/plots/step13_continual_baselines.png (2×2: grid
  ZS+ACC / WN18RR ZS+ACC / WN18RR retention / BWT both benchmarks)

### Stage 11 Results (2026-12-16) — complex spatial grids (7 arms × 3 seeds = 21 model-seeds, mean ± std)

12×12 4-room apartment: 23 wall cells + **8 single-cell doorway gaps**
(the only cross-room passages, held OUT of training walks), 8
env-specific obstacles/env (connectivity-gated), 6 pickable object
types with in-stream pickup dynamics (36 pickups in the training
stream), obs 48 = cell 32 + object 16 (shared type table + shared
empty vector). Train E0→E5 sequentially (no replay); ZS on novel E6/E7:
doorway (32 directed gap edges/env, chance 0.0083, strict floor +
revealed) + object (multi-step cross-room prefix, answer = type there,
chance 0.1667). Pooled R chance 0.0487. W&B lucky-haze-28 (8xq0ro97),
~1,200 s CPU; budget parity asserted 22,528×5 / 6,144 / 0.

| Model | Act Params | Mem Floats | Val MSE | ZS Obj t1\|cov | ZS Door t1\|cov | ACC | BWT |
|---|---|---|---|---|---|---|---|
| sw_etem | 14,338 | 22,528 | 0.5713 | 0.3889 | 0.3444 | 0.0961 | +0.0018 |
| engram_tem | 28,674 | 22,528 | 0.5945 | 0.2778 | **0.5333** | **0.1066** | +0.0022 |
| random_sparse_etem | 14,410 | 22,528 | 0.5728 | 0.3889 | 0.3333 | 0.0956 | −0.0080 |
| vanilla_tem | 28,674 | 6,144 | 0.5998 | 0.1667 | 0.0000 | 0.0390 | −0.0015 |
| gru_ewc | 31,216 | 0 | 0.5940 | 0.1667 | 0.0556 | 0.0402 | −0.0062 |
| transformer_replay | 105,968 | 22,528 | **0.0899** | 0.1667 | 0.0778 | 0.0429 | −0.0035 |
| hopfield_transformer | 342,962 | 22,528 | 0.7209 | **0.5556** | 0.3556 | 0.0798 | −0.0326 |
| *chance* | — | 0 | — | *0.1667* | *0.0083* | *0.0487* | *0* |

Key findings (full reasoning in `agent/docs/stage11_complex_grid.md`):
- **Doorway shortcuts = memory ARCHITECTURE, not topology:** all 4
  engram state arms 0.33–0.53 Top-1|cov (**41–64× chance**) with the
  strict floor ≈0 (gap cells never seen at train time — composed
  zero-shot routing) — but sw_etem 0.3444 vs random_sparse_etem 0.3333
  (Δ +0.011, ±0.13 seed std): the small-world mask buys **nothing**
  over its density-matched control on bottlenecks (inverts Stage 8's
  SW lead on uniform lattices).
- **Hebbian ≪ engram:** vanilla_tem doorway Top-1 = exactly 0.0000 in
  every seed/condition (fit is fine) — γ-decayed M cannot carry the
  held-out routing readout; k-WTA engram does at 40×+ chance.
- **Fit-vs-retrieve, third stage running:** transformer_replay best
  Val MSE by 6.4× (0.0899) yet doorway 0.0778, object at chance,
  ACC ≈ pooled chance.
- **Object ZS underpowered at this coverage:** coverage 0.2409 →
  top1_cov over ~5 pooled covered queries (sw seeds 1.0/0.0/0.167 →
  ±0.4374); raw object Top-1 0.15–0.20 ≈ chance for ALL arms — the
  64-pooled-query doorway column is the solid ZS result here.
- **Gate α discriminates object vs empty in all 5 gated arms**
  (Δ +0.014 sw … +0.039 hop; levels hop 0.832 > engram 0.625 >
  sw/rs ≈0.49 > vanilla 0.26 — the latter below τ, gate shut).
- **ACC:** engram state arms ≈2× pooled chance (engram_tem 0.1066 >
  sw 0.0961 ≈ rs 0.0956 > hop 0.0798 ≫ baselines ≈ chance); BWT ≈ 0
  for all (|BWT| ≤ 0.033); engram_tem nominally tops sw here (n=3).
- Demo 8.8 s (budget + resume assertions green). Plot:
  experiments/plots/step11_complex_grid.png (object ZS / SW-vs-RS
  doorway contrast / retention E0→E5 / gate α object vs empty)

### Build Rules
- Incremental: one module per turn, verify before moving on
- No CLI arguments — all config via YAML files
- W&B experiment tracking for every experiment
- Git commit every turn
- Each module has a `if __name__ == "__main__":` demo block
- Runs in <60s on CPU/GPU, <2 GB VRAM
- **Package management: use `uv add <package>` — NEVER create requirements.txt**
- **After EVERY stage: update `paper/paper.tex` (arXiv) with the stage's
  key results — main body for headline numbers, appendices for full
  tables — and update `agent/docs/full_report.md` + `agent/docs/stageN_*.md`
  with the detailed narrative, then recompile
  (`cd paper && pdflatex && bibtex && pdflatex ×2`) and commit the
  refreshed PDF with the stage. Stage 14 onwards.

### Architecture
```
configs/          → YAML configs (global + per-experiment)
src/data/         → Stage 1: grid world, Stage 9: family trees,
                    Stage 10: WN18RR continual loader (HF + npz cache),
                    Stage 11: complex 4-room grid (walls/doorways/
                    obstacles/pickable objects, dynamic bindings)
src/topology/     → Stage 2: Watts-Strogatz small-world mask
src/memory/       → Stage 3: Hebbian + Engram Hopfield
src/models/       → Stage 4: TEM core, Stage 5: baselines, Stage 13:
                    EWC / reservoir replay / HopfieldTransformer
src/utils/        → metrics + wandb tracking + device selection +
                    Stage 15 interpretability (rate maps / engram
                    orthogonality / gate calibration / rollout drift)
experiments/      → step1..step15 scripts (config-driven)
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

### Stage 12a Results (2026-12-18) — real Wikidata royal pedigrees (7 arms × 3 seeds, mean ± std)
- Data: 6 dynasties × 250 (Habsburg, WindsorHanover, Capetian,
  TudorStuart, Romanov, Hohenzollern), cache `data/royal_pedigrees_cache.npz`;
  3,118 held-out transitive queries (great_grandparent 1766 / uncle_aunt
  719 / cousin 633), mean prefix 2.77, walkable = 8 directed kinship
  rels + jump_reset (p=0.15); consanguinity shortcut targets dropped
  (Stage-9 rule). E0–E3 train, ZS on never-trained E4/E5, chance 0.0040,
  coverage 0.069 (model-independent).
- sw_etem best on every headline: ZS transitive **0.0533±0.0161**
  (13.3× chance), Top-1|cov **0.7564±0.1289**, ACC **0.0555±0.0113**,
  BWT **−0.0220±0.0057**, Val MSE **1.0750±0.0029**, at 44% fewer active
  params than dense engram_tem (18,434 vs 32,770, ρ=0.125).
- WS ≈ ER pooled (ΔZS +0.0026, σ 0.017) but WS better on supportability
  (ΔTop-1|cov +0.0923), retention (ΔBWT +0.0105) and cousin (+0.0139) —
  4th stage where *being* sparse is the headline; the pattern only shows
  at retention/support edges.
- Difficulty: uncle_aunt 0.0806 > cousin 0.0556 > great_grandparent
  0.0420 (hop structure + target-set size).
- Fit-vs-retrieve split persists: hopfield_transformer 2nd ZS (0.0467)
  / cov 0.5960 yet worst Val MSE 1.3899; gru_ewc best BWT (−0.0058,
  EWC holds) but ZS only 3.2× chance.
- Gate follows memory type: α ≈ 0.31 sparse engram (sw 0.308, rs 0.306,
  hop 0.318) vs 0.166 dense engram vs 0.004 Hebbian; blend ≈ pure-mem
  (0.0533 vs 0.0556), pure-proj 6× worse (0.0083) = transitive lookup is
  a memory operation.
- Budget parity asserted: 24,576 (5 arms) / 8,192 Hebbian / 0 gru_ewc.
- 21 model-seeds, 1,135 s CPU; W&B `restful-blaze-31` (qkdguw62) synced
  (two session-boundary kills abandoned: wandering-sun-29,
  fearless-monkey-30; resume from ckpt_stage2 verified). Doc:
  `agent/docs/stage12a_royal_pedigrees.md`. Plot:
  `experiments/plots/step12a_royal_pedigrees.png`.

### Stage 12b Results (2026-12-18) — sequential FB15k-237 + relation pathway (full run on local RTX 4050 GPU)
- `relation_mode` in TEMCore: `"full"` (default, per-relation dense
  W_r[r]) | `"factorized"` (**W_r = S ⊙ (U diag(v_r) Vᵀ)**, rank
  rel_rank=64; S = topology mask). n_relations=0 (all prior stages) ⇒
  no params, rel_id ignored, **bit-identical to HEAD** (3 configs × 24
  Adam steps: identical params/preds/losses/grads/state-dict keys).
- Vocabulary: n_relations = 474 directed (237 × {fwd,inv}) + JUMP_ID
  474 for teleports; relation passed at step t = INCOMING edge of node
  t; baselines (gru_ewc/transformer_replay/hopfield) stay relation-blind,
  only the 5 TEMCore arms get rel_id via step_forward().
- Relation params reported separately from episodic memory: factorized
  2·256·64 + 475·64 = **63,168** vs full 475·256² = **31,129,600**
  (492.8×); active_params subtracts dead W_a AND masked-out dense W_r.
- 8 arms × 5 seeds [42–46] (7 + `sw_etem_full` full-vs-factorized
  ablation); budgets 81,920 (256×320, 6 arms) / 16,384 Hebbian / 0.
- Demo green **19.0 s** CPU / **7.4 s** GPU: 8/8 arms, budget +
  relation-param asserts, resume test (RESUME from ckpt_stage2, pass 2
  re-executed 0 seeds), both contrast tables + 2×2 plot.
- **Full benchmark RUN locally on the RTX 4050 GPU** (8 arms × 5 seeds
  = 40 model-seeds, 3,850 s / 64 min, W&B `fine-violet-32` (1uz3w4g8),
  peak GPU 791 MiB / 6141, peak RSS 1.98 GB) — first GPU experiment in
  the repo (Stages 1–13 were all CPU). GPU support = `.to(device)`
  placement + cuDNN train-mode Fisher fix + device-built hopfield mask,
  all **bit-identical on CPU** (state-dict keys, 24-step losses/preds,
  param+memory SHA across 4 configs).
- **Full-run results** (chance 0.0013, cov 0.067): transformer_replay
  wins ZS (**0.1219±0.0106**, 92× chance, ACC 0.1264); vanilla_tem is
  the best TEM arm (ZS 0.0538, BWT −0.0397 at 1/5 the engram budget —
  INVERTS every grid stage where Hebbian ≈ chance); gru_ewc forgets
  catastrophically (BWT −0.193, λ=5000 insufficient); hopfield_
  transformer collapses (ZS 0.0190, BWT −0.114, worst Val MSE 1.2408).
- **Factorization confirmed at scale:** sw_etem (63,168 rel params)
  beats sw_etem_full (31,129,600 = 492.8×) on pooled ZS (+0.0041), ACC
  (+0.0033), BWT (+0.0128) at identical Val MSE (+0.0001); dense wins
  only coverage-conditional Top-1|cov (0.143 vs 0.095) but forgets
  faster. SW vs RS: SW ahead on 4/5 metrics, all within seed σ (5th
  running: being sparse is the effect, WS pattern a wash).
- Data: `src/data/fb15k237_continual.py` + `data/fb15k237_cache.npz`
  (272,115 triples, 5 disjoint BFS tasks, 15% non-bridge holdout,
  labeled jump_reset walks); mock invariants green in 0.1 s.
- Doc: `agent/docs/stage12b_fb15k237.md`. Plot:
  `experiments/plots/step12b_fb15k237.png`.

### Stage 12c (2026-12-18) — device-aware migration (GPU support, code-only)
- **No new experiment** — every runner (steps 4–13) now auto-selects
  CUDA: `src/utils/device.py` (`get_device()` + `place()`; `place`
  also moves the plain tensor state of the non-Module engram/Hebbian
  memory that `model.to()` cannot see). Steps 1–3 stay CPU (pure
  exploration scripts).
- Per-runner pattern: device at config load → `place` after
  `build_model` (or `build_placed` wrapper) → data rows `.to(device)`
  at the model boundary (train/val seqs, `obs_env`/`obs_task`,
  `walk_obs`, `prefix_obs`) → `torch.zeros(..., device=device)` →
  resume paths `ewc.to/replay.to(device)` after CPU ckpt load (steps
  10, 11, 12a, 12b, 13). CPU-only math (step6 ceilings, adjacency
  integer work) intentionally left on CPU. 12b's inline place/device
  block now uses the shared util.
- **CPU bit-identity proven:** step9 demo HEAD vs migrated — logs
  byte-identical except the new `Device: cpu` line + wall time.
- **GPU green everywhere:** demos step7b 28 s, step8 9/9 arms,
  step9 32 s, step10 26 s, step11 13 s, step12a 16 s, step12b 8/8 +
  resume test; full configs steps 4/5/6/7 completed all
  training/eval/tables/plots on cuda. CPU↔GPU delta = float reduction
  order (valMSE ±0.002, ZS argmax flips), same sub-seed-σ jitter as
  characterized in 12b.
- Fix found by verification: `tracking.log_artifact` crashed on
  **offline** runs (`run.name is None` → TypeError, skipped
  `tracker.finish()`) — pre-existing, falls back to the file stem;
  online unaffected.
- **Kaggle tooling removed (12c follow-up): local-only runs** —
  `kaggle_runner.py`, `scripts/package_kaggle.py`, `dist/` deleted;
  runners renamed `step10_wn18rr_kaggle.py → step10_wn18rr.py`,
  `step12b_fb15k237_kaggle.py → step12b_fb15k237.py` (configs'
  `experiment_name` + docstrings likewise); the `/kaggle/working`
  offline-W&B branch dropped from both runners.
- Doc: `agent/docs/stage12c_gpu_migration.md`.

### Stage 14 Results (2026-12-18) — TEM architectural variations (6 arms × 3 seeds × 2 benchmarks, mean ± std, GPU)
- **3 levers, all TEMCore, all sw_etem + gated_matched:** `attractor_steps`
  {0,2,3} (iterative EngramHopfield cleanup of the PREDICTED observation
  inside the model-chained loop only), `relation_mode` full vs
  factorized (rel_rank 64), `g_top_k` k-WTA on g_t at 25% of n_g.
  Arms: base / attractor2 / attractor3 / factorized / gk_sparse /
  combined. 36 model-seeds, 5,421 s, W&B `different-plasma-33` (yqu9gb6m).
- **Family trees are now relation-aware** (Stage-14 decision): 4 walk
  relations (self_stay/parent_child/spouse/sibling) labelled on every
  walkable edge + trajectory hop + walk-entry id = n_relations 5; node
  walks **byte-identical to Stage 9** (A/B vs git HEAD: trajectories/
  obs/adjacency/shortcuts/queries all IDENTICAL — labeling adds no RNG).
  WN18RR `make_walk_rels` adds the FB15k-237 `-1` sentinel (bug fixed:
  without it `incoming_rels` silently dropped the last walk node).
- **Design verified:** guided ZS / Val MSE / R / ACC / BWT bit-identical
  across base/attractor2/attractor3 (trees 0.2241±0.0154, WN18RR
  0.4735±0.0795 — the latter reproduces Stage 13's relation-blind
  0.4687, protocol fidelity with the pathway active).
- **Trees unified (ZS t=100, chance 0.0278):** base guided 0.2241 /
  chained 0.0509 / ACC 0.1613 / BWT −0.1222; factorized guided
  **0.2417** (lifts grandparent 0.083→0.194, uncle_aunt 0.056→0.125)
  + BWT **−0.0370** (3.3× better) at 26,946 active params; gk_sparse
  best Val MSE 1.0690 but ACC 0.0849 (−47%) and BWT −0.199;
  attractor moves chained not at all (0.0509→0.0486, noise);
  combined chained best-tied 0.0509.
- **WN18RR unified (ZS t=200, chance 0.0012):** base guided 0.4735 /
  chained 0.0150 / ACC 0.0449; attractor chained rises monotonically
  0.0150→0.0172→**0.0193** (+29%, cleanup fixes drift); factorized
  active 229,378→**75,202** (3.05×) and rel params 1,507,328→34,240
  (**44×**) but guided halves to 0.2415 (rank 64 too small for 23
  relations × n_g 256) while BWT best −0.0038; gk_sparse best ACC
  **0.0569** (+27%), best raw ZS 0.0664, Val MSE 1.0002; combined best
  chained **0.0223** (+49%) and best Val MSE 0.9883.
- **Findings:** (1) attractor = eval-only by construction, helps
  chaining only where the answer is in memory (WN18RR), not on trees
  where chaining is at chance — cleanup fixes drift, not absence;
  (2) factorisation trades retention for guided Top-1 at fixed rank —
  rank must scale with vocabulary × state; (3) k-WTA sparsity = better
  fit everywhere but retention splits by benchmark (fit-vs-retrieve
  dissociation reproduced INSIDE the model family); (4) no lever was
  secretly carrying Stages 8–13 — every arm ≥6.6× (trees) / ≥56×
  (WN18RR) chance guided.
- Doc: `agent/docs/stage14_tem_variations.md`. Plot:
  `experiments/plots/step14_tem_variations.png` (2×2: trees guided vs
  chained × attractor / WN18RR 6 arms / params-vs-ACC Pareto / BWT).
- **Paper artifacts:** `paper/paper.tex` + `paper/paper.pdf` (arXiv,
  7 pp, key results in main body + appendices), shared `paper/refs.bib`,
  and Markdown co-author report at `agent/docs/full_report.md`; paper
  compiles clean with pdflatex+bibtex.

### Stage 15 Results (2026-12-18) — mechanistic interpretability (4 analyses, checkpoint-only + 1 fallback)
- **4 utilities in `src/utils/interpretability.py`** (model + data in,
  dict out, no weight mutation): `compute_spatial_rate_maps` (Skaggs
  bits/spike + rotation gridness on CPU), `compute_engram_orthogonality`
  (per-stage memory snapshots when given, else replay; task sets = each
  task's top-quartile slot-count delta — first-activated saturates after
  E0/E1), `compute_gate_calibration` (numpy AUROC/ECE, no sklearn),
  `compute_rollout_drift` (guided prefix vs model-chained + cleanup,
  relation-aware). Smoke test 0.3 s CPU.
- **Provenance:** rate maps = Stage-13 grid + Stage-11 complex-grid
  ckpts (grid `random_sparse_etem` is NOT a Stage-13 arm →
  FALLBACK-TRAINED under the exact Stage-13 protocol, banner in stdout,
  cached `results/stage15_interpretability/fallback/`); gate = Stage-10
  WN18RR (sw_etem/sw_tem/vanilla_tem) + Stage-13 hopfield_transformer +
  grid arms; orthogonality = Stage-13 wn18rr `ckpt_stage1..5` memory
  snapshots; drift = Stage-14 wn18rr base/attractor2/attractor3.
- **Rate maps:** all 6 models 1.39–1.42 bits/spike, ~78% active g_t,
  gridness ≈ 0 (−0.05…+0.02) → place-like code, NO hexagonal structure
  on either topology.
- **Orthogonality (WN18RR E0→E4):** slot keys near-orthogonal (sw_etem
  within 0.004 / cross 0.008), Jaccard off-diag 0.097 / 0.066; bank
  fills in E0/E1 (190 then 66 slots touched) and later tasks REUSE the
  hot set — retention = new keys in shared slots, not slot-per-task.
- **Gate calibration:** engram arms rank coverage well (WN18RR AUROC
  0.808 sw_etem / 0.791 hopfield, α 0.71 vs 0.34) vs Hebbian at chance
  (0.568 / 0.530, α–acc corr ≈ 0) → α tracks retrieval only when a
  structured memory exists; grid arms 0.75–0.87.
- **Rollout drift:** attractor cleanup triples chained hop-1 (0.028 →
  0.086) but hops 2–4 stay ≈0.014; guided non-monotone (0.028 → 0.016 →
  0.064 → 0.019). Design check: guided bit-parity across attractor arms
  (max|Δ| = 0.00e+00).
- **Retention appendix:** engram flat 0.037→0.052 vs Hebbian collapse
  (vanilla E0 0.080 → 0.006 by E2).
- Doc: `agent/docs/stage15_interpretability.md`. Plots:
  `experiments/plots/step15_interpretability.png` (2×2 flagship) +
  `step15_engram_vs_hebbian.png` (appendix). W&B `floral-dream-37`.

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
| 10 | wn18rr_continual.py | ✅ Done | dc3c734 |
| 11 | complex_grid_world.py | ✅ Done | dd508be |
| 12a | royal_pedigrees.py | ✅ Done | 96666fc |
| 12b | fb15k237_continual.py + tem_core `relation_mode` | ✅ Done (full GPU run) | 3e673fb |
| 12c | device.py + all runners (device awareness) | ✅ Done (GPU-capable, CPU bit-identical) | cb1ef81 |
| 13 | baselines.py (EWC + replay + HopfieldTransformer) | ✅ Done | 4aa6d6c |
| 14 | tem_core attractor/g_top_k + relation-aware trees + step14 runner + paper/ | ✅ Done (full GPU run) | aaabc1e |
| 15 | interpretability.py (rate maps / orthogonality / gate / drift) + step15 runner | ✅ Done (demo 4.1 s, full 82 s GPU) | (this commit) |
| utils | tracking.py | ✅ Done | 3fb23b9 |
| utils | metrics.py | ✅ Done | 3fb23b9 |
