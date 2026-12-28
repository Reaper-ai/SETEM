# SW-ETEM / SE-TEM: Full Project Report

**Sparse Episodic Tolman–Eichenbaum Machine for Continual Relational Retrieval**

> **2026-12-28 revision:** Following `agent/instructions/REVISION_v2.md`,
> the proposed model is renamed **SE-TEM** and the claim is narrowed to
> context-conditioned relational retrieval under continual learning. All
> primary arms now have five valid seeds (42--46); see the
> [experiment registry](experiment_registry.md),
> [protocol audit](protocol_audit.md), [result audit](result_audit.md),
> and [manuscript](../../paper/paper.tex). The historical per-stage
> narrative below is retained as the project record.

Gaurav Upreti  
Indian Institute of Information Technology Una

> Comprehensive co-author report. The concise publication version is
> [`paper/paper.tex`](../../paper/paper.tex) /
> [`paper/paper.pdf`](../../paper/paper.pdf); per-stage narrative detail
> lives in the linked `stage*.md` documents in this directory.

## Abstract

This report documents the complete SW-ETEM research programme: 15 staged
experiments (Dec 8--18, 2026; >250 trained models), from the first
grid-world generator to the relation-aware architectural ablation and
the mechanistic interpretability suite. It collects every headline table,
the exact protocols and hyperparameters, cross-cutting findings, open
problems, and reproducibility instructions.

## Executive summary

- **Architecture.** SW-ETEM = TEM (Whittington et al., *Cell* 2020) with
  (a) a Watts--Strogatz masked recurrent state at density
  $\rho=0.125$, (b) a k-WTA Modern-Hopfield "engram" memory
  (Hopfield, 1982; Ramsauer et al., ICLR 2021), (c) a confidence-gated
  readout with *scale matching*, and (d) an optional per-relation
  pathway (dense or low-rank) for multi-relational walks.
- **Headline result.** Zero-shot relational retrieval (transitive or
  link-prediction queries whose answer edge never appears in training or
  context walks) at 9--50× chance and 1.5--38× the best sequence
  baseline, with 35--58% fewer active parameters than the dense version
  of the same model across the five benchmarks.
- **Fair-baseline result (Stage 13).** EWC (Kirkpatrick et al., 2017),
  budget-matched replay (Mnih et al., 2015; Vitter, 1985), and a
  memory-equipped Transformer control do not close the retrieval gap
  (1.8--9.8× behind), though replay reaches ACC parity on WN18RR.
- **Stable dissociation.** Fit (Val MSE) and retrieval (held-out
  queries) are different capabilities: the best-fitting model is
  systematically an average-or-worse retriever on every benchmark.
- **Key findings.** The parameter savings come from sparsity itself
  rather than the specific small-world wiring; retention is carried by
  engram rather than Hebbian memory; the scale-matched gate is necessary
  for the readout to use memory; the low-rank relation pathway matches
  the dense pathway at 493× fewer relation parameters.
- **Mechanistic picture.** Analysis of trained checkpoints shows that
  the recurrent state is a place-like code (1.39--1.42 bits/spike, no
  hexagonal gridness), engram slot keys stay near-orthogonal across the
  five WN18RR tasks while later tasks reuse the hot slots, and the
  confidence gate ranks covered vs missed queries at AUROC 0.81 with
  engram memory vs 0.53--0.57 (chance) without it.
- **Limitations.** On FB15k-237, budget-matched replay achieves higher ZS
  (0.1219 vs 0.0320). Autonomous model-chained composition remains
  near-chance on family trees.

## Programme overview

| Stage | Date | What was established |
|---|---|---|
| 1 | Dec 08 | Multi-env grid generator with held-out edges; W&B + YAML runner pattern |
| 2 | Dec 08 | Watts--Strogatz mask, $\sigma_{SW}$/$\omega$/SWI metrics (bug fix: $\omega$ used $C_{rand}$) |
| 3a | Dec 08 | Hebbian memory $M_t=\gamma M_{t-1}+\eta\, g\!\otimes\! x$ (interference demo) |
| 3b | Dec 08 | Engram Hopfield: k-WTA allocation, retrieval cos 1.0, no forgetting |
| 4 | Dec 08 | TEMCore: pluggable memory × topology, gradient flow |
| 5 | Dec 08 | GRU/Transformer baselines |
| 6 | Dec 08 | Recipe ablation → fixed TEM recipe (successor binding, full-seq loss); sparsity free |
| 7 | Dec 09 | Zero-shot + continual protocol; strict-vs-revealed; label-provenance analysis |
| 7.5 | Dec 10 | Gated readout: naive gate underperforms, *scale-matched* gate succeeds |
| 8 | Dec 10 | 4× scale-up (10×10 grid), engram top-k retrieval, unified tables |
| 9 | Dec 14 | Family trees: transitive ZS (grandparent/uncle/cousin) |
| 10 | Dec 15 | Real WN18RR: 5 disjoint tasks, link ZS, chaining clears chance |
| 11 | Dec 16 | Complex 4-room grid: doorways/objects, strict-floor ZS |
| 12a | Dec 18 | Wikidata royal pedigrees (6 dynasties, 3,118 transitive queries) |
| 12b | Dec 18 | FB15k-237 + relation pathway (first GPU run, RTX 4050) |
| 12c | Dec 18 | Device-aware migration; Kaggle tooling removed |
| 13 | Dec 16 | Fair baselines: EWC + budget-matched replay + memory control |
| 14 | Dec 18 | Architectural ablation: attractor / factorised / k-WTA (36 model-seeds) |
| 15 | Dec 18 | Mechanistic interpretability: rate maps, slot orthogonality, gate AUROC, rollout drift |
| 16 | Dec 26 | Component ablations: no_memory, hopfield_fifo, budget_hebbian, cosine_top1, no_gate_additive, no_scale_match, fixed_blend_0.5, slots_/rank_ sweeps (WN18RR relation-aware, 3 seeds 42-44 + 1-seed sweeps) |
| 17 | Dec 26 | Calibration + multi-hop: ECE, Brier, reliability diagrams, risk-coverage curves; path-length guided vs chained (WN18RR S10/S13/S14, pooled over seeds) |
| 18 | Dec 26 | Standard KGE baselines: TransE, ComplEx, RotatE on WN18RR/FB15k-237 filtered MRR/Hits@k (single seed; separate protocol, not comparable to TEM) |
| 19 | Dec 26 | Measured efficiency: stored MB, params, active params, impl + analytic FLOPs/step, query latency, throughput, retrieval/update cost, train seconds/epoch (RTX 4050 Laptop, seed 42) |

## Method

### State, memory, readout

$$
\begin{aligned}
g_t &= \operatorname{norm}\big((W_a \odot S)\, g_{t-1} + W_{in} x_t\big)
&&\text{(small-world mask } S,\ \rho=k/n_g=0.125\text{)}\\
\hat{x}_{t+1} &= (1-\alpha)\, W_{out} g_t + \alpha\, \tilde{m},
\qquad \alpha=\sigma\big(\gamma(c-\tau)\big)
&&\text{(gated, scale-matched readout)}
\end{aligned}
$$

- **Successor binding** (Stage 6): memory stores
  $[\operatorname{norm}(g_{t-1});\operatorname{norm}(x_t)]$ so it
  predicts $x_{t+1}$; the legacy "current" binding can only retrieve
  $x_t$ and was rejected.
- **Engram memory**: $n_s=n_g$ slots, k-WTA allocation
  ($k_{wta}=n_g/16$), top-k attention retrieval ($k=12$ grid/trees,
  $16$ KGs), $\beta=10$. Hebbian control: $\gamma=0.9$ decay.
- **Scale matching** (Stage 7.5): $\|W_{out}g\|$ is 2--6× $\|m\|$,
  which pinned the naive gate shut ($\tau=1.16$--$1.26$ above the
  confidence range, $\alpha\approx0$, gate effect exactly $+0.000$).
  Rescaling $m$ to $\|W_{out}g\|$ drops $\tau$ to $0.10$--$0.80$ and
  the gate opens ($\alpha$ up to 0.86; engram Top-1|cov 0.056 → 0.398).
- **Relation pathway** (Stage 12b): step $t$ is conditioned on the
  *incoming* relation of node $t$; entry/teleport steps get a dedicated
  id. Dense per-relation $W_r$ vs low-rank
  $S\odot(U\operatorname{diag}(v_r)V^\top)$ at rank 64. With
  $n_{rel}=0$ (Stages 4--13) the pathway is inert and bit-identical to
  the pre-relation code (verified: 3 configs × 24 Adam steps, identical
  params/preds/losses/grads).

### Recipe (fixed, config-driven)

Successor binding; full-sequence MSE; linear $W_{out}$; gated +
scale-matched readout; $\gamma=0.9$; Adam lr $10^{-3}$, clip 1.0;
$\rho=0.125$; 30 epochs/stage (grids, trees), 20 (KGs); seeds 42--46;
memory budgets 20,480 floats (grids/trees) / 81,920 (KGs), asserted
equal across memory-equipped arms at run time.

### Protocols

- **Continual:** stages $E_0..E_{K-1}$, no replay; $R_{k,j}$ = Top-1
  on task $j$ after stage $k$ (fresh 200-step walk);
  $\mathrm{ACC}=\mathrm{mean}_j R_{K-1,j}$;
  $\mathrm{BWT}=\mathrm{mean}_{j<K-1}(R_{K-1,j}-R_{j,j})$. Memory is
  snapshotted/restored around probes.
- **Zero-shot:** answer edges/transitive relations never walked at
  train time; *covered* = final hop edge present in the context walk;
  Top-1|cov conditions on coverage; guided-prefix (ground-truth prefix
  replay) and model-chained (model picks its own intermediates) variants.
- **Grid label caveat:** per-env reshuffled observation labels make
  *strict* grid scores chance for every model; a hit-provenance analysis
  (Stage 7) showed all above-chance strict hits were recency
  memorisation. Tree/KB benchmarks use entity-identity labels.

## Benchmarks

| Benchmark | Scale | Stages | ZS queries | Chance | Held out |
|---|---|---|---|---|---|
| Grid 5×5 / 10×10 | 25/100 states | 6 | 144 pooled | 0.040/0.010 | directed edges (20%) |
| Family trees | 8×36 people | 6 | 144 pooled | 0.028 | transitive kinship |
| WN18RR | 5×1,000 ents | 5 | 1,627 | 0.0012 | 13.5% bridge-constrained edges |
| Complex 4-room grid | 12×12, 8 doors | 6 | 64 pooled | 0.0083 | doorway gaps |
| Royal pedigrees | 6 dynasties × 250 | 4 | 3,118 | 0.0040 | transitive kinship |
| FB15k-237 | 5 BFS tasks, 272k triples | 5 | pooled | 0.0013 | 15% non-bridge triples |

## Results by stage

### Stage 6 — Recipe ablation (3 seeds)

| Variant | Params | Val MSE | Val Cos |
|---|---|---|---|
| sw_etem (chosen) | 2,048 | **0.869±0.003** | 0.357±0.003 |
| engram_tem | 2,048 | 0.873±0.006 | **0.364±0.008** |
| sw_tem | 2,048 | 0.884±0.002 | 0.337±0.003 |
| vanilla_tem | 2,048 | 0.892±0.011 | 0.340±0.016 |
| transformer | 75,472 | 0.864±0.012 | 0.492±0.006 |
| gru | 27,088 | 1.242±0.039 | 0.248±0.019 |
| Bayes ceiling | --- | 0.709 | 0.532 |
| Linear ceiling | --- | 0.806 | 0.435 |

Sparsity is free ($\rho=0.125$ matches dense); the TEM cosine gap was a
training issue (last-step loss + unit-norm prediction + a memory hint
that retrieved $x_t$), fixed by the Stage-6 recipe (0.085 → 0.35). TEM
sits near its linear ceiling; the transformer reaches the Bayes ceiling.

![Stage 6: recipe ablation](../../experiments/plots/step6_ablation.png)

### Stages 7 / 7.5 — Zero-shot protocol and the scale-matched gate

Stage 7 established strict-vs-revealed ZS and the label-provenance
control; Stage 7.5 established the readout. Headline Top-1|cov at
$t_{ctx}=40$ (chance 0.040): raw gated = fixed ($+0.000$, gate shut);
scale-matched: engram_tem 0.056 → **0.398±0.107**, sw_etem 0.111 →
0.269; vanilla best at fixed_matched 0.176. Blend outperforms both
endpoints (pure projection 0.069 / pure memory 0.286 / matched blend
0.266). Gate scalars: $\gamma\approx4.4$--$5.1$.

![Stage 7.5: 2×2 readout factorial + achievable-gate curve](../../experiments/plots/step7b_gated_readout.png)

### Stage 8 — 10×10 grid scale-up (3 seeds)

| Model | Act. params | Val MSE | ZS Top-1\|cov | ACC | BWT |
|---|---|---|---|---|---|
| sw_etem | 10,242 | 0.974 | 0.492±0.050 | 0.140±0.013 | +0.001 |
| engram_tem | 24,578 | 1.039 | **0.518±0.016** | 0.132±0.013 | −0.009 |
| sw_tem | 10,242 | 1.008 | 0.013 | 0.007 | −0.005 |
| vanilla_tem | 24,578 | 1.053 | 0.013 | 0.007 | −0.002 |
| gru | 29,152 | 1.324 | 0.013 | 0.010 | +0.007 |
| transformer | 103,904 | **0.916** | 0.013 | 0.011 | +0.007 |

Recipe transfers to 4× scale (≈50× chance); sw_etem banks 58.3% fewer
active params with better Val MSE than dense engram_tem; MLP head = no
gain, +25% params; coverage grows with $t_{ctx}$ (0.116/0.197/0.303 at
50/100/200) while Top-1|cov stays 0.4--0.55.

### Stage 9 — Family trees: transitive generalization (3 seeds)

| Model | Act. params | Val MSE | ZS Top-1 | ACC | BWT |
|---|---|---|---|---|---|
| sw_etem | 10,242 | 1.053 | **0.252±0.026** | 0.221±0.029 | −0.037 |
| engram_tem | 24,578 | 1.091 | 0.220±0.009 | **0.248±0.014** | **−0.016** |
| random_sparse_etem | 10,314 | **1.051** | 0.229±0.040 | 0.221±0.027 | −0.056 |
| sw_tem | 10,242 | 1.079 | 0.206±0.003 | 0.097±0.002 | −0.122 |
| vanilla_tem | 24,578 | 1.132 | 0.144±0.009 | 0.088±0.003 | −0.075 |
| gru | 29,152 | 1.464 | 0.111±0.015 | 0.097±0.032 | −0.069 |
| transformer | 103,904 | **0.129** | 0.109±0.017 | 0.088±0.017 | −0.169 |

Transitive relations (grandparent/uncle_aunt/cousin) never walked are
recovered at 4--9× chance on *novel* families. WS vs ER deconfounded:
all deltas inside seed noise (4th stage: being sparse is the effect).
Per-relation: cousin easiest, grandparent hardest. **Model-chained
composition at chance for all 8 arms** (0.023--0.083 vs 0.028) — the
open problem.

![Stage 9: per-relation ZS, context scaling, retention](../../experiments/plots/step9_family_trees.png)

### Stage 10 — Real WN18RR (5 seeds)

| Model | Act. params | Val MSE | ZS Top-1\|cov | ACC | BWT |
|---|---|---|---|---|---|
| sw_etem | 40,962 | **1.0032** | **0.0597±0.0071** | **0.0523±0.0062** | −0.0089 |
| engram_tem | 98,306 | 1.0219 | 0.0572±0.0077 | 0.0502±0.0081 | −0.0109 |
| random_sparse_etem | 41,018 | 1.0033 | 0.0573±0.0121 | 0.0505±0.0103 | **−0.0061** |
| vanilla_tem | 98,306 | 1.0250 | 0.0323 | 0.0275 | −0.0306 |
| gru | 33,280 | 1.2363 | 0.0337 | 0.0284 | −0.0710 |
| transformer | 108,032 | 1.2120 | 0.0391 | 0.0339 | −0.0509 |

50× chance; covered-query Top-1 0.41--0.44 for engram arms (~350×);
engram arms climb with $t_{ctx}$ while Hebbian/baselines are flat;
**chaining clears chance for the first time** (0.014--0.023 = 12--19×,
still 2--3× below guided); the Stage-9 "transformer fits does not
retrieve" architecture-level claim is *retracted* — on i.i.d.
observations the baselines fit worst (train→val gap 0.55 vs 0.20).

![Stage 10: WN18RR ZS bars, context scaling, retention](../../experiments/plots/step10_wn18rr.png)

### Stage 11 — Complex 4-room grid (7 arms × 3 seeds)

Doorway (held-out gap) Top-1|cov: engram state arms 0.33--0.53
(41--64× chance 0.0083) with strict floor ≈0; vanilla_tem doorway =
**exactly 0.0000** in every seed (Hebbian $\gamma$-decay cannot carry
held-out routing); sw_etem 0.3444 vs random_sparse_etem 0.3333 — the WS
mask buys nothing over its density-matched control on bottlenecks
(inverts Stage 8); transformer_replay best Val MSE by 6.4× (0.0899) yet
doorway 0.0778; object ZS underpowered (≈5 pooled covered queries,
±0.44 seed std).

![Stage 11: doorway vs object ZS, SW-vs-RS contrast](../../experiments/plots/step11_complex_grid.png)

### Stage 12a — Wikidata royal pedigrees (7 arms × 3 seeds)

sw_etem best on every headline: ZS **0.0533±0.0161** (13.3× chance
0.0040), Top-1|cov **0.7564±0.1289**, ACC 0.0555, BWT −0.0220, Val MSE
1.0750, at 44% fewer active params than dense. WS ≈ ER pooled but WS
better on supportability (+0.0923 Top-1|cov), retention (+0.0105 BWT)
and cousin. Difficulty: uncle_aunt > cousin > great_grandparent. Gate
levels: sparse engram $\alpha\approx0.31$ vs dense 0.166 vs Hebbian
0.004; blend ≈ pure-mem, pure-proj 6× worse ⇒ transitive lookup *is* a
memory operation.

![Stage 12a: royal pedigree ZS + gate analysis](../../experiments/plots/step12a_royal_pedigrees.png)

### Stage 12b — FB15k-237 + relation pathway (first GPU run)

- 474 directed relations + jump; only the 5 TEMCore arms receive
  `rel_id`; baselines stay relation-blind.
- Factorised: 63,168 relation params vs dense
  475·256² = 31,129,600 (**493×**); factorised *outperforms* dense on
  pooled ZS +0.0041, ACC +0.0033, BWT +0.0128 at identical Val MSE;
  dense is better only in Top-1|cov (0.143 vs 0.095).
- **Boundary result:** transformer_replay achieves the highest ZS
  **0.1219±0.0106** (92× chance), ACC 0.1264; best TEM arm vanilla_tem
  ZS 0.0538; gru_ewc forgets catastrophically (BWT −0.193, $\lambda=5000$
  insufficient on this data); hopfield_transformer collapses (ZS 0.0190).
- First GPU experiment (RTX 4050): 40 model-seeds in 3,850 s, peak
  791 MiB; CPU↔GPU delta = float reduction order only.

![Stage 12b: FB15k-237 results + full-vs-factorised contrast](../../experiments/plots/step12b_fb15k237.png)

### Stage 13 — Fair baseline upgrade (7 arms × 3 seeds × 2 benchmarks)

The "unfair baseline" critique (Stages 8--10 gave baselines no
replay/EWC) settled:

| Grid 10×10 | ZS Top-1\|cov | ACC | WN18RR | ZS Top-1\|cov | ACC |
|---|---|---|---|---|---|
| sw_etem | **0.4922** | **0.1397** | sw_etem | **0.4687** | 0.0535 |
| engram_tem | 0.5179 | 0.1319 | engram_tem | 0.4119 | 0.0462 |
| gru | 0.0128 | 0.0100 | gru | 0.0314 | 0.0296 |
| gru_ewc | 0.0000 | 0.0123 | gru_ewc | 0.0163 | 0.0187 |
| transformer | 0.0128 | 0.0108 | transformer | 0.0121 | 0.0398 |
| transformer_replay | 0.0357 | 0.0123 | transformer_replay | 0.0303 | **0.0593** |
| hopfield_transformer | 0.2786 | 0.0795 | hopfield_transformer | 0.0477 | 0.0191 |

- No upgraded arm within 1.8× of sw_etem's conditioned ZS (either
  benchmark); budget parity asserted at run time (20,480 / 81,920
  floats).
- Replay: ACC parity on WN18RR (0.0593 vs 0.0535), 11× behind on the
  grid (buffer holds 21/144 seqs there vs 42/80 on WN18RR).
- EWC ($\lambda=5000$ calibrated on the full 6-stage schedule:
  forgetting 0.287 → 0.004) improves fit and BWT but collapses
  covered-query retrieval (grid Top-1|cov → 0.0000).
- hopfield_transformer (memory + TEM readout, transformer state):
  22× raw transformer on grid ZS yet 1.8×/9.8× behind sw_etem at 29.7×
  the params — residual = recurrent path-integrated $g_t$ (+ topology),
  not memory or readout.

![Stage 13: fair-baseline 2×2 (ZS+ACC, retention, BWT)](../../experiments/plots/step13_continual_baselines.png)

### Stage 14 — Architectural ablation: attractor / factorised / k-WTA

6 arms × 3 seeds × 2 benchmarks = 36 model-seeds, GPU, 5,421 s, W&B
`different-plasma-33`. Three levers on the frozen recipe, all-TEMCore
arms: `attractor_steps` {0,2,3} (EngramHopfield cleanup of the predicted
observation inside the model-chained loop only), `relation_mode` full vs
factorised (rank 64), `g_top_k` k-WTA on $g_t$ at 25% of $n_g$. Family
trees are now relation-aware (4 walk relations + entry id = 5; node
walks *byte-identical* to Stage 9 — HEAD A/B proof); WN18RR walks carry
relation ids via `make_walk_rels` (the FB15k-237 −1 sentinel fixed a
real bug: without it `incoming_rels` dropped the last walk node).

| Arm | Trees guided Top-1\|cov | Trees chained | Trees BWT | WN18RR guided Top-1\|cov | WN18RR chained | WN18RR ACC |
|---|---|---|---|---|---|---|
| base | 0.2241 | **0.0509** | −0.1222 | **0.4735** | 0.0150 | 0.0449 |
| attractor2 | 0.2241 | 0.0486 | −0.1222 | 0.4735 | 0.0172 | 0.0449 |
| attractor3 | 0.2241 | 0.0486 | −0.1222 | 0.4735 | 0.0193 | 0.0449 |
| factorised | **0.2417** | 0.0440 | **−0.0370** | 0.2415 | 0.0193 | 0.0465 |
| gk_sparse | 0.1832 | 0.0370 | −0.1991 | 0.4541 | 0.0113 | **0.0569** |
| combined | 0.2018 | **0.0509** | −0.1333 | 0.3923 | **0.0223** | 0.0431 |

Trees $t=100$, chance 0.0278; WN18RR $t=200$, chance 0.0012.

Active params: base/gk_sparse 20,482 (trees) / 229,378 (WN18RR);
factorised/combined 26,482→26,946 (trees — 5 relations too few to
amortise rank-64 $U,V$) and **75,202** (WN18RR, 3.05× fewer; relation
params 1,507,328 → 34,240 = 44×). Val MSE: combined best on WN18RR
(0.9883), gk_sparse best on trees (1.0690). Raw ZS Top-1 WN18RR:
gk_sparse 0.0664 best (base 0.0508; coverage 0.0533 identical across
arms).

- **Design verified:** guided / Val MSE / $R$ / ACC / BWT are
  *bit-identical* across base/attractor2/attractor3 on both benchmarks
  (0.2241 / 0.4735) — the lever is provably eval-only; WN18RR 0.4735
  reproduces Stage 13's relation-blind 0.4687 (protocol fidelity with
  the pathway active).
- **Attractor** raises chained monotonically on WN18RR
  (0.0150→0.0172→0.0193, +29%; combined +49%) and does nothing on trees
  where chaining sits at 1.3--1.8× chance — cleanup fixes *drift*, not
  *absence* (the answer was never bound). Per-relation trees: attractor
  moves uncle_aunt chained 0.028→0.014 (noise).
- **Factorised** is the trees winner (best guided 0.2417 with the
  hardest relations lifted: grandparent 0.083→0.194, uncle_aunt
  0.056→0.125; BWT −0.0370 = 3.3× better than base) and the WN18RR
  parameter winner (3.05×/44×) but halves WN18RR guided (0.474→0.242):
  fixed rank 64 is ample for 5 relations × $n_g=128$, insufficient for
  23 × 256 — rank must scale with vocabulary × state. It keeps chained
  on par with dense (0.0193) and the best WN18RR BWT (−0.0038).
- **gk_sparse**: best Val MSE on both benchmarks, best WN18RR ACC (+27%)
  and raw ZS, but trees ACC −47% and BWT −0.199 — the fit-vs-retrieve
  dissociation reproduced *inside* one model family, and retention
  splits by benchmark (25% state helps the 5-task KG schedule, starves
  the 6-stage transitive one).
- **No lever was secretly carrying Stages 8--13:** every arm stays
  ≥6.6× (trees) / ≥56× (WN18RR) chance on guided ZS; the relation-aware
  recipe is robust to all three perturbations.

Raw tables: `results/stage14_tem_variations/summary.json`.

![Stage 14: 2×2 ablation figure](../../experiments/plots/step14_tem_variations.png)

### Stage 15 — Mechanistic interpretability (checkpoint-only)

Four diagnostics in `src/utils/interpretability.py` (smoke test 0.3 s
CPU) run on already-trained Stage 10/11/13/14 checkpoints — the grid
`random_sparse_etem` arm was missing and is re-trained once under the
exact Stage-13 protocol (provenance banner printed). Demo 4.1 s, full
run 82 s, W&B `floral-dream-37`.

- **Spatial rate maps:** the top recurrent units tile both grids with
  1.39--1.42 bits/spike at ~78% active state, but rotation gridness of
  the top-10 units is ≈0 (−0.05…+0.02) on every arm — a *place-like*
  code, no hexagonal grid-cell structure, and the wiring pattern
  (small-world vs dense vs random-sparse) does not change the spatial
  content.
- **Engram slot orthogonality** (WN18RR E0→E4, exact per-stage memory
  snapshots): slot keys near-orthogonal across tasks (sw_etem within
  0.004 / cross 0.008; hopfield 0.037/0.038) with light slot-set overlap
  (Jaccard off-diag 0.097 / 0.066). The 256-slot bank fills within
  E0/E1 (190 then 66 slots first touched) and later tasks *reuse* the
  hot set — retention = new near-orthogonal keys in shared slots, not
  slot-per-task partitioning.
- **Confidence-gate calibration:** engram models rank coverage well
  (WN18RR AUROC 0.808 sw_etem / 0.791 hopfield_transformer, $\alpha$
  0.71 covered vs 0.34 missed, 2.1×) while the Hebbian arms are at
  chance (0.568/0.530, $\alpha$–acc corr ≈0, $\alpha$ pinned at
  0.22--0.25); grid arms 0.75--0.87. The gate tracks retrieval *only
  when a structured memory exists* — gate and engram co-adapt.
- **Multi-hop rollout drift** (Stage-14 arms): attractor cleanup triples
  chained hop-1 cosine (0.028→0.086) but hops 2--4 stay ≈0.014; guided
  prefix replay is non-monotone (0.028→0.016→0.064→0.019). Design
  check: guided curves are *bit-identical* across the three arms (max
  $|\Delta| = 0$) — cleanup provably runs only inside the chained loop.
- **Retention (appendix):** from the Stage-10 $R$ matrices (5 seeds)
  engram ACC is flat (sw_etem 0.037→0.052) while Hebbian collapses
  (vanilla_tem E0-specific 0.080→0.006 by E2) — the behavioural
  signature of the slot geometry above.

Raw tables: `results/stage15_interpretability/summary.json`; full
narrative: [`stage15_interpretability.md`](stage15_interpretability.md).

![Stage 15: mechanistic interpretability suite](../../experiments/plots/step15_interpretability.png)

![Stage 15 appendix: engram vs Hebbian retention](../../experiments/plots/step15_engram_vs_hebbian.png)

### Stage 16 — Component ablations (WN18RR relation-aware, 3 seeds 42-44)

14 arms on the WN18RR relation-aware protocol against the full reference
(sw_etem_base, 3 seeds). One-seed sweep points (fixed_blend_0.5, slots_,
rank_) carry no error bars and are labelled as such.

| Arm | Seeds | Act. params | Raw Top-1 | Coverage | Top-1\|cov | ACC | BWT |
|---|---|---|---|---|---|---|---|
| reference (full) | 3 | 229,378 | 0.051±0.015 | 0.053±0.005 | **0.474±0.097** | 0.045±0.012 | −0.011±0.006 |
| no_memory | 3 | 229,378 | 0.031±0.005 | 0.053±0.005 | 0.016±0.007 | 0.025±0.003 | −0.039±0.006 |
| hopfield_fifo | 3 | 229,378 | 0.086±0.014 | 0.053±0.005 | **0.520±0.044** | **0.084±0.018** | −0.000±0.010 |
| budget_hebbian | 3 | 229,378 | 0.031±0.005 | 0.053±0.005 | 0.015±0.007 | 0.025±0.003 | −0.039±0.006 |
| no_gate_additive | 3 | 229,378 | 0.035±0.009 | 0.053±0.005 | 0.094±0.055 | 0.027±0.007 | −0.035±0.006 |
| no_scale_match | 3 | 229,378 | 0.044±0.003 | 0.053±0.005 | 0.031±0.010 | 0.034±0.005 | −0.053±0.005 |
| fixed_blend_0.5 | 1 | 229,378 | 0.038 | 0.050 | 0.568 | 0.035 | −0.012 |
| slots_64 | 1 | 229,378 | 0.046 | 0.050 | 0.395 | 0.040 | −0.034 |
| slots_128 | 1 | 229,378 | 0.055 | 0.050 | 0.543 | 0.048 | −0.034 |
| slots_512 | 1 | 229,378 | 0.036 | 0.050 | 0.580 | 0.036 | +0.004 |
| rank_8 | 1 | 45,242 | 0.033 | 0.050 | 0.333 | 0.028 | −0.010 |
| rank_16 | 1 | 49,522 | 0.041 | 0.050 | 0.247 | 0.034 | −0.004 |
| rank_32 | 1 | 58,082 | 0.058 | 0.050 | 0.284 | 0.054 | +0.011 |
| rank_128 | 1 | 109,442 | 0.065 | 0.050 | 0.259 | 0.059 | +0.006 |

**Findings.** No single lever carries the result: every arm stays well
above chance on guided retrieval. The confidence gate and engram memory
are the largest contributors — removing the gate drops Top-1\|cov from
0.47 to ~0.02-0.16; removing memory drops it to ~0.01. Scale matching
is necessary for the gate (without it Top-1\|cov collapses to ~0.03).
Fixed-budget Hebbian memory at the same float budget performs at chance
on covered queries — competitive allocation, not merely the budget,
matters. The rank sweep shows the efficiency/performance trade-off:
rank 8 (45k active params) Top-1\|cov 0.33; rank 128 (109k active
params) Top-1\|cov 0.26; rank 64 default (75k active params) Top-1\|cov
0.24. Rank must scale with vocabulary × state.

Raw tables: `results/stage16_component_ablations/`.

### Stage 17 — Calibration + multi-hop path length

Calibration beyond AUROC on WN18RR (S10 5-seed, S13/S14 3-seed):
ECE, Brier, reliability diagrams, accuracy vs confidence, risk-coverage
curves. The gate detects **coverage more than correctness**: AUROC for
covered vs uncovered 0.80-0.85, but AUROC for hit vs miss only 0.51-0.69
and alpha-accuracy correlation 0.00-0.14. ECE ≈0.27-0.29 for engram
arms (miscalibrated); Hebbian arms at chance (0.53-0.57, alpha pinned
at 0.22-0.25).

| Arm | Seeds | AUROC_cov | AUROC_hit | ECE | Brier | Corr(alpha,hit) | AURC |
|---|---|---|---|---|---|---|---|
| sw_etem (S10) | 5 | 0.775±0.119 | 0.628±0.057 | 0.277±0.023 | 0.194±0.015 | 0.092±0.028 | 0.901±0.006 |
| sw_etem (S13) | 3 | 0.825±0.015 | 0.625±0.078 | 0.273±0.029 | 0.190±0.020 | 0.098±0.032 | 0.900±0.007 |
| engram_tem (S13) | 3 | 0.806±0.023 | 0.644±0.043 | 0.295±0.013 | 0.168±0.015 | 0.130±0.025 | 0.901±0.011 |
| hopfield_transformer (S13) | 3 | 0.794±0.005 | 0.693±0.043 | 0.069±0.009 | 0.030±0.002 | 0.090±0.063 | 0.943±0.004 |
| sw_etem_base (S14) | 3 | 0.826±0.016 | 0.668±0.094 | 0.291±0.046 | 0.190±0.025 | 0.141±0.069 | 0.907±0.018 |
| sw_tem (Hebbian, S10) | 5 | 0.574±0.059 | 0.497±0.089 | 0.203±0.010 | 0.079±0.007 | 0.002±0.053 | 0.949±0.010 |
| vanilla_tem (Hebbian, S10) | 5 | 0.545±0.040 | 0.499±0.152 | 0.189±0.013 | 0.072±0.004 | 0.000±0.087 | 0.949±0.013 |

**Multi-hop (Figure: fig_path_length).** Guided-prefix retrieval is the
solved capability (Top-1\|cov 0.36-0.54 across depth buckets 2-5+).
Autonomous chaining remains near-chance (0.001) beyond hop 1 even with
attractor cleanup (0.028→0.086 first hop, hops 2-4 ≈0.014). We do not
claim general autonomous multi-hop reasoning.

Raw tables: `results/stage17_calibration_multihop/summary.json`.

### Stage 18 — Standard KGE baselines (filtered MRR / Hits@k)

TransE, ComplEx, RotatE on standard WN18RR/FB15k-237 splits, single
seed, filtered protocol. Different protocol from the continual episodic
retrieval evaluation — not directly comparable to conditioned Top-1;
reported separately to anchor absolute link-prediction quality.

| Dataset | Model | MRR | Hits@1 | Hits@3 | Hits@10 |
|---|---|---|---|---|---|
| WN18RR | TransE | 0.171 | 0.036 | 0.255 | 0.416 |
| WN18RR | ComplEx | 0.389 | 0.375 | 0.394 | 0.416 |
| WN18RR | RotatE | 0.392 | 0.328 | 0.428 | 0.508 |
| FB15k-237 | TransE | 0.161 | 0.100 | 0.171 | 0.278 |
| FB15k-237 | ComplEx | 0.196 | 0.107 | 0.220 | 0.383 |
| FB15k-237 | RotatE | 0.162 | 0.098 | 0.171 | 0.288 |

Train/eval 68s/76s per dataset on RTX 4050 Laptop. TransE uses
normalised entities with pairwise ranking; ComplEx bilinear sigmoid;
RotatE complex L2 with unit-normalised entities and scale-free pairwise
ranking loss (initial RotatE bug fixed; seed-99 validation MRR ~0.4095).

Raw tables: `results/stage18_kge_baselines/*_seed42.json`.

### Stage 19 — Measured efficiency (RTX 4050 Laptop, seed 42)

Stored MB, params, active params, impl + analytic FLOPs/step, query
latency, throughput, retrieval/update cost, train seconds/epoch. The
dense PyTorch implementation stores W_a as a dense masked tensor and
materialises factorized W_r per step — active params and analytic FLOPs
are capacity/lower-bound metrics; stored MB and measured FLOPs/latency
are actual costs.

| Model | Stored MB | Params | Active | Impl FLOPs/step | Query ms | Retrieval us | Update us |
|---|---|---|---|---|---|---|---|
| sw_etem | 0.940 | 98,306 | 40,962 | 264,967 | 0.464 | 63.7 | 358.4 |
| dense_engram_tem | 0.940 | 98,306 | 98,306 | 264,967 | 0.462 | 59.9 | 334.4 |
| dense_vanilla_tem | 0.688 | 98,306 | 98,306 | 295,879 | 0.303 | 69.8 | 51.7 |
| GRU | 0.127 | 33,280 | 33,280 | 16,384 | 0.075 | — | — |
| Transformer | 0.412 | 108,032 | 108,032 | — | — | — | — |
| HopfieldTransformer | 4.962 | 1,218,370 | 1,218,370 | 68,103 | 1.023 | — | — |
| rel_full | 6.690 | 1,605,634 | 229,378 | 264,967 | 0.487 | 60.7 | 327.0 |
| rel_factorized_r8 | 0.956 | 102,586 | 45,242 | 1,315,591 | 0.477 | 58.5 | 324.8 |
| rel_factorized_r16 | 0.972 | 106,866 | 49,522 | 2,366,215 | 0.481 | 58.7 | 330.4 |
| rel_factorized_r32 | 1.005 | 115,426 | 58,082 | 4,467,463 | 0.495 | 60.8 | 336.9 |
| rel_factorized_r64 | 1.070 | 132,546 | 75,202 | 8,669,959 | 0.513 | 60.2 | 333.3 |
| rel_factorized_r128 | 1.201 | 166,786 | 109,442 | 17,074,951 | 0.500 | 61.8 | 339.1 |

Transformer latency is per token (0.012 ms); throughput 86,166 steps/s.
Train seconds/epoch: sw_etem 0.358, dense_engram_tem 0.331,
dense_vanilla_tem 0.335, HopfieldTransformer 1.406, rel_factorized_r64
0.350. Factorized pathways reduce stored params/MB but materialise W_r
per step — impl FLOPs rise with rank while stored MB falls.

Raw tables: `results/stage19_efficiency/efficiency.json`.

## Cross-cutting findings

1. **Fit ≠ retrieval (every stage).** Transformer/replay win Val MSE and
   lose ZS; EWC trades retrieval for fit. Validation loss is not a proxy
   for relational generalisation.
2. **Sparsity is free (and slightly better).** $\rho=0.125$ matches or
   outperforms dense at 35--58% fewer active params, on 5 benchmarks.
3. **WS ≈ ER at fixed memory** (Stages 8, 9, 10, 11, 12a, 12b): pooled
   deltas inside seed noise; the pattern only shows at
   retention/support edges (12a) — and *inverts* on doorway bottlenecks
   (11). Being sparse is the effect; the WS wiring is not decisive. The
   mask's real value: it *encodes* the 1/8 FLOP share for a future
   sparse kernel.
4. **Engram drives retention.** BWT engram −0.01..−0.06 vs Hebbian
   −0.12..−0.13 vs transformer −0.17; Hebbian cannot carry held-out
   routing at all (doorway = 0.0000). Hypothesis: $\gamma=0.9$ decays to
   0.005 over 50--200-step walks + single-matrix capacity.
5. **The naive gate fails; the scale-matched gate works.** Without scale
   matching $\alpha\in[0.01,0.09]$ (gate effect +0.000); with it
   $\alpha$ up to 0.86 and +0.343 on engram.
6. **Factorised relations** beat dense at 493× fewer relation
   parameters (12b), confirmed again in Stage 14.
7. **Guided vs chained:** guided-prefix retrieval is the solved
   capability (9--50× chance); autonomous per-hop chaining is
   near-chance on trees, 12--19× on WN18RR — the main open problem.
8. **Mechanistic picture.** The capability sits in a place-like recurrent
   state (informative, non-grid), a near-orthogonal-but-shared engram
   slot bank, and a confidence gate that is calibrated *iff* a
   structured memory exists (engram AUROC 0.81 vs Hebbian 0.53--0.57,
   i.e. ≈chance) — behaviour, geometry and gate agree, and no single
   component alone explains the advantage.

## Open problems & next steps

1. **Autonomous chaining** — Stage 14's attractor lever targets exactly
   this (cleanup before argmax in the chained loop); if chained ≫ chance
   survives at 2--3 steps, the next step is training-time consistency
   (chain-aware loss).
2. **Coverage / raw Top-1 power** — headline $t_{ctx}$ and more paths
   per object (Stage 11 object column is ±0.44).
3. **FB15k-237 replay win** — understand why dense relation supervision
   favours replay; try relation-aware replay or engram+replay hybrid.
4. **KGE anchor** — TransE/ComplEx (Bordes et al., 2013; Trouillon et
   al., 2016) on WN18RR/FB15k-237 to position raw link prediction vs
   the literature.
5. **Sparse kernel** — bank the $\rho=0.125$ FLOP share the mask
   currently only encodes.
6. **Hebbian confidence calibration** — $\tau\approx0.59$ vs $c\approx0.16$
   keeps Hebbian gates shut.

## Reproducibility

- **Environment:** `uv` (never requirements.txt); run from repo root;
  `uv run python experiments/stepN_*.py` (each reads its YAML, no CLI
  args); `uv run python -m src.data.*` for data demos;
  `uv run python src/models/tem_core.py` for the core test suite (11
  tests, <2 s).
- **Configs:** `configs/expN_*.yaml` — per-stage seeds, schedules,
  budgets; `configs/wandb.yaml` (mode online/offline/disabled).
- **Resume:** every runner writes `ckpt_stageK.pt`
  (model+optimizer+memory+$R$) and `results.json`; re-running skips
  completed (arm, seed) pairs and resumes mid-model. Verified three ways
  in demos (full skip / eval-only / mid-training).
- **W&B:** project `TEM` — stage runs `prime-sea-1` … `fine-violet-32`
  (see `agent/instructions/MEMORY.md` for per-stage run IDs).
- **Hardware:** Stages 1--13 CPU; 12b onward GPU-capable (RTX 4050
  6 GiB, `src/utils/device.py`); CPU↔GPU delta = float reduction order
  only (sub-seed jitter).
- **Key invariants asserted at run time:** memory-budget parity across
  arms; Stage-9/10 data byte-identity vs git HEAD after the Stage-14
  label additions; `rel_id` pathway inert when $n_{rel}=0$; demo resume
  assertions.

## Document map

- [`paper/paper.tex`](../../paper/paper.tex) — concise arXiv version
  (key results only).
- [`agent/docs/full_report.md`](full_report.md) — this comprehensive
  report (maintained in Markdown).
- `agent/docs/stage*.md` — per-stage narrative (19 stage documents).
- `agent/instructions/MEMORY.md` — running log, all tables.
- `agent/updates/CHANGELOG.md` — per-stage file-level changes.
- `experiments/plots/*.png` — all figures above.

## Selected references

- Whittington, J. C. R., Muller, T. H., Mark, S., Chen, G., Barry, C.,
  Burgess, N., & Behrens, T. E. J. (2020). The Tolman-Eichenbaum
  Machine: Unifying space and relational memory through generalization
  in the hippocampal formation. *Cell*, 183(5), 1249--1263.
  arXiv:1912.00807.
- Whittington, J. C. R., Warren, J., & Behrens, T. E. J. (2022).
  Relating transformers to models and neural representations of the
  hippocampal formation. arXiv:2112.04035.
- Hopfield, J. J. (1982). Neural networks and physical systems with
  emergent collective computational abilities. *PNAS*, 79(8),
  2554--2558.
- Ramsauer, H., et al. (2021). Hopfield networks is all you need. *ICLR*.
- Kirkpatrick, J., et al. (2017). Overcoming catastrophic forgetting in
  neural networks. *PNAS*, 114(13), 3521--3526.
- Mnih, V., et al. (2015). Human-level control through deep
  reinforcement learning. *Nature*, 518, 529--533.
- Vitter, J. S. (1985). Random sampling with a reservoir. *ACM TOMS*,
  11(1), 37--57.
- Watts, D. J., & Strogatz, S. H. (1998). Collective dynamics of
  'small-world' networks. *Nature*, 393, 440--442.
