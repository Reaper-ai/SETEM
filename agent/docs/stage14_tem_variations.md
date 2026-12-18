# Stage 14 — TEM Architectural Variations (attractor / factorized / k-WTA)

Status: ✅ COMPLETE — full ablation (6 arms × 3 seeds × 2 benchmarks =
36 model-seeds) run and documented; W&B `different-plasma-33`.

## 1. Motivation — three levers introduced but never measured

Stages 4–13 froze ONE TEM recipe (successor binding, gated readout,
linear projection, full-sequence loss) while several architectural
levers were added to `TEMCore` along the way and only ever exercised by
their defaults. Stage 14 ablates three of them on **both** established
protocols:

| Lever | What it does | Default (Stages 4–13) | Ablated values |
|---|---|---|---|
| `attractor_steps` | iterative EngramHopfield cleanup of the **predicted** sensory vector before each next hop of model-chained inference — drift that compounds across hops is pulled back to the stored attractors before the cosine argmax snaps it to a node | 0 (bit-exact identity) | 2, 3 |
| `relation_mode` | `full` = dense per-relation `W_r` masked by the topology (Stage-12b) vs `factorized` = low-rank `U diag(v_r) V^T` per relation at `rel_rank` | `"full"` (rank 64 unused) | `"factorized"`, rank 64 |
| `g_top_k` | k-WTA mask on the recurrent state `g_t` **after** the recurrent update — the mask multiplies the state, so gradients flow through the surviving units only | `None` (off) | `round(0.25 · n_g)` → 32 (trees) / 64 (WN18RR) |

### The 6 arms (all `sw_etem` + `gated_matched`, all TEMCore)

| Arm | attractor_steps | relation_mode | g_top_k |
|---|---|---|---|
| `sw_etem_base` | 0 | full | — (the Stage-8/9/10 reference) |
| `sw_etem_attractor2` | 2 | full | — |
| `sw_etem_attractor3` | 3 | full | — |
| `sw_etem_factorized` | 0 | factorized (rank 64) | — |
| `sw_etem_gk_sparse` | 0 | full | 32 / 64 |
| `sw_etem_combined` | 2 | factorized (rank 64) | 32 / 64 |

No baselines/EWC/replay — this stage is an *in-recipe* ablation: every
arm differs from `sw_etem_base` only in the three levers, so any metric
gap is attributable to them.

## 2. Relation-aware family trees (Stage-14 data extension)

Stage 9's family trees were **relation-blind** (`n_relations = 0`); the
`factorized` lever would have been a no-op there. Per the Stage-14
decision, the trees benchmark now carries a labelled relation pathway:

- `src/data/family_tree.py` labels **every walkable edge** of each
  family's train graph with one of 4 walk-graph relations —
  `WALK_RELATIONS = (self_stay, parent_child, spouse, sibling)` (ids
  0–3; both directions for symmetric relations) — into `rel_of`;
  held-out transitive shortcut edges are **never** labelled (they are
  not walkable, so no walk can ever feed them to the pathway).
- Every training/validation trajectory gets `train_traj_rels` /
  `val_traj_rels`: per-hop relation ids plus the trailing `-1`
  sentinel (FB15k-237 `make_walk_labeled` convention), so the
  length-preserving `incoming_rels` helper works unchanged.
- The **walk-entry node** gets its own id 4 → `n_relations = 5`,
  mirroring WN18RR's `JUMP_ID = 22 / N_MODEL_REL = 23`.
- **Byte identity proven:** labeling happens *after* each walk is drawn
  (no RNG call added), and an A/B against `git HEAD` shows
  trajectories, observations, adjacency, shortcuts and queries are
  **bit-identical** to Stage 9 — only labels were added, so Stage 9
  reproduces unchanged.

Guided prefixes are true walk edges → `prefix_rels` lookups always
succeed; a model-chained pick that lands on a non-edge falls back to
the entry id (a "teleport"), exactly like WN18RR's jump fallback.

## 3. WN18RR labeled walks

- `make_walk_rels(task, length, seed) → (walk, rels)` returns the same
  node walk as `make_walk` plus per-hop relation ids with the FB15k-237
  `-1` sentinel (`rels[i]` = relation of `walk[i] → walk[i+1]`, final
  entry = sentinel, `len(rels) == len(walk)`). Shared implementation:
  module-level `_walk_labeled` used by both the builder (trajectory
  generation) and the dataset (query contexts) — one convention, no
  drift.
- **Bug fixed on the way:** the original walk helper lacked the trailing
  sentinel that `incoming_rels` (`[ENTRY] + rels[:-1]`) requires —
  without it the binding loop silently dropped the last walk node. The
  sentinel now exists; node walks are byte-identical to Stage 10 (A/B
  verified against HEAD).
- `n_relations = 23` (22 directed + jump_reset; JUMP doubles as the
  walk-entry id). `rel_of` covers **train** edges only — guided prefix
  hops are train edges by construction, so lookups are safe.

## 4. Runner — `experiments/step14_tem_variations.py`

`configs/exp14_tem_variations.yaml`, no CLI args, `uv` env, W&B
tracking. Per-benchmark protocol mirrors Stage 9 / Stage 10 exactly:

- **trees**: 8 families × 36 individuals, guided-prefix transitive
  Top-1 for `grandparent` / `uncle_aunt` / `cousin` **plus** the
  model-chained hit in the same pass, schedule E0…E5, ZS pooled over
  novel E6/E7 (144 queries, chance 1/36), n_g 128, engram 128/8/12,
  30 epochs/stage; per-relation Table 2.
- **WN18RR**: 5 disjoint ~1,000-entity tasks (cached npz), guided-prefix
  link Top-1|cov + model-chained, ACC/BWT over E0…E4, n_g 256, engram
  256/16/16, 20 epochs/stage; param efficiency + raw ZS Top-1/coverage
  Table 2.
- **Chained eval**: `model.cleanup()` is called ONLY inside the chained
  loop before the argmax → guided metrics are bit-identical across
  base/attractor2/attractor3 by construction (the attractor is an
  eval-time lever on the chained readout; training never sees it).
- **R probes run guided-only** (chained would multiply query cost
  K-fold); the bound memory is snapshotted/restored around each probe
  round so measurement cannot perturb training.
- **Unified table** (one per benchmark):
  `Variant | Active Params | Val MSE | Guided ZS Top-1|cov | Chained ZS Top-1 | Continual ACC | BWT`.
  Active Params = total − (n_g² − mask entries) − dead dense-`W_rel`
  entries (the `factorized` arm has none — `S` is applied on the fly).
- **2×2 plot** `experiments/plots/step14_tem_variations.png`:
  (a) trees guided vs chained across `attractor_steps ∈ {0,2,3}`,
  (b) WN18RR guided vs chained ZS Top-1|cov, 6 arms + chance,
  (c) active params (log-x) vs continual ACC Pareto, both benchmarks,
  (d) BWT grouped bars, trees vs WN18RR.
- Persistence: `ckpt_stage{k}.pt` after every stage (model + optimizer +
  memory + R so far), `results.json` on completion; re-runs skip
  completed pairs and resume mid-model from the highest checkpoint.

### Demo

`main(config, demo=True)` — 1 seed, schedule [0,1], 2 epochs/stage,
tiny budgets, mock WN18RR graph, W&B disabled, fresh demo directory.
Runs all 6 arms × both benchmarks, then verifies checkpoint resumption
two ways: (i) deletes one `results.json` (ckpts remain) → must RESUME
from `ckpt_stage2` with R and re-evaluated val MSE bit-identical;
(ii) full second pass → must skip all 12 model-seeds.

## 5. Results — 36 model-seeds (6 arms × 3 seeds × 2 benchmarks)

Full run: 5,421 s, W&B `different-plasma-33` (yqu9gb6m), plot
`experiments/plots/step14_tem_variations.png`, 36/36 model-seeds in
pass 1 (demo resume tests green).

**Design verified first:** guided ZS, Val MSE, R and ACC/BWT are
**bit-identical across base/attractor2/attractor3** on both benchmarks
(trees 0.2241±0.0154, WN18RR 0.4735±0.0795) — the attractor only runs
inside the chained loop, exactly as specified. WN18RR guided
0.4735±0.0795 reproduces Stage 13's relation-blind sw_etem 0.4687
(protocol fidelity with the pathway now active).

### 5.1 Unified table — family trees (Stage-9 protocol, 6-stage continual, ZS t=100, chance 0.0278)

| Variant | Active Params | Val MSE | Guided ZS Top-1\|cov | Chained ZS Top-1 | Continual ACC | BWT |
|---|---|---|---|---|---|---|
| sw_etem_base | 20,482 | 1.1223±0.0100 | 0.2241±0.0154 | **0.0509±0.0173** | **0.1613±0.0076** | −0.1222±0.0186 |
| sw_etem_attractor2 | 20,482 | 1.1223±0.0100 | 0.2241±0.0154 | 0.0486±0.0113 | 0.1613±0.0076 | −0.1222±0.0186 |
| sw_etem_attractor3 | 20,482 | 1.1223±0.0100 | 0.2241±0.0154 | 0.0486±0.0150 | 0.1613±0.0076 | −0.1222±0.0186 |
| sw_etem_factorized | 26,946 | 1.1940±0.0013 | **0.2417±0.0591** | 0.0440±0.0131 | 0.1620±0.0372 | **−0.0370±0.0463** |
| sw_etem_gk_sparse | 20,482 | **1.0690±0.0010** | 0.1832±0.0136 | 0.0370±0.0131 | 0.0849±0.0114 | −0.1991±0.0185 |
| sw_etem_combined | 26,946 | 1.0725±0.0060 | 0.2018±0.0459 | **0.0509±0.0118** | 0.1096±0.0029 | −0.1333±0.0256 |

Per-relation guided/chained (headline t=100):

| Variant | grandparent g/ch | uncle_aunt g/ch | cousin g/ch |
|---|---|---|---|
| base | 0.083 / 0.014 | 0.056 / 0.028 | 0.222 / 0.066 |
| attractor2 | 0.083 / 0.014 | 0.056 / 0.014 | 0.222 / 0.066 |
| attractor3 | 0.083 / 0.014 | 0.056 / 0.014 | 0.222 / 0.066 |
| **factorized** | **0.194** / 0.042 | **0.125** / 0.042 | 0.174 / 0.045 |
| gk_sparse | 0.014 / 0.000 | 0.083 / 0.028 | 0.233 / 0.049 |
| combined | 0.097 / 0.000 | 0.111 / 0.069 | 0.205 / 0.059 |

### 5.2 Unified table — WN18RR (Stage-10 protocol, 5-stage continual, ZS t=200, chance 0.0012)

| Variant | Active Params | Val MSE | Guided ZS Top-1\|cov | Chained ZS Top-1 | Continual ACC | BWT |
|---|---|---|---|---|---|---|
| sw_etem_base | 229,378 | 1.0031±0.0021 | **0.4735±0.0795** | 0.0150±0.0035 | 0.0449±0.0101 | −0.0108±0.0050 |
| sw_etem_attractor2 | 229,378 | 1.0031±0.0021 | 0.4735±0.0795 | 0.0172±0.0076 | 0.0449±0.0101 | −0.0108±0.0050 |
| sw_etem_attractor3 | 229,378 | 1.0031±0.0021 | 0.4735±0.0795 | 0.0193±0.0085 | 0.0449±0.0101 | −0.0108±0.0050 |
| sw_etem_factorized | **75,202** | 1.0118±0.0035 | 0.2415±0.0797 | 0.0193±0.0023 | 0.0465±0.0078 | **−0.0038±0.0041** |
| sw_etem_gk_sparse | 229,378 | 1.0002±0.0017 | 0.4541±0.1095 | 0.0113±0.0016 | **0.0569±0.0110** | −0.0049±0.0020 |
| sw_etem_combined | 75,202 | **0.9883±0.0019** | 0.3923±0.0239 | **0.0223±0.0061** | 0.0431±0.0074 | −0.0112±0.0073 |

Raw ZS Top-1 (Table 2): base 0.0508, gk_sparse **0.0664**, combined
0.0498, factorized 0.0529 — coverage 0.0533 identical across arms
(seed-fixed walks). Relation params: full 1,507,328 vs factorized
34,240 (**44× fewer**); on trees full 81,920 vs factorized 16,704
(4.9×) — but with only 5 relations the low-rank U,V add more than the
dead dense entries subtract (active 26,946 vs 20,482).

## 6. Findings

**1. Attractor cleanup: correct by construction, helps chaining only
where the memory has the answer (WN18RR, +29%).**
Guided/Val/R are bit-identical across {0,2,3} on both benchmarks —
the lever is provably eval-only. Model-chained Top-1 on WN18RR rises
monotonically 0.0150 → 0.0172 → 0.0193 (3 steps, +29% over base,
above its own seed σ at step 3 vs the trees delta), and `combined`
posts the overall best chained 0.0223 (+49%). On trees chaining does
**not** move (0.0509 → 0.0486/0.0486, inside noise): when chained
sits at 1.3–1.8× chance, pulling the predicted vector back to stored
attractors cannot help — the answer was never bound. Cleanup fixes
*drift*, not *absence*.

**2. Factorisation is a rank-allocation trade-off: free retention on
trees, −49% guided on WN18RR.**
Rank 64 against n_g=128 / 5 relations **improves** guided ZS
(0.2417 vs 0.2241) and cuts forgetting3.3× (BWT −0.037 vs −0.122),
with the biggest lifts exactly on the hard relations (grandparent
0.083→0.194, uncle_aunt 0.056→0.125). Against n_g=256 / 23 relations
the same fixed rank halves guided ZS (0.2415 vs 0.4735) — yet still
wins BWT (−0.0038, best) and chains as well as dense (0.0193), at
3.05× fewer active params and 44× fewer relation params. The rank must
scale with (vocabulary × state size), not be fixed at 64.

**3. k-WTA state sparsity (25%): better fit everywhere, retention
splits by benchmark — the fit-vs-retrieve dissociation inside one
model family.**
gk_sparse posts the best Val MSE on both benchmarks (trees 1.0690 vs
1.1223, WN18RR 1.0002) yet collapses trees ACC (0.0849 vs 0.1613,
−47%) and BWT (−0.199) while *improving* WN18RR ACC (0.0569, best,
+27%) and raw ZS (0.0664, best) with a neutral guided (0.4541). The
mask that concentrates state helps the 5-task KG schedule and starves
the 6-stage transitive benchmark — and its better validation loss
again predicts nothing about retrieval.

**4. No single lever dominates; the levers compose.**
`combined` is the best chained arm on WN18RR (0.0223) and best Val MSE
(0.9883) but only mid guided; `factorized` is the trees arm (best
guided + best BWT); `base` keeps the best trees ACC/chained. Every arm
stays ≥56× (WN18RR) / ≥6.6× (trees) chance on guided ZS — the
relation-aware recipe is robust to all three perturbations, which is
the ablation's main negative-but-reassuring result: none of the levers
was secretly carrying Stage 8–13's headline numbers.

## 7. Files

- `src/models/tem_core.py` — Stage-14 flags (`attractor_steps`,
  `g_top_k`, `_g_kwta` k-WTA in both update paths), `cleanup()`
  (successor cue `[g;0]` → iterative `retrieve` → return `xi[n_g:]`;
  `steps=0` bit-exact identity; empty memory → input unchanged).
  Test 11 green; Stages 4–13 bit-identical with defaults.
- `src/data/family_tree.py` — `WALK_RELATIONS`, `label_walk`,
  `rel_of`/`train_traj_rels`/`val_traj_rels`, demo asserts (every
  walkable edge labelled, shortcuts never, sentinel convention).
- `src/data/wn18rr_continual.py` — `_walk_labeled` (sentinel fix),
  `make_walk_rels`, dataset `rel_of`, demo asserts.
- `configs/exp14_tem_variations.yaml` — 6 arms + `variations`
  (`g_top_k_frac: 0.25`, `rel_rank: 64`), seeds [42, 43, 44].
- `experiments/step14_tem_variations.py` — runner (above).
- `experiments/plots/step14_tem_variations.png` — 2×2 figure.
- `results/stage14_tem_variations/{summary.json, <bench>/<arm>_seed<seed>/}`.
