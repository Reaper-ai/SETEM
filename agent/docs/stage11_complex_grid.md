# Stage 11 — Complex Spatial Grids (Walls, Doorway Bottlenecks, Objects)

Status: ✅ COMPLETE — full benchmark (7 arms × 3 seeds = 21 model-seeds)
run and documented.

## 1. Motivation — from a lattice to an apartment

Stages 1–10 ran on **uniform Euclidean lattices** (10×10 grid) and
static graphs (WN18RR). Every cell was reachable from every other cell
in a straight line, and observations were static: cell *c* always looked
the same. Stage 11 asks what happens when the world acquires
**structure that must be routed around** and **bindings that change
while the agent watches**:

1. **Spatial bottlenecks.** A 12×12 apartment split by an impassable
   cross-wall with only **8 single-cell doorway gaps** — the *only*
   cross-room passages. Doorway gaps are **held out of every training
   walk** (training uses strict adjacency), so "step through the
   doorway and you will be at cell *v*" is a genuinely zero-shot
   shortcut the model must compose, not memorise.
2. **Dynamic (location, object) binding.** 6 pickable object types sit
   at randomised cells; the `interact` action **removes** the object
   mid-trajectory (pickup events are visible in the observation stream
   — ~15–20 % of trajectories contain one), so the object part of the
   observation at a cell is *not* a function of the cell.
3. **Environment-specific layouts.** Walls/doorways are shared across
   all 8 environments; **obstacles and object placements are redrawn
   per environment** (E6/E7 are novel for zero-shot), and the cell
   vectors are reshuffled per environment as in every previous stage.

The deliverable question: does the Stage-13 upgraded suite (EWC,
budget-matched replay, memory-equipped hopfield control) still separate
from `sw_etem` when the task requires *routing through an unseen
bottleneck* and *reading an object out of a cell* — and does the
small-world mask beat its density-matched random control specifically
on doorway shortcuts?

### The 7 arms (Stage-13 suite, unchanged)

| Arm | What it is | Memory floats |
|---|---|---|
| `sw_etem` | TEMCore + small-world mask (ρ=0.125) + engram | 22,528 |
| `engram_tem` | TEMCore dense + engram | 22,528 |
| `random_sparse_etem` | TEMCore **random (ER) mask** + engram — the density-matched control for the SW contrast | 22,528 |
| `vanilla_tem` | TEMCore dense + transient **Hebbian** `M` (`n_g × n_x`) | 6,144 |
| `gru_ewc` | GRU + diagonal-Fisher EWC (λ=5000, Stage-13 calibration) | 0 |
| `transformer_replay` | Transformer + reservoir replay capped at the engram budget | 22,528 |
| `hopfield_transformer` | causal Transformer + the same EngramHopfield + gated readout, `d_model = n_g` | 22,528 |

Budget parity asserted at run time:
`sw_etem = engram_tem = random_sparse_etem = hopfield_transformer =
transformer_replay = engram_slots × (n_g + n_x) = 128 × 176 = 22,528`
floats; `vanilla_tem`'s Hebbian `M` is `128 × 48 = 6,144` by
construction (a different memory type — reported, outside the parity
set); `gru_ewc = 0`.

## 2. The data module — `src/data/complex_grid_world.py`

### 2.1 Geometry

```
grid 12×12 = 144 cells;  wall row 6  ∪  wall col 6  = 23 wall cells
doorway gaps (8, shared across envs):  row-wall (6,1) (6,4) (6,7) (6,10)
                                       col-wall (1,6) (4,6) (7,6) (10,6)
gap cells are wall cells made PASSABLE -> the only cross-room passages
rooms: TL / TR / BL / BR (36 / 30 / 30 / 25 cells before obstacles)
obstacles: 8 random NON-wall, NON-doorway-side cells per environment,
           rejected unless the full graph stays connected AND each room
           stays internally connected under the strict graph
           -> 121 passable (full) / 113 strict per env, all 8 distinct
```

Two adjacency modes per environment: **full** (gaps open — revealed
evaluation walks may cross) and **strict** (gaps closed — training,
validation and strict walks never leave their room).

### 2.2 Observations — `obs_dim = 48 = cell 32 + object 16`

```
φ_k(c) = [ base_cell[π_k(c)] ;  O(type(c,k))  or  o_empty ]
```

* **cell part (32):** per-environment permutation `π_k` of a shared
  random cell table (sensory identity reshuffled per env, as always).
* **object part (16):** ONE shared unit-normalised `(6, 16)` **type
  table** + one shared empty vector — object *types* are universal,
  *placements* are not (redrawn per env, never inside a doorway).

### 2.3 Actions & trajectories

`A = {north, south, east, west, interact, observe}` with
`P(move)=0.75, P(observe)=0.12, P(interact)=0.13`:

* move → 4-neighbour if passable, else stay (blocked stutter);
* observe → stay, re-read (stutter);
* interact → **pickup** if an object sits here (it disappears — the
  binding is dynamic *within* a trajectory), else no-op.

Each trajectory renders **per step** (so an in-stream pickup flips the
object part to `o_empty` from the next observation on) and starts from
the env's **base** placement — the object map resets per trajectory.
24 train + 8 val trajectories × 30 steps per env; global action mix
(move 4,316 / blocked 1,308 / observe 826 / pickup 36 / noop 938).

### 2.4 Zero-shot query sets

**Doorway queries — 32 per env.** For each of the 8 gap cells *g* with
side cells *a, b*: the directed crossing edges `(a→g)`, `(g→a)`,
`(b→g)`, `(g→b)`. Prefix = `[u]` (one cell), target = *v*; scoring =
cosine argmax in the **cell subspace** over the env's passable cells
(chance `1/|valid| ≈ 0.0083`). `covered` = the context walk used that
directed edge — **impossible under strict** (gap cells are closed), so
strict coverage ≡ 0 by construction; revealed coverage > 0.

**Object queries — ~10–12 per env.** For every object still **present
at the end** of the context walk (pickups applied): sample start cells
in a **different room**, BFS a path over the FULL graph (through the
doorway gaps), require prefix length 4…40 hops. Prefix = `path[:-1]`
(observed under the walk's final placement), target = the object cell;
the answer is the object **TYPE** there — scored by cosine argmax over
the shared type vectors (chance `1/6`). `covered` = the walk visited
the target cell (present-at-end ⇒ never picked up ⇒ it was present
whenever the walk saw it). Revealed walks only; `n_paths_per_object:
2` → 10–12 queries/env → ~20 pooled over E6/E7.

Measured full-config yields: E6/E7 t=100 → 32 doorway + 10 object each,
prefixes 5…21 hops, revealed coverage 2–6/10, strict gap entries 0.

## 3. Config + runner

- `configs/exp11_complex_grid.yaml` — seeds `[42, 43, 44]`,
  `n_g=128`, `n_x=48`, engram `128/8/12`, `proj_type: linear`,
  `readout_mode: gated`, `scale_match: true`, 30 epochs/stage,
  EWC λ=5000 / replay ratio 1 weight 1.0 (Stage-13 calibrations),
  schedule `[0..5]`, ZS context lengths `[50, 100, 200]` headline 100,
  `eval_context_length: 200`, `n_paths_per_object: 2`.
- `experiments/step11_complex_grid.py` — single-benchmark runner
  reusing the Stage-13 machinery with three extensions:

  1. **Two query families per probe.** `run_queries` tags every row
     `doorway`/`object`; the R probe pools both on every seen env
     (revealed walk t=200) and stores per-family means `r_dw` / `r_obj`
     alongside pooled `R` in checkpoints and `results.json`.
     ACC/BWT run on the pooled probe (pooled chance ≈ 0.0312);
     ZS reports both headline columns.
  2. **Memory-type-aware snapshot.** `HebbianMemory.M` and
     `EngramHopfield.E` are plain attributes outside `state_dict`, so
     checkpoints carry `{"kind": "engram"|"hebbian", ...}` and restore
     accordingly (needed for `vanilla_tem`).
  3. **Gate probe (plot panel d).** After final eval, every validation
     trajectory is streamed online (`bind=True`) and each step's gate
     α is paired with whether the *next* observation's object subspace
     equals the shared empty vector → mean α on object vs empty target
     cells. NaN (excluded from the panel) for the two ungated arms.

  **Unified table:**
  `Model | Active Params | Memory Floats | Val MSE | ZS Object Top-1|cov |
  ZS Doorway Top-1|cov | Continual ACC | BWT`, followed by the explicit
  **`sw_etem` vs `random_sparse_etem` doorway-bottleneck contrast**
  block (revealed/strict/coverage + per-family R means) and a raw-Top-1
  supplementary table.
- **2×2 plot** `experiments/plots/step11_complex_grid.png`:
  (a) ZS object-location Top-1|cov, (b) doorway accuracy SW vs
  random-sparse (strict floor + revealed + |cov), (c) continual
  retention E0→E5 (pooled R), (d) gate α object vs empty (5 gated arms).
- W&B: one run, prefixed metrics `seed/…`, `model/…`, `zs/<family>/…`,
  `continual/…`, tables `table/stage11_{unified,zeroshot,doorway_contrast,gate}`,
  plot artifact.

## 4. Demo

`main(config, demo=True)` — 1 seed, schedule [0,1], tiny budgets
(4 trajs × 12 steps, 4 obstacles, t=50, 1 path/object), W&B disabled,
fresh demo directory. Runs all 7 arms, then verifies checkpoint
resumption two ways: (i) deletes one `results.json` (ckpts remain) →
must RESUME with pooled `R`, `r_dw`, `r_obj` and re-evaluated val MSE
identical; (ii) full second pass → must skip all 7 model-seeds.
**8.8 s**, all assertions green (budget parity 22,528 / 6,144 / 0,
wall impassability, doorway passability, dynamic pickups, E6/E7 layout
novelty are asserted in the data module demo, 0.2 s).

## 5. Results — 21 model-seeds (7 arms × 3 seeds)

Full run: **~1,200 s CPU** (22:58 → 23:18), W&B `lucky-haze-28`
(8xq0ro97), 4 tables + plot artifact uploaded, plot
`experiments/plots/step11_complex_grid.png`. Budget parity asserted at
run time: 22,528 (5 engram-budget arms) / 6,144 (vanilla_tem
Hebbian) / 0 (gru_ewc) ✓. Chances: object 0.1667 (1/6), doorway
0.0083 (1/121), pooled R 0.0487; ZS coverage 0.2409 (object) /
0.1615 (doorway).

### 5.1 Unified table — complex grid (6-stage continual E0→E5, ZS on novel E6/E7, headline t=100 revealed)

| Model | Active Params | Memory Floats | Val MSE | ZS Object Top-1\|cov | ZS Doorway Top-1\|cov | Continual ACC | BWT |
|---|---|---|---|---|---|---|---|
| sw_etem | 14,338 | 22,528 | 0.5713±0.0033 | 0.3889±0.4374 | 0.3444±0.1286 | 0.0961±0.0085 | +0.0018±0.0186 |
| engram_tem | 28,674 | 22,528 | 0.5945±0.0045 | 0.2778±0.1571 | **0.5333±0.1440** | **0.1066±0.0147** | +0.0022±0.0109 |
| random_sparse_etem | 14,410 | 22,528 | 0.5728±0.0040 | 0.3889±0.4374 | 0.3333±0.1361 | 0.0956±0.0140 | −0.0080±0.0096 |
| vanilla_tem | 28,674 | 6,144 | 0.5998±0.0010 | 0.1667±0.2357 | 0.0000±0.0000 | 0.0390±0.0003 | −0.0015±0.0021 |
| gru_ewc | 31,216 | 0 | 0.5940±0.0023 | 0.1667±0.2357 | 0.0556±0.0786 | 0.0402±0.0018 | −0.0062±0.0044 |
| transformer_replay | 105,968 | 22,528 | **0.0899±0.0230** | 0.1667±0.2357 | 0.0778±0.0685 | 0.0429±0.0033 | −0.0035±0.0062 |
| hopfield_transformer | 342,962 | 22,528 | 0.7209±0.0041 | **0.5556±0.3143** | 0.3556±0.0314 | 0.0798±0.0141 | −0.0326±0.0140 |
| *chance* | — | 0 | — | *0.1667* | *0.0083* | *0.0487* | *0* |

Raw Top-1 / coverage (headline): object raw — sw 0.1980, engram
0.1785, rs 0.1980, vanilla/gru/tf 0.1495, hop 0.1689 (chance 0.1667);
doorway raw — sw 0.0625, **engram 0.0938**, rs 0.0573, vanilla
0.0000, gru 0.0156, tf 0.0104, hop 0.0573; doorway **strict floor**
≤ 0.0104 for every arm (coverage ≡ 0 by construction).

### 5.2 Doorway-bottleneck contrast — `sw_etem` vs `random_sparse_etem`

| Metric | sw_etem | random_sparse_etem | Δ (sw − rs) |
|---|---|---|---|
| ZS Doorway Top-1\|cov (revealed, t=100) | 0.3444±0.1286 | 0.3333±0.1361 | +0.0111 |
| ZS Doorway Top-1 (revealed, t=100) | 0.0625±0.0383 | 0.0573±0.0295 | +0.0052 |
| ZS Doorway Top-1 (strict floor) | 0.0000 | 0.0000 | 0.0000 |
| ZS Doorway coverage (revealed) | 0.1615±0.0575 | 0.1615±0.0575 | 0.0000 |
| R-probe Doorway Top-1 (last stage) | 0.0625 | 0.0642 | −0.0017 |
| R-probe Object Top-1 (last stage) | 0.2056 | 0.1870 | +0.0185 |

(identical coverage is a built-in sanity check — coverage depends only
on the walk, which is model-independent.)

### 5.3 Gate probe (panel d) + per-family R diagnostics

Mean gate α on object vs empty target cells (online binding, val
trajectories): sw_etem 0.4840/0.4703, engram_tem 0.6254/0.5968,
random_sparse_etem 0.5009/0.4781, vanilla_tem 0.2636/0.2417,
hopfield_transformer 0.8320/0.7929 (gru_ewc / transformer_replay: NaN,
excluded). Last-stage R means (chance 0.0083 / 0.1667): doorway —
engram 0.0764, rs 0.0642, sw 0.0625, hop 0.0434, tf 0.0052, gru
0.0017, vanilla **0.0000**; object — hop 0.2069, sw/engram 0.2056,
rs 0.1870, others 0.1574.

## 6. Findings

**1. Doorway shortcuts are a *memory-architecture* capability — and the
small-world mask adds nothing over its density-matched control.**
All four engram state arms clear the held-out bottleneck at
0.33–0.53 Top-1|cov = **41–64× chance**, while the strict floor is
≈0 (≤0.0104): gap cells were never visited in training, so this is
composed zero-shot routing through an unseen passage, not
memorisation. But `sw_etem` 0.3444 vs `random_sparse_etem` 0.3333
(Δ +0.0111, seed std ±0.13) and the R-probe doorway mean is even
marginally *higher* for random (0.0642 vs 0.0625): the SW wiring buys
nothing here. The shortcut lives in the engram + gated readout. This
inverts the Stage-8 story (SW led on uniform lattices) — under real
spatial bottlenecks, topology ≠ capability.

**2. `vanilla_tem`'s transient Hebbian memory cannot answer doorway
queries at all — exactly 0.0000 in every seed and both conditions.**
Its fit is fine (Val MSE 0.5998 ≈ the TEM arms) but covered-query
doorway Top-1 is identically zero and ACC (0.0390) sits below pooled
chance (0.0487). Memory *presence* is not enough: the γ-decayed
rank-1 outer-product `M` (6,144 floats) cannot support the held-out
routing readout that the k-WTA-slot engram (22,528) carries at 40×+
chance. This is the cleanest engram-vs-Hebbian separation in the
project so far.

**3. The fit-vs-retrieve split replicates a third stage running.**
`transformer_replay` posts the best Val MSE of any arm by **6.4×**
(0.0899 vs sw_etem 0.5713) — replay solves next-observation fit on a
world with dynamic pickups — yet its doorway Top-1|cov is 0.0778
(9× chance vs sw's 41×), object at chance, ACC 0.0429 ≈ pooled
chance. EWC shows the same shape (Val 0.5940, doorway 0.0556).
Protecting/rehearsing weights buys fit; neither acquires the ability
to answer held-out relational queries from a context walk.

**4. `hopfield_transformer`: best *nominal* object score, worst
continual drift, 24× the params.**
ZS object Top-1|cov 0.5556 is nominally highest (sw 0.3889) but the
covered subset is only ~5 pooled queries (coverage 0.2409), so the
std is ±0.31 — not significant at n=3, and its *raw* object Top-1
(0.1689) is at chance like everyone else's. Meanwhile it has the
worst BWT (−0.0326) and a declining retention curve, at 342,962
active params (24× sw_etem's 14,338). Its doorway score
(0.3556±0.0314) is tight and TEM-comparable — memory+readout again
carrying the retrieval, recurrent state carrying the retention.

**5. Object-location ZS is underpowered at this coverage — the doorway
column is the reliable one.**
Coverage 0.2409 means top1_cov is computed over ~5 pooled covered
queries: one hit moves it by 0.2 (sw_etem's three seeds: 1.0, 0.0,
0.167 — hence ±0.4374). Raw object Top-1 clusters at 0.15–0.20 vs
chance 0.1667 for **all seven arms** — no arm yet reliably reads the
object type out of a navigated-to cell. Follow-up: raise coverage
(headline t=200 and/or more paths per object) before drawing
object-binding conclusions; the 64-pooled-query doorway column is the
statistically solid ZS result of this stage.

**6. The confidence gate does its job: α is higher on object-bearing
targets than on empty cells in all five gated arms** —
Δ(α_obj − α_empty) = +0.014 sw, +0.029 engram, +0.023 rs, +0.022
vanilla, +0.039 hopfield. Absolute levels track memory type
(hopfield 0.832 > engram 0.625 > sw/rs ≈ 0.49 > vanilla 0.26), and
vanilla_tem's gate stays shut below τ — consistent with the
Hebbian-confidence gap already flagged in Stage 13.

**7. Continual retention: engram state arms hold ~2× pooled chance
across E0→E5; baselines sit at chance; BWT ≈ 0 for everyone**
(|BWT| ≤ 0.033). ACC: engram_tem 0.1066 > sw_etem 0.0961 ≈
random_sparse 0.0956 > hopfield 0.0798 ≫ transformer_replay 0.0429 /
gru_ewc 0.0402 / vanilla_tem 0.0390 (chance 0.0487). `engram_tem`
nominally tops `sw_etem` on this benchmark (doorway 0.5333 vs 0.3444,
ACC 0.1066 vs 0.0961) — at n=3 suggestive rather than conclusive,
but unlike Stages 8/10 the dense engram is not behind the small-world
one.

**Take-away:** a world with walls and doorways separates **memory
architectures** (engram ≫ Hebbian ≫ none: 41–64× vs 0× vs ~9× chance
on doorway shortcuts) far more than **topologies** (SW ≈ ER-random,
Δ +0.011); the zero-shot bottleneck capability composes through never-
seen gap cells, the fit-vs-retrieve split holds for a third time, and
the object-type readout needs more statistical power before it can
carry a claim.
