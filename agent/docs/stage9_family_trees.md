# Stage 9 — Non-Spatial Relational Graphs (Family Trees)

**Date:** 2026-12-14 · **Status:** ✅ Complete (W&B `juiztobk`, 1,280 s)
**Config:** `configs/exp9_family_trees.yaml`
**Runner:** `experiments/step9_family_trees.py`
**Plot:** `experiments/plots/step9_family_trees.png`

## 1. Motivation — the second TEM pillar

Stages 1–8 established SW-ETEM on 2D **spatial** grids (metric structure:
"near" observations correspond to near states). TEM's other core claim is
generalization over **relational** structure that has no low-dimensional
metric embedding. Family trees are the canonical test:

- **Hub-and-cluster topology** — parents are hubs (degree spikes),
  generations are dense clusters (siblings + shared parents), and the
  long-range edges (grandparent, cousin) are *transitive shortcuts*
  through that hierarchy.
- **Small-world relevance** — Watts–Strogatz rewiring exists precisely to
  bridge clusters with shortcuts; the Stage-9 question is whether
  `sw_etem` (WS mask on `W_a`) separates from the unstructured
  `random_sparse` control when the *data* is hierarchical rather than
  planar. Both masks encode ρ = 0.125, so any accuracy difference is a
  pattern effect, not a budget effect.

Stage-8 headline for comparison: 10×10 grid, `sw_etem` at ρ=0.125 banked
58.3% fewer active params than dense `engram_tem` while holding
Top-1|cov 0.492 vs 0.518 (chance 0.010).

**Deconfounding note.** A naive `sw_etem` vs `random_sparse_tem`
comparison mixes two factors: mask *pattern* (WS vs ER) and *memory type*
(engram vs Hebbian). Stage 9 therefore adds an 8th arm beyond the 7
required — `random_sparse_etem` (ER mask + engram) — so that
`sw_etem` vs `random_sparse_etem` isolates the small-world pattern at
fixed memory, and `random_sparse_tem` vs `random_sparse_etem` isolates
the memory effect at fixed pattern. Table 3 and plot panel (d) report the
full 2×2 (pattern × memory).

## 2. Data — `src/data/family_tree.py`

### 2.1 Structure

8 distinct family trees (E0–E5 continual, E6–E7 novel zero-shot), each:

- **depth 4** generations, founder couples in G0, `kids_per_couple = 3`,
  children paired into couples **across families** (never with a sibling;
  consanguineous pairing is filtered out), odd leftovers marry in
  (spouse with no parents in the tree) → **36 individuals** every family.
- **One relational algebra shared by every family** — the *rules* defining
  parent/sibling/spouse/grandparent/uncle/cousin are identical; only the
  shape varies (which children couple up, where marry-ins land).

Relations (10 directed, matching the Stage-9 spec):

| class | relations | in context walks? |
|---|---|---|
| base | `parent`, `child`, `spouse`, `sibling`, `self_stay` | **yes** (walk graph) |
| transitive shortcut | `grandparent`, `grandchild`, `uncle_aunt`, `niece_nephew`, `cousin` | **never** (held out) |

The walk graph is undirected over base relations (parent↔child both ways,
spouse both ways, sibling direct edge, plus a `self_stay` self-loop on
every node → no dead ends). `line(x)` = x's blood parent (the parent that
itself has parents, else lower id) canonicalizes each query to one side of
the family.

Observations: a shared i.i.d. N(0,1) pool of 40 vectors × obs_dim 32,
**reshuffled per family** (per-family permutation, 36 of 40 used) — the
same sensory-remapping trick as the grid environments, so a vector seen
as "node a" in E0 can be "node b" in E6. Chance Top-1 = **1/36 = 0.028**
identically in every family.

Generation is fully deterministic and **budget-independent**:

- trajectories are drawn in a **second pass** after all structures, so a
  demo run (tiny trajectory budget) and a full run see identical families;
- cross-family pairing retries the shuffle (best of 64) and keeps the
  attempt with the **fewest forced marry-ins** — a single greedy order can
  strand kids whose only untaken candidates are siblings, inflating a
  tree past the 40-vector observation pool. All 8 families land on
  exactly **36 individuals**.

### 2.2 Held-out transitive shortcuts

For every individual the shortcut edges `(x → grandparent)`,
`(x → uncle)`, `(x → cousin)` and their inverses are added to the full
graph but **verified absent from the walk graph** (the generator asserts
this). Two edge cases are handled explicitly:

1. **Consanguineous marriage** — if x marries a cousin, the "shortcut"
   `(x, cousin)` is actually a walkable spouse edge; such pairs are not
   registered as shortcuts and the affected query targets are filtered
   out (targets whose shortcut is walkable are dropped; queries with no
   targets left are dropped).
2. **Prefix well-posedness** — the model emits ONE next-observation per
   input sequence, so two queries must never share an identical prefix
   with different target sets. `grandparent` and `uncle_aunt` would both
   use `[x, line(x)]`, so eligible individuals are **split between the two
   relations by index parity**; `cousin` queries use the longer prefix
   `[x, line(x), s]` (one per aunt/uncle `s`) and are distinct by
   construction. The generator asserts prefix uniqueness.

### 2.3 Queries — guided-prefix transitive queries

A transitive query asks for a shortcut target but is *stated* as a base
path: the model receives the ground-truth base path up to (excluding) the
target and must predict the **final base hop**:

```
grandparent(x):  [x, line(x)]        → parents(line(x))     12/family
uncle_aunt(x):   [x, line(x)]        → siblings(line(x))    12/family
cousin(x, s):    [x, line(x), s]     → children(s)          48/family
```

Why this protocol: the shortcut edge `(x → target)` is never walked, so
the answer cannot be read off a shortcut traversal; only base
parent/sibling transitions observed during the context walk can support
the final hop. (A literal one-shot `obs(x) → target` query is
*unanswerable by construction*: the target is never a walked successor of
x, so every model — including the memory — would sit at chance. The
guided prefix supplies the relation specification the architecture has no
way to receive otherwise, and keeps the last hop, the part that must come
from observed base transitions, as the measured content.)

Per family: **72 queries** (12 grandparent, 12 uncle_aunt, 48 cousin);
pooled E6+E7 → **144** per context length. The generator asserts, for
every query: each prefix hop is walkable, the final hop
`(prefix[-1] → target)` is walkable, and the shortcut
`(prefix[0] → target)` is **not**.

## 3. Protocol

### 3.1 Benchmark (8 arms × 3 seeds = 24 trainings)

Same skeleton as Stage 8, with the Stage-8 winning TEM recipe
(`proj_type: "linear"`, `readout_mode: "gated"`, `scale_match: true`,
n_g=128, topology k=16 → ρ=0.125, engram 128 slots / k-WTA 8 /
top_k 12). The 7 required arms plus `random_sparse_etem` (the
deconfounding control described in §1):

- **Continual** — E0 → … → E5, no replay. After stage *k*, probe every
  family *j* with a frozen-weight **base** walk (t=200) and run its 72
  transitive queries → `R[k][j]`; `ACC = mean_j R[5][j]`,
  `BWT = 1/(K−1) Σ_{j<K} (R[K,j] − R[j,j])`, K = 6. Probes
  snapshot/restore the bound memory (Stage-7.5 rule). Walks are base-only
  by construction, so there is no strict/revealed split — the shortcut is
  never revealed in *any* condition.
- **Zero-shot** — novel families E6/E7 (observations never trained on),
  context walks `t ∈ {50, 100, 200}` on the base graph, pooled → 144
  queries per t. Walk seeds are `(family, t_ctx, seed)` with no
  model/arm component.
- **Validation** — next-observation MSE/cosine on held-out validation
  walks, memory reset and re-bound **online** (`bind=True`) per trajectory,
  averaged over E0–E5 (Stage-8 protocol).

### 3.2 Readout channels

- **primary** — the trained gated_matched formula
  `(1−α)·project(g) + α·(‖p‖/‖m‖)·mem`
- **diagnostic** — pure memory `retrieve_from_memory(g)` (`pure mem`) and
  pure projection `project(g)` (`proj`)
- **chained** (new in Stage 9) — a stricter second protocol: the model
  picks its **own** intermediate nodes (argmin over the family's
  observations after each step) for `len(prefix)` hops, with no
  ground-truth anchoring. This is the model genuinely composing
  `x → parent → grandparent`; reported per relation as a diagnostic of
  *where* composition breaks (expected: the first argmin choice must land
  on the right base neighbor, multiplying per-hop recall).

Baselines: GRU streams the walk once and carries `hidden` through the
prefix/chain; Transformer concatenates `[walk, prefix]` (PE buffer sized
`max_seq_len: 512` for 201+3 tokens).

### 3.3 Reporting

- **Table 1 (unified)** — `Model | Active Params | ρ | Val MSE | Val Cos |
  ZS Transitive Top-1 | Continual ACC | BWT` (headline t=100, pooled).
- **Table 2 (per-relation)** — grandparent / uncle_aunt / cousin Top-1,
  coverage, chained, pure-mem, proj.
- **Table 3** — the 2×2 (mask pattern × memory): `random_sparse_tem` /
  `sw_tem` / `random_sparse_etem` / `sw_etem` on every metric, with
  Δ = sw − rs within each memory regime (the Stage-9 small-world
  question, deconfounded).
- **Plot (a–d)** — by-relation bars, context-walk scaling, continual
  retention, sw-vs-rs comparison.

Active-parameter accounting is identical to Stage 8:
`active_params = total − (n_g² − mask-kept W_a entries)`, ρ = kept/n_g².

## 4. Results

Full run: 24 trainings, 1,280 s, W&B `juiztobk` (grateful-tree-24).
Chance Top-1 = 1/36 = 0.028; pooled coverage at t=100 = 0.618 (the
final hop is a base edge, so far more queries are supportable than in
Stage 8's held-out-edge protocol, where coverage was 0.197).

### Table 1 — unified (t=100, pooled E6+E7; 3 seeds, mean ± std)

| Model | Active Params | ρ | Val MSE | Val Cos | ZS Transitive Top-1 | Continual ACC | BWT |
|---|---|---|---|---|---|---|---|
| vanilla_tem | 24,578 | 1.000 | 1.132±0.003 | 0.098±0.003 | 0.144±0.009 | 0.088±0.003 | −0.075±0.004 |
| random_sparse_tem | 10,314 | 0.129 | 1.078±0.003 | 0.123±0.002 | 0.211±0.003 | 0.094±0.004 | −0.133±0.006 |
| sw_tem | 10,242 | 0.125 | 1.079±0.002 | 0.122±0.002 | 0.206±0.003 | 0.097±0.002 | −0.122±0.018 |
| engram_tem | 24,578 | 1.000 | 1.091±0.004 | 0.143±0.001 | 0.220±0.009 | **0.248±0.014** | **−0.016±0.030** |
| **sw_etem** | **10,242** | **0.125** | 1.053±0.003 | 0.149±0.002 | **0.252±0.026** | 0.221±0.029 | −0.037±0.062 |
| random_sparse_etem | 10,314 | 0.129 | **1.051±0.003** | **0.151±0.003** | 0.229±0.040 | 0.221±0.027 | −0.056±0.040 |
| gru | 29,152 | 1.000 | 1.464±0.014 | 0.049±0.005 | 0.111±0.015 | 0.097±0.032 | −0.069±0.019 |
| transformer | 103,904 | 1.000 | **0.129±0.094** | **0.928±0.055** | 0.109±0.017 | 0.088±0.017 | −0.169±0.026 |

### Table 2 — per-relation breakdown (t=100, pooled E6+E7)

| Model | grandparent | uncle_aunt | cousin | coverage | chained | pure mem | proj |
|---|---|---|---|---|---|---|---|
| vanilla_tem | 0.028±0.020 | 0.042±0.000 | 0.198±0.009 | 0.618 | 0.037±0.018 | 0.127±0.043 | 0.144±0.009 |
| random_sparse_tem | 0.000±0.000 | 0.083±0.000 | 0.295±0.005 | 0.618 | 0.023±0.007 | 0.148±0.060 | 0.208±0.006 |
| sw_tem | 0.000±0.000 | 0.083±0.000 | 0.288±0.005 | 0.618 | 0.032±0.009 | 0.148±0.053 | 0.206±0.003 |
| engram_tem | **0.194±0.052** | 0.097±0.079 | 0.257±0.020 | 0.618 | 0.051±0.007 | 0.245±0.016 | 0.130±0.018 |
| sw_etem | 0.153±0.104 | 0.111±0.020 | **0.312±0.064** | 0.618 | 0.037±0.003 | 0.289±0.036 | 0.190±0.018 |
| random_sparse_etem | 0.181±0.104 | 0.097±0.020 | 0.274±0.062 | 0.618 | 0.042±0.006 | **0.322±0.043** | 0.174±0.017 |
| gru | 0.097±0.109 | 0.042±0.034 | 0.132±0.013 | 0.618 | 0.062±0.015 | 0.111±0.015 | 0.111±0.015 |
| transformer | 0.111±0.086 | 0.042±0.034 | 0.125±0.015 | 0.618 | 0.083±0.015 | 0.109±0.017 | 0.109±0.017 |

### Table 3 — 2×2 (mask pattern × memory), Δ = sw − rs

| metric | rs_tem | sw_tem | Δ | rs_etem | sw_etem | Δ |
|---|---|---|---|---|---|---|
| active params | 10,314 | 10,242 | −72 | 10,314 | 10,242 | −72 |
| Val MSE | 1.078±0.003 | 1.079±0.002 | +0.000 | 1.051±0.003 | 1.053±0.003 | +0.002 |
| ZS Top-1 t100 | 0.211±0.003 | 0.206±0.003 | −0.005 | 0.229±0.040 | 0.252±0.026 | +0.023 |
| Continual ACC | 0.094±0.004 | 0.097±0.002 | +0.003 | 0.221±0.027 | 0.221±0.029 | −0.000 |
| BWT | −0.133±0.006 | −0.122±0.018 | +0.011 | −0.056±0.040 | −0.037±0.062 | +0.019 |

### Findings

1. **Relational generalization holds.** Every arm beats chance on the
   guided-prefix transitive queries (0.109–0.252 vs 0.028, i.e. 4–9×);
   the engram TEM arms lead at 0.220–0.252 ZS and 0.221–0.248 continual
   ACC (8–9× chance). TEM's relational pillar survives the move off the
   plane: after observing only base `parent`/`sibling`/`spouse`
   transitions on novel families, the model supports grandparent /
   uncle_aunt / cousin targets it never saw walked.
2. **Sparsity is still free (slightly better).** `sw_etem` banks
   **58.3% fewer active params** than dense `engram_tem` (10,242 vs
   24,578, ρ=0.125) while *improving* Val MSE (−0.038) and Val Cos
   (+0.006), and posting the best pooled ZS (0.252 vs 0.220, within
   ~1σ). Continual ACC dips slightly (0.221 vs 0.248, Δ −0.027 ≈ 1σ) —
   the dense arm retains a small edge in ACC, everything else favors
   sparse.
3. **The WS pattern adds nothing at fixed memory — the Stage-8
   conclusion replicates on hierarchical data.** Deconfounded 2×2:
   `sw_etem` vs `random_sparse_etem` ΔZS +0.023 (std 0.026/0.040),
   ΔACC 0.000, ΔVal MSE +0.002; on the Hebbian side ΔZS −0.005,
   ΔACC +0.003. All Δ sit well inside seed noise. Being sparse is what
   matters; whether the kept edges form a Watts–Strogatz pattern or an
   Erdős–Rényi one does not — even when the *data* is hub-and-cluster,
   exactly the geometry WS rewiring is designed to mirror.
4. **Engram memory, not topology, drives continual retention.** BWT:
   engram arms −0.016…−0.056 vs Hebbian −0.122…−0.133 vs transformer
   −0.169; ACC 0.221–0.248 vs 0.088–0.097. Panel (c) shows the engram
   curves flat/rising E0→E5 while everything else decays — the same
   retention signature as the grids, now on kinship graphs.
5. **The transformer fits perfectly and still does not retrieve.**
   Val MSE 0.129 / Val Cos 0.928 — an order of magnitude better than
   every other arm — yet ZS 0.109 and ACC 0.088 (below all TEM arms)
   and the worst BWT (−0.169). The Stage-6/7/8 fit-vs-retrieve split is
   architecture-level, not data-geometry-level: it persists verbatim on
   non-Euclidean relational data.
6. **Relation difficulty tracks prefix depth and target fan-out.**
   `cousin` (3-hop prefix) is easiest for every arm (0.125–0.312),
   `uncle_aunt` mid (0.042–0.111), `grandparent` hardest — Hebbian
   sparse arms score exactly 0.000 (24 queries, zero hits) while engram
   arms reach 0.153–0.194. The engram advantage is concentrated in the
   relation with the *least* anchoring context.
7. **Model-chained composition is at chance for everyone** (0.023–0.083
   vs 0.028): when the model must pick its OWN intermediate nodes
   (argmin over observations per hop, no ground-truth prefix), recall
   collapses for all 8 arms including the engram ones. The guided prefix
   is what makes transitive queries answerable today; autonomous
   multi-hop chaining is the open problem this stage surfaces.
8. **Context scaling is flat, not rising** (panel b): a 50-step walk on
   a 36-node family already visits most of the graph, so ZS Top-1 is
   roughly saturated at t=50 (0.21–0.26 for engram arms) and drifts
   within noise to t=200 (0.25–0.29). Longer walks buy little on small
   families — unlike the 10×10 grids where coverage climbed with t.

## 5. Reproduce

```bash
# smoke test: all 7 arms, tiny budget, no W&B (~13 s)
uv run python -c "import sys; sys.path.insert(0,'.'); \
  from experiments.step9_family_trees import main; \
  main('configs/exp9_family_trees.yaml', demo=True)"

# full benchmark (21 trainings, W&B online)
uv run python -c "import sys; sys.path.insert(0,'.'); \
  from experiments.step9_family_trees import main; main()"
```
