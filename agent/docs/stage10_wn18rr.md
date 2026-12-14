# Stage 10 — Real WN18RR Knowledge Graph (K=5 Continual Tasks, Kaggle)

# Stage 10 — Real WN18RR Knowledge Graph (K=5 Continual Tasks, Kaggle)

Status: ✅ COMPLETE — full benchmark (8 arms × 5 seeds = 40
model-seeds) run and documented; Kaggle package verified.

## 1. Motivation — from synthetic to a real knowledge graph

Stages 1–9 validated SW-ETEM on synthetic 2D grids (metric structure)
and synthetic family trees (hub-and-cluster relational structure). Both
generators share one luxury: full control over geometry and relation
algebra. Stage 10 removes it and moves to **WN18RR**, a real
multi-relational knowledge graph benchmark (WordNet nouns + 11 lexical
relations) with 40,559 entities, 11 relations and 86,835 train triples
(7 self-loop triples dropped → 86,828).

Three things change at once:

1. **Scale of the entity space** — 1,000-entity tasks scored over raw
   observations (chance Top-1 ≈ 0.0012) instead of 36–100.
2. **Multi-relational structure** — every triple expands to two directed
   edges (11 relations × {forward, inverse} = **22 directed relations**)
   plus a `jump_reset` teleport operator, so walks are ergodic on a
   heterogeneous graph instead of a uniform lattice.
3. **Continual protocol** — the graph is partitioned into **K = 5
   disjoint connected subgraphs**, trained sequentially E0 → E4 with no
   replay, so forgetting is measured across *disjoint entity sets*
   (each task's observations are unseen until its stage).

Packaging target: a Kaggle T4/P100 kernel (16 GB VRAM) with 9-hour
session limits, 5 seeds, fully YAML-configured, with checkpoint
resumption.

## 2. Data — `src/data/wn18rr_continual.py`

The module runs the **exact same pipeline** for the real graph and for
the mock fallback used by demos (`use_mock_graph: true`), so a <30 s
smoke test exercises the production code path.

### 2.1 Loading + offline cache

- Tries `KGraph/WN18RR` first (the spec'd id — currently unavailable on
  the Hub), then mirror fallbacks `VLyb/WN18RR` (clean
  `head/relation/tail` schema) and `d1egoprog/WN18RR` (TSV-in-a-column).
- First successful load writes `data/wn18rr_cache.npz` (15 MB, 86,835
  triples); every later run — including offline Kaggle sessions — reads
  the cache and never touches the network. The packaged Kaggle zip
  bundles the cache when present.
- Self-loops (`h == t`, 7 triples) are dropped; entity/relation id maps
  are built from sorted unique strings → deterministic across processes.

### 2.2 BFS frontier partition → K=5 disjoint connected tasks

- Undirected adjacency over all 40,559 entities.
- For each of the 5 tasks in order: seed = the unclaimed node with the
  most unclaimed neighbours (deterministic, sorted tie-break), then
  claim through unclaimed neighbours (BFS frontier) until
  `entities_per_task = 1000` are claimed.
- Each claimed entity has its BFS parent inside the same task → the
  induced subgraph is **connected**; tasks are **disjoint** by
  construction (asserted in the demo via global entity ids).
- The task's directed edges = every triple with both endpoints claimed,
  expanded to (h -r-> t) and (t -r⁻¹-> h).
- Measured on WN18RR: directed **train** edges per task (after holdout)
  `[3134, 2178, 2482, 2228, 2632]`, held-out directed edges
  `[548, 366, 196, 392, 464]`.

### 2.3 15% holdout with an alternate-path guarantee (Tarjan bridges)

- Holdout unit = an **undirected pair** (both directed forms of a triple
  are removed together, so a held-out link can never be read off in the
  reverse direction either).
- Pairs are visited in a seeded shuffled order; a pair is removed **only
  while it is not a bridge** of the current training graph (iterative
  Tarjan, recomputed after every successful removal). Removing only
  current non-bridges keeps the task's training graph connected, so
  **every held-out directed edge (u, v) retains an alternate train path
  u → … → v** — the reachability the spec requires, and what makes each
  query answerable.
- Because WN18RR is hierarchical (many tree-like regions), the bridge
  constraint binds before 15% in some tasks: measured overall
  **13.45% held out** (548/366/196/392/464 directed edges per task).
- Both endpoints keep ≥1 incident train edge (the alternate path enters
  the target), so the target's observation can be bound by walks.

### 2.4 Observations, walks, trajectories

- **Observations:** one global seeded i.i.d. N(0,1) pool
  (`seed + 7`), `obs_dim = 64` per entity — vectors are distinct and
  independent of task order (an entity would get the same vector if it
  appeared in another task, but tasks are disjoint so this only
  guarantees cross-run determinism).
- **Walks:** seeded jump_reset random walks on the task's *training*
  graph: with probability `p_jump = 0.15` teleport uniformly to any task
  entity (`jump_reset`, the walk's 23rd operator — never an edge),
  otherwise follow a uniformly chosen out-edge over the 22 directed
  relations. Walks stay inside the task subgraph.
- **Trajectories** (train/val) are generated in a **second pass** with
  independent RNG streams (`seed + 100003·k + i`, `+5000` for val), so
  structure/queries/observations are identical regardless of the
  trajectory budget — a demo run and a full run see the same data
  (Stage-9 lesson applied).

### 2.5 Queries — guided-path zero-shot link prediction

For every held-out directed edge (u, v):

1. Take the **shortest train path** u → w₁ → … → p → v (BFS over sorted
   out-edges → deterministic; the held-out edge itself is never walked).
2. State the query as its prefix `[u, w₁, …, p]` with target set =
   {held-out successors of u whose path shares this prefix}.
3. **Merge identical prefixes** into one set-valued query — the model
   emits ONE next-observation per input sequence, so no two queries ever
   have the same input with different targets (Stage-9 well-posedness
   rule).
4. Drop paths longer than `max_prefix_len = 8` (36 of 1,663 on WN18RR).

Scoring = cosine argmin of the readout over the task's 1,000 entity
observations; hit if the argmin is in the target set; **chance =
mean(|targets|) / n_entities ≈ 0.0012**. `covered` = the final hop
(p, t) was traversed in the context walk (Stage-8/9 semantics — the
target is only *supportable* from memory if its transition was
observed).

Measured: **1,627 queries** over the 5 tasks, mean prefix 3.52, mean
targets/query 1.19, 36 dropped as too long.

Invariants asserted by the module demo: 22 directed relations +
jump_reset, 5 disjoint connected tasks, held-out pairs absent from the
train graph, every prefix hop walkable, every final hop a train edge,
prefixes collision-free, observations distinct, walks in range, and
holdout within [10%, 16%] of target.

## 3. Protocol

### 3.1 Benchmark — 8 arms × 5 seeds = 40 model-seeds

Recipe = Stage-8/9 winners scaled to `n_g = 256`: topology k = 32
(**ρ = 0.125**), β = 0.1, engram 256 slots / k-WTA 16 / top_k 16
(same 1/16 and 1/16 ratios as Stage 8's 128/8/12), gated readout +
`scale_match`, `proj_type: linear`, seeds `[42, 43, 44, 45, 46]`.

| Axis | Definition |
|---|---|
| Continual | E0 → E4 sequential, no replay. After stage k, probe **every** task j with a frozen-weight walk (t = 200) + its link queries → R[k][j]. ACC = mean_j R[4][j]; BWT = 1/(K−1) Σ_{j<K} (R[4,j] − R[j,j]), K = 5. Probes snapshot/restore the bound memory (Stage-7.5 rule). |
| Zero-shot links | Held-out edges (never trained, never walked) after the **final** stage, context walk t_ctx ∈ {100, 200, 400}, pooled over all 5 tasks; headline **t = 200**. |
| Validation | Next-observation MSE/cos on held-out validation walks of all 5 tasks, memory reset and re-bound ONLINE while scoring, final model (Stage-8 protocol). |
| Diagnostic | Model-chained channel (model picks its own intermediate nodes) + pure-memory / pure-projection channels, as in Stage 9. |

Arms: `vanilla_tem, random_sparse_tem, sw_tem, engram_tem, sw_etem,
random_sparse_etem, gru, transformer` — the 7 required + the ER+engram
deconfounding control so `sw_etem` vs `random_sparse_etem` isolates the
small-world **pattern** at fixed memory.

### 3.2 Checkpointing (Kaggle 9-hour sessions)

`results/stage10_wn18rr/<variant>_seed<seed>/`:

- `ckpt_stage1.pt … ckpt_stage5.pt` — written after **every** stage
  (model + optimizer + R-so-far + stage losses);
- `results.json` — written on completion (marks the model-seed done).

On re-run: completed (variant, seed) pairs are skipped entirely; an
interrupted model-seed reloads the highest checkpoint (optimizer
state included) and continues at stage k+1. Verified three ways in the
demo: (i) full re-run executes 0 model-seeds, (ii) deleting one
`results.json` re-evaluates from `ckpt_stage5` with R identical to the
original run, (iii) deleting `results.json` **and** `ckpt_stage5`
re-trains stage 5 from `ckpt_stage4` with the saved optimizer.

### 3.3 Kaggle packaging — `scripts/package_kaggle.py`

Bundles `src/`, `configs/exp10_wn18rr.yaml`, `configs/wandb.yaml`,
`experiments/step10_wn18rr_kaggle.py`, `kaggle_runner.py`, the WN18RR
cache (if present) and a generated README into
`dist/sw_etem_kaggle.zip` (1.1 MB — the npz compresses ~14× under
deflate). On Kaggle the runner detects `/kaggle/working` and forces
W&B **offline** (sync later with `wandb sync`). Verified by extracting
the zip to a temp dir and running the demo from the bundle (40 s, all
checks green).

## 4. Results

Full benchmark: 40 model-seeds (8 arms × 5 seeds), 3,722 s total
(716 s + 3,006 s on CPU), W&B `fallen-cosmos-26` (dtpym0ts) synced.
Chance Top-1 = 0.0012, coverage is model-independent by construction
(walks are seed-fixed): 0.023 / 0.062 / 0.114 at t = 100 / 200 / 400.

### Table 1 — unified (ZS t=200 pooled over 5 tasks, R probes t=200; 5 seeds, mean ± std)

| Model | Active Params | ρ | Val MSE | Val Cos | ZS Link Top-1\|cov | Continual ACC | BWT |
|---|---|---|---|---|---|---|---|
| vanilla_tem | 98,306 | 1.000 | 1.0250±0.0016 | 0.1458±0.0008 | 0.0323±0.0033\|0.062 | 0.0275±0.0036 | −0.0306±0.0062 |
| random_sparse_tem | 41,018 | 0.126 | 1.0166±0.0013 | 0.1149±0.0017 | 0.0313±0.0044\|0.062 | 0.0260±0.0038 | −0.0311±0.0063 |
| sw_tem | 40,962 | 0.125 | 1.0156±0.0010 | 0.1167±0.0009 | 0.0309±0.0022\|0.062 | 0.0262±0.0025 | −0.0303±0.0070 |
| engram_tem | 98,306 | 1.000 | 1.0219±0.0027 | 0.1610±0.0029 | 0.0572±0.0077\|0.062 | 0.0502±0.0081 | −0.0109±0.0046 |
| **sw_etem** | **40,962** | **0.125** | **1.0032±0.0014** | 0.1438±0.0022 | **0.0597±0.0071**\|0.062 | **0.0523±0.0062** | −0.0089±0.0036 |
| random_sparse_etem | 41,018 | 0.126 | 1.0033±0.0033 | 0.1427±0.0041 | 0.0573±0.0121\|0.062 | 0.0505±0.0103 | **−0.0061±0.0036** |
| gru | 33,280 | 1.000 | 1.2363±0.0121 | 0.0332±0.0058 | 0.0337±0.0044\|0.062 | 0.0284±0.0043 | −0.0710±0.0200 |
| transformer | 108,032 | 1.000 | 1.2120±0.0147 | 0.0609±0.0068 | 0.0391±0.0112\|0.062 | 0.0339±0.0108 | −0.0509±0.0268 |
| *chance* | — | — | — | — | *0.0012* | *0.0012* | *0.000* |

### Table 2 — 2×2 (mask pattern × memory), Δ = sw − rs

| metric | rs_tem | sw_tem | Δ | rs_etem | sw_etem | Δ |
|---|---|---|---|---|---|---|
| active params | 41,018 | 40,962 | −56 | 41,018 | 40,962 | −56 |
| ρ | 0.1259 | 0.1250 | −0.0009 | 0.1259 | 0.1250 | −0.0009 |
| Val MSE | 1.0166±0.0013 | 1.0156±0.0010 | −0.0010 | 1.0033±0.0033 | 1.0032±0.0014 | −0.0001 |
| Val Cos | 0.1149±0.0017 | 0.1167±0.0009 | +0.0018 | 0.1427±0.0041 | 0.1438±0.0022 | +0.0011 |
| ZS Top-1 t200 | 0.0313±0.0044 | 0.0309±0.0022 | −0.0005 | 0.0573±0.0121 | 0.0597±0.0071 | +0.0025 |
| coverage | 0.0624±0.0176 | 0.0624±0.0176 | +0.0000 | 0.0624±0.0176 | 0.0624±0.0176 | +0.0000 |
| Continual ACC | 0.0260±0.0038 | 0.0262±0.0025 | +0.0002 | 0.0505±0.0103 | 0.0523±0.0062 | +0.0017 |
| BWT | −0.0311±0.0063 | −0.0303±0.0070 | +0.0008 | −0.0061±0.0036 | −0.0089±0.0036 | −0.0027 |

### Findings

1. **The recipe transfers to a real knowledge graph.** Every arm beats
   chance (26–50×) on guided-path held-out-link queries over 1,000
   entities, and engram TEM leads: **sw_etem ZS 0.0597±0.0071 (50×
   chance) and ACC 0.0523±0.0062 (43× chance)** with **58.3% fewer
   active params** than dense engram_tem (40,962 vs 98,306, ρ = 0.125),
   better Val MSE (1.0032 vs 1.0219), ZS +0.0025 and ACC +0.0021 (both
   inside seed σ) — sparsity stays free on heterogeneous multi-relational
   structure.
2. **Supportability replicates: Top-1|cov = 0.41–0.44 for engram arms**
   (≈350× chance) — when the final hop (p, t) was actually observed in
   the context walk, engram memory retrieves the held-out target ~44% of
   the time (sw_etem 0.444, rs_etem 0.442, engram_tem 0.412) vs
   0.049–0.062 for Hebbian arms and 0.011–0.049 for baselines.
   Uncovered queries still score 0.028–0.041 (25–34× chance): the
   target's observation can be bound elsewhere in the walk even when the
   specific (p, t) transition was not.
3. **WS pattern ≈ ER for the third stage running:** ΔZS +0.0025,
   ΔACC +0.0017, ΔVal MSE −0.0001 (σ = 0.007–0.012), Hebbian side
   ΔZS −0.0005. At fixed ρ the mask *pattern* never buys anything on
   grids (Stage 8), hub-and-cluster trees (Stage 9) or a real KB
   (Stage 10); *being* sparse is what matters.
4. **The fit-vs-retrieve split inverts — it was never
   architecture-intrinsic.** On WN18RR's i.i.d. 64-dim observations the
   sequence baselines fit *worst*: GRU Val MSE 1.236 / Cos 0.033,
   transformer 1.212 / 0.061 vs TEM 1.003–1.025 / 0.115–0.161 — the
   opposite of Stage 9 (transformer Val Cos 0.928, 10× better than
   TEM). Training loss exposes why: baselines drive train loss to
   0.66–0.68 while TEM sits at 0.80 — with only 16 training trajectories
   per task, GRU/transformer memorize the walks (train→val gap ≈ 0.55)
   while TEM's recurrent + gated-memory inductive bias generalizes
   (gap ≈ 0.20). The Stage-9 split was a property of smooth relational
   structure, not of the architectures.
5. **Engram still drives retention:** BWT engram −0.006…−0.011 vs
   Hebbian −0.030 vs transformer −0.051 vs GRU −0.071; engram arms own
   the top of both ZS and ACC, and the gate opens widest for them
   (α ≈ 0.34, conf 0.27–0.34 vs Hebbian α ≈ 0.22–0.23, conf 0.17–0.18).
   The blend beats both endpoints (sw_etem 0.0597 vs pure-mem 0.0375 vs
   pure-proj 0.0414).
6. **Context scaling separates the memory types:** engram arms climb
   with t_ctx (sw_etem 0.0398 → 0.0597 → 0.0626 for t = 100/200/400,
   tracking coverage 0.023 → 0.062 → 0.114) while Hebbian arms and
   baselines are flat (0.031–0.041). Longer walks only help a model that
   can store and retrieve what it walks.
7. **Model-chained composition clears chance for the first time**
   (Stage 9: at chance): 0.014–0.023 = 12–19× chance at t=200, though
   still 2–3× below guided-prefix — and vanilla_tem is the best chainer
   (0.0225). With chance at 0.0012 the bar is low, so this is a weak
   signal, but the Stage-9 "chaining collapses everywhere" conclusion
   does not automatically extend to larger entity spaces.
8. **Protocol sanity:** coverage is bit-identical across all arms at
   every t (walks carry no model component); holdout landed at 13.5%
   (the bridge constraint binds before the 15% target on hierarchical
   WN18RR); 36 of 1,663 queries dropped for prefix length > 8.

Plot: `experiments/plots/step10_wn18rr.png` (a: ZS Top-1 bars,
b: context scaling, c: retention E0→E4, d: 4-arm 2×2).

## 5. Reproduce

```bash
# data module smoke test (mock graph, all invariants, <5 s)
uv run python -m src.data.wn18rr_continual

# experiment demo: mock graph, all 8 arms, 1 seed, checkpoint-resume
# verification, plot — <60 s, W&B disabled
uv run python -c "
import sys; sys.path.insert(0, '.')
from experiments.step10_wn18rr_kaggle import main
main('configs/exp10_wn18rr.yaml', demo=True)"

# full benchmark (8 arms × 5 seeds, W&B online); re-run to resume
uv run python experiments/step10_wn18rr_kaggle.py

# Kaggle bundle
uv run python scripts/package_kaggle.py   # -> dist/sw_etem_kaggle.zip
```

Outputs: `experiments/plots/step10_wn18rr.png` (2×2), `results/stage10_wn18rr/summary.json`, unified table + 2×2 table on stdout, W&B
tables/artifacts.
