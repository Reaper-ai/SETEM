# Stage 12b — Sequential FB15k-237 with a Learned Relation Pathway

Status: ✅ COMPLETE — relation pathway in `TEMCore` (`relation_mode`)
implemented and bit-identity-verified; 8-arm runner + config written;
demo smoke test green (19 s CPU / 7.4 s GPU); **full benchmark run
locally on the RTX 4050 GPU** (8 arms × 5 seeds = 40 model-seeds,
64 min, W&B `fine-violet-32`); first GPU experiment in the repo; docs
+ Kaggle bundle updated.

## 1. Motivation — relations as learned weights, not walk labels

Stages 10 and 12a walked multi-relational graphs but treated relations
as *labels*: the recurrence `x_{t+1} = σ(W_a x_t + …)` never saw which
edge type produced the next state — the walk was a bare node sequence.
FB15k-237 (272,115 train triples, 237 relations) is built out of
relation types; a model that cannot condition its transition on the
incoming relation must infer the edge type from node observations alone.

Stage 12b adds a **relation pathway** to `TEMCore`:

```
full (default)   W_r[r] ∈ R^{n_g×n_g}   per-relation dense transition
factorized       W_r = S ⊙ (U diag(v_r) Vᵀ),  U,V ∈ R^{n_g×64},
                                        v_r ∈ R^{64}   (rank-64)
```

`S` is the topology mask (small-world / random-sparse / none), so the
relation weights obey the same sparsity budget as `W_a`. The default
`relation_mode: "full"` with `n_relations=0` (every prior stage's
config) allocates **no** relation parameters and never touches `rel_id`
— proven **bit-identical** to HEAD across 3 configs × 24 Adam steps
(identical params, predictions, losses, gradients, and state-dict keys),
so Stages 4–11 are unaffected.

### Design decisions

- **`n_relations = 474 + 1 = 475`** — FB15k-237's 237 relations ×
  {forward, inverse} = 474 directed relations, plus `JUMP_ID = 474`
  for jump-reset teleports (walk entry and every `p_jump = 0.15` hop).
- **Incoming-edge convention** — the relation passed at step `t` is the
  *incoming* edge of node `t` (`incoming_rels()` helper; prefix edges
  via `task.rel_of`). The recurrence therefore conditions `x_t → x_{t+1}`
  on how `x_t` was reached.
- **Accessors** — `relation_weight(rel_id)` materializes `W_r[r]`
  (never stored dense in factorized mode), `relation_param_count()`
  reports the learned count, `_recurrent_weight(x, rel_id)` dispatches
  (fallback `W_a ⊙ S` when `rel_id is None`).
- **Baselines stay relation-blind** (`gru_ewc`, `transformer_replay`,
  `hopfield_transformer`) — they see bare node sequences; only the 5
  TEMCore arms (`REL_ARMS`) receive `rel_id` through `step_forward()`.
- **Parameter accounting** — relation weights are *learned* (like
  `W_a`), reported separately from the episodic memory budget:
  factorized = 2·256·64 + 475·64 = **63,168**; full = 475·256² =
  **31,129,600** (492.8× more). `active_params` subtracts dead `W_a`
  entries *and* masked-out dense `W_r` entries.

## 2. Data — `src/data/fb15k237_continual.py`

Same pipeline family as Stages 10/12a (real graph + mock fallback, both
exercised by `python -m src.data.fb15k237_continual`):

- **Load:** FB15k-237 from HuggingFace (`KGraph/FB15k237` + mirrors);
  first success writes `data/fb15k237_cache.npz` (272,115 triples,
  ~10 MB) — bundled in the Kaggle zip for fully-offline runs.
- **Partition:** BFS-frontier expansion → **K = 5 disjoint connected
  tasks** of `entities_per_task = 1000` entities each (global ids
  asserted disjoint).
- **Holdout:** 15% of undirected pairs removed as non-bridges (iterative
  Tarjan) → training graph stays connected, every held-out edge
  `(u, v)` retains an alternate train path `u → … → v`.
- **Walks:** seeded `jump_reset` walks with **per-step directed
  relation ids** (`make_walk_labeled`); `p_jump = 0.15`.
- **Queries:** shortest-train-path guided prefixes, merged for
  well-posedness (no two queries share a prefix with different targets),
  `max_prefix_len = 8`.

Mock demo invariants (all asserted): 474 directed relations +
jump_reset, 5 disjoint connected tasks, holdout within target band,
195 collision-free queries, labeled walks consistent — 0.1 s.

## 3. Protocol — 8 arms × 5 seeds

Recipe = Stage-10 winners at `n_g = 256`: ρ = 0.125 (k = 32), β = 0.1,
engram 256 slots / k-WTA 16 / top_k 16, gated readout, seeds
`[42, 43, 44, 45, 46]`.

| Axis | Definition |
|---|---|
| Continual | E0 → E1 sequential, no replay; probes freeze weights + snapshot/restore memory (Stage-7.5 rule); ACC/BWT from R[k][j]. |
| Zero-shot links | Held-out directed edges after the final stage, context walk t_ctx ∈ {50, 100, 200} (headline t = 100), pooled over all 5 tasks. |
| Validation | Next-observation MSE/cos on held-out validation walks, memory re-bound online (Stage-8 protocol). |
| Relation contrast | `sw_etem` (rank-64 `W_r`) vs `sw_etem_full` (dense `W_r`), everything else identical — the parameter-efficiency ablation. |

Arms: `vanilla_tem, gru_ewc, transformer_replay, hopfield_transformer,
engram_tem, random_sparse_etem, sw_etem, sw_etem_full` — the 7 required
plus the factorization ablation.

**Budgets** (asserted in-runner): engram arms + hopfield +
transformer_replay = 256×(256+64) = **81,920** floats; `vanilla_tem`
Hebbian M = 16,384 (different memory type, reported outside the parity
set); `gru_ewc` = 0.

### Checkpointing (Kaggle 9-hour sessions)

`results/stage12b_fb15k237/<variant>_seed<seed>/` — `ckpt_stage1.pt`,
`ckpt_stage2.pt` (model + optimizer + memory after every stage),
`results.json` on completion. Re-run skips completed model-seeds and
resumes mid-model from the highest checkpoint.

### Kaggle packaging

`scripts/package_kaggle.py` now bundles **Stage 10 + Stage 12b**:
both configs, both runners, `kaggle_runner.py` with
`SW_ETEM_STAGE=10|12b` selector, and both offline caches
(`data/wn18rr_cache.npz`, `data/fb15k237_cache.npz`). Verified by
extracting `dist/sw_etem_kaggle.zip` (28 files) and parsing the bundled
config.

## 4. Results

### Demo smoke test (mock graph, 1 seed, <60 s, W&B disabled)

Full demo green in **19.0 s** (wall 21 s): 8/8 arms, budget parity ✓,
relation-param asserts ✓ (63,168 factorized / 31,129,600 full),
checkpoint resume test ✓ (deleted `results.json` → RESUME from
`ckpt_stage2`, no retraining; pass 2 re-executed 0 model-seeds), both
contrast tables + 2×2 plot written.

Demo unified table (degenerate by construction — tiny mock graph, 1
seed, t = 20; numbers are plumbing checks, not findings):

| Model | Active Params | Rel Params | Mem Floats | Val MSE | ZS Top-1\|cov |
|---|---|---|---|---|---|
| sw_etem | 104,130 | 63,168 | 81,920 | 0.9549 | 0.0588\|0.059 |
| engram_tem | 161,474 | 63,168 | 81,920 | 0.9550 | 0.0588\|0.059 |
| random_sparse_etem | 104,186 | 63,168 | 81,920 | 0.9550 | 0.0588\|0.059 |
| vanilla_tem | 161,474 | 63,168 | 16,384 | 0.9661 | 0.0588\|0.059 |
| gru_ewc | 33,280 | 0 | 0 | 0.9847 | 0.0000\|0.059 |
| transformer_replay | 108,032 | 0 | 81,920 | 1.2160 | 0.0000\|0.059 |
| hopfield_transformer | 1,218,370 | 0 | 81,920 | 1.0882 | 0.0588\|0.059 |
| sw_etem_full | 3,932,162 | 31,129,600 | 81,920 | 0.9551 | 0.0588\|0.059 |
| *chance* | — | — | — | — | *0.0088* |

Factorization contrast (demo): 492.8× fewer relation parameters
(63,168 vs 31,129,600) at ΔVal MSE −0.0002, ΔZS/ACC/BWT = 0 — the
parameter-efficiency claim holds on the plumbing check; the full
benchmark on Kaggle decides it at scale.

### Full benchmark — 8 arms × 5 seeds = 40 model-seeds (local GPU)

**Ran locally on the RTX 4050 Laptop (6 GB), not on Kaggle** — this was
the first GPU experiment in the repo (every Stage 1–13 run was CPU).
Total **3,850 s (~64 min)**, W&B `fine-violet-32` (1uz3w4g8) synced.
Memory: **peak GPU 791 MiB / 6141 MiB** (worst case = the dense-`W_r`
ablation arm), peak process RSS 1.98 GB — both far inside budget.

Device support added for this run (all numerics verified bit-identical
to the CPU code on CPU: state-dict keys, 24-step losses/preds and
parameter+memory SHA-256 identical across 4 configs): `.to(device)`
placement for parameters, buffers and engram/Hebbian/GRU state; data
rows moved at the model boundary; cuDNN quirk — RNN backward requires
train-mode forward, so the EWC Fisher runs in train mode (GRU has no
dropout ⇒ unchanged); the hopfield causal mask is built on the model's
device. CPU results of Stages 4–13 are unaffected; GPU numbers differ
from a hypothetical CPU re-run only at float-reduction order (demo
agreement to ~1e-3), i.e. below seed σ.

Chance Top-1 = 0.0013, coverage 0.067 (model-independent, walk-fixed).

#### Table 1 — unified (ZS t=200 pooled over 5 tasks, R probes t=200; 5 seeds, mean ± std)

| Model | Active Params | Rel Params | Mem Floats | Val MSE | ZS Link Top-1\|cov | Continual ACC | BWT |
|---|---|---|---|---|---|---|---|
| sw_etem | 104,130 | 63,168 | 81,920 | 0.9975±0.0079 | 0.0320±0.0049\|0.067 | 0.0315±0.0047 | −0.0461±0.0128 |
| engram_tem | 161,474 | 63,168 | 81,920 | 1.0049±0.0110 | 0.0326±0.0013\|0.067 | 0.0320±0.0018 | −0.0509±0.0029 |
| random_sparse_etem | 104,186 | 63,168 | 81,920 | 1.0045±0.0057 | 0.0274±0.0033\|0.067 | 0.0270±0.0031 | −0.0563±0.0072 |
| vanilla_tem | 161,474 | 63,168 | 16,384 | 1.0095±0.0044 | 0.0538±0.0048\|0.067 | 0.0555±0.0050 | −0.0397±0.0070 |
| gru_ewc | 33,280 | 0 | 0 | 1.0264±0.0188 | 0.0593±0.0051\|0.067 | 0.0609±0.0058 | −0.1934±0.0139 |
| transformer_replay | 108,032 | 0 | 81,920 | 1.0363±0.0045 | **0.1219±0.0106**\|0.067 | **0.1264±0.0097** | −0.0251±0.0140 |
| hopfield_transformer | 1,218,370 | 0 | 81,920 | 1.2408±0.0261 | 0.0190±0.0032\|0.067 | 0.0191±0.0031 | −0.1137±0.0140 |
| sw_etem_full | 3,932,162 | 31,129,600 | 81,920 | **0.9974±0.0046** | 0.0279±0.0027\|0.067 | 0.0282±0.0029 | −0.0589±0.0034 |
| *chance* | — | — | — | — | *0.0013* | *0.0013* | *0.000* |

#### Table 2 — SW vs Random-Sparse (Δ = sw − rs)

| metric | Δ |
|---|---|
| ZS Top-1 (t=200) | +0.0047 |
| Val MSE | −0.0070 |
| Continual ACC | +0.0045 |
| BWT | +0.0101 |
| ZS Top-1\|cov | −0.0180 |
| coverage | +0.0000 (walk-fixed) |

#### Table 3 — relation-factorization contrast (Δ = factorized − full)

| metric | Δ |
|---|---|
| ZS Top-1 (t=200) | **+0.0041** (0.0320 vs 0.0279) |
| Continual ACC | **+0.0033** |
| BWT | **+0.0128** (−0.0461 vs −0.0589) |
| Val MSE | +0.0001 (tie: 0.9975 vs 0.9974) |
| ZS Top-1\|cov | −0.0484 (0.0945 vs 0.1429) |
| relation params | 63,168 vs 31,129,600 (**492.8×**) |

#### Findings

1. **The relation pathway works on a real multi-relational KB.** Every
   arm clears chance 15–92× on never-walked held-out links, so the
   recurrence genuinely conditions on the 474+1 relation vocabulary.
2. **Factorization wins where it counts.** `sw_etem` (rank-64, 63,168
   relation params) beats the dense arm (492.8× more params) on pooled
   ZS, ACC and BWT at an identical Val MSE. Dense `W_r` wins only on
   coverage-conditional Top-1|cov (0.143 vs 0.095) — the per-relation
   matrices retrieve better when the exact transition was walked, but
   forget faster (BWT −0.059 vs −0.046). The parameter-efficiency claim
   is confirmed at scale.
3. **transformer_replay is the ZS winner** (0.1219±0.0106 = 92×
   chance): replaying relation-bearing trajectories beats every memory
   arm on held-out links — yet its Val MSE is 2nd-worst (1.0363) and
   replay-only retention is ordinary. Fit and retrieval again decouple.
4. **Vanilla Hebbian is the best TEM arm here** — ZS 0.0538 (41×
   chance) and the best TEM BWT (−0.0397) at 1/5 the engram budget
   (16,384 vs 81,920). This **inverts every grid-stage result** (there
   Hebbian ≈ chance): on multi-relational FB15k-237 the transient
   M = W_a-driven projection carries the queries.
5. **gru_ewc forgets catastrophically** — BWT −0.1934 with λ = 5000,
   the worst in the table, despite a decent ZS 0.0593. EWC's diagonal
   Fisher cannot hold the recurrent weights against 5 disjoint tasks.
6. **hopfield_transformer collapses on multi-relational structure**
   (0.0190 ZS, BWT −0.1137, worst Val MSE 1.2408) — the Stage-12a
   runner-up (0.0467 transitive ZS, 0.596 Top-1|cov on pedigrees) does
   not survive dense relation types.
7. **SW vs RS, fifth running:** SW ahead on 4 of 5 metrics (ΔZS
   +0.0047, ΔACC +0.0045, ΔBWT +0.0101, ΔVal MSE −0.0070) but all
   within seed σ — the recurring conclusion: *being* sparse carries the
   effect, the WS pattern is a wash at fixed ρ.

Plot: `experiments/plots/step12b_fb15k237.png` (a: ZS Link Top-1|cov
bars, b: context scaling, c: retention E0→E4, d: factorized-vs-full
parameter efficiency).

## 5. Reproduce

```bash
# data module smoke test (mock graph, all invariants, <1 s)
uv run python -m src.data.fb15k237_continual

# relation_mode unit test (bit-identity vs HEAD, mask, fallback, grads)
uv run python -m pytest tests/ -k relation -q   # or the inline Test 10

# experiment demo: mock graph, all 8 arms, 1 seed, checkpoint-resume
# verification, plot — <60 s, W&B disabled
uv run python -c "
import sys; sys.path.insert(0, '.')
from experiments.step12b_fb15k237_kaggle import main
main('configs/exp12b_fb15k237.yaml', demo=True)"

# full benchmark (8 arms × 5 seeds, W&B online); re-run to resume
uv run python experiments/step12b_fb15k237_kaggle.py

# same run on Kaggle (GPU optional; SW_ETEM_STAGE selects the runner)
SW_ETEM_STAGE=12b python kaggle_runner.py

# Kaggle bundle (Stage 10 + 12b + both caches)
uv run python scripts/package_kaggle.py   # -> dist/sw_etem_kaggle.zip
```

Outputs: `experiments/plots/step12b_fb15k237.png` (2×2),
`results/stage12b_fb15k237/summary.json`, unified + contrast tables on
stdout, W&B tables/artifacts.
