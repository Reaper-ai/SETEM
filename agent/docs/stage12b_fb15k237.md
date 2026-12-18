# Stage 12b — Sequential FB15k-237 with a Learned Relation Pathway (Kaggle)

Status: ✅ COMPLETE — relation pathway in `TEMCore` (`relation_mode`)
implemented and bit-identity-verified; 8-arm runner + config written;
demo smoke test green (19 s, all asserts + resume test); full benchmark
packaged for Kaggle (`scripts/package_kaggle.py`). Full 8 arms × 5 seeds
runs on Kaggle, not locally.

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

### Full benchmark (Kaggle)

Run on a T4/P100 kernel via `SW_ETEM_STAGE=12b python kaggle_runner.py`
(8 arms × 5 seeds, `configs/exp12b_fb15k237.yaml`); results land in
`results/stage12b_fb15k237/summary.json` + the 2×2 plot. *Pending
Kaggle execution — local verification was demo/smoke only by design
(the full FB15k-237 protocol is the Kaggle target, as in Stage 10).*

Plot: `experiments/plots/step12b_fb15k237.png` (a: ZS Link Top-1|cov
bars, b: context scaling, c: retention E0→E1, d: factorized-vs-full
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

# full benchmark on Kaggle (8 arms × 5 seeds)
SW_ETEM_STAGE=12b python kaggle_runner.py

# Kaggle bundle (Stage 10 + 12b + both caches)
uv run python scripts/package_kaggle.py   # -> dist/sw_etem_kaggle.zip
```

Outputs: `experiments/plots/step12b_fb15k237.png` (2×2),
`results/stage12b_fb15k237/summary.json`, unified + contrast tables on
stdout, W&B tables/artifacts.
