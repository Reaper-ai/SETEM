# experiments/step14_tem_variations.py
"""Step 14: TEM architectural variations — attractor / factorized / k-WTA.

Stages 4-13 froze ONE TEM recipe (successor binding, gated readout, linear
proj, full-sequence loss) and never measured the architectural levers that
were added along the way. This stage ablates three of them on BOTH
established protocols, 6 arms x 3 seeds each:

  Arms (all sw_etem: small-world mask + engram + gated_matched readout)
    sw_etem_base         attractor_steps=0, relation_mode=full,
                         g_top_k=None  (the Stage-8/9/10 reference)
    sw_etem_attractor2   attractor_steps=2 — iterative EngramHopfield
                         cleanup of the PREDICTED observation before each
                         next hop of model-chained inference (drift that
                         compounds across hops is pulled back to the
                         stored attractors before the argmax snaps it)
    sw_etem_attractor3   attractor_steps=3 (same, one update deeper)
    sw_etem_factorized   relation_mode=factorized, rel_rank=64 — low-rank
                         U diag(v_r) V^T per relation instead of a dense
                         masked W_r (parameter-efficiency lever)
    sw_etem_gk_sparse    g_top_k = round(0.25 * n_g) — k-WTA mask on the
                         recurrent state g_t after the recurrent update;
                         the mask multiplies the state, so gradients flow
                         through the surviving units only
    sw_etem_combined     attractor 2 + factorized + g_top_k together

  Relation pathway (Stage 14; BOTH benchmarks are relation-aware)
    trees    4 walk-graph relations (self_stay / parent_child / spouse /
             sibling — labelled on every walkable edge and every
             trajectory hop by src/data/family_tree.py) + 1 walk-entry id
             -> n_relations = 5. Before Stage 14 the trees benchmark was
             relation-blind; node walks are byte-identical to Stage 9.
    wn18rr   22 directed relations + jump_reset teleport -> n_relations =
             23 (JUMP_ID doubles as the entry id). Walks come from
             make_walk_rels: same node sequence as make_walk, plus
             per-hop relation ids with the FB15k-237 -1 sentinel.
    guided prefixes get [ENTRY] + true edge relations; a model-chained
    pick that lands on a non-edge is treated as a teleport (entry id).

  Benchmarks (protocols byte-compatible with their source stages)
    trees    Stage 9: 8 families x 36 individuals, guided-prefix
             transitive Top-1 (grandparent / uncle_aunt / cousin) plus the
             model-chained hit, schedule E0..E5, ZS pooled over novel
             E6/E7 (144 queries, chance 1/36), n_g 128, engram 128/8/12,
             30 epochs/stage
    wn18rr   Stage 10: 5 disjoint ~1,000-entity tasks, guided-prefix link
             Top-1|cov plus model-chained, ACC/BWT over E0..E4, n_g 256,
             engram 256/16/16, 20 epochs/stage

  Unified table (one per benchmark)
    Variant | Active Params | Val MSE | Guided ZS Top-1|cov |
    Chained ZS Top-1 | Continual ACC | BWT
  Table 2: per-relation guided/chained breakdown (trees) or raw ZS
           Top-1/coverage (WN18RR)
  2x2 plot: (a) trees guided vs chained across attractor_steps {0,2,3}
            (b) WN18RR guided vs chained ZS Top-1|cov, 6 arms
            (c) Active Params vs Continual ACC (Pareto, log-x)
            (d) BWT across the 6 arms, both benchmarks

Persistence: results/<bench>/<arm>_seed<seed>/ckpt_stage{k}.pt after every
stage (model + optimizer + memory + R so far) and results.json on
completion; a re-run skips completed pairs and resumes mid-model from the
highest checkpoint.

Run `main(config_path, demo=True)` for a <60 s smoke run (1 seed,
schedule [0,1], mock WN18RR graph, W&B disabled) that also verifies
checkpoint resumption.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

CONFIG_PATH = "configs/exp14_tem_variations.yaml"
BENCHES = ("trees", "wn18rr")


def main(config_path: str = CONFIG_PATH, demo: bool = False) -> None:
    import sys
    sys.path.insert(0, ".")

    import numpy as np
    import torch
    import torch.nn.functional as F

    from src.data.family_tree import FamilyTree, WALK_RELATIONS, label_walk
    from src.data.wn18rr_continual import WN18RRContinual
    from src.models.tem_core import TEMCore
    from src.topology.small_world import SmallWorldTopology, erdos_renyi_mask
    from src.utils.tracking import (WandbTracker, TrainingCurveLogger,
                                    load_config, top1_from_obs)
    from src.utils.device import get_device, place

    exp = load_config(config_path)
    wandb_config = load_config("configs/wandb.yaml")
    t_start = time.time()

    device = get_device()

    if demo:  # <60 s smoke run: 1 seed, schedule [0,1], no W&B
        exp["seeds"] = [42]
        t, w = exp["trees"], exp["wn18rr"]
        t["training"]["n_epochs"] = 2
        t["data"].update(n_train_trajectories=4, traj_length=12,
                         n_val_trajectories=2)
        t["zeroshot"].update(context_lengths=[50], headline_context=50)
        t["continual"].update(eval_context_length=40, schedule=[0, 1])
        w["data"].update(use_mock_graph=True, entities_per_task=150,
                         n_train_trajectories=4, n_val_trajectories=2,
                         traj_length=12)
        w["training"]["n_epochs"] = 2
        w["zeroshot"].update(context_lengths=[30], headline_context=30)
        w["continual"].update(eval_context_length=30, schedule=[0, 1])
        exp["results_dir"] = "results/stage14_tem_variations_demo"
        wandb_config = {**wandb_config, "mode": "disabled"}
        # fresh demo directory so the run is deterministic every time
        if Path(exp["results_dir"]).exists():
            shutil.rmtree(exp["results_dir"])

    print("=" * 78)
    print(f"Experiment: {exp.get('experiment_name', 'unknown')}"
          + ("   [DEMO]" if demo else ""))
    print("=" * 78)

    tracker = WandbTracker(wandb_config, exp)

    seeds = exp["seeds"]
    variants = exp["variants"]
    lev = exp["variations"]
    results_root = Path(exp["results_dir"])
    g_top_k_frac = float(lev["g_top_k_frac"])
    rel_rank = int(lev["rel_rank"])
    rels = exp["trees"]["zeroshot"]["relations"]   # trees per-rel order

    # ---------------------------------------------------------------- masks
    _mask_cache: dict = {}

    def build_mask(kind: str, seed: int, topo: dict, n_g: int):
        # deterministic per (kind, seed, n_g): build ONCE and reuse across
        # pass 1 / resume test / pass 2 (and across arms — every arm uses
        # the SAME small-world topology at a fixed seed, so the ablation
        # isolates the levers, not the mask)
        key = (kind, int(seed), int(n_g))
        if key in _mask_cache:
            return _mask_cache[key]
        if kind == "dense":
            out = (None, {"mask_density": 1.0})
        elif kind == "random":
            m = erdos_renyi_mask(n_g, topo["k"], seed=seed)
            out = (m, {"mask_density": float(m.sum() / m.numel())})
        elif kind == "small_world":
            res = SmallWorldTopology(
                n=n_g, k=topo["k"], beta=topo["beta"], seed=seed,
                n_random_controls=topo["n_random_controls"],
            ).generate()
            out = (res.mask, {
                "mask_density": float(res.mask.sum() / res.mask.numel()),
                "sigma_sw": res.sigma_sw, "omega": res.omega, "swi": res.swi,
                "avg_degree": res.avg_degree,
            })
        else:
            raise ValueError(f"Unknown topology: {kind}")
        _mask_cache[key] = out
        return out

    # -------------------------------------------------------- model helpers
    def arm_flags(variant: dict, n_g: int, n_rel: int) -> dict:
        """Resolved Stage-14 lever values for (arm, benchmark)."""
        gk = (int(round(g_top_k_frac * n_g))
              if variant.get("g_top_k") else None)
        return {
            "attractor_steps": int(variant.get("attractor_steps", 0)),
            "relation_mode": str(variant.get("relation_mode", "full")),
            "g_top_k": gk,
            "n_relations": int(n_rel),
        }

    def build_model(variant: dict, mask, seed: int, bcfg: dict,
                    flags: dict) -> TEMCore:
        torch.manual_seed(seed)
        tem_cfg = bcfg["tem"]
        return TEMCore(
            n_g=bcfg["n_g"], n_x=bcfg["n_x"], memory_type=variant["memory"],
            topology_mask=mask, gamma=tem_cfg["gamma"],
            engram_slots=tem_cfg["engram_slots"],
            engram_k_wta=tem_cfg["engram_k_wta"],
            engram_beta=tem_cfg["engram_beta"],
            engram_top_k=tem_cfg.get("engram_top_k"),
            bind_mode=tem_cfg["bind_mode"],
            memory_hint_weight=tem_cfg["memory_hint_weight"],
            normalize_pred=tem_cfg["normalize_pred"],
            readout_mode=tem_cfg["readout_mode"],
            scale_match=tem_cfg["scale_match"],
            proj_type=variant.get("proj", "linear"),
            seed=seed,
            # --- Stage-14 levers (defaults reproduce Stages 4-13) ---
            attractor_steps=flags["attractor_steps"],
            g_top_k=flags["g_top_k"],
            relation_mode=flags["relation_mode"],
            n_relations=flags["n_relations"],
            rel_rank=rel_rank,
        )

    def build_placed(variant: dict, mask, seed: int, bcfg: dict,
                     flags: dict) -> TEMCore:
        return place(build_model(variant, mask, seed, bcfg, flags), device)

    def active_params(model, n_g: int) -> tuple[int, float, int]:
        """(active parameters, rho, relation-pathway parameters).

        Dead W_a entries do not count; the "full" arm's masked-out dense
        W_rel entries are dead too (factorized W_r has none — S is applied
        on the fly).
        """
        total = sum(p.numel() for p in model.parameters())
        rel_p = int(model.relation_param_count())
        if not hasattr(model, "S"):
            return int(total), 1.0, rel_p
        active_wa = float(model.S.sum().item())
        rho = active_wa / (n_g * n_g)
        dead = n_g * n_g - active_wa
        if getattr(model, "W_rel", None) is not None:
            dead += int(model.W_rel.shape[0]) * (n_g * n_g - active_wa)
        return int(total - dead), rho, rel_p

    def snapshot_memory(model) -> dict:
        """Copy of the bound memory, so probes cannot perturb training."""
        mem = model.memory
        return {"E": mem.E.clone(), "active": mem.active_mask.clone(),
                "ages": mem.slot_ages.clone(),
                "counts": mem.slot_counts.clone(), "step": mem.step}

    def restore_memory(model, snap: dict) -> None:
        mem = model.memory
        mem.E.copy_(snap["E"])
        mem.active_mask.copy_(snap["active"])
        mem.slot_ages.copy_(snap["ages"])
        mem.slot_counts.copy_(snap["counts"])
        mem.step = snap["step"]

    # --------------------------------------------------- train / eval core
    def train_stage(model, pairs, opt, bcfg: dict,
                    epoch_cb=None) -> float:
        """Train one continual stage on (observation, incoming-rel) pairs."""
        tr_cfg, tem_cfg = bcfg["training"], bcfg["tem"]
        last_loss = 0.0
        for ep in range(tr_cfg["n_epochs"]):
            model.train()
            epoch_loss = 0.0
            ep_preds, ep_tgts = [], []
            for obs, in_rels in pairs:
                opt.zero_grad()
                model.reset_state()
                total = torch.zeros(1, device=device)
                last_t = None
                for t in range(len(obs) - 1):
                    out = model.forward(obs[t], bind=True,
                                        rel_id=int(in_rels[t]))
                    last_t = F.mse_loss(out.x_pred, obs[t + 1])
                    if epoch_cb is not None:
                        ep_preds.append(out.x_pred.detach())
                        ep_tgts.append(obs[t + 1].detach())
                    total = total + last_t
                loss = (total / (len(obs) - 1)
                        if tem_cfg["full_sequence_loss"] else last_t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               tr_cfg["grad_clip"])
                opt.step()
                epoch_loss += loss.item()
            last_loss = epoch_loss / len(pairs)
            if epoch_cb is not None:
                epoch_cb(ep, last_loss, ep_preds, ep_tgts)
        return last_loss

    def evaluate_val(model, val_pairs, max_trajectories=None,
                     return_top1=False, obs_bank=None):
        """Next-observation MSE / cosine / optional Top-1 on val walks."""
        mse = cos = top1 = n = 0
        model.eval()
        with torch.no_grad():
            use = (val_pairs[:max_trajectories]
                   if max_trajectories else val_pairs)
            for obs, in_rels in use:
                model.reset_memory()          # clears memory AND state
                pp, tt = [], []
                for t in range(len(obs) - 1):
                    out = model.forward(obs[t], bind=True,
                                        rel_id=int(in_rels[t]))
                    pp.append(out.x_pred)
                    tt.append(obs[t + 1])
                preds, tgts = torch.stack(pp), torch.stack(tt)
                mse += F.mse_loss(preds, tgts).item()
                cos += F.cosine_similarity(preds, tgts, dim=-1).mean().item()
                if return_top1 and obs_bank is not None:
                    top1 += top1_from_obs(preds, tgts, obs_bank)
                n += 1
        if return_top1:
            return mse / n, cos / n, top1 / n
        return mse / n, cos / n

    def score(x: torch.Tensor, targets: list[int], obs_env: torch.Tensor):
        """Top-1 = nearest observation (cosine); (hit, cos to best target)."""
        sims = F.cosine_similarity(x[None], obs_env, dim=-1)
        s = int(sims.argmax())
        hit = int(s in targets)
        cos = max(F.cosine_similarity(x[None], obs_env[t:t + 1]).item()
                  for t in targets)
        return hit, cos

    # ---------------------------------------------------------- query engine
    def run_queries(model, ctx: dict, chained: bool = True) -> list[dict]:
        """Bind the context walk (with incoming relation ids), then run
        every query of `ctx`:

          guided   replay the ground-truth prefix with the carried state
                   (bind=False) and read through the trained gated formula
          chained  the model picks its own intermediate nodes: replay the
                   chain, CLEANUP the predicted observation through the
                   attractor (attractor_steps=0 is the identity, so the
                   reference arms are bit-exact), argmax to a node, and
                   repeat for the remaining hops

        Rows carry the guided hit, the chained hit, walk-coverage of the
        final hop, and the readout diagnostics (gate alpha, confidence).
        """
        obs_env = ctx["obs"]
        walk_obs = ctx["walk_obs"]
        in_rels = ctx["in_rels"]
        rows = []
        with torch.no_grad():
            model.reset_memory()
            for x, r in zip(walk_obs, in_rels):
                model.forward(x, bind=True, rel_id=int(r))

            for q in ctx["queries"]:
                prefix = q["prefix"]
                prefix_obs = obs_env[prefix]
                depth = len(prefix)

                # --- guided: replay the ground-truth prefix
                model.reset_state()
                out = None
                pre_in = ctx["prefix_rels"](prefix)
                for i, x in enumerate(prefix_obs):
                    out = model.forward(x, bind=False,
                                        rel_id=int(pre_in[i]))
                x_read = out.x_pred
                meta = out.metadata
                a = meta.get("gate_alpha")
                alpha = float(a.item()) if a is not None else float("nan")
                conf = float(meta["confidence"].item())
                ratio = float(meta.get("scale_ratio", 1.0))

                # --- chained: model picks its own intermediates
                chained_hit = float("nan")
                if chained:
                    chain = [prefix[0]]
                    chain_in = [ctx["entry_rel"]]
                    n = prefix[0]
                    for _ in range(depth):
                        model.reset_state()
                        xc = None
                        for i, nd in enumerate(chain):
                            xc = model.forward(obs_env[nd], bind=False,
                                               rel_id=int(chain_in[i]))
                        # Stage-14 attractor cleanup before the argmax
                        # (drift compounds across hops; 0 steps = identity)
                        x_hat = model.cleanup(xc.x_pred)
                        n = int(F.cosine_similarity(
                            x_hat[None], obs_env, dim=-1).argmax())
                        chain.append(n)
                        # a pick that is not a walkable edge behaves like
                        # a teleport (entry / jump id)
                        chain_in.append(ctx["edge_rel"](chain[-2], n))
                    chained_hit = int(n in q["targets"])

                hit, cos = score(x_read, q["targets"], obs_env)
                rows.append({
                    "rel": q.get("rel"),
                    "depth": depth,
                    "hit": hit, "hit_chained": chained_hit, "cos": cos,
                    "covered": q["covered"],
                    "alpha": alpha, "conf": conf, "ratio": ratio,
                })
        return rows

    def summarise(rows: list[dict]) -> dict:
        cov = [r for r in rows if r["covered"]]
        unc = [r for r in rows if not r["covered"]]

        def mean(key, rs):
            vals = [r[key] for r in rs]
            vals = [v for v in vals
                    if not (isinstance(v, float) and np.isnan(v))]
            return float(np.mean(vals)) if vals else float("nan")

        out = {
            "top1": mean("hit", rows),
            "top1_chained": mean("hit_chained", rows),
            "cos": mean("cos", rows),
            "coverage": len(cov) / len(rows) if rows else float("nan"),
            "top1_cov": mean("hit", cov),
            "top1_uncov": mean("hit", unc),
            "alpha": mean("alpha", rows),
            "conf": mean("conf", rows),
            "ratio": mean("ratio", rows),
            "n": len(rows),
        }
        if rows and rows[0].get("rel"):          # trees only
            out["by_rel"] = {}
            for rel in rels:
                rs = [r for r in rows if r["rel"] == rel]
                rc = [r for r in rs if r["covered"]]
                out["by_rel"][rel] = {
                    "top1": mean("hit", rs),
                    "chained": mean("hit_chained", rs),
                    "coverage": len(rc) / len(rs) if rs else float("nan"),
                    "top1_cov": mean("hit", rc),
                    "n": len(rs),
                }
        return out

    def agg(vals):
        vals = [v for v in vals if not np.isnan(v)]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (
            float("nan"), float("nan"))

    def to_jsonable(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, dict):
            return {k: to_jsonable(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [to_jsonable(v) for v in o]
        return o

    # ------------------------------------------- benchmark 1: family trees
    def trees_proto(bcfg: dict) -> dict:
        data_cfg, zs_cfg = bcfg["data"], bcfg["zeroshot"]
        cl_cfg, val_cfg = bcfg["continual"], bcfg["val"]
        schedule = cl_cfg["schedule"]

        dataset = FamilyTree(
            n_families=data_cfg["n_families"],
            depth=data_cfg["depth"],
            obs_dim=data_cfg["obs_dim"],
            n_founder_couples=data_cfg["n_founder_couples"],
            kids_per_couple=data_cfg["kids_per_couple"],
            seed=data_cfg["seed"],
            traj_length=data_cfg["traj_length"],
            n_train_trajectories=data_cfg["n_train_trajectories"],
            n_val_trajectories=data_cfg["n_val_trajectories"],
        ).generate()
        obs = dataset.observations              # per family (N, n_x)
        adj_train = dataset.adjacency_train
        queries = dataset.queries
        rel_of = dataset.rel_of                # Stage-14 edge labels
        n_nodes = dataset.n_nodes
        entry_rel = len(WALK_RELATIONS)        # walk-entry id
        n_relations = entry_rel + 1             # 4 walk relations + entry

        def make_walk(env: int, length: int, wseed: int) -> list[int]:
            """Seeded walk on the family's base graph (Stage-9 recipe)."""
            rng = np.random.RandomState(wseed)
            s = int(rng.randint(0, adj_train[env].shape[0]))
            walk = [s]
            for _ in range(length - 1):
                nb = torch.where(adj_train[env][walk[-1]] > 0)[0].tolist()
                walk.append(nb[int(rng.randint(0, len(nb)))])
            return walk

        def walk_seed(env: int, t_ctx: int, seed: int) -> int:
            # no stage/model/arm component: R[k][j] changes only with the model
            return 10000 * env + 100 * t_ctx + seed

        def incoming_rels(step_rels: list[int]) -> list[int]:
            """in[i] = relation INTO node i (length preserved); the entry
            node and any -1 sentinel get the entry id."""
            return [entry_rel] + [entry_rel if r < 0 else int(r)
                                  for r in step_rels[:-1]]

        def walk_rels(env: int, walk: list[int]) -> list[int]:
            """Hop relations of `walk` + trailing -1 (FB15k-237 convention)."""
            return label_walk(rel_of[env], torch.tensor(walk)).tolist()

        def prefix_rels(env: int, prefix: list[int]) -> list[int]:
            ro = rel_of[env]
            return [entry_rel] + [int(ro[(a, b)])
                                  for a, b in zip(prefix, prefix[1:])]

        def edge_rel(env: int, a: int, b: int) -> int:
            # model-chained picks may land on non-edges -> entry id
            return int(rel_of[env].get((a, b), entry_rel))

        def make_ctx(env: int, t_ctx: int, seed: int) -> dict:
            walk = make_walk(env, t_ctx, walk_seed(env, t_ctx, seed))
            obs_env = obs[env].to(device)
            walk_edges = set(zip(walk[:-1], walk[1:]))
            qs = [{"prefix": list(q.prefix),
                   "targets": list(q.targets),
                   "covered": any((q.prefix[-1], t) in walk_edges
                                  for t in q.targets),
                   "rel": q.rel}
                  for q in queries[env]]
            return {"obs": obs_env, "walk_obs": obs_env[walk],
                    "in_rels": incoming_rels(walk_rels(env, walk)),
                    "queries": qs,
                    "prefix_rels": (lambda p, e=env: prefix_rels(e, p)),
                    "entry_rel": entry_rel,
                    "edge_rel": (lambda a, b, e=env: edge_rel(e, a, b))}

        def train_seqs(k: int):
            return [(obs[k][tr].to(device),
                     incoming_rels(dataset.train_traj_rels[k][i].tolist()))
                    for i, tr in enumerate(dataset.train_trajectories[k])]

        def val_seqs():
            return [(obs[f][tr].to(device),
                     incoming_rels(dataset.val_traj_rels[f][i].tolist()))
                    for f in val_cfg["families"]
                    for i, tr in enumerate(dataset.val_trajectories[f])]

        def r_probe(env: int, seed: int) -> dict:
            return make_ctx(env, cl_cfg["eval_context_length"], seed)

        def zs_entries(seed: int):
            return [(t_ctx, [make_ctx(env, t_ctx, seed)
                             for env in zs_cfg["test_families"]])
                    for t_ctx in zs_cfg["context_lengths"]]

        chance = 1.0 / float(np.mean(n_nodes))
        print(f"\n[trees] {len(n_nodes)} families x {n_nodes[0]} individuals "
              f"(depth {data_cfg['depth']}), {len(queries[0])} transitive "
              f"queries/family {dataset.metadata['query_counts']}, "
              f"{len(schedule)} stages E{schedule[0]}..E{schedule[-1]}, "
              f"ZS families E{zs_cfg['test_families'][0]}"
              f"..E{zs_cfg['test_families'][-1]}, chance {chance:.3f}")
        print(f"  relation pathway: n_relations={n_relations} "
              f"({len(WALK_RELATIONS)} walk relations {list(WALK_RELATIONS)} "
              f"+ walk-entry id {entry_rel}), rel_rank={rel_rank}, "
              f"g_top_k_frac={g_top_k_frac}")
        return {"train_seqs": train_seqs, "val_seqs": val_seqs,
                "r_probe": r_probe, "zs_entries": zs_entries,
                "headline_key": str(zs_cfg["headline_context"]),
                "chance": chance, "n_relations": n_relations,
                "entry_rel": entry_rel, "chained": True,
                "obs_bank": (lambda e: obs[e].to(device)),
                "label": "family trees (Stage-9 protocol)"}

    # ----------------------------------------------------- benchmark 2: WN18RR
    def wn18rr_proto(bcfg: dict) -> dict:
        data_cfg, zs_cfg = bcfg["data"], bcfg["zeroshot"]
        cl_cfg, val_cfg = bcfg["continual"], bcfg["val"]
        schedule = cl_cfg["schedule"]

        dataset = WN18RRContinual(
            n_tasks=data_cfg["n_tasks"],
            entities_per_task=data_cfg["entities_per_task"],
            obs_dim=data_cfg["obs_dim"],
            holdout_frac=data_cfg["holdout_frac"],
            p_jump=data_cfg["p_jump"],
            seed=data_cfg["seed"],
            traj_length=data_cfg["traj_length"],
            n_train_trajectories=data_cfg["n_train_trajectories"],
            n_val_trajectories=data_cfg["n_val_trajectories"],
            use_mock_graph=data_cfg["use_mock_graph"],
            hf_dataset_id=data_cfg["hf_dataset_id"],
            hf_fallback_ids=data_cfg["hf_fallback_ids"],
            cache_path=data_cfg["cache_path"],
            max_prefix_len=data_cfg["max_prefix_len"],
        ).generate()
        tasks = dataset.tasks
        queries = [t.queries for t in tasks]
        n_nodes = [t.n_nodes for t in tasks]
        entry_rel = int(dataset.metadata["n_directed_relations"])  # 22
        n_relations = entry_rel + 1                                # 23

        def walk_seed(task: int, t_ctx: int, seed: int) -> int:
            return 10000 * task + 100 * t_ctx + seed

        def incoming_rels(step_rels: list[int]) -> list[int]:
            """in[i] = relation INTO node i; entry and jump_reset teleports
            (-1) get JUMP_ID (step12b convention)."""
            return [entry_rel] + [entry_rel if r < 0 else int(r)
                                  for r in step_rels[:-1]]

        def prefix_rels(task: int, prefix: list[int]) -> list[int]:
            out = [entry_rel]
            for i in range(1, len(prefix)):
                out.append(int(tasks[task].rel_of[(prefix[i - 1], prefix[i])]))
            return out

        def edge_rel(task: int, a: int, b: int) -> int:
            # held-out / non-edges (model picks) behave like teleports
            return int(tasks[task].rel_of.get((a, b), entry_rel))

        def make_ctx(task: int, t_ctx: int, seed: int) -> dict:
            walk, step_rels = dataset.make_walk_rels(
                task, t_ctx, walk_seed(task, t_ctx, seed))
            obs_task = tasks[task].obs.to(device)
            walk_edges = set(zip(walk[:-1], walk[1:]))
            qs = [{"prefix": list(q.prefix),
                   "targets": list(q.targets),
                   "covered": any((q.prefix[-1], t) in walk_edges
                                  for t in q.targets),
                   "rel": None}
                  for q in queries[task]]
            return {"obs": obs_task, "walk_obs": obs_task[walk],
                    "in_rels": incoming_rels(step_rels), "queries": qs,
                    "prefix_rels": (lambda p, k=task: prefix_rels(k, p)),
                    "entry_rel": entry_rel,
                    "edge_rel": (lambda a, b, k=task: edge_rel(k, a, b))}

        def train_seqs(k: int):
            return [(tasks[k].obs[tr].to(device),
                     incoming_rels(rl.tolist()))
                    for tr, rl in zip(tasks[k].train_trajectories,
                                      tasks[k].train_traj_rels)]

        def val_seqs():
            return [(tasks[k].obs[tr].to(device),
                     incoming_rels(rl.tolist()))
                    for k in val_cfg["tasks"]
                    for tr, rl in zip(tasks[k].val_trajectories,
                                      tasks[k].val_traj_rels)]

        def r_probe(task: int, seed: int) -> dict:
            return make_ctx(task, cl_cfg["eval_context_length"], seed)

        def zs_entries(seed: int):
            return [(t_ctx, [make_ctx(k, t_ctx, seed) for k in schedule])
                    for t_ctx in zs_cfg["context_lengths"]]

        chance = float(np.mean(
            [len(q.targets) / n_nodes[k]
             for k in schedule for q in queries[k]]))
        print(f"\n[wn18RR] {dataset.metadata['source']} — "
              f"{dataset.metadata['n_entities_total']} entities, "
              f"{len(schedule)} disjoint tasks x {n_nodes[0]} entities, "
              f"{dataset.metadata['queries_total']} guided-prefix queries "
              f"(chance {chance:.4f})")
        print(f"  relation pathway: n_relations={n_relations} "
              f"({entry_rel} directed + jump_reset id {entry_rel}), "
              f"rel_rank={rel_rank}, g_top_k_frac={g_top_k_frac}")
        return {"train_seqs": train_seqs, "val_seqs": val_seqs,
                "r_probe": r_probe, "zs_entries": zs_entries,
                "headline_key": str(zs_cfg["headline_context"]),
                "chance": chance, "n_relations": n_relations,
                "entry_rel": entry_rel,
                "chained": bool(zs_cfg.get("chained", True)),
                "obs_bank": (lambda e: tasks[e].obs.to(device)),
                "label": "WN18RR (Stage-10 protocol)"}

    # ------------------------------------------- persistence (ckpt + resume)
    def load_run(d: Path) -> dict | None:
        try:
            return json.loads((d / "results.json").read_text())
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            return None

    def run_one(bname: str, bcfg: dict, variant: dict, seed: int, d: Path,
                mask, minfo, proto: dict, flags: dict) -> dict:
        """Train (or resume) one arm x seed; ckpt after every stage."""
        name = variant["name"]
        n_g = bcfg["n_g"]
        tr_cfg = bcfg["training"]
        schedule = bcfg["continual"]["schedule"]
        K = len(schedule)
        d.mkdir(parents=True, exist_ok=True)

        model = build_placed(variant, mask, seed, bcfg, flags)
        opt = torch.optim.Adam(model.parameters(), lr=tr_cfg["lr"])

        R = np.zeros((K, K))
        stage_losses: list[float] = []
        start_stage = 0
        ckpts = sorted(d.glob("ckpt_stage*.pt"))
        if ckpts:
            ck = torch.load(ckpts[-1], map_location="cpu",
                            weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            R = np.asarray(ck["R"], dtype=float)
            stage_losses = list(ck["stage_losses"])
            start_stage = int(ck["next_stage"])
            restore_memory(model, ck["memory"])
            print(f"  {name:20s} seed={seed} RESUME {ckpts[-1].name} "
                  + (f"-> continue at stage {start_stage + 1}/{K}"
                     if start_stage < K else
                     f"-> all {K} stages done, re-evaluating"))

        curve = TrainingCurveLogger(
            tracker, name, seed,
            epochs_per_stage=int(bcfg['training']['n_epochs']),
            start_stage=start_stage)
        for k in range(start_stage, K):
            seqs = proto["train_seqs"](schedule[k])
            def epoch_cb(ep, loss, ep_preds, ep_tgts, _k=k):
                bank = proto["obs_bank"](schedule[_k])
                tp = (top1_from_obs(torch.cat(ep_preds),
                                    torch.cat(ep_tgts), bank)
                      if ep_preds else None)
                snap = snapshot_memory(model)
                v = evaluate_val(model, proto["val_seqs"](),
                                 max_trajectories=2, return_top1=True,
                                 obs_bank=bank)
                restore_memory(model, snap)
                curve.record_val(_k, epoch=ep, val_mse=v[0], val_cos=v[1],
                                 val_top1=v[2])
                curve.record_epoch(_k, ep, train_loss=loss,
                                   train_top1=tp)
            stage_losses.append(train_stage(model, seqs, opt, bcfg,
                                            epoch_cb=epoch_cb))
            # --- R probes: guided only (chained would multiply query cost
            #     K-fold); snapshot/restore the bound memory so measurement
            #     cannot perturb training
            model.eval()
            mem_before = snapshot_memory(model)
            for j in range(K):
                ctx = proto["r_probe"](schedule[j], seed)
                rows = run_queries(model, ctx, chained=False)
                R[k, j] = summarise(rows)["top1"]
            restore_memory(model, mem_before)
            curve.record_stage(k, r_row=list(R[k]),
                               acc=float(np.mean(R[k])),
                               bwt=(float(R[k, k - 1] - R[k - 1, k - 1])
                                    if k > 0 else None))
            model.reset_state()
            torch.save({
                "next_stage": k + 1, "variant": name, "seed": seed,
                "model": model.state_dict(), "opt": opt.state_dict(),
                "memory": snapshot_memory(model), "R": R,
                "stage_losses": stage_losses,
            }, d / f"ckpt_stage{k + 1}.pt")

        # --- validation (online binding, reset per trajectory)
        val_mse, val_cos = evaluate_val(model, proto["val_seqs"]())
        # --- zero-shot: guided + model-chained in ONE pass per context
        zs = {}
        for t_ctx, parts in proto["zs_entries"](seed):
            rows: list[dict] = []
            for ctx in parts:
                rows += run_queries(model, ctx,
                                    chained=bool(proto["chained"]))
            zs[str(t_ctx)] = summarise(rows)

        params = sum(p.numel() for p in model.parameters())
        act, rho, rel_p = active_params(model, n_g)
        mem_floats = int(model.memory.E.numel())
        run = {"params": params, "active_params": act, "rho": rho,
               "rel_params": rel_p, "mask_info": minfo,
               "memory_floats": mem_floats, "flags": flags,
               "R": R, "stage_losses": stage_losses,
               "val_mse": val_mse, "val_cos": val_cos,
               "acc": float(np.mean(R[-1, :])),
               "bwt": float(np.mean(
                   [R[-1, j] - R[j, j] for j in range(K - 1)])),
               "zs": zs}
        if hasattr(model, "gate_gamma"):
            run["gate_gamma"] = float(model.gate_gamma.item())
            run["gate_tau"] = float(model.gate_tau.item())

        z_h = zs[proto["headline_key"]]
        curve.record_stage(K - 1, acc=run["acc"], bwt=run["bwt"],
                           zs_top1=z_h["top1"], zs_cov=z_h["coverage"],
                           extra={"val_mse": val_mse,
                                  "val_cos": val_cos})
        curve.attach(run)
        (d / "results.json").write_text(
            json.dumps(to_jsonable(run), indent=1))

        z_head = zs[proto["headline_key"]]
        print(f"  [{bname}] {name:20s} seed={seed} "
              f"loss={stage_losses[-1]:.3f} "
              f"valMSE={val_mse:.3f} valCos={val_cos:.3f} "
              f"ZS guided|cov={z_head['top1_cov']:.4f} "
              f"chained={z_head['top1_chained']:.4f} "
              f"(cov={z_head['coverage']:.3f}) "
              f"ACC={run['acc']:.4f} BWT={run['bwt']:+.4f} "
              f"active={act} relP={rel_p}")
        tracker.log({
            f"{bname}/seed/{name}/{seed}/val_mse": val_mse,
            f"{bname}/seed/{name}/{seed}/val_cos": val_cos,
            f"{bname}/seed/{name}/{seed}/zs_guided_top1": z_head["top1"],
            f"{bname}/seed/{name}/{seed}/zs_guided_top1_cov":
                z_head["top1_cov"],
            f"{bname}/seed/{name}/{seed}/zs_chained_top1":
                z_head["top1_chained"],
            f"{bname}/seed/{name}/{seed}/zs_coverage": z_head["coverage"],
            f"{bname}/seed/{name}/{seed}/acc": run["acc"],
            f"{bname}/seed/{name}/{seed}/bwt": run["bwt"],
            f"{bname}/seed/{name}/{seed}/active_params": act,
            f"{bname}/seed/{name}/{seed}/rel_params": rel_p,
        })
        return run

    def run_bench(bname: str, bcfg: dict, proto: dict) -> tuple[dict, int]:
        """Run every incomplete (arm, seed); return (results, n_run)."""
        n_g = bcfg["n_g"]
        results: dict[str, dict] = {}
        n_run = 0
        print(f"\n--- {bname}: {proto['label']} ---")
        for variant in variants:
            name = variant["name"]
            mask, minfo = build_mask(variant["topology"], seeds[0],
                                     bcfg["topology"], n_g)
            flags = arm_flags(variant, n_g, proto["n_relations"])
            print(f"  {name:20s} attractor_steps={flags['attractor_steps']} "
                  f"relation_mode={flags['relation_mode']} "
                  f"g_top_k={flags['g_top_k']} "
                  f"n_relations={flags['n_relations']}")

            seed_runs = []
            for seed in seeds:
                d = results_root / bname / f"{name}_seed{seed}"
                run = load_run(d)
                if run is not None:
                    print(f"    {name:18s} seed={seed} complete -> skip")
                    seed_runs.append(run)
                    continue
                t0 = time.time()
                seed_runs.append(
                    run_one(bname, bcfg, variant, seed, d, mask, minfo,
                            proto, flags))
                n_run += 1
                print(f"    ({time.time() - t0:.1f}s)")

            # ---------------------------------------------------- aggregate
            results[name] = {
                "variant": variant,
                "flags": flags,
                "params": seed_runs[0]["params"],
                "active_params": seed_runs[0]["active_params"],
                "rho": seed_runs[0]["rho"],
                "rel_params": seed_runs[0]["rel_params"],
                "memory_floats": seed_runs[0]["memory_floats"],
                "mask_info": minfo,
                "val_mse": agg([r["val_mse"] for r in seed_runs]),
                "val_cos": agg([r["val_cos"] for r in seed_runs]),
                "acc": agg([r["acc"] for r in seed_runs]),
                "bwt": agg([r["bwt"] for r in seed_runs]),
                "R": np.mean([np.asarray(r["R"], dtype=float)
                              for r in seed_runs], axis=0),
                "stage_losses": seed_runs[0]["stage_losses"],
                "zs": {},
            }
            for key in seed_runs[0]["zs"]:
                entry = {
                    f: agg([r["zs"][key][f] for r in seed_runs])
                    for f in ("top1", "top1_chained", "top1_cov",
                              "top1_uncov", "coverage", "cos",
                              "alpha", "conf")
                }
                if "by_rel" in seed_runs[0]["zs"][key]:
                    entry["by_rel"] = {
                        rel: {f: agg([r["zs"][key]["by_rel"][rel][f]
                                      for r in seed_runs])
                              for f in ("top1", "chained", "coverage",
                                        "top1_cov")}
                        for rel in rels}
                results[name]["zs"][key] = entry
            if "gate_gamma" in seed_runs[0]:
                results[name]["gate_gamma"] = agg(
                    [r["gate_gamma"] for r in seed_runs])
                results[name]["gate_tau"] = agg(
                    [r["gate_tau"] for r in seed_runs])

            # every arm holds the SAME engram budget (lever parity)
            budgets = {r["memory_floats"] for r in seed_runs}
            assert len(budgets) == 1, f"{bname}/{name}: memory {budgets}"

            z = results[name]["zs"][proto["headline_key"]]
            tracker.log({
                f"{bname}/model/{name}/params": results[name]["params"],
                f"{bname}/model/{name}/active_params":
                    results[name]["active_params"],
                f"{bname}/model/{name}/rel_params":
                    results[name]["rel_params"],
                f"{bname}/model/{name}/memory_floats":
                    results[name]["memory_floats"],
                f"{bname}/model/{name}/rho": results[name]["rho"],
                f"{bname}/model/{name}/val_mse": results[name]["val_mse"][0],
                f"{bname}/model/{name}/val_cos": results[name]["val_cos"][0],
                f"{bname}/model/{name}/zs_guided_top1": z["top1"][0],
                f"{bname}/model/{name}/zs_guided_top1_cov": z["top1_cov"][0],
                f"{bname}/model/{name}/zs_chained_top1":
                    z["top1_chained"][0],
                f"{bname}/model/{name}/zs_coverage": z["coverage"][0],
                f"{bname}/model/{name}/acc": results[name]["acc"][0],
                f"{bname}/model/{name}/bwt": results[name]["bwt"][0],
            })
            for k in range(results[name]["R"].shape[0]):
                for j in range(results[name]["R"].shape[1]):
                    tracker.log({
                        f"{bname}/continual/{name}/R_{k + 1}_{j + 1}":
                            float(results[name]["R"][k, j])})
        return results, n_run

    # ------------------------------------------------------- execute passes
    bench_cfgs = {b: exp[b] for b in BENCHES}
    protos = {"trees": trees_proto(exp["trees"]),
              "wn18rr": wn18rr_proto(exp["wn18rr"])}

    all_results: dict[str, dict] = {}
    print("\n--- pass 1 ---")
    n_total = 0
    for bname in BENCHES:
        all_results[bname], n = run_bench(bname, bench_cfgs[bname],
                                          protos[bname])
        n_total += n
    n_expected = len(BENCHES) * len(variants) * len(seeds)
    print(f"pass 1 executed {n_total}/{n_expected} model-seeds")

    if demo:
        # --- checkpoint-resumption verification -------------------------
        # (i) stage-level resume: delete one results.json (ckpts remain),
        #     rerun -> must reload model/optimizer/memory and re-evaluate.
        tgt = next(v for v in variants if v["name"] == "sw_etem_base")
        tgt_dir = results_root / "trees" / "sw_etem_base_seed42"
        orig = all_results["trees"]["sw_etem_base"]
        (tgt_dir / "results.json").unlink()
        print("\n--- resume test: deleted trees/sw_etem_base_seed42/"
              "results.json, rerunning (must RESUME from ckpt_stage2, "
              "no retraining) ---")
        mask, minfo = build_mask(tgt["topology"], seeds[0],
                                 bench_cfgs["trees"]["topology"],
                                 bench_cfgs["trees"]["n_g"])
        flags = arm_flags(tgt, bench_cfgs["trees"]["n_g"],
                          protos["trees"]["n_relations"])
        rerun = run_one("trees", bench_cfgs["trees"], tgt, 42, tgt_dir,
                        mask, minfo, protos["trees"], flags)
        assert np.allclose(np.asarray(rerun["R"]), np.asarray(orig["R"])), \
            "resumed R must match the original run"
        assert abs(rerun["val_mse"] - orig["val_mse"][0]) < 1e-9, \
            "re-evaluated val MSE must match (weights restored exactly)"
        # (ii) full second pass: every (arm, seed) must be skipped.
        print("\n--- pass 2 (all complete -> must skip everything) ---")
        n2 = 0
        for bname in BENCHES:
            _, n = run_bench(bname, bench_cfgs[bname], protos[bname])
            n2 += n
        assert n2 == 0, f"resumption failed: {n2} re-executions"
        print(f"✓ checkpoint resumption verified: pass 2 re-executed "
              f"{n2} model-seeds")

    # ------------------------------------------------------- summary tables
    def fmt(pair):
        return f"{pair[0]:.4f}±{pair[1]:.4f}"

    for bname in BENCHES:
        bcfg = bench_cfgs[bname]
        proto = protos[bname]
        results = all_results[bname]
        hc = proto["headline_key"]
        chance = proto["chance"]
        K = len(bcfg["continual"]["schedule"])

        # --- unified table (the Stage-14 deliverable)
        print("\n" + "=" * 136)
        print(f"  UNIFIED TABLE — {bname.upper()} ({proto['label']}), "
              f"{K}-stage continual, ZS headline context t={hc}")
        print("  " + "-" * 132)
        print(f"  {'Variant':20s} {'Active Params':>13s} | {'Val MSE':>13s} | "
              f"{'Guided ZS Top-1|cov':>20s} | {'Chained ZS Top-1':>17s} | "
              f"{'Continual ACC':>13s} {'BWT':>11s}")
        print("  " + "-" * 132)
        for name, r in results.items():
            z = r["zs"][hc]
            print(f"  {name:20s} {r['active_params']:13d} | "
                  f"{fmt(r['val_mse']):>13s} | {fmt(z['top1_cov']):>20s} | "
                  f"{fmt(z['top1_chained']):>17s} | "
                  f"{fmt(r['acc']):>13s} {fmt(r['bwt']):>11s}")
        print("  " + "-" * 132)
        print(f"  {'chance':20s} {'-':>13s} | {'-':>13s} | "
              f"{chance:20.4f} | {chance:17.4f} | "
              f"{chance:13.4f} {'0.000':>11s}")
        print("  Active Params = total - (n_g^2 - mask entries) - dead "
              "dense-W_rel entries; Rel Params reported in W&B/summary.")
        print("  Guided ZS = ground-truth prefix replay; Chained ZS = the "
              "model picks its own intermediates (attractor cleanup on).")
        print("=" * 136)

        # --- table 2
        if bname == "trees":
            print("\n" + "=" * 124)
            print(f"  TABLE 2 — TREES per-relation guided vs model-chained "
                  f"ZS Top-1 (headline context t={hc})")
            print("  " + "-" * 120)
            hdr = f"  {'Variant':20s}"
            for rel in rels:
                hdr += f" {rel[:10] + ' g':>13s} {rel[:10] + ' ch':>13s}"
            print(hdr)
            print("  " + "-" * 120)
            for name, r in results.items():
                line = f"  {name:20s}"
                for rel in rels:
                    br = r["zs"][hc]["by_rel"][rel]
                    line += (f" {br['top1'][0]:>11.4f}  "
                             f"{br['chained'][0]:>11.4f}")
                print(line)
            print("  " + "-" * 120)
            print("  g = guided prefix replay, ch = model-chained "
                  "(per-relation chance ≈ 1/36 = 0.028)")
            print("=" * 124)
            tracker.log_table(
                "table/trees_by_rel",
                ["Variant"] + [f"{rel} guided" for rel in rels]
                + [f"{rel} chained" for rel in rels],
                [[n] + [round(results[n]["zs"][hc]["by_rel"][rel]["top1"][0], 4)
                        for rel in rels]
                 + [round(results[n]["zs"][hc]["by_rel"][rel]["chained"][0], 4)
                    for rel in rels]
                 for n in results],
            )
        else:
            print("\n" + "=" * 92)
            print(f"  TABLE 2 — WN18RR zero-shot raw Top-1 / coverage "
                  f"(headline context t={hc})")
            print("  " + "-" * 88)
            print(f"  {'Variant':20s} {'ZS Top-1':>13s} {'coverage':>11s} "
                  f"{'ZS Top-1|cov':>15s} {'chained':>11s} {'cos':>9s}")
            print("  " + "-" * 88)
            for name, r in results.items():
                z = r["zs"][hc]
                print(f"  {name:20s} {fmt(z['top1']):>13s} "
                      f"{fmt(z['coverage']):>11s} {fmt(z['top1_cov']):>15s} "
                      f"{fmt(z['top1_chained']):>11s} {fmt(z['cos']):>9s}")
            print("  " + "-" * 88)
            print(f"  {'chance':20s} {chance:13.4f} {'-':>11s} "
                  f"{'-':>15s} {chance:11.4f} {'-':>9s}")
            print("=" * 92)
            tracker.log_table(
                "table/wn18rr_zeroshot",
                ["Variant", "ZS Top-1", "ZS Top-1|cov", "Coverage",
                 "Chained Top-1"],
                [[n, round(r["zs"][hc]["top1"][0], 4),
                  round(r["zs"][hc]["top1_cov"][0], 4),
                  round(r["zs"][hc]["coverage"][0], 4),
                  round(r["zs"][hc]["top1_chained"][0], 4)]
                 for n, r in results.items()],
            )

        tracker.log_table(
            f"table/{bname}_unified",
            ["Variant", "Active Params", "Val MSE",
             f"Guided ZS Top-1|cov t{hc}", f"Chained ZS Top-1 t{hc}",
             "Continual ACC", "BWT"],
            [[n, r["active_params"], round(r["val_mse"][0], 4),
              round(r["zs"][hc]["top1_cov"][0], 4),
              round(r["zs"][hc]["top1_chained"][0], 4),
              round(r["acc"][0], 4), round(r["bwt"][0], 4)]
             for n, r in results.items()],
        )

        # --- W&B sweep metrics per context length
        for name, r in results.items():
            for key, z in r["zs"].items():
                tracker.log({
                    f"{bname}/zs/t{key}/{name}/guided_top1": z["top1"][0],
                    f"{bname}/zs/t{key}/{name}/guided_top1_cov":
                        z["top1_cov"][0],
                    f"{bname}/zs/t{key}/{name}/chained_top1":
                        z["top1_chained"][0],
                    f"{bname}/zs/t{key}/{name}/coverage":
                        z["coverage"][0],
                })

    # -------------------------------------------------------- visualization
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        colors = {
            "sw_etem_base": "#4CAF50",
            "sw_etem_attractor2": "#8BC34A",
            "sw_etem_attractor3": "#CDDC39",
            "sw_etem_factorized": "#00BCD4",
            "sw_etem_gk_sparse": "#FF9800",
            "sw_etem_combined": "#9C27B0",
        }
        short = {a: a.replace("sw_etem_", "") for a in colors}
        arms = [v["name"] for v in variants]
        t_res, w_res = all_results["trees"], all_results["wn18rr"]
        t_key = protos["trees"]["headline_key"]
        w_key = protos["wn18rr"]["headline_key"]
        t_chance = protos["trees"]["chance"]
        w_chance = protos["wn18rr"]["chance"]
        attractor_arms = ["sw_etem_base", "sw_etem_attractor2",
                          "sw_etem_attractor3"]

        fig, axes = plt.subplots(2, 2, figsize=(14.5, 10))

        def grouped_bar(ax, names, res, series, chance_v, title, ylab):
            """series = [(label, getter(arm) -> (mean, std), alpha, hatch)]"""
            x = np.arange(len(names))
            w = 0.36
            for i, (lab, get, al, hat) in enumerate(series):
                pairs = [get(a) for a in names]
                ax.bar(x + (i - 0.5) * w, [p[0] for p in pairs], w,
                       yerr=[p[1] for p in pairs], capsize=2,
                       alpha=al, hatch=hat,
                       color=[colors.get(a, "#333333") for a in names],
                       edgecolor="black", linewidth=0.4, label=lab)
            ax.axhline(chance_v, color="red", ls="--", lw=1.4,
                       label=f"chance ({chance_v:.4f})")
            ax.set_xticks(x)
            ax.set_xticklabels([short[a] for a in names], rotation=20,
                               ha="right", fontsize=9)
            ax.set_ylabel(ylab)
            ax.set_title(title, fontsize=10)
            ax.set_ylim(0, None)
            ax.legend(fontsize=7.5)
            ax.grid(True, alpha=0.3, axis="y")

        # (a) trees: guided vs chained across attractor_steps {0,2,3}
        grouped_bar(
            axes[0, 0], attractor_arms, t_res,
            [("Guided ZS Top-1|cov",
              lambda a: t_res[a]["zs"][t_key]["top1_cov"],
              0.95, None),
             ("Chained ZS Top-1",
              lambda a: t_res[a]["zs"][t_key]["top1_chained"],
              0.55, "//")],
            t_chance,
            "(a) Family trees — guided vs model-chained ZS Top-1\n"
            "    across attractor_steps ∈ {0, 2, 3}",
            "Top-1")

        # (b) WN18RR: guided vs chained across the 6 arms
        grouped_bar(
            axes[0, 1], arms, w_res,
            [("Guided ZS Top-1|cov",
              lambda a: w_res[a]["zs"][w_key]["top1_cov"],
              0.95, None),
             ("Chained ZS Top-1",
              lambda a: w_res[a]["zs"][w_key]["top1_chained"],
              0.55, "//")],
            w_chance,
            "(b) WN18RR — guided vs model-chained ZS link Top-1|cov\n"
            "    (6 architectural variants)",
            "Top-1")

        # (c) Active Params vs Continual ACC (Pareto, log-x)
        ax = axes[1, 0]
        for bname, res, marker, col in (
                ("trees", t_res, "^", "#2E7D32"),
                ("wn18rr", w_res, "o", "#1565C0")):
            xs = [res[a]["active_params"] for a in arms]
            ys = [res[a]["acc"][0] for a in arms]
            yerr = [res[a]["acc"][1] for a in arms]
            ax.errorbar(xs, ys, yerr=yerr, fmt=marker, ms=8, lw=0,
                        capsize=3, color=col, label=bname, alpha=0.85)
            for a, xi, yi in zip(arms, xs, ys):
                ax.annotate(short[a], (xi, yi), textcoords="offset points",
                            xytext=(6, 4), fontsize=7.5,
                            color=colors[a])
        ax.set_xscale("log")
        ax.set_xlabel("active parameters (log scale)")
        ax.set_ylabel("continual ACC (mean Top-1 after final stage)")
        ax.set_title("(c) Pareto — active params vs continual ACC\n"
                     "(full / factorized / g_top_k)", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, which="both")

        # (d) BWT across the 6 arms, both benchmarks
        ax = axes[1, 1]
        x = np.arange(len(arms))
        w = 0.36
        ax.bar(x - w / 2, [t_res[a]["bwt"][0] for a in arms], w,
               yerr=[t_res[a]["bwt"][1] for a in arms], capsize=2,
               alpha=0.9, color="#4CAF50", edgecolor="black", lw=0.4,
               label="family trees")
        ax.bar(x + w / 2, [w_res[a]["bwt"][0] for a in arms], w,
               yerr=[w_res[a]["bwt"][1] for a in arms], capsize=2,
               alpha=0.9, color="#3F51B5", edgecolor="black", lw=0.4,
               label="WN18RR")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([short[a] for a in arms], rotation=20,
                           ha="right", fontsize=9)
        ax.set_ylabel("BWT  (R[T,j] − R[j,j], mean over j)")
        ax.set_title("(d) Backward transfer — 6 architectural variants,\n"
                     "both benchmarks", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plot_path = Path("experiments/plots/step14_tem_variations.png")
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=110)
        plt.close()
        print(f"\nPlot saved: {plot_path}")
        tracker.log_artifact(plot_path)
    except ImportError:
        print("\n(matplotlib not available — skipping plot)")

    # --------------------------------------------- final W&B dump + summary
    tracker.log({
        "chance/trees": protos["trees"]["chance"],
        "chance/wn18rr": protos["wn18rr"]["chance"],
        "variations/g_top_k_frac": g_top_k_frac,
        "variations/rel_rank": rel_rank,
        "variations/trees_n_relations": protos["trees"]["n_relations"],
        "variations/wn18rr_n_relations": protos["wn18rr"]["n_relations"],
        "timing/total_seconds": time.time() - t_start,
    })
    tracker.finish()

    summary = {}
    for bname in BENCHES:
        hc = protos[bname]["headline_key"]
        summary[bname] = {
            "chance": protos[bname]["chance"],
            "headline_key": hc,
            "n_relations": protos[bname]["n_relations"],
            "models": {n: {"flags": r["flags"],
                           "active_params": r["active_params"],
                           "rho": r["rho"],
                           "rel_params": r["rel_params"],
                           "memory_floats": r["memory_floats"],
                           "val_mse": r["val_mse"][0],
                           "zs_guided_top1": r["zs"][hc]["top1"][0],
                           "zs_guided_top1_cov": r["zs"][hc]["top1_cov"][0],
                           "zs_chained_top1": r["zs"][hc]["top1_chained"][0],
                           "zs_coverage": r["zs"][hc]["coverage"][0],
                           "acc": r["acc"][0], "bwt": r["bwt"][0]}
                       for n, r in all_results[bname].items()}}
        if bname == "trees":
            summary[bname]["by_rel"] = {
                n: {rel: {"guided": r["zs"][hc]["by_rel"][rel]["top1"][0],
                          "chained": r["zs"][hc]["by_rel"][rel]["chained"][0]}
                    for rel in rels}
                for n, r in all_results[bname].items()}
    results_root.mkdir(parents=True, exist_ok=True)
    (results_root / "summary.json").write_text(json.dumps(
        to_jsonable(summary), indent=1))
    print(f"Summary written: {results_root / 'summary.json'}")

    elapsed = time.time() - t_start
    print(f"\nElapsed: {elapsed:.1f}s "
          f"({'DEMO' if demo else 'FULL'} run)")
    print("\n✓ Experiment complete.")


if __name__ == "__main__":
    main(CONFIG_PATH)
