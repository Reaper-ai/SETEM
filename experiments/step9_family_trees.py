# experiments/step9_family_trees.py
"""Step 9: non-Euclidean relational graphs — hierarchical family trees.

Stages 1-8 proved SW-ETEM on 2D spatial grids (metric structure). This
stage tests TEM's second pillar — relational generalization — on graphs
whose structure is hub-and-cluster (parents are hubs, generations are
clusters) with no embedding in a low-dimensional metric space.

Data (src/data/family_tree.py): 8 family trees, depth 4, 36 individuals
each, ONE relational algebra shared by every family; node observations are
i.i.d. pool vectors reshuffled per family (chance Top-1 = 1/36 = 0.028).
Context walks traverse only BASE relations (parent/child, spouse, sibling,
self_stay). The transitive shortcuts (grandparent, grandchild, uncle_aunt,
niece_nephew, cousin) are NEVER walked, so a model cannot read a shortcut
off the walk — it must support the target from observed base transitions.

Queries are guided-prefix transitive queries: the model receives the
ground-truth base path up to (excluding) the target and predicts the FINAL
base hop:

    grandparent:  [x, line(x)]          -> parents(line(x))   (12/family)
    uncle_aunt:   [x, line(x)]          -> siblings(line(x))  (12/family)
    cousin:       [x, line(x), s]       -> children(s)         (48/family)

grandparent/uncle_aunt would collide on the identical prefix [x, line]
(the model emits ONE next-observation per input sequence), so eligible
individuals are split between the two relations by index parity; cousin
prefixes are distinct by construction. Every shortcut (x -> target) is
verified absent from the walk graph, every prefix hop verified walkable.

Benchmark (8 arms x 3 seeds, one sequential run per model x seed —
the 7 required models plus `random_sparse_etem`, an Erdos-Renyi + engram
control added to deconfound the small-world question: without it,
`sw_etem` vs `random_sparse_tem` would mix mask pattern with memory type):

  Continual   E0 -> ... -> E5, no replay. After stage k, probe every family
              j with a frozen-weight base walk (t=200) and run its 72
              transitive queries -> R[k][j]; ACC = mean_j R[5][j],
              BWT = 1/(K-1) sum_{j<K} (R[K,j] - R[j,j]), K = 6.
              Probes snapshot/restore the bound memory (Stage-7.5 rule).

  Zero-shot   novel families E6/E7 (observations never trained on), context
              walk t_ctx in {50, 100, 200} on the BASE graph only, pooled
              -> 144 guided-prefix queries per t_ctx.

  Validation  next-observation MSE/cosine on held-out validation walks with
              the memory reset and re-bound ONLINE while scoring (bind=True)
              per family, averaged over E0..E5 (Stage-8 protocol).

Readout channels (TEM):
  primary    the trained formula (1-alpha)*project(g) + alpha*ratio*mem
  diagnostic pure memory retrieve_from_memory(g) (*_pure), pure projection
             project(g) (*_proj)
  chained    a second, stricter protocol: the model picks its OWN
             intermediate nodes (argmin over observations after each step)
             for len(prefix) hops — no ground-truth anchoring. This is the
             model genuinely composing the base path; reported per relation
             as a diagnostic of where composition breaks.

Run `main(config_path, demo=True)` for a <60 s smoke run (tiny budget,
no W&B).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

CONFIG_PATH = "configs/exp9_family_trees.yaml"


def main(config_path: str = CONFIG_PATH, demo: bool = False) -> None:
    import sys
    sys.path.insert(0, ".")

    import numpy as np
    import torch
    import torch.nn.functional as F

    from src.data.family_tree import FamilyTree
    from src.models.baselines import GRUBaseline, TransformerBaseline
    from src.models.tem_core import TEMCore
    from src.topology.small_world import SmallWorldTopology, erdos_renyi_mask
    from src.utils.tracking import (WandbTracker, TrainingCurveLogger,
                                    load_config, top1_from_obs)

    exp = load_config(config_path)
    wandb_config = load_config("configs/wandb.yaml")
    t_start = time.time()

    from src.utils.device import get_device, place
    device = get_device()

    if demo:  # <60 s smoke run: tiny budget, no W&B, all 7 arms
        exp["seeds"] = [42]
        exp["training"]["n_epochs"] = 2
        exp["data"]["n_train_trajectories"] = 4
        exp["data"]["traj_length"] = 12
        exp["data"]["n_val_trajectories"] = 2
        exp["zeroshot"]["context_lengths"] = [50]
        exp["zeroshot"]["headline_context"] = 50
        exp["continual"]["eval_context_length"] = 40
        exp["continual"]["schedule"] = [0, 1, 2]
        wandb_config = {**wandb_config, "mode": "disabled"}

    print("=" * 78)
    print(f"Experiment: {exp.get('experiment_name', 'unknown')}"
          + ("   [DEMO]" if demo else ""))
    print("=" * 78)

    tracker = WandbTracker(wandb_config, exp)

    # ------------------------------------------------------------------ data
    n_x, n_g = exp["n_x"], exp["n_g"]
    data_cfg, tr_cfg = exp["data"], exp["training"]
    tem_cfg, bas_cfg = exp["tem"], exp["baselines"]
    zs_cfg, cl_cfg, val_cfg = exp["zeroshot"], exp["continual"], exp["val"]
    seeds = exp["seeds"]
    schedule = cl_cfg["schedule"]
    zs_families = zs_cfg["test_families"]
    ctx_lengths = zs_cfg["context_lengths"]
    headline_ctx = zs_cfg["headline_context"]
    rels = zs_cfg["relations"]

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

    n_nodes = dataset.n_nodes                 # per family (36 everywhere)
    obs = dataset.observations                # per family (N, 32)
    adj_full = dataset.adjacency              # base + shortcuts
    adj_train = dataset.adjacency_train       # walkable base graph only
    queries = dataset.queries                 # per family guided-prefix qs
    train_by_env = {f: [obs[f][tr].to(device)
                        for tr in dataset.train_trajectories[f]]
                    for f in schedule}
    val_by_env = {f: [obs[f][tr].to(device)
                      for tr in dataset.val_trajectories[f]]
                  for f in val_cfg["families"]}

    chance = 1.0 / float(np.mean(n_nodes))
    print(f"\nData: {len(n_nodes)} families x {n_nodes[0]} individuals "
          f"(depth {data_cfg['depth']}), {len(queries[0])} transitive "
          f"queries/family {dataset.metadata['query_counts']}")
    print(f"Arms = {[v['name'] for v in exp['variants']]}")
    print(f"seeds = {seeds}   ZS families = E{zs_families[0]}"
          f"..E{zs_families[-1]} (pooled), R-probe schedule = {schedule}")
    print(f"Chance Top-1 = {chance:.3f}   rho target = "
          f"{exp['topology']['k'] / n_g:.3f}")

    # ---------------------------------------------------------------- masks
    def build_mask(kind: str, seed: int):
        if kind == "dense":
            return None, {"mask_density": 1.0}
        if kind == "random":
            m = erdos_renyi_mask(n_g, exp["topology"]["k"], seed=seed)
            return m, {"mask_density": float(m.sum() / m.numel())}
        if kind == "small_world":
            res = SmallWorldTopology(
                n=n_g, k=exp["topology"]["k"], beta=exp["topology"]["beta"],
                seed=seed, n_random_controls=exp["topology"]["n_random_controls"],
            ).generate()
            return res.mask, {
                "mask_density": float(res.mask.sum() / res.mask.numel()),
                "sigma_sw": res.sigma_sw, "omega": res.omega, "swi": res.swi,
                "avg_degree": res.avg_degree,
            }
        raise ValueError(f"Unknown topology: {kind}")

    # ------------------------------------------------------------ walk utils
    def make_walk(adj: torch.Tensor, length: int, seed: int) -> list[int]:
        """Seeded random walk on `adj`; identical for every model at a seed."""
        rng = np.random.RandomState(seed)
        s = int(rng.randint(0, adj.shape[0]))
        walk = [s]
        for _ in range(length - 1):
            nb = torch.where(adj[walk[-1]] > 0)[0].tolist()
            walk.append(nb[int(rng.randint(0, len(nb)))])
        return walk

    def walk_seed(env: int, t_ctx: int, seed: int) -> int:
        # no stage/model/arm component: R[k][j] changes only with the model
        return 10000 * env + 100 * t_ctx + seed

    def score(x: torch.Tensor, targets: list[int], obs_env: torch.Tensor):
        """Top-1 = nearest of the family's observations (cosine).

        Returns (argmin node, hit, cosine to the best target).
        """
        sims = F.cosine_similarity(x[None], obs_env, dim=-1)
        s = int(sims.argmax())
        hit = int(s in targets)
        cos = max(F.cosine_similarity(x[None], obs_env[t:t + 1]).item()
                  for t in targets)
        return s, hit, cos

    # ------------------------------------------------------------ model utils
    def snapshot_memory(model) -> dict | None:
        """Copy of the bound memory, so probes cannot perturb training."""
        if not hasattr(model, "memory"):            # GRU / Transformer
            return None
        mem = model.memory
        if hasattr(mem, "M"):                       # HebbianMemory
            return {"kind": "hebbian", "M": mem.M.clone(), "step": mem.step}
        return {"kind": "engram", "E": mem.E.clone(),                # Engram
                "active": mem.active_mask.clone(),
                "ages": mem.slot_ages.clone(),
                "counts": mem.slot_counts.clone(), "step": mem.step}

    def restore_memory(model, snap: dict | None) -> None:
        if snap is None:
            return
        mem = model.memory
        if snap["kind"] == "hebbian":
            mem.M.copy_(snap["M"])
            mem.step = snap["step"]
        else:
            mem.E.copy_(snap["E"])
            mem.active_mask.copy_(snap["active"])
            mem.slot_ages.copy_(snap["ages"])
            mem.slot_counts.copy_(snap["counts"])
            mem.step = snap["step"]

    def is_baseline(variant: dict) -> bool:
        return variant["name"] in ("gru", "transformer")

    def build_model(variant: dict, mask, seed: int):
        torch.manual_seed(seed)
        if variant["name"] == "gru":
            return GRUBaseline(n_x=n_x, hidden_dim=bas_cfg["hidden_dim"])
        if variant["name"] == "transformer":
            # walks reach 201 tokens (+ a short query prefix), so size the
            # positional-encoding buffer for it
            return TransformerBaseline(
                n_x=n_x, d_model=bas_cfg["d_model"], nhead=bas_cfg["nhead"],
                num_layers=bas_cfg["num_layers"],
                max_seq_len=bas_cfg.get("max_seq_len", 512),
            )
        return TEMCore(
            n_g=n_g, n_x=n_x, memory_type=variant["memory"],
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
        )

    def build_placed(variant: dict, mask, seed: int):
        return place(build_model(variant, mask, seed), device)

    def active_params(model, variant: dict) -> tuple[int, float]:
        """(active parameters, rho) — dead W_a entries do not count."""
        total = sum(p.numel() for p in model.parameters())
        if is_baseline(variant):
            return int(total), 1.0
        active_wa = float(model.S.sum().item())
        rho = active_wa / (n_g * n_g)
        return int(total - (n_g * n_g - active_wa)), rho

    def train_stage(model, variant: dict, env: int, opt,
                    epoch_cb=None) -> float:
        """Train one continual stage on family `env` (no replay)."""
        seqs = train_by_env[env]
        baseline = is_baseline(variant)
        last_loss = 0.0
        for ep in range(tr_cfg["n_epochs"]):
            model.train()
            epoch_loss = 0.0
            ep_preds, ep_tgts = [], []
            for seq in seqs:
                opt.zero_grad()
                if baseline:
                    if variant["name"] == "gru":
                        preds, _ = model.forward_sequence(seq)
                        loss = F.mse_loss(preds[:-1], seq[1:])
                    else:
                        out = model.forward(seq)
                        preds = out.prediction
                        loss = F.mse_loss(preds[:-1], seq[1:])
                    if epoch_cb is not None:
                        ep_preds.append(preds[:-1].detach())
                        ep_tgts.append(seq[1:].detach())
                else:
                    model.reset_state()
                    total = torch.zeros(1, device=device)
                    last = None
                    for t in range(len(seq) - 1):
                        out = model.forward(seq[t], bind=True)
                        last = F.mse_loss(out.x_pred, seq[t + 1])
                        if epoch_cb is not None:
                            ep_preds.append(out.x_pred.detach())
                            ep_tgts.append(seq[t + 1].detach())
                        total = total + last
                    loss = (last if not tem_cfg["full_sequence_loss"]
                            else total / (len(seq) - 1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               tr_cfg["grad_clip"])
                opt.step()
                epoch_loss += loss.item()
            last_loss = epoch_loss / len(seqs)
            if epoch_cb is not None:
                tp = (top1_from_obs(torch.cat(ep_preds),
                                    torch.cat(ep_tgts),
                                    obs[env].to(device))
                      if ep_preds else None)
                epoch_cb(ep, last_loss, tp)
        return last_loss

    # ------------------------------------------------------------- evaluation
    def evaluate_val(model, variant: dict, max_trajectories=None,
                     return_top1=False):
        """Next-observation MSE/cos on validation walks (online binding)."""
        baseline = is_baseline(variant)
        mse = cos = top1 = n = 0
        model.eval()
        with torch.no_grad():
            for env in val_cfg["families"]:
                seqs_e = (val_by_env[env][:max_trajectories]
                          if max_trajectories else val_by_env[env])
                for seq in seqs_e:
                    if baseline:
                        if variant["name"] == "gru":
                            preds, _ = model.forward_sequence(seq)
                            preds = preds[:-1]
                        else:
                            preds = model.forward(seq).prediction[:-1]
                        tgts = seq[1:]
                    else:
                        model.reset_memory()
                        preds, tgts = [], []
                        for t in range(len(seq) - 1):
                            out = model.forward(seq[t], bind=True)
                            preds.append(out.x_pred)
                            tgts.append(seq[t + 1])
                        preds = torch.stack(preds)
                        tgts = torch.stack(tgts)
                    mse += F.mse_loss(preds, tgts).item()
                    cos += F.cosine_similarity(
                        preds, tgts, dim=-1).mean().item()
                    if return_top1:
                        top1 += top1_from_obs(preds, tgts,
                                              obs[env].to(device))
                    n += 1
        if return_top1:
            return mse / n, cos / n, top1 / n
        return mse / n, cos / n

    # ---------------------------------------------------------- query engine
    def run_queries(model, variant: dict, env: int, walk: list[int]):
        """Run every transitive query of family `env` after the context walk.

        Returns one dict per query with the primary readout (trained gated
        formula), the pure-memory / pure-projection diagnostics, and the
        model-chained hit (model picks its own intermediate nodes).
        """
        obs_env = obs[env].to(device)
        walk_obs = obs_env[walk]
        walk_edges = set(zip(walk[:-1], walk[1:]))
        baseline = is_baseline(variant)
        rows = []

        with torch.no_grad():
            if baseline:
                if variant["name"] == "gru":
                    # stream the walk ONCE; queries continue from h_walk
                    _, h_walk = model.forward_sequence(walk_obs)
                    h_walk = h_walk.view(1, 1, -1)
            else:
                # TEM: adapt online by binding during the walk
                model.reset_memory()
                for x in walk_obs:
                    model.forward(x, bind=True)

            for q in queries[env]:
                prefix_obs = obs_env[q.prefix]
                depth = len(q.prefix)

                if variant["name"] == "gru":
                    # --- guided: replay the ground-truth prefix
                    h = h_walk
                    for x in prefix_obs:
                        out = model.forward(x, hidden=h)
                        h = out.hidden
                    x_read = out.prediction.squeeze(0)
                    # --- chained: model picks its own intermediates
                    h, cur, n = h_walk, obs_env[q.prefix[0]], q.prefix[0]
                    for _ in range(depth):
                        out = model.forward(cur, hidden=h)
                        h = out.hidden
                        n = int(F.cosine_similarity(
                            out.prediction.squeeze(0)[None], obs_env,
                            dim=-1).argmax())
                        cur = obs_env[n]
                    chained_hit = int(n in q.targets)
                    x_pure = x_proj = x_read
                    alpha = conf = float("nan")
                    ratio = 1.0
                elif variant["name"] == "transformer":
                    seq = torch.cat([walk_obs, prefix_obs], dim=0)
                    x_read = model.forward(seq).prediction[-1]
                    chain = torch.cat(
                        [walk_obs, obs_env[q.prefix[0:1]]], dim=0)
                    for _ in range(depth):
                        x̂ = model.forward(chain).prediction[-1]
                        n = int(F.cosine_similarity(
                            x̂[None], obs_env, dim=-1).argmax())
                        chain = torch.cat([chain, obs_env[n:n + 1]], dim=0)
                    chained_hit = int(n in q.targets)
                    x_pure = x_proj = x_read
                    alpha = conf = float("nan")
                    ratio = 1.0
                else:
                    # --- TEM: guided = replay prefix with carried state
                    model.reset_state()
                    out = None
                    for x in prefix_obs:
                        out = model.forward(x, bind=False)
                    x_read = out.x_pred
                    x_pure = model.retrieve_from_memory(out.g_t)
                    x_proj = model.project(out.g_t)
                    meta = out.metadata
                    a = meta.get("gate_alpha")
                    alpha = float(a.item()) if a is not None else float("nan")
                    conf = float(meta["confidence"].item())
                    ratio = float(meta.get("scale_ratio", 1.0))
                    # --- chained: model picks its own intermediates
                    chain = [obs_env[q.prefix[0]]]
                    for _ in range(depth):
                        model.reset_state()
                        xc = None
                        for x in chain:
                            xc = model.forward(x, bind=False)
                        n = int(F.cosine_similarity(
                            xc.x_pred[None], obs_env, dim=-1).argmax())
                        chain.append(obs_env[n])
                    chained_hit = int(n in q.targets)

                s, hit, cos = score(x_read, q.targets, obs_env)
                _, hit_p, _ = score(x_pure, q.targets, obs_env)
                _, hit_j, _ = score(x_proj, q.targets, obs_env)
                rows.append({
                    "rel": q.rel, "depth": depth,
                    "hit": hit, "hit_chained": chained_hit,
                    "hit_pure": hit_p, "hit_proj": hit_j,
                    "cos": cos,
                    "covered": any((q.prefix[-1], t) in walk_edges
                                   for t in q.targets),
                    "alpha": alpha, "conf": conf, "ratio": ratio,
                })
        return rows

    def summarise(rows: list[dict]) -> dict:
        cov = [r for r in rows if r["covered"]]
        unc = [r for r in rows if not r["covered"]]

        def mean(key, rs):
            return float(np.mean([r[key] for r in rs])) if rs else float("nan")

        by_rel = {}
        for rel in rels:
            rs = [r for r in rows if r["rel"] == rel]
            rc = [r for r in rs if r["covered"]]
            by_rel[rel] = {
                "top1": mean("hit", rs),
                "chained": mean("hit_chained", rs),
                "coverage": len(rc) / len(rs) if rs else float("nan"),
                "top1_cov": mean("hit", rc),
                "n": len(rs),
            }

        return {
            "top1": mean("hit", rows),
            "top1_chained": mean("hit_chained", rows),
            "top1_pure": mean("hit_pure", rows),
            "top1_proj": mean("hit_proj", rows),
            "cos": mean("cos", rows),
            "coverage": len(cov) / len(rows) if rows else float("nan"),
            "top1_cov": mean("hit", cov),
            "top1_uncov": mean("hit", unc),
            "alpha": mean("alpha", rows),
            "alpha_cov": mean("alpha", cov),
            "alpha_uncov": mean("alpha", unc),
            "conf": mean("conf", rows),
            "ratio": mean("ratio", rows),
            "by_rel": by_rel,
            "samples": {
                "alpha": [r["alpha"] for r in rows],
                "hit": [r["hit"] for r in rows],
                "covered": [r["covered"] for r in rows],
            },
        }

    def evaluate_zs(model, variant: dict, t_ctx: int, seed: int) -> dict:
        """Zero-shot evaluation, pooled over the novel families E6/E7."""
        rows: list[dict] = []
        for env in zs_families:
            walk = make_walk(adj_train[env], t_ctx, walk_seed(env, t_ctx, seed))
            rows += run_queries(model, variant, env, walk)
        return summarise(rows)

    def evaluate_r(model, variant: dict, env: int, seed: int) -> dict:
        """Continual probe: transitive-query accuracy on family `env`."""
        t_ctx = cl_cfg["eval_context_length"]
        walk = make_walk(adj_train[env], t_ctx, walk_seed(env, t_ctx, seed))
        return summarise(run_queries(model, variant, env, walk))

    # ------------------------------------------------------------ run all
    variants = exp["variants"]
    results: dict[str, dict] = {}

    def agg(vals):
        vals = [v for v in vals if not np.isnan(v)]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (
            float("nan"), float("nan"))

    ZS_SCALARS = ["top1", "top1_chained", "top1_pure", "top1_proj", "cos",
                  "coverage", "top1_cov", "alpha", "alpha_cov",
                  "alpha_uncov", "conf", "ratio"]
    REL_SCALARS = ["top1", "chained", "coverage", "top1_cov"]

    for variant in variants:
        name = variant["name"]
        baseline = is_baseline(variant)
        if baseline:
            mask, minfo = None, {"mask_density": 1.0}
        else:
            mask, minfo = build_mask(variant["topology"], seeds[0])

        seed_runs = []
        for seed in seeds:
            model = build_placed(variant, mask, seed)
            opt = torch.optim.Adam(model.parameters(), lr=tr_cfg["lr"])

            # --- sequential continual training with R probes after each
            # stage. Probes reset/bind memory, so snapshot the bound memory
            # and restore it: measurement must not perturb training.
            K = len(schedule)
            R = np.zeros((K, K))
            stage_losses = []
            curve = TrainingCurveLogger(
                tracker, name, seed,
                epochs_per_stage=int(tr_cfg["n_epochs"]))
            for k, env in enumerate(schedule):
                def epoch_cb(ep, loss, train_top1, _k=k):
                    snap = snapshot_memory(model)
                    v = evaluate_val(model, variant,
                                     max_trajectories=2,
                                     return_top1=True)
                    restore_memory(model, snap)
                    curve.record_val(_k, epoch=ep, val_mse=v[0], val_cos=v[1],
                                     val_top1=v[2])
                    curve.record_epoch(_k, ep, train_loss=loss,
                                       train_top1=train_top1)
                stage_losses.append(train_stage(model, variant, env,
                                                opt, epoch_cb=epoch_cb))
                model.eval()
                mem_before = snapshot_memory(model)
                for j, env_j in enumerate(schedule):
                    R[k, j] = evaluate_r(model, variant, env_j, seed)["top1"]
                restore_memory(model, mem_before)
                curve.record_stage(k, r_row=list(R[k]),
                                   acc=float(np.mean(R[k])),
                                   bwt=(float(R[k, k - 1] - R[k - 1, k - 1])
                                        if k > 0 else None))

            # --- validation (online binding, reset per trajectory)
            val_mse, val_cos = evaluate_val(model, variant)

            # --- zero-shot on the novel families E6/E7 (pooled)
            zs = {t: evaluate_zs(model, variant, t, seed)
                  for t in ctx_lengths}

            params = sum(p.numel() for p in model.parameters())
            act, rho = active_params(model, variant)
            run = {"params": params, "active_params": act, "rho": rho,
                   "mask_info": minfo, "R": R, "zs": zs,
                   "stage_losses": stage_losses,
                   "val_mse": val_mse, "val_cos": val_cos,
                   "acc": float(np.mean(R[-1, :])),
                   "bwt": float(np.mean(
                       [R[-1, j] - R[j, j] for j in range(K - 1)]))}
            if not baseline:
                run["gate_gamma"] = float(model.gate_gamma.item())
                run["gate_tau"] = float(model.gate_tau.item())
            z_head = zs[headline_ctx]
            curve.record_stage(K - 1, acc=run["acc"], bwt=run["bwt"],
                               zs_top1=z_head["top1"],
                               zs_cov=z_head["coverage"],
                               extra={"val_mse": val_mse,
                                      "val_cos": val_cos})
            curve_dir = Path("results/stage9_family_trees") / "curves"
            curve_dir.mkdir(parents=True, exist_ok=True)
            (curve_dir / f"{name}_seed{seed}.json").write_text(
                json.dumps(curve.records, indent=1))
            seed_runs.append(run)
            print(f"  {name:20s} seed={seed} "
                  f"loss={stage_losses[-1]:.3f} "
                  f"valMSE={val_mse:.3f} valCos={val_cos:.3f} "
                  f"ZS(t={headline_ctx}) top1={z_head['top1']:.3f} "
                  f"chained={z_head['top1_chained']:.3f} "
                  f"(cov={z_head['coverage']:.2f}) "
                  f"ACC={run['acc']:.3f} BWT={run['bwt']:+.3f}")

        # ---------------------------------------------------- aggregate
        results[name] = {
            "variant": variant,
            "params": seed_runs[0]["params"],
            "active_params": seed_runs[0]["active_params"],
            "rho": seed_runs[0]["rho"],
            "mask_info": minfo,
            "val_mse": agg([r["val_mse"] for r in seed_runs]),
            "val_cos": agg([r["val_cos"] for r in seed_runs]),
            "acc": agg([r["acc"] for r in seed_runs]),
            "bwt": agg([r["bwt"] for r in seed_runs]),
            "zs": {},
            "R": np.mean([r["R"] for r in seed_runs], axis=0),
            "stage_losses": seed_runs[0]["stage_losses"],
        }
        for t in ctx_lengths:
            entry = {k: agg([r["zs"][t][k] for r in seed_runs])
                     for k in ZS_SCALARS}
            entry["by_rel"] = {
                rel: {k: agg([r["zs"][t]["by_rel"][rel][k]
                              for r in seed_runs]) for k in REL_SCALARS}
                for rel in rels}
            results[name]["zs"][t] = entry
        if not baseline:
            results[name]["gate_gamma"] = agg(
                [r["gate_gamma"] for r in seed_runs])
            results[name]["gate_tau"] = agg(
                [r["gate_tau"] for r in seed_runs])

        tracker.log({
            f"model/{name}/params": results[name]["params"],
            f"model/{name}/active_params": results[name]["active_params"],
            f"model/{name}/rho": results[name]["rho"],
            f"model/{name}/val_mse": results[name]["val_mse"][0],
            f"model/{name}/val_cos": results[name]["val_cos"][0],
            f"model/{name}/acc": results[name]["acc"][0],
            f"model/{name}/bwt": results[name]["bwt"][0],
            f"model/{name}/zs_top1":
                results[name]["zs"][headline_ctx]["top1"][0],
            f"model/{name}/zs_top1_chained":
                results[name]["zs"][headline_ctx]["top1_chained"][0],
            f"model/{name}/zs_coverage":
                results[name]["zs"][headline_ctx]["coverage"][0],
        })

    # ------------------------------------------------------- summary tables
    def fmt(pair):
        return f"{pair[0]:.3f}±{pair[1]:.3f}"

    # --- Table 1: unified table (the Stage-9 deliverable)
    print("\n" + "=" * 116)
    print(f"  UNIFIED TABLE — family trees (36 individuals, depth 4), "
          f"{len(schedule)}-stage continual (walk t="
          f"{cl_cfg['eval_context_length']}), "
          f"ZS transitive (t={headline_ctx}, pooled E6+E7)")
    print("  " + "-" * 112)
    print(f"  {'Model':20s} {'Active Params':>13s} {'ρ':>5s} | "
          f"{'Val MSE':>13s} {'Val Cos':>13s} | "
          f"{'ZS Transitive Top-1':>20s} | {'Continual ACC':>14s} "
          f"{'BWT':>13s}")
    print("  " + "-" * 112)
    for name, r in results.items():
        print(f"  {name:20s} {r['active_params']:13d} {r['rho']:5.3f} | "
              f"{fmt(r['val_mse']):>13s} {fmt(r['val_cos']):>13s} | "
              f"{fmt(r['zs'][headline_ctx]['top1']):>20s} | "
              f"{fmt(r['acc']):>14s} {fmt(r['bwt']):>13s}")
    print("  " + "-" * 112)
    print(f"  {'chance (1/36)':20s} {'-':>13s} {'-':>5s} | "
          f"{'-':>13s} {'-':>13s} | {'-':>20s} | {chance:14.3f} "
          f"{'0.000':>13s}")
    print("  Active Params = total − (n_g² − entries kept by the mask); "
          "ρ = kept W_a entries / n_g².")
    print("  ZS Transitive Top-1 pools E6+E7 (144 guided-prefix queries); "
          "ACC/BWT come from R[k][j].")
    print("=" * 116)

    tracker.log_table(
        "table/unified",
        ["Model", "Active Params", "rho", "Val MSE", "Val Cos",
         f"ZS Transitive Top-1 t{headline_ctx}", "Continual ACC", "BWT"],
        [[n, r["active_params"], round(r["rho"], 3),
          round(r["val_mse"][0], 4), round(r["val_cos"][0], 4),
          round(r["zs"][headline_ctx]["top1"][0], 4),
          round(r["acc"][0], 4), round(r["bwt"][0], 4)]
         for n, r in results.items()],
    )

    # --- Table 2: per-relation transitive breakdown
    print("\n" + "=" * 124)
    print(f"  TABLE 2 — per-relation transitive breakdown "
          f"(t={headline_ctx}, pooled E6+E7; chained = model picks its own "
          f"intermediate nodes)")
    print("  " + "-" * 120)
    print(f"  {'Model':20s} | {'grandparent':>13s} {'uncle_aunt':>13s} "
          f"{'cousin':>13s} | {'coverage':>9s} {'chained':>9s} "
          f"{'pure mem':>10s} {'proj':>8s}")
    print("  " + "-" * 120)
    for name, r in results.items():
        z = r["zs"][headline_ctx]
        cells = " ".join(
            f"{fmt(z['by_rel'][rel]['top1']):>13s}" for rel in rels)
        print(f"  {name:20s} | {cells} | {z['coverage'][0]:9.3f} "
              f"{fmt(z['top1_chained']):>9s} {fmt(z['top1_pure']):>10s} "
              f"{fmt(z['top1_proj']):>8s}")
    print("  " + "-" * 120)
    print(f"  {'chance (1/36)':20s} | {chance:13.3f} {chance:13.3f} "
          f"{chance:13.3f} | {'-':>9s} {'-':>9s} {'-':>10s} {'-':>8s}")
    print("  per-relation coverage / Top-1|cov are logged to W&B under "
          "zs/<t>/<model>/rel_*.")
    print("=" * 124)

    tracker.log_table(
        "table/by_relation",
        ["Model"] + [f"Top-1 {r}" for r in rels] +
        ["coverage", "chained Top-1", "pure mem Top-1", "proj Top-1"],
        [[n] + [round(r["zs"][headline_ctx]["by_rel"][rel]["top1"][0], 4)
                for rel in rels] +
         [round(r["zs"][headline_ctx]["coverage"][0], 4),
          round(r["zs"][headline_ctx]["top1_chained"][0], 4),
          round(r["zs"][headline_ctx]["top1_pure"][0], 4),
          round(r["zs"][headline_ctx]["top1_proj"][0], 4)]
         for n, r in results.items()],
    )

    # --- Table 3: small-world vs random-sparse, 2x2 (pattern x memory)
    print("\n" + "=" * 118)
    print("  TABLE 3 — small-world vs random-sparse, 2×2 (mask pattern × "
          "memory): does the WS pattern help at fixed memory?")
    print("  " + "-" * 114)
    print(f"  {'metric':18s} | {'rs_tem':>15s} {'sw_tem':>15s} {'Δ':>9s} "
          f"| {'rs_etem':>15s} {'sw_etem':>15s} {'Δ':>9s}")
    print("  " + "-" * 114)
    arms4 = ("random_sparse_tem", "sw_tem", "random_sparse_etem", "sw_etem")
    if all(a in results for a in arms4):
        rs_h, sw_h, rs_e, sw_e = (results[a] for a in arms4)

        def cell(v):     # agg (mean, std) pair or plain scalar
            return (f"{v[0]:.3f}±{v[1]:.3f}" if isinstance(v, tuple)
                    else f"{v:.3f}")

        def delta(a, b):
            a0 = a[0] if isinstance(a, tuple) else a
            b0 = b[0] if isinstance(b, tuple) else b
            return f"{b0 - a0:+.3f}"

        def zs(r, key, rel=None):
            z = r["zs"][headline_ctx]
            return z["by_rel"][rel][key] if rel else z[key]

        metrics = [
            ("active params", rs_h["active_params"], sw_h["active_params"],
             rs_e["active_params"], sw_e["active_params"]),
            ("rho", rs_h["rho"], sw_h["rho"], rs_e["rho"], sw_e["rho"]),
            ("Val MSE", rs_h["val_mse"], sw_h["val_mse"],
             rs_e["val_mse"], sw_e["val_mse"]),
            ("Val Cos", rs_h["val_cos"], sw_h["val_cos"],
             rs_e["val_cos"], sw_e["val_cos"]),
            (f"ZS Top-1 t{headline_ctx}",
             zs(rs_h, "top1"), zs(sw_h, "top1"),
             zs(rs_e, "top1"), zs(sw_e, "top1")),
            ("ZS chained", zs(rs_h, "top1_chained"), zs(sw_h, "top1_chained"),
             zs(rs_e, "top1_chained"), zs(sw_e, "top1_chained")),
            ("Continual ACC", rs_h["acc"], sw_h["acc"],
             rs_e["acc"], sw_e["acc"]),
            ("BWT", rs_h["bwt"], sw_h["bwt"], rs_e["bwt"], sw_e["bwt"]),
        ] + [(f"ZS {rel}",
              zs(rs_h, "top1", rel), zs(sw_h, "top1", rel),
              zs(rs_e, "top1", rel), zs(sw_e, "top1", rel))
             for rel in rels]
        for label, a1, b1, a2, b2 in metrics:
            print(f"  {label:18s} | {cell(a1):>15s} {cell(b1):>15s} "
                  f"{delta(a1, b1):>9s} | {cell(a2):>15s} {cell(b2):>15s} "
                  f"{delta(a2, b2):>9s}")
    print("  " + "-" * 114)
    print("  Δ = sw − rs within each memory regime; both masks encode "
          "rho ≈ 0.125, so Δ isolates the PATTERN effect. random_sparse_etem "
          "was added\n  beyond the 7 required arms to deconfound the "
          "original sw_etem-vs-random_sparse_tem gap (which mixed memory "
          "type\n  with mask pattern).")
    print("=" * 118)

    # -------------------------------------------------------- visualization
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = list(results.keys())
        colors = {
            "vanilla_tem": "#9E9E9E",
            "random_sparse_tem": "#795548",
            "sw_tem": "#2196F3",
            "engram_tem": "#00BCD4",
            "sw_etem": "#4CAF50",
            "gru": "#FF9800",
            "transformer": "#E91E63",
        }
        rel_colors = {"grandparent": "#1565C0",
                      "uncle_aunt": "#EF6C00",
                      "cousin": "#2E7D32"}

        fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

        # (a) transitive zero-shot Top-1 by relation type (grouped bars)
        ax = axes[0, 0]
        x = np.arange(len(names))
        w = 0.25
        for i, rel in enumerate(rels):
            ys = [results[n]["zs"][headline_ctx]["by_rel"][rel]["top1"][0]
                  for n in names]
            es = [results[n]["zs"][headline_ctx]["by_rel"][rel]["top1"][1]
                  for n in names]
            ax.bar(x + (i - 1) * w, ys, w, yerr=es, capsize=2,
                   color=rel_colors[rel], alpha=0.9, label=rel)
        ax.axhline(chance, color="red", ls="--", lw=1.5,
                   label=f"chance ({chance:.3f})")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("ZS transitive Top-1")
        ax.set_title("(a) Transitive zero-shot Top-1 by relation type "
                     f"(t={headline_ctx}, pooled E6+E7)", fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

        # (b) context-walk scaling curve
        ax = axes[0, 1]
        for n in names:
            ys = [results[n]["zs"][t]["top1"][0] for t in ctx_lengths]
            es = [results[n]["zs"][t]["top1"][1] for t in ctx_lengths]
            ax.errorbar(ctx_lengths, ys, yerr=es, marker="o",
                        color=colors.get(n, "#333333"), label=n,
                        capsize=2, lw=1.4, ms=5)
        ax.axhline(chance, color="red", ls="--", lw=1.5,
                   label=f"chance ({chance:.3f})")
        ax.set_xlabel("Context walk length t_ctx")
        ax.set_ylabel("ZS transitive Top-1")
        ax.set_title("(b) Context-walk scaling (base walks, pooled E6+E7)",
                     fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

        # (c) continual retention curves E0 -> E5
        ax = axes[1, 0]
        stages = list(range(len(schedule)))
        for n in names:
            ys = [float(np.mean(results[n]["R"][k, :])) for k in stages]
            ax.plot(stages, ys, marker="o", ms=4.5,
                    color=colors.get(n, "#333333"), label=n, lw=1.5)
        ax.axhline(chance, color="red", ls="--", lw=1.5,
                   label=f"chance ({chance:.3f})")
        ax.set_xticks(stages)
        ax.set_xticklabels([f"E{k}" for k in stages])
        ax.set_xlabel("continual stage (after training on family)")
        ax.set_ylabel("mean transitive Top-1 over families")
        ax.set_title(f"(c) Continual retention E0→E{schedule[-1]} "
                     f"(walk t={cl_cfg['eval_context_length']})", fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

        # (d) small-world vs random-sparse in both memory regimes
        ax = axes[1, 1]
        arms4 = ["random_sparse_tem", "sw_tem",
                 "random_sparse_etem", "sw_etem"]
        if all(a in results for a in arms4):
            labels = rels + ["ZS pooled", "ACC"]
            bar_colors = {"random_sparse_tem": "#795548",
                          "sw_tem": "#2196F3",
                          "random_sparse_etem": "#A1887F",
                          "sw_etem": "#4CAF50"}

            def series(name):
                r = results[name]
                z = r["zs"][headline_ctx]
                return ([z["by_rel"][rel]["top1"] for rel in rels]
                        + [z["top1"], r["acc"]])

            x = np.arange(len(labels))
            w = 0.2
            for i, arm in enumerate(arms4):
                v = series(arm)
                ax.bar(x + (i - 1.5) * w, [q[0] for q in v], w,
                       yerr=[q[1] for q in v], capsize=2, alpha=0.9,
                       color=bar_colors[arm], label=arm)
            ax.axhline(chance, color="red", ls="--", lw=1.5,
                       label=f"chance ({chance:.3f})")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
            ax.set_ylabel("Top-1 / ACC")
            ax.set_title("(d) Small-world vs random-sparse "
                         "(both ρ = 0.125, both memory types)", fontsize=10)
            ax.set_ylim(0, None)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plot_path = Path("experiments/plots/step9_family_trees.png")
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=110)
        plt.close()
        print(f"\nPlot saved: {plot_path}")
        tracker.log_artifact(plot_path)
    except ImportError:
        print("\n(matplotlib not available — skipping plot)")

    # ----------------------------------------------------- final W&B dump
    for name, r in results.items():
        for t in ctx_lengths:
            z = r["zs"][t]
            log = {f"zs/t{t}/{name}/{k}": z[k][0] for k in ZS_SCALARS}
            log.update({f"zs/t{t}/{name}/{k}_std": z[k][1]
                        for k in ZS_SCALARS})
            for rel in rels:
                for k in REL_SCALARS:
                    log[f"zs/t{t}/{name}/rel_{rel}_{k}"] = \
                        z["by_rel"][rel][k][0]
            tracker.log(log)
        for k in range(len(schedule)):
            for j in range(len(schedule)):
                tracker.log({
                    f"continual/{name}/R_{k + 1}_{j + 1}":
                        float(r["R"][k, j]),
                })
        if "gate_gamma" in r:
            tracker.log({f"gate/{name}/gamma": r["gate_gamma"][0],
                         f"gate/{name}/tau": r["gate_tau"][0]})
    tracker.log({"chance/top1": chance,
                 "topology/target_rho": exp["topology"]["k"] / n_g,
                 "timing/total_seconds": time.time() - t_start})
    tracker.finish()

    elapsed = time.time() - t_start
    print(f"\nElapsed: {elapsed:.1f}s "
          f"({'DEMO' if demo else 'FULL'} run)")
    print("\n✓ Experiment complete.")


if __name__ == "__main__":
    main(CONFIG_PATH)
