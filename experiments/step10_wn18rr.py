# experiments/step10_wn18rr.py
"""Step 10: real WN18RR knowledge graph, K=5 continual tasks.

Stages 1-9 proved SW-ETEM on synthetic 2D grids and synthetic family
trees. This stage scales to a REAL multi-relational knowledge graph:

Data (src/data/wn18rr_continual.py)
  WN18RR (40,559 entities, 11 relations, 86,835 train triples) is
  partitioned by BFS frontier expansion into K=5 DISJOINT connected
  induced subgraphs (~1,000 entities each). Every triple becomes two
  DIRECTED edges (11 relations x {fwd, inv} = 22 directed relations) and
  walks add a `jump_reset` teleport (p_jump). 15% of each task's pairs
  are held out (BOTH directions) while non-bridge (Tarjan, recomputed
  after each removal), so the training graph stays connected and every
  held-out (u, v) keeps an ALTERNATE train path. Node observations are
  seeded i.i.d. 64-dim vectors from one global pool.

Queries (guided-path zero-shot link prediction, Stage-9 protocol)
  For every held-out directed edge (u, v): shortest train path
  u -> w1 -> ... -> p -> v, prefix [u, ..., p] (the held-out edge is
  NEVER walked), targets = held-out successors of p, merged by identical
  prefix so no two queries share an input with different targets.
  Scored by cosine argmin over the task's ~1,000 observations
  (chance = mean |targets| / n_entities ~ 0.0012).

Benchmark (8 arms x 5 seeds, one sequential run per model x seed)
  Continual   E0 -> ... -> E4, no replay. After stage k, probe every task
              j with a frozen-weight walk (t=eval_context_length) and its
              held-out link queries -> R[k][j]; ACC = mean_j R[4][j],
              BWT = 1/(K-1) sum_{j<K} (R[4,j] - R[j,j]), K = 5.
              Probes snapshot/restore the bound memory (Stage-7.5 rule).
  Zero-shot   held-out LINKS (never trained) pooled over all 5 tasks
              after the final stage, context walk t_ctx in {100, 200, 400}
              on the task train graph only.
  Validation  next-observation MSE/cosine on held-out validation walks of
              ALL 5 tasks, memory reset and re-bound ONLINE while scoring,
              final model (Stage-8 protocol).

Checkpointing (long local runs)
  Every model x seed writes results/<variant>_seed<seed>/ckpt_stage{k}.pt
  after each stage (model + optimizer + R so far) and results.json on
  completion; a re-run skips completed (variant, seed) pairs and resumes
  mid-model from the highest checkpoint.

Run `main(config_path, demo=True)` for a <60 s smoke run (mock graph, all
8 arms, 1 seed, W&B disabled) that also verifies checkpoint resumption.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

CONFIG_PATH = "configs/exp10_wn18rr.yaml"


def main(config_path: str = CONFIG_PATH, demo: bool = False) -> None:
    import sys
    sys.path.insert(0, ".")

    import numpy as np
    import torch
    import torch.nn.functional as F

    from src.data.wn18rr_continual import WN18RRContinual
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

    if demo:  # <60 s smoke run: mock graph, tiny budget, no W&B
        exp["seeds"] = [42]
        exp["data"]["use_mock_graph"] = True
        exp["data"]["entities_per_task"] = 150
        exp["data"]["n_train_trajectories"] = 4
        exp["data"]["n_val_trajectories"] = 2
        exp["data"]["traj_length"] = 12
        exp["training"]["n_epochs"] = 2
        exp["zeroshot"]["context_lengths"] = [30]
        exp["zeroshot"]["headline_context"] = 30
        exp["zeroshot"]["chained"] = False     # chained doubles query cost
        exp["continual"]["eval_context_length"] = 30
        exp["results_dir"] = "results/stage10_wn18rr_demo"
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
    ctx_lengths = zs_cfg["context_lengths"]
    headline_ctx = zs_cfg["headline_context"]
    use_chained = bool(zs_cfg.get("chained", True))
    results_dir = Path(exp["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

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
    n_nodes = [t.n_nodes for t in tasks]
    queries = [t.queries for t in tasks]
    train_by_task = {k: [tasks[k].obs[tr].to(device) for tr in
                         tasks[k].train_trajectories]
                     for k in schedule}
    val_by_task = {k: [tasks[k].obs[tr].to(device)
                       for tr in tasks[k].val_trajectories]
                   for k in val_cfg["tasks"]}

    # pooled chance = mean over queries of |targets| / n_entities(task)
    chance = float(np.mean(
        [len(q.targets) / n_nodes[k]
         for k in schedule for q in queries[k]]))

    print(f"\nData: WN18RR {dataset.metadata['source']} — "
          f"{dataset.metadata['n_entities_total']} entities, "
          f"{dataset.metadata['n_relations']} relations "
          f"({dataset.metadata['n_directed_relations']} directed + "
          f"jump_reset), {len(schedule)} tasks x "
          f"{n_nodes[0]} entities")
    print(f"  holdout {dataset.metadata['heldout_frac_actual']:.1%} "
          f"-> {dataset.metadata['queries_total']} guided-path queries "
          f"(prefix {dataset.metadata['mean_prefix_len']}, "
          f"targets {dataset.metadata['mean_targets_per_query']}, "
          f"dropped>max: {dataset.metadata['queries_dropped_too_long']})")
    print(f"Arms = {[v['name'] for v in exp['variants']]}")
    print(f"seeds = {seeds}   R-probe schedule = E{schedule[0]}"
          f"->E{schedule[-1]}, t_ctx = {ctx_lengths} "
          f"(headline {headline_ctx})")
    print(f"Chance Top-1 = {chance:.4f}   rho target = "
          f"{exp['topology']['k'] / n_g:.3f}   "
          f"results -> {results_dir}")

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
                seed=seed,
                n_random_controls=exp["topology"]["n_random_controls"],
            ).generate()
            return res.mask, {
                "mask_density": float(res.mask.sum() / res.mask.numel()),
                "sigma_sw": res.sigma_sw, "omega": res.omega, "swi": res.swi,
                "avg_degree": res.avg_degree,
            }
        raise ValueError(f"Unknown topology: {kind}")

    # ------------------------------------------------------------ walk utils
    def walk_seed(task: int, t_ctx: int, seed: int) -> int:
        # no stage/model/arm component: R[k][j] changes only with the model
        return 10000 * task + 100 * t_ctx + seed

    def score(x: torch.Tensor, targets: list[int], obs_task: torch.Tensor):
        """Top-1 = nearest of the task's observations (cosine).

        Returns (argmin node, hit, cosine to the best target).
        """
        sims = F.cosine_similarity(x[None], obs_task, dim=-1)
        s = int(sims.argmax())
        hit = int(s in targets)
        cos = max(F.cosine_similarity(x[None], obs_task[t:t + 1]).item()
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
            # walks reach 401 tokens (+ a short query prefix), so size the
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

    def train_stage(model, variant: dict, task: int, opt,
                    epoch_cb=None) -> float:
        """Train one continual stage on task `task` (no replay)."""
        seqs = train_by_task[task]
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
                                    tasks[task].obs.to(device))
                      if ep_preds else None)
                epoch_cb(ep, last_loss, tp)
        return last_loss

    # ------------------------------------------------------------- evaluation
    def evaluate_val(model, variant: dict, max_trajectories=None,
                     return_top1=False):
        """Next-observation MSE/cos (and optional Top-1) on validation walks."""
        baseline = is_baseline(variant)
        mse = cos = top1 = n = 0
        model.eval()
        with torch.no_grad():
            for k in val_cfg["tasks"]:
                seqs_k = (val_by_task[k][:max_trajectories]
                          if max_trajectories else val_by_task[k])
                for seq in seqs_k:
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
                                              tasks[k].obs.to(device))
                    n += 1
        if return_top1:
            return mse / n, cos / n, top1 / n
        return mse / n, cos / n

    # ---------------------------------------------------------- query engine
    def run_queries(model, variant: dict, task: int, walk: list[int]):
        """Run every held-out link query of `task` after the context walk.

        Returns one dict per query with the primary readout (trained gated
        formula), the pure-memory / pure-projection diagnostics, and the
        model-chained hit (model picks its own intermediate nodes).
        """
        obs_task = tasks[task].obs.to(device)
        walk_obs = obs_task[walk]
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

            for q in queries[task]:
                prefix_obs = obs_task[q.prefix]
                depth = len(q.prefix)

                if variant["name"] == "gru":
                    # --- guided: replay the ground-truth prefix
                    h = h_walk
                    for x in prefix_obs:
                        out = model.forward(x, hidden=h)
                        h = out.hidden
                    x_read = out.prediction.squeeze(0)
                    # --- chained: model picks its own intermediates
                    if use_chained:
                        h, cur, n = h_walk, obs_task[q.prefix[0]], q.prefix[0]
                        for _ in range(depth):
                            out = model.forward(cur, hidden=h)
                            h = out.hidden
                            n = int(F.cosine_similarity(
                                out.prediction.squeeze(0)[None], obs_task,
                                dim=-1).argmax())
                            cur = obs_task[n]
                        chained_hit = int(n in q.targets)
                    else:
                        chained_hit = float("nan")
                    x_pure = x_proj = x_read
                    alpha = conf = float("nan")
                    ratio = 1.0
                elif variant["name"] == "transformer":
                    seq = torch.cat([walk_obs, prefix_obs], dim=0)
                    x_read = model.forward(seq).prediction[-1]
                    if use_chained:
                        chain = torch.cat(
                            [walk_obs, obs_task[q.prefix[0:1]]], dim=0)
                        for _ in range(depth):
                            x̂ = model.forward(chain).prediction[-1]
                            n = int(F.cosine_similarity(
                                x̂[None], obs_task, dim=-1).argmax())
                            chain = torch.cat(
                                [chain, obs_task[n:n + 1]], dim=0)
                        chained_hit = int(n in q.targets)
                    else:
                        chained_hit = float("nan")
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
                    if use_chained:
                        chain = [obs_task[q.prefix[0]]]
                        for _ in range(depth):
                            model.reset_state()
                            xc = None
                            for x in chain:
                                xc = model.forward(x, bind=False)
                            n = int(F.cosine_similarity(
                                xc.x_pred[None], obs_task,
                                dim=-1).argmax())
                            chain.append(obs_task[n])
                        chained_hit = int(n in q.targets)
                    else:
                        chained_hit = float("nan")

                s, hit, cos = score(x_read, q.targets, obs_task)
                _, hit_p, _ = score(x_pure, q.targets, obs_task)
                _, hit_j, _ = score(x_proj, q.targets, obs_task)
                rows.append({
                    "depth": depth,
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
            vals = [r[key] for r in rs]
            vals = [v for v in vals
                    if not (isinstance(v, float) and np.isnan(v))]
            return float(np.mean(vals)) if vals else float("nan")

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
            "conf": mean("conf", rows),
            "ratio": mean("ratio", rows),
            "n": len(rows),
        }

    def evaluate_zs(model, variant: dict, t_ctx: int, seed: int) -> dict:
        """Zero-shot LINK evaluation, pooled over all 5 tasks."""
        rows: list[dict] = []
        for k in schedule:
            walk = dataset.make_walk(k, t_ctx, walk_seed(k, t_ctx, seed))
            rows += run_queries(model, variant, k, walk)
        return summarise(rows)

    def evaluate_r(model, variant: dict, task: int, seed: int) -> dict:
        """Continual probe: held-out link accuracy on task `task`."""
        t_ctx = cl_cfg["eval_context_length"]
        walk = dataset.make_walk(task, t_ctx, walk_seed(task, t_ctx, seed))
        return summarise(run_queries(model, variant, task, walk))

    # -------------------------------------------------------- persistence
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

    def run_one(variant: dict, seed: int, d: Path, mask, minfo) -> dict:
        """Train (or resume) one model x seed, then evaluate; save results.

        ckpt_stage{k}.pt is written after every stage k (model + optimizer
        + R-so-far), results.json marks the run complete.
        """
        name = variant["name"]
        d.mkdir(parents=True, exist_ok=True)
        model = build_placed(variant, mask, seed)
        opt = torch.optim.Adam(model.parameters(), lr=tr_cfg["lr"])

        K = len(schedule)
        R = np.zeros((K, K))
        stage_losses: list[float] = []
        curve = TrainingCurveLogger(
            tracker, name, seed,
            epochs_per_stage=int(tr_cfg["n_epochs"]),
            start_stage=0)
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
            print(f"  {name:20s} seed={seed} RESUME {ckpts[-1].name} "
                  + (f"-> continue at stage {start_stage + 1}/{K}"
                     if start_stage < K else
                     f"-> all {K} stages done, re-evaluating"))

        for k in range(start_stage, K):
            def epoch_cb(ep, loss, train_top1, _k=k):
                snap = snapshot_memory(model)
                v = evaluate_val(model, variant, max_trajectories=2,
                                 return_top1=True)
                restore_memory(model, snap)
                curve.record_val(_k, epoch=ep, val_mse=v[0], val_cos=v[1],
                                 val_top1=v[2])
                curve.record_epoch(_k, ep, train_loss=loss,
                                   train_top1=train_top1)
            stage_losses.append(train_stage(model, variant, schedule[k],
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
            torch.save({"next_stage": k + 1, "variant": name, "seed": seed,
                        "model": model.state_dict(), "opt": opt.state_dict(),
                        "R": R, "stage_losses": stage_losses},
                       d / f"ckpt_stage{k + 1}.pt")

        # --- validation (online binding, reset per trajectory)
        val_mse, val_cos = evaluate_val(model, variant)
        # --- zero-shot link eval over the held-out edges (pooled)
        zs = {t: evaluate_zs(model, variant, t, seed) for t in ctx_lengths}

        params = sum(p.numel() for p in model.parameters())
        act, rho = active_params(model, variant)
        run = {"params": params, "active_params": act, "rho": rho,
               "mask_info": minfo, "R": R, "zs": zs,
               "stage_losses": stage_losses,
               "val_mse": val_mse, "val_cos": val_cos,
               "acc": float(np.mean(R[-1, :])),
               "bwt": float(np.mean(
                   [R[-1, j] - R[j, j] for j in range(K - 1)]))}
        if not is_baseline(variant):
            run["gate_gamma"] = float(model.gate_gamma.item())
            run["gate_tau"] = float(model.gate_tau.item())

        z_head_ = zs[headline_ctx]
        curve.record_stage(K - 1, acc=run["acc"], bwt=run["bwt"],
                           zs_top1=z_head_["top1"],
                           zs_cov=z_head_["coverage"],
                           extra={"val_mse": val_mse, "val_cos": val_cos})
        curve.attach(run)
        (d / "results.json").write_text(
            json.dumps(to_jsonable(run), indent=1))

        z_head = zs[headline_ctx]
        print(f"  {name:20s} seed={seed} "
              f"loss={stage_losses[-1]:.3f} "
              f"valMSE={val_mse:.3f} valCos={val_cos:.3f} "
              f"ZS(t={headline_ctx}) top1={z_head['top1']:.4f} "
              f"cov={z_head['coverage']:.3f} "
              f"ACC={run['acc']:.4f} BWT={run['bwt']:+.4f}")
        tracker.log({
            f"seed/{name}/{seed}/val_mse": val_mse,
            f"seed/{name}/{seed}/val_cos": val_cos,
            f"seed/{name}/{seed}/zs_top1":
                z_head["top1"],
            f"seed/{name}/{seed}/zs_coverage":
                z_head["coverage"],
            f"seed/{name}/{seed}/acc": run["acc"],
            f"seed/{name}/{seed}/bwt": run["bwt"],
        })
        return run

    # ------------------------------------------------------------ run all
    variants = exp["variants"]

    def agg(vals):
        vals = [v for v in vals if not np.isnan(v)]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (
            float("nan"), float("nan"))

    ZS_SCALARS = ["top1", "top1_chained", "top1_pure", "top1_proj", "cos",
                  "coverage", "top1_cov", "top1_uncov", "alpha", "conf",
                  "ratio"]

    def load_run(d: Path) -> dict | None:
        try:
            run = json.loads((d / "results.json").read_text())
            run["zs"] = {int(t): v for t, v in run["zs"].items()}
            return run
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            return None

    def run_all() -> tuple[dict, int]:
        """Run every incomplete (variant, seed); return (results, n_run)."""
        results: dict[str, dict] = {}
        n_run = 0
        for variant in variants:
            name = variant["name"]
            baseline = is_baseline(variant)
            if baseline:
                mask, minfo = None, {"mask_density": 1.0}
            else:
                mask, minfo = build_mask(variant["topology"], seeds[0])

            seed_runs = []
            for seed in seeds:
                d = results_dir / f"{name}_seed{seed}"
                run = load_run(d)
                if run is not None:
                    print(f"  {name:20s} seed={seed} complete -> skip")
                    seed_runs.append(run)
                    continue
                seed_runs.append(run_one(variant, seed, d, mask, minfo))
                n_run += 1

            # ------------------------------------------------ aggregate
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
                "R": np.mean([np.asarray(r["R"], dtype=float)
                              for r in seed_runs], axis=0),
                "stage_losses": seed_runs[0]["stage_losses"],
            }
            for t in ctx_lengths:
                results[name]["zs"][t] = {
                    k: agg([r["zs"][t][k] for r in seed_runs])
                    for k in ZS_SCALARS}
            if not baseline:
                results[name]["gate_gamma"] = agg(
                    [r["gate_gamma"] for r in seed_runs])
                results[name]["gate_tau"] = agg(
                    [r["gate_tau"] for r in seed_runs])

            z = results[name]["zs"][headline_ctx]
            tracker.log({
                f"model/{name}/params": results[name]["params"],
                f"model/{name}/active_params":
                    results[name]["active_params"],
                f"model/{name}/rho": results[name]["rho"],
                f"model/{name}/val_mse": results[name]["val_mse"][0],
                f"model/{name}/val_cos": results[name]["val_cos"][0],
                f"model/{name}/acc": results[name]["acc"][0],
                f"model/{name}/bwt": results[name]["bwt"][0],
                f"model/{name}/zs_top1": z["top1"][0],
                f"model/{name}/zs_coverage": z["coverage"][0],
            })
        return results, n_run

    # ------------------------------------------------------- execute passes
    print("\n--- pass 1 ---")
    results, n_run = run_all()
    print(f"pass 1 executed {n_run}/{len(variants) * len(seeds)} "
          f"model-seeds")

    if demo:
        # --- checkpoint-resumption verification -------------------------
        # (i) stage-level resume: delete one results.json (ckpts remain),
        #     rerun -> must reload the model/optimizer and skip training.
        tgt = next(v for v in variants if v["name"] == "sw_etem")
        tgt_dir = results_dir / "sw_etem_seed42"
        (tgt_dir / "results.json").unlink()
        print("\n--- resume test: deleted sw_etem_seed42/results.json, "
              "rerunning (must RESUME from ckpt_stage5, no retraining) ---")
        mask, minfo = build_mask(tgt["topology"], seeds[0])
        rerun = run_one(tgt, 42, tgt_dir, mask, minfo)
        assert np.allclose(np.asarray(rerun["R"]),
                           np.asarray(results["sw_etem"]["R"])), \
            "resumed R must match the original run"
        # (ii) full second pass: every (variant, seed) must be skipped.
        print("\n--- pass 2 (all complete -> must skip everything) ---")
        _, n_run2 = run_all()
        assert n_run2 == 0, f"resumption failed: {n_run2} re-executions"
        print(f"✓ checkpoint resumption verified: pass 2 re-executed "
              f"{n_run2} model-seeds")

    # ------------------------------------------------------- summary tables
    def fmt(pair):
        return f"{pair[0]:.4f}±{pair[1]:.4f}"

    # --- Table 1: unified table (the Stage-10 deliverable)
    print("\n" + "=" * 126)
    print(f"  UNIFIED TABLE — WN18RR ({n_nodes[0]} entities/task, "
          f"K={len(schedule)} disjoint tasks, holdout "
          f"{dataset.metadata['heldout_frac_actual']:.1%}), "
          f"{len(schedule)}-stage continual (walk t="
          f"{cl_cfg['eval_context_length']}), "
          f"ZS held-out links (t={headline_ctx}, pooled 5 tasks)")
    print("  " + "-" * 122)
    print(f"  {'Model':20s} {'Active Params':>13s} {'ρ':>5s} | "
          f"{'Val MSE':>13s} {'Val Cos':>13s} | "
          f"{'ZS Link Top-1|cov':>24s} | {'Continual ACC':>14s} "
          f"{'BWT':>13s}")
    print("  " + "-" * 122)
    for name, r in results.items():
        z = r["zs"][headline_ctx]
        zs_cell = f"{fmt(z['top1'])}|{z['coverage'][0]:.3f}"
        print(f"  {name:20s} {r['active_params']:13d} {r['rho']:5.3f} | "
              f"{fmt(r['val_mse']):>13s} {fmt(r['val_cos']):>13s} | "
              f"{zs_cell:>24s} | "
              f"{fmt(r['acc']):>14s} {fmt(r['bwt']):>13s}")
    print("  " + "-" * 122)
    print(f"  {'chance':20s} {'-':>13s} {'-':>5s} | "
          f"{'-':>13s} {'-':>13s} | "
          f"{f'{chance:.4f} (mean|tgts|/n)':>24s} | {chance:14.4f} "
          f"{'0.000':>13s}")
    print("  Active Params = total − (n_g² − entries kept by the mask); "
          "ρ = kept W_a entries / n_g².")
    print("  ZS Link Top-1|cov pools the held-out-edge queries of all 5 "
          "tasks (never walked); ACC/BWT come from R[k][j].")
    print("=" * 126)

    tracker.log_table(
        "table/unified",
        ["Model", "Active Params", "rho", "Val MSE", "Val Cos",
         f"ZS Link Top-1|cov t{headline_ctx}", "Continual ACC", "BWT"],
        [[n, r["active_params"], round(r["rho"], 3),
          round(r["val_mse"][0], 4), round(r["val_cos"][0], 4),
          f"{round(r['zs'][headline_ctx]['top1'][0], 4)}"
          f"|{round(r['zs'][headline_ctx]['coverage'][0], 4)}",
          round(r["acc"][0], 4), round(r["bwt"][0], 4)]
         for n, r in results.items()],
    )

    # --- Table 2: small-world vs random-sparse, 2x2 (pattern x memory)
    print("\n" + "=" * 118)
    print("  TABLE 2 — small-world vs random-sparse, 2×2 (mask pattern × "
          "memory): does the WS pattern help on WN18RR?")
    print("  " + "-" * 114)
    print(f"  {'metric':18s} | {'rs_tem':>15s} {'sw_tem':>15s} {'Δ':>9s} "
          f"| {'rs_etem':>15s} {'sw_etem':>15s} {'Δ':>9s}")
    print("  " + "-" * 114)
    arms4 = ("random_sparse_tem", "sw_tem", "random_sparse_etem", "sw_etem")
    if all(a in results for a in arms4):
        rs_h, sw_h, rs_e, sw_e = (results[a] for a in arms4)

        def cell(v):     # agg (mean, std) pair or plain scalar
            return (f"{v[0]:.4f}±{v[1]:.4f}" if isinstance(v, tuple)
                    else f"{v:.4f}")

        def delta(a, b):
            a0 = a[0] if isinstance(a, tuple) else a
            b0 = b[0] if isinstance(b, tuple) else b
            return f"{b0 - a0:+.4f}"

        def zs(r, key):
            return r["zs"][headline_ctx][key]

        metrics = [
            ("active params", rs_h["active_params"], sw_h["active_params"],
             rs_e["active_params"], sw_e["active_params"]),
            ("rho", rs_h["rho"], sw_h["rho"], rs_e["rho"], sw_e["rho"]),
            ("Val MSE", rs_h["val_mse"], sw_h["val_mse"],
             rs_e["val_mse"], sw_e["val_mse"]),
            ("Val Cos", rs_h["val_cos"], sw_h["val_cos"],
             rs_e["val_cos"], sw_e["val_cos"]),
            (f"ZS Link Top-1 t{headline_ctx}",
             zs(rs_h, "top1"), zs(sw_h, "top1"),
             zs(rs_e, "top1"), zs(sw_e, "top1")),
            ("ZS coverage", zs(rs_h, "coverage"), zs(sw_h, "coverage"),
             zs(rs_e, "coverage"), zs(sw_e, "coverage")),
            ("Continual ACC", rs_h["acc"], sw_h["acc"],
             rs_e["acc"], sw_e["acc"]),
            ("BWT", rs_h["bwt"], sw_h["bwt"], rs_e["bwt"], sw_e["bwt"]),
        ]
        for label, a1, b1, a2, b2 in metrics:
            print(f"  {label:18s} | {cell(a1):>15s} {cell(b1):>15s} "
                  f"{delta(a1, b1):>9s} | {cell(a2):>15s} {cell(b2):>15s} "
                  f"{delta(a2, b2):>9s}")
    print("  " + "-" * 114)
    print("  Δ = sw − rs within each memory regime; both masks encode "
          "rho ≈ 0.125, so Δ isolates the PATTERN effect.")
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
            "random_sparse_etem": "#A1887F",
            "sw_etem": "#4CAF50",
            "gru": "#FF9800",
            "transformer": "#E91E63",
        }

        fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

        # (a) zero-shot link Top-1 per model
        ax = axes[0, 0]
        x = np.arange(len(names))
        ys = [results[n]["zs"][headline_ctx]["top1"][0] for n in names]
        es = [results[n]["zs"][headline_ctx]["top1"][1] for n in names]
        ax.bar(x, ys, yerr=es, capsize=3, alpha=0.9,
               color=[colors.get(n, "#333333") for n in names])
        ax.axhline(chance, color="red", ls="--", lw=1.5,
                   label=f"chance ({chance:.4f})")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("ZS link Top-1")
        ax.set_title(f"(a) Zero-shot held-out-link Top-1 "
                     f"(t={headline_ctx}, pooled 5 tasks)", fontsize=10)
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
                   label=f"chance ({chance:.4f})")
        ax.set_xlabel("Context walk length t_ctx")
        ax.set_ylabel("ZS link Top-1")
        ax.set_title("(b) Context-walk scaling (held-out links, "
                     "pooled 5 tasks)", fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

        # (c) continual retention curves E0 -> E4
        ax = axes[1, 0]
        stages = list(range(len(schedule)))
        for n in names:
            ys = [float(np.mean(results[n]["R"][k, :])) for k in stages]
            ax.plot(stages, ys, marker="o", ms=4.5,
                    color=colors.get(n, "#333333"), label=n, lw=1.5)
        ax.axhline(chance, color="red", ls="--", lw=1.5,
                   label=f"chance ({chance:.4f})")
        ax.set_xticks(stages)
        ax.set_xticklabels([f"E{k}" for k in stages])
        ax.set_xlabel("continual stage (after training on task)")
        ax.set_ylabel("mean link Top-1 over tasks")
        ax.set_title(f"(c) Continual retention E0→E{schedule[-1]} "
                     f"(walk t={cl_cfg['eval_context_length']})", fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

        # (d) small-world vs random-sparse in both memory regimes
        ax = axes[1, 1]
        if all(a in results for a in arms4):
            labels = [f"ZS Top-1 t{headline_ctx}", "coverage", "ACC"]
            bar_colors = {"random_sparse_tem": "#795548",
                          "sw_tem": "#2196F3",
                          "random_sparse_etem": "#A1887F",
                          "sw_etem": "#4CAF50"}

            def series(name):
                r = results[name]
                z = r["zs"][headline_ctx]
                return [z["top1"], z["coverage"], r["acc"]]

            x = np.arange(len(labels))
            w = 0.2
            for i, arm in enumerate(arms4):
                v = series(arm)
                ax.bar(x + (i - 1.5) * w, [q[0] for q in v], w,
                       yerr=[q[1] for q in v], capsize=2, alpha=0.9,
                       color=bar_colors[arm], label=arm)
            ax.axhline(chance, color="red", ls="--", lw=1.5,
                       label=f"chance ({chance:.4f})")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
            ax.set_ylabel("Top-1 / coverage / ACC")
            ax.set_title("(d) Small-world vs random-sparse "
                         "(both ρ = 0.125, both memory types)", fontsize=10)
            ax.set_ylim(0, None)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plot_path = Path("experiments/plots/step10_wn18rr.png")
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=110)
        plt.close()
        print(f"\nPlot saved: {plot_path}")
        tracker.log_artifact(plot_path)
    except ImportError:
        print("\n(matplotlib not available — skipping plot)")

    # --------------------------------------------- final W&B dump + summary
    for name, r in results.items():
        for t in ctx_lengths:
            z = r["zs"][t]
            log = {f"zs/t{t}/{name}/{k}": z[k][0] for k in ZS_SCALARS}
            log.update({f"zs/t{t}/{name}/{k}_std": z[k][1]
                        for k in ZS_SCALARS})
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
                 "data/metadata": json.dumps(
                     to_jsonable(dataset.metadata)),
                 "timing/total_seconds": time.time() - t_start})
    tracker.finish()

    summary = {n: {"active_params": r["active_params"],
                   "rho": r["rho"],
                   "val_mse": r["val_mse"][0], "val_cos": r["val_cos"][0],
                   "zs_top1": r["zs"][headline_ctx]["top1"][0],
                   "zs_coverage": r["zs"][headline_ctx]["coverage"][0],
                   "acc": r["acc"][0], "bwt": r["bwt"][0]}
               for n, r in results.items()}
    (results_dir / "summary.json").write_text(json.dumps(
        {"chance": chance, "headline_ctx": headline_ctx,
         "metadata": to_jsonable(dataset.metadata),
         "models": to_jsonable(summary)}, indent=1))
    print(f"Summary written: {results_dir / 'summary.json'}")

    elapsed = time.time() - t_start
    print(f"\nElapsed: {elapsed:.1f}s "
          f"({'DEMO' if demo else 'FULL'} run)")
    print("\n✓ Experiment complete.")


if __name__ == "__main__":
    main(CONFIG_PATH)
