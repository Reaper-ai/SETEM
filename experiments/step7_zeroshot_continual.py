# experiments/step7_zeroshot_continual.py
"""Step 7: Zero-shot held-out-edge generalization + continual retention.

Evaluates every Stage-6 model (5 TEM variants + GRU + Transformer, 3 seeds
each) on the two cognitive hypotheses that i.i.d. validation loss cannot
measure. Both evaluations come out of ONE sequential training run per
model/seed:

  Continual (E0 -> E1 -> E2, no replay)
      After each stage k, probe every env j with a frozen-weight context
      walk and query the 8 held-out edges -> matrix R[k][j]. From the final
      row:  ACC = mean_j R[2][j]
            BWT = 1/(K-1) * sum_{j<K} (R[K,j] - R[j,j])   (K = 3)

  Zero-shot (novel env E3, never trained on)
      Context walk of t_ctx in {10, 20, 40} steps in E3 (sensory labels
      completely unseen), gradients frozen, only online adaptation allowed
      (bind=True for TEM, context window for GRU/Transformer). Then query
      directly across the held-out edges: feed x_u, read out the model's
      answer, nearest-neighbour over the 25 room observations -> Top-1 and
      cosine similarity with x_v.

Two walk conditions are run SIDE BY SIDE:

  strict    (literal spec protocol) - walk on adjacency_train, so the held-
      out edge (u->v) is never traversed anywhere: not in training (the
      Stage-1 split removed it) and not in the walk. The target transition
      is unobservable and the rooms are random vectors with no geometric
      structure to infer it from -> information-theoretic chance
      (Top-1 = 1/25 = 0.04, cos = 0). Probes confirmed every model scores
      chance here; this is a measurement of the task, not of the models.
  revealed  (online-binding control) - walk on the full adjacency, so
      held-out edges may be traversed during the walk and bound into
      memory. Accuracy is then coverage x retrieval-skill and does
      discriminate models.

Readout channels (each model queried through its designated knowledge
store, per the spec's framing "online memory binding for TEM; context
window for GRU/Transformer"):
  TEM variants  -> pure memory retrieval retrieve_from_memory(g(x_u))
                   (the trained formula x_hat = W_out g + lambda*mem is
                   scored too and logged as *_direct; it collapses to
                   chance because the W_out term drowns the memory hint)
  GRU           -> prediction after streaming the walk + x_u
  Transformer    -> last-position prediction over [walk, x_u]

HIT PROVENANCE (printed with Table 1): because observations are reshuffled
per env, a held-out transition in the eval env's label space can still be a
legal trained transition in training env k's label space. Every strict hit
is therefore attributed to the training-env vector-transition map that
explains it (env_map_explains). Hits dominated by the LAST continual stage
= memorized vector transitions + weight recency, not zero-shot structural
generalization.
"""

from __future__ import annotations

from pathlib import Path

CONFIG_PATH = "configs/exp7_zeroshot_continual.yaml"


def main(config_path: str = CONFIG_PATH) -> None:
    import sys
    sys.path.insert(0, ".")

    import numpy as np
    import torch
    import torch.nn.functional as F

    from src.data.tiny_grid_world import TinyGridWorld
    from src.models.tem_core import TEMCore
    from src.models.baselines import GRUBaseline, TransformerBaseline
    from src.topology.small_world import SmallWorldTopology, erdos_renyi_mask
    from src.utils.tracking import WandbTracker, load_config

    exp = load_config(config_path)
    wandb_config = load_config("configs/wandb.yaml")

    from src.utils.device import get_device, place
    device = get_device()

    print("=" * 78)
    print(f"Experiment: {exp.get('experiment_name', 'unknown')}")
    print("=" * 78)

    tracker = WandbTracker(wandb_config, exp)

    # ------------------------------------------------------------------ data
    n_x, n_g = exp["n_x"], exp["n_g"]
    data_cfg, tr_cfg = exp["data"], exp["training"]
    tem_cfg, bas_cfg = exp["tem"], exp["baselines"]
    zs_cfg, cl_cfg = exp["zeroshot"], exp["continual"]
    seeds = exp["seeds"]
    conditions = exp["conditions"]
    n_states = data_cfg["grid_size"] ** 2

    dataset = TinyGridWorld(
        grid_size=data_cfg["grid_size"],
        n_envs=data_cfg["n_envs"],
        obs_dim=n_x,
        heldout_frac=data_cfg["heldout_frac"],
        seed=data_cfg["seed"],
        traj_length=data_cfg["traj_length"],
        n_train_trajectories=data_cfg["n_train_trajectories"],
        n_val_trajectories=data_cfg["n_val_trajectories"],
    ).generate()

    obs = dataset.observations                     # (n_envs, 25, n_x)
    adj_full = dataset.adjacency
    adj_train = dataset.adjacency_train
    heldout = dataset.heldout_edges                # (8, 2)
    perms = dataset.env_permutations               # per-env label reshuffle
    schedule = cl_cfg["schedule"]                  # [0, 1, 2]
    zs_env = zs_cfg["test_env"]
    ctx_lengths = zs_cfg["context_lengths"]
    headline_ctx = zs_cfg["headline_context"]

    # queries: both directions of every held-out edge
    queries: list[tuple[int, int]] = []
    for u, v in heldout.tolist():
        queries += [(u, v), (v, u)]
    neighbors = [
        set(torch.where(adj_full[s] > 0)[0].tolist()) for s in range(n_states)
    ]

    # per-env training sequences (state walks are shared, labels reshuffled)
    train_by_env = {
        e: [obs[e][t].to(device) for t in dataset.train_trajectories]
        for e in range(data_cfg["n_envs"])
    }

    chance = 1.0 / n_states
    print(f"\nData: {n_states} states, {len(heldout)} held-out edges "
          f"({len(queries)} directed queries), {len(schedule)} continual "
          f"stages + ZS env E{zs_env}")
    print(f"Chance Top-1 = {chance:.3f}   conditions = {conditions}")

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
            }
        raise ValueError(f"Unknown topology: {kind}")

    # ------------------------------------------------------------ walk utils
    def make_walk(adj: torch.Tensor, length: int, seed: int) -> list[int]:
        """Seeded random walk on `adj`; identical for every model at a seed."""
        rng = np.random.RandomState(seed)
        s = int(rng.randint(0, n_states))
        walk = [s]
        for _ in range(length - 1):
            nb = torch.where(adj[walk[-1]] > 0)[0].tolist()
            walk.append(nb[int(rng.randint(0, len(nb)))])
        return walk

    def walk_seed(env: int, t_ctx: int, seed: int) -> int:
        # no stage/model component: R[k][j] changes only with the model
        return 10000 * env + 100 * t_ctx + seed

    def score(x: torch.Tensor, u: int, v: int, obs_env: torch.Tensor):
        """Top-1 = nearest of the 25 room observations (cosine)."""
        sims = F.cosine_similarity(x[None], obs_env, dim=-1)
        s = int(sims.argmax())
        cos = F.cosine_similarity(x[None], obs_env[v:v + 1]).item()
        return s, int(s == v), int(s in neighbors[u]), cos

    # --- hit provenance: which training-env vector-transition map explains a
    # predicted state? Because observations are reshuffled per env, a held-out
    # transition in env j's label space can still be a legal trained transition
    # in env k's label space -> memorized cross-env vector map, not
    # zero-shot structural generalization.
    def env_map_explains(u: int, s_pred: int, env: int, k: int) -> bool:
        inv_env = torch.argsort(perms[env])   # base index -> eval-env state
        inv_k = torch.argsort(perms[k])
        r_u = int(inv_k[perms[env][u]])       # env-k state with u's vector
        for sp in torch.where(adj_train[r_u] > 0)[0].tolist():
            if int(inv_env[perms[k][sp]]) == s_pred:
                return True
        return False

    # ------------------------------------------------------------ model utils
    def snapshot_memory(model) -> dict | None:
        """Copy of the bound memory, so probes cannot perturb training."""
        if not hasattr(model, "memory"):            # GRU / Transformer
            return None
        mem = model.memory
        if hasattr(mem, "M"):                       # HebbianMemory
            return {"kind": "hebbian", "M": mem.M.clone(), "step": mem.step}
        return {"kind": "engram", "E": mem.E.clone(),                 # Engram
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
            return TransformerBaseline(
                n_x=n_x, d_model=bas_cfg["d_model"], nhead=bas_cfg["nhead"],
                num_layers=bas_cfg["num_layers"],
            )
        return TEMCore(
            n_g=n_g, n_x=n_x, memory_type=variant["memory"],
            topology_mask=mask, gamma=tem_cfg["gamma"],
            engram_slots=tem_cfg["engram_slots"],
            engram_k_wta=tem_cfg["engram_k_wta"],
            engram_beta=tem_cfg["engram_beta"],
            bind_mode=tem_cfg["bind_mode"],
            memory_hint_weight=tem_cfg["memory_hint_weight"],
            normalize_pred=tem_cfg["normalize_pred"],
            readout_mode=tem_cfg.get("readout_mode", "fixed"),
            seed=seed,
        )

    def build_placed(variant: dict, mask, seed: int):
        return place(build_model(variant, mask, seed), device)

    def train_stage(model, variant: dict, env: int, opt) -> float:
        """Train one continual stage on `env` (no replay of earlier envs)."""
        seqs = train_by_env[env]
        baseline = is_baseline(variant)
        last_loss = 0.0
        for _ in range(tr_cfg["n_epochs"]):
            model.train()
            epoch_loss = 0.0
            for seq in seqs:
                opt.zero_grad()
                if baseline:
                    if variant["name"] == "gru":
                        preds, _ = model.forward_sequence(seq)
                        loss = F.mse_loss(preds[:-1], seq[1:])
                    else:
                        out = model.forward(seq)
                        loss = F.mse_loss(out.prediction[:-1], seq[1:])
                else:
                    model.reset_state()
                    total = torch.zeros(1, device=device)
                    last = None
                    for t in range(len(seq) - 1):
                        out = model.forward(seq[t], bind=True)
                        last = F.mse_loss(out.x_pred, seq[t + 1])
                        total = total + last
                    loss = (last if not tem_cfg["full_sequence_loss"]
                            else total / (len(seq) - 1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               tr_cfg["grad_clip"])
                opt.step()
                epoch_loss += loss.item()
            last_loss = epoch_loss / len(seqs)
        return last_loss

    # ------------------------------------------------------------- evaluation
    def run_queries(model, variant: dict, env: int, walk: list[int]):
        """Query every held-out edge after the context walk.

        Returns one dict per directed query with both readout channels.
        """
        obs_env = obs[env].to(device)
        walk_obs = obs_env[walk]
        walk_edges = set(zip(walk[:-1], walk[1:]))
        baseline = is_baseline(variant)
        rows = []

        with torch.no_grad():
            if not baseline:
                # TEM: adapt online by binding during the walk
                model.reset_memory()
                for x in walk_obs:
                    model.forward(x, bind=True)

            for u, v in queries:
                if baseline:
                    if variant["name"] == "gru":
                        model.forward_sequence(walk_obs)   # resets hidden
                        x_read = model.forward(obs_env[u]).prediction.squeeze(0)
                    else:
                        seq = torch.cat([walk_obs, obs_env[u:u + 1]], dim=0)
                        x_read = model.forward(seq).prediction[-1]
                    x_direct = x_read
                else:
                    # TEM: reset the recurrent state (memory kept), then
                    # read the bound memory with cue g(x_u)
                    model.reset_state()
                    out = model.forward(obs_env[u], bind=False)
                    x_read = model.retrieve_from_memory(out.g_t)
                    x_direct = out.x_pred

                s, hit, nbr, cos = score(x_read, u, v, obs_env)
                s_d, hit_d, _, cos_d = score(x_direct, u, v, obs_env)
                rows.append({
                    "hit": hit, "hit_direct": hit_d, "nbr": nbr,
                    "cos": cos, "cos_direct": cos_d,
                    "covered": (u, v) in walk_edges,
                    "u": u, "v": v, "pred": s,
                    # which training-env vector map explains the prediction?
                    "maps": [k for k in schedule
                             if env_map_explains(u, s, env, k)],
                })
        return rows

    def summarise(rows: list[dict]) -> dict:
        cov = [r for r in rows if r["covered"]]
        unc = [r for r in rows if not r["covered"]]
        hits = [r for r in rows if r["hit"]]

        def mean(key, rs):
            return float(np.mean([r[key] for r in rs])) if rs else float("nan")

        # provenance of strict-condition hits (memorized cross-env maps)
        hit_maps = {k: sum(1 for r in hits if k in r["maps"])
                    for k in schedule}
        expl_maps = {k: sum(1 for r in rows if k in r["maps"])
                     for k in schedule}
        hit_none = sum(1 for r in hits if not r["maps"])

        return {
            "top1": mean("hit", rows),
            "top1_direct": mean("hit_direct", rows),
            "cos": mean("cos", rows),
            "cos_direct": mean("cos_direct", rows),
            "nbr": mean("nbr", rows),
            "coverage": len(cov) / len(rows),
            "top1_cov": mean("hit", cov),
            "top1_uncov": mean("hit", unc),
            "n_hits": len(hits),
            "hit_maps": hit_maps,          # hits explained by env-k map
            "expl_maps": expl_maps,        # queries explainable by env-k map
            "hit_none": hit_none,          # hits with no explaining map
        }

    def evaluate_seed(model, variant: dict, env: int, t_ctx: int,
                      condition: str, seed: int) -> dict:
        adj = adj_train if condition == "strict" else adj_full
        walk = make_walk(adj, t_ctx, walk_seed(env, t_ctx, seed))
        return summarise(run_queries(model, variant, env, walk))

    # ------------------------------------------------------------ run all
    variants = exp["variants"]
    results: dict[str, dict] = {}

    def agg(vals):
        return float(np.mean(vals)), float(np.std(vals))

    for variant in variants:
        name = variant["name"]
        baseline = is_baseline(variant)
        if baseline:
            mask, minfo = None, {"mask_density": 1.0}
        elif variant["topology"] in ("dense",):
            mask, minfo = build_mask("dense", seeds[0])
        else:
            mask, minfo = build_mask(variant["topology"], seeds[0])

        seed_runs = []
        for seed in seeds:
            model = build_placed(variant, mask, seed)
            opt = torch.optim.Adam(model.parameters(), lr=tr_cfg["lr"])

            # --- sequential continual training with R probes after each stage
            # Probes reset/bind memory (run_queries), so snapshot the bound
            # memory and restore it: measurement must not perturb training.
            # (g_t/_prev_g need no isolation — training resets them at the
            # start of every sequence.)
            R = {c: np.zeros((len(schedule), len(schedule)))
                 for c in conditions}
            stage_losses = []
            for k, env in enumerate(schedule):
                stage_losses.append(train_stage(model, variant, env, opt))
                model.eval()
                mem_before = snapshot_memory(model)
                for j, env_j in enumerate(schedule):
                    for c in conditions:
                        m = evaluate_seed(model, variant, env_j,
                                          cl_cfg["eval_context_length"],
                                          c, seed)
                        R[c][k, j] = m["top1"]
                restore_memory(model, mem_before)

            # --- zero-shot evaluation on the novel env E3
            zs = {c: {} for c in conditions}
            for t_ctx in ctx_lengths:
                for c in conditions:
                    zs[c][t_ctx] = evaluate_seed(model, variant, zs_env,
                                                 t_ctx, c, seed)

            # --- metrics for this seed
            params = sum(p.numel() for p in model.parameters())
            run = {"params": params, "mask_info": minfo,
                   "R": R, "zs": zs, "stage_losses": stage_losses,
                   "acc": {}, "bwt": {}}
            K = len(schedule)
            for c in conditions:
                run["acc"][c] = float(np.mean(R[c][-1, :]))
                run["bwt"][c] = float(np.mean(
                    [R[c][-1, j] - R[c][j, j] for j in range(K - 1)]))
            seed_runs.append(run)

            print(f"  {name:18s} seed={seed} "
                  f"loss={stage_losses[-1]:.3f} "
                  f"ZS(t={headline_ctx}) strict="
                  f"{zs['strict'][headline_ctx]['top1']:.3f} "
                  f"revealed={zs['revealed'][headline_ctx]['top1']:.3f}"
                  f"(cov={zs['revealed'][headline_ctx]['coverage']:.2f}) "
                  f"ACC_s={run['acc']['strict']:.3f} "
                  f"ACC_r={run['acc']['revealed']:.3f}")

        # ---------------------------------------------------- aggregate
        results[name] = {
            "params": seed_runs[0]["params"],
            "mask_info": minfo,
            "zs": {}, "acc": {}, "bwt": {},
            "R": {c: np.mean([r["R"][c] for r in seed_runs], axis=0)
                  for c in conditions},
        }
        for c in conditions:
            results[name]["acc"][c] = agg([r["acc"][c] for r in seed_runs])
            results[name]["bwt"][c] = agg([r["bwt"][c] for r in seed_runs])
            results[name]["zs"][c] = {}
            for t_ctx in ctx_lengths:
                zs_t = [r["zs"][c][t_ctx] for r in seed_runs]
                entry = {}
                for key in ["top1", "top1_direct", "cos", "nbr",
                            "coverage", "top1_cov"]:
                    vals = [z[key] for z in zs_t]
                    vals = [v for v in vals if not np.isnan(v)]
                    entry[key] = agg(vals) if vals else (float("nan"),
                                                         float("nan"))
                results[name]["zs"][c][t_ctx] = entry

        # strict-hit provenance, summed over seeds at the headline context
        zs_head = [r["zs"]["strict"][headline_ctx] for r in seed_runs]
        results[name]["hit_maps"] = {
            k: sum(z["hit_maps"][k] for z in zs_head) for k in schedule}
        results[name]["expl_maps"] = {
            k: sum(z["expl_maps"][k] for z in zs_head) for k in schedule}
        results[name]["n_hits"] = sum(z["n_hits"] for z in zs_head)
        results[name]["hit_none"] = sum(z["hit_none"] for z in zs_head)

        tracker.log({
            f"model/{name}/params": results[name]["params"],
            **{f"model/{name}/mask_density":
               results[name]["mask_info"].get("mask_density", 1.0)},
            **{f"model/{name}/acc_{c}": results[name]["acc"][c][0]
               for c in conditions},
            **{f"model/{name}/bwt_{c}": results[name]["bwt"][c][0]
               for c in conditions},
        })

    # ------------------------------------------------------- summary tables
    def fmt(pair):
        return f"{pair[0]:.3f}±{pair[1]:.3f}"

    print("\n" + "=" * 96)
    print("  TABLE 1 — spec protocol (STRICT walk: held-out edges never "
          f"traversed), t_ctx={headline_ctx}")
    print("  " + "-" * 92)
    print(f"  {'Model':18s} {'Params':>7s} {'ρ':>5s} | {'ZS Top-1 Acc':>14s} "
          f"| {'ZS Cos':>14s} | {'Continual ACC':>14s} | {'BWT':>14s}")
    print("  " + "-" * 92)
    for name, r in results.items():
        zs = r["zs"]["strict"][headline_ctx]
        print(f"  {name:18s} {r['params']:7d} "
              f"{r['mask_info'].get('mask_density', 1.0):5.3f} | "
              f"{fmt(zs['top1']):>14s} {fmt(zs['cos']):>14s} | "
              f"{fmt(r['acc']['strict']):>14s} {fmt(r['bwt']['strict']):>14s}")
    print("  " + "-" * 92)
    print(f"  chance (1/25)      {'-':>7s} {'-':>5s} | {chance:14.3f} "
          f"| {'0.000':>14s} | {chance:14.3f} | {'0.000':>14s}")
    print("=" * 96)

    # --- strict-hit provenance: do baseline hits come from memorized
    # cross-env vector-transition maps (weight recency) rather than
    # zero-shot structural generalization?
    map_cols = " ".join(f"{'E' + str(k) + ' map':>9s}" for k in schedule)
    expl_cols = "/".join(f"E{k}" for k in schedule)
    print("\n" + "=" * 88)
    print("  STRICT hit provenance — which training-env vector map explains "
          "each hit (t_ctx=" + str(headline_ctx) + ", summed over seeds)")
    print("  " + "-" * 84)
    print(f"  {'Model':18s} {'hits':>5s} | {map_cols} {'none':>6s} | "
          f"{'explainable ' + expl_cols:>21s}")
    print("  " + "-" * 84)
    for name, r in results.items():
        hm, em = r["hit_maps"], r["expl_maps"]
        expl = "/".join(str(em[k]) for k in schedule)
        print(f"  {name:18s} {r['n_hits']:5d} | " +
              " ".join(f"{hm[k]:9d}" for k in schedule) +
              f" {r['hit_none']:6d} | {expl:>21s}")
    print("  " + "-" * 84)
    last_k = schedule[-1]
    print(f"  Read: E{last_k} is the LAST continual stage — dominance of the "
          f"E{last_k} map indicates memorized")
    print("  vector transitions with weight recency, not zero-shot generalization.")
    print("=" * 88)

    c0, c1, c2 = ctx_lengths[0], ctx_lengths[1], headline_ctx
    print("\n" + "=" * 112)
    print("  TABLE 2 — online-binding control (REVEALED walk: held-out edges "
          "may be traversed during the context walk)")
    print("  " + "-" * 108)
    print(f"  {'Model':18s} {'Params':>7s} {'ρ':>5s} | "
          f"{'ZS t' + str(c0):>9s} {'ZS t' + str(c1):>9s} "
          f"{'ZS t' + str(c2):>9s} | "
          f"{'cov t' + str(c2):>8s} {'Top1|cov':>9s} | {'ACC':>13s} {'BWT':>13s}")
    print("  " + "-" * 108)
    for name, r in results.items():
        z10 = r["zs"]["revealed"][c0]["top1"]
        z20 = r["zs"]["revealed"][c1]["top1"]
        z40 = r["zs"]["revealed"][headline_ctx]
        cov = z40["coverage"]
        cov_s = f"{cov[0]:.3f}" if not np.isnan(cov[0]) else "-"
        tc = z40["top1_cov"]
        tc_s = f"{tc[0]:.3f}" if not np.isnan(tc[0]) else "-"
        print(f"  {name:18s} {r['params']:7d} "
              f"{r['mask_info'].get('mask_density', 1.0):5.3f} | "
              f"{fmt(z10):>9s} {fmt(z20):>9s} {fmt(z40['top1']):>9s} | "
              f"{cov_s:>8s} {tc_s:>9s} | "
              f"{fmt(r['acc']['revealed']):>13s} {fmt(r['bwt']['revealed']):>13s}")
    print("  " + "-" * 108)
    print(f"  chance (1/25)      {'-':>7s} {'-':>5s} | "
          f"{chance:9.3f} {chance:9.3f} {chance:9.3f} | "
          f"{'-':>8s} {'-':>9s} | {chance:13.3f} {'0.000':>13s}")
    print("=" * 112)

    # -------------------------------------------------------- visualization
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = list(results.keys())
        colors = ["#9E9E9E", "#2196F3", "#00BCD4", "#4CAF50",
                  "#FF9800", "#E91E63", "#7E57C2"]

        fig, axes = plt.subplots(2, 2, figsize=(14, 9))

        # Panel 1: ZS Top-1 vs context length, strict
        for i, n in enumerate(names):
            ys = [results[n]["zs"]["strict"][t]["top1"][0] for t in ctx_lengths]
            err = [results[n]["zs"]["strict"][t]["top1"][1]
                   for t in ctx_lengths]
            axes[0, 0].errorbar(ctx_lengths, ys, yerr=err, marker="o",
                                color=colors[i % len(colors)], label=n,
                                capsize=2, lw=1.4)
        axes[0, 0].axhline(chance, color="red", ls="--", lw=1.5,
                           label=f"chance ({chance:.2f})")
        axes[0, 0].set_xlabel("Context walk length t_ctx")
        axes[0, 0].set_ylabel("Zero-shot Top-1 accuracy")
        axes[0, 0].set_title("Zero-shot held-out-edge retrieval — STRICT "
                             "(never traversed)")
        axes[0, 0].set_ylim(-0.02, max(0.17, chance * 4))
        axes[0, 0].legend(fontsize=7, ncol=2)
        axes[0, 0].grid(True, alpha=0.3)

        # Panel 2: ZS Top-1 vs context length, revealed
        for i, n in enumerate(names):
            ys = [results[n]["zs"]["revealed"][t]["top1"][0]
                  for t in ctx_lengths]
            err = [results[n]["zs"]["revealed"][t]["top1"][1]
                   for t in ctx_lengths]
            axes[0, 1].errorbar(ctx_lengths, ys, yerr=err, marker="o",
                                color=colors[i % len(colors)], label=n,
                                capsize=2, lw=1.4)
        # dotted (same colour): accuracy restricted to queries the walk
        # actually covered — where online binding has signal
        for i, n in enumerate(names):
            ys = [results[n]["zs"]["revealed"][t]["top1_cov"][0]
                  for t in ctx_lengths]
            axes[0, 1].plot(ctx_lengths, ys, marker="s", ls=":",
                            color=colors[i % len(colors)], lw=1.1, alpha=0.8)
        axes[0, 1].plot([], [], ls=":", marker="s", color="gray",
                        label="dotted = Top-1|covered queries")
        axes[0, 1].axhline(chance, color="red", ls="--", lw=1.5,
                           label=f"chance ({chance:.2f})")
        axes[0, 1].set_xlabel("Context walk length t_ctx")
        axes[0, 1].set_ylabel("Zero-shot Top-1 accuracy")
        axes[0, 1].set_title("Zero-shot held-out-edge retrieval — REVEALED "
                             "(online binding)")
        axes[0, 1].legend(fontsize=7, ncol=2)
        axes[0, 1].grid(True, alpha=0.3)

        # Panel 3: continual ACC, strict vs revealed
        x = np.arange(len(names))
        w = 0.36
        acc_s = [results[n]["acc"]["strict"][0] for n in names]
        acc_r = [results[n]["acc"]["revealed"][0] for n in names]
        axes[1, 0].bar(x - w / 2, acc_s, w, label="strict", color="#9E9E9E")
        axes[1, 0].bar(x + w / 2, acc_r, w, label="revealed",
                       color="#2196F3")
        axes[1, 0].axhline(chance, color="red", ls="--", lw=1.5,
                           label=f"chance ({chance:.2f})")
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        axes[1, 0].set_ylabel("Continual ACC (final row mean)")
        axes[1, 0].set_title("Continual learning — average held-out-edge "
                             "accuracy")
        axes[1, 0].legend(fontsize=8)
        axes[1, 0].grid(True, alpha=0.3, axis="y")

        # Panel 4: BWT, strict vs revealed
        bwt_s = [results[n]["bwt"]["strict"][0] for n in names]
        bwt_r = [results[n]["bwt"]["revealed"][0] for n in names]
        axes[1, 1].bar(x - w / 2, bwt_s, w, label="strict", color="#9E9E9E")
        axes[1, 1].bar(x + w / 2, bwt_r, w, label="revealed", color="#2196F3")
        axes[1, 1].axhline(0.0, color="red", ls="--", lw=1.5, label="BWT=0")
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        axes[1, 1].set_ylabel("Backward transfer BWT")
        axes[1, 1].set_title("Continual learning — backward transfer")
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plot_path = Path("experiments/plots/step7_zeroshot_continual.png")
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=110)
        plt.close()
        print(f"\nPlot saved: {plot_path}")
        tracker.log_artifact(plot_path)
    except ImportError:
        print("\n(matplotlib not available — skipping plot)")

    # ----------------------------------------------------- final W&B dump
    for name, r in results.items():
        for c in conditions:
            for t in ctx_lengths:
                zs = r["zs"][c][t]
                tracker.log({
                    f"zs/{c}/t{t}/{name}/top1": zs["top1"][0],
                    f"zs/{c}/t{t}/{name}/top1_std": zs["top1"][1],
                    f"zs/{c}/t{t}/{name}/cos": zs["cos"][0],
                    f"zs/{c}/t{t}/{name}/coverage": zs["coverage"][0],
                    f"zs/{c}/t{t}/{name}/top1_cov": zs["top1_cov"][0],
                    f"zs/{c}/t{t}/{name}/top1_direct": zs["top1_direct"][0],
                    f"zs/{c}/t{t}/{name}/any_neighbour": zs["nbr"][0],
                })
            for k in range(len(schedule)):
                for j in range(len(schedule)):
                    tracker.log({
                        f"continual/{c}/{name}/R_{k + 1}_{j + 1}":
                            float(r["R"][c][k, j]),
                    })
        for k in schedule:
            tracker.log({
                f"provenance/{name}/hits_explained_by_E{k}":
                    r["hit_maps"][k],
                f"provenance/{name}/queries_explainable_by_E{k}":
                    r["expl_maps"][k],
            })
        tracker.log({f"provenance/{name}/strict_hits_total": r["n_hits"],
                     f"provenance/{name}/strict_hits_unexplained":
                         r["hit_none"]})
    tracker.log({"chance/top1": chance, "chance/any_neighbour":
                 float(np.mean([len(nb) for nb in neighbors]) / n_states)})

    tracker.finish()
    print("\n✓ Experiment complete.")


if __name__ == "__main__":
    main(CONFIG_PATH)
