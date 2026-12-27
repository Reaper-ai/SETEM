# experiments/step8_grid10x10_scale.py
"""Step 8: scale SW-ETEM to the 10x10 grid — sparsity savings + MLP head.

Stages 1-7.5 all ran on the 5x5 toy grid (25 states, n_g=32, obs_dim=16).
This stage answers three questions the toy grid could not:

  1. SCALE      Does the recipe survive a 4x larger problem?
                10x10 grid = 100 states, 180 edges (36 held out -> 72
                directed queries, chance 1/100), obs_dim=32, n_g=128,
                8 environments: E0..E5 = continual schedule, E6..E7 = two
                novel envs for zero-shot (pooled).

  2. SPARSITY   Is the small-world mask still an efficiency win at scale?
                topology k=16 -> rho = k/n = 16/128 = 0.125 (the ER control
                has E[rho] = k/(n-1) * (n-1)/n = 0.125 as well), so 87.5% of
                W_a is structurally zero. The unified table reports ACTIVE
                parameters (total - dead W_a entries) next to rho, i.e. the
                parameter/FLOP saving the sparse arms actually bank.

  3. PROJECTION Is the structural branch better off nonlinear? Every TEM arm
                uses the Stage-7.5 headline readout (gated + scale_match),
                and the decoder is either the linear W_out g (Stages 4-7.5)
                or a compact 2-layer GELU head (proj_type="mlp"):
                    engram_tem_mlp  vs  engram_tem
                    sw_etem_mlp     vs  sw_etem
                Those two pairs are the ONLY difference between arms, so the
                MLP effect is read off directly.

Benchmark (one sequential training run per model x seed, 3 seeds x 9 arms):

  Continual   E0 -> E1 -> ... -> E5, no replay. After stage k, probe every
              env j with a frozen-weight context walk (t=200) and query the
              36 held-out edges -> R[k][j];  ACC = mean_j R[5][j],
              BWT = 1/(K-1) * sum_{j<K} (R[K,j] - R[j,j]), K = 6.
              R probes run the REVEALED walk only: Stage 7 established that
              the strict walk is information-theoretic chance (1/100), so
              re-running it for 6 stages would only cost time.

  Zero-shot   novel env E6 / E7 (sensory labels never trained on), context
              walk t_ctx in {50, 100, 200}, both walk conditions:
                  strict    = walk on adjacency_train (held-out edges never
                              traversed) -> chance, a measurement of the task
                  revealed  = walk on the full adjacency (online binding)
              Pooled over E6+E7 -> 144 directed queries per (t_ctx, condition).

  Validation  next-observation MSE / cosine on the held-out validation walks,
              with the memory RESET and re-bound ONLINE while scoring
              (bind=True), averaged over E0..E5 — scored the way it is
              trained, on trajectories it has not seen. (Stage 6 scored with
              bind=False on a memory that accumulated across trajectories;
              the protocol change is deliberate and is documented in
              agent/docs/stage8_grid10x10.md.)

Readout channels:
  TEM   primary = the trained formula x_hat = (1-α)·project(g) + α·(‖p‖/‖m‖)·mem
                  (gated_matched, per arm), projected through project() which
                  is W_out g or the MLP head
        diagnostic = pure memory retrieve_from_memory(g) (*_pure) and pure
                  projection project(g) (*_proj)
  GRU   prediction after streaming the walk, then x_u (the walk's final
        hidden state is reused for every query — identical maths to
        re-running the walk, 1/72 of the work)
  TF    last-position prediction over [walk, x_u]

Run `main(config_path, demo=True)` for a <60 s smoke run (tiny budget, no W&B).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

CONFIG_PATH = "configs/exp8_grid10x10.yaml"


def main(config_path: str = CONFIG_PATH, demo: bool = False) -> None:
    import sys
    sys.path.insert(0, ".")

    import numpy as np
    import torch
    import torch.nn.functional as F

    from src.data.tiny_grid_world import TinyGridWorld
    from src.models.tem_core import TEMCore
    from src.models.baselines import GRUBaseline, TransformerBaseline
    from src.topology.small_world import SmallWorldTopology, erdos_renyi_mask
    from src.utils.tracking import (WandbTracker, TrainingCurveLogger,
                                    load_config, top1_from_obs)

    exp = load_config(config_path)
    wandb_config = load_config("configs/wandb.yaml")
    t_start = time.time()

    from src.utils.device import get_device, place
    device = get_device()

    if demo:  # <60 s smoke run: tiny budget, no W&B, all 9 arms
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
    zs_cfg, cl_cfg = exp["zeroshot"], exp["continual"]
    val_cfg = exp["val"]
    seeds = exp["seeds"]
    zs_conds = zs_cfg["conditions"]
    cl_conds = cl_cfg["conditions"]
    schedule = cl_cfg["schedule"]
    zs_envs = zs_cfg["test_envs"]
    ctx_lengths = zs_cfg["context_lengths"]
    headline_ctx = zs_cfg["headline_context"]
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

    obs = dataset.observations                     # (n_envs, 100, 32)
    adj_full = dataset.adjacency
    adj_train = dataset.adjacency_train
    heldout = dataset.heldout_edges                # (36, 2)
    perms = dataset.env_permutations               # per-env label reshuffle

    # queries: both directions of every held-out edge
    queries: list[tuple[int, int]] = []
    for u, v in heldout.tolist():
        queries += [(u, v), (v, u)]
    neighbors = [
        set(torch.where(adj_full[s] > 0)[0].tolist()) for s in range(n_states)
    ]

    # per-env sequences (state walks are shared, labels reshuffled)
    train_by_env = {
        e: [obs[e][t].to(device) for t in dataset.train_trajectories]
        for e in schedule
    }
    val_by_env = {
        e: [obs[e][t].to(device) for t in dataset.val_trajectories]
        for e in val_cfg["envs"]
    }

    chance = 1.0 / n_states
    print(f"\nData: {n_states} states, {len(heldout)} held-out edges "
          f"({len(queries)} directed queries), {len(schedule)} continual "
          f"stages, ZS envs E{zs_envs[0]}..E{zs_envs[-1]}")
    print(f"Arms = {[v['name'] for v in exp['variants']]}")
    print(f"seeds = {seeds}   ZS conditions = {zs_conds}   "
          f"R-probe conditions = {cl_conds}")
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
        s = int(rng.randint(0, n_states))
        walk = [s]
        for _ in range(length - 1):
            nb = torch.where(adj[walk[-1]] > 0)[0].tolist()
            walk.append(nb[int(rng.randint(0, len(nb)))])
        return walk

    def walk_seed(env: int, t_ctx: int, seed: int) -> int:
        # no stage/model/arm component: R[k][j] changes only with the model
        return 10000 * env + 100 * t_ctx + seed

    def score(x: torch.Tensor, u: int, v: int, obs_env: torch.Tensor):
        """Top-1 = nearest of the 100 room observations (cosine)."""
        sims = F.cosine_similarity(x[None], obs_env, dim=-1)
        s = int(sims.argmax())
        cos = F.cosine_similarity(x[None], obs_env[v:v + 1]).item()
        return s, int(s == v), int(s in neighbors[u]), cos

    def env_map_explains(u: int, s_pred: int, env: int, k: int) -> bool:
        """Does training-env k's vector-transition map explain the hit?

        Observations are reshuffled per env, so a held-out transition in env
        j's label space can still be a legal trained transition in env k's
        label space -> a memorized cross-env map, not generalization.
        """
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
            # walks reach 201 tokens, so size the positional-encoding buffer
            # for it (Stage 7 used the default 100 with 41-token walks)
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
        """(active parameters, rho) — dead W_a entries do not count.

        Active = total params - (n_g^2 - entries kept by the topology mask).
        Dense arms and the baselines keep every entry -> rho = 1.0.
        """
        total = sum(p.numel() for p in model.parameters())
        if is_baseline(variant):
            return int(total), 1.0
        active_wa = float(model.S.sum().item())
        rho = active_wa / (n_g * n_g)
        return int(total - (n_g * n_g - active_wa)), rho

    def train_stage(model, variant: dict, env: int, opt,
                    epoch_cb=None) -> float:
        """Train one continual stage on `env` (no replay of earlier envs)."""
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
        """Next-observation MSE / cosine on validation walks.

        TEM: the memory is RESET per trajectory and re-bound ONLINE while
        scoring (bind=True), so the model is measured in exactly the mode it
        was trained in. Baselines: one pass over the sequence.
        """
        baseline = is_baseline(variant)
        mse = cos = top1 = n = 0
        model.eval()
        with torch.no_grad():
            for env in val_cfg["envs"]:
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

    def run_queries(model, variant: dict, env: int, walk: list[int]):
        """Query every held-out edge after the context walk.

        Returns one dict per directed query with the primary readout (the
        trained formula) plus the pure-memory / pure-projection channels.
        """
        obs_env = obs[env].to(device)
        walk_obs = obs_env[walk]
        walk_edges = set(zip(walk[:-1], walk[1:]))
        baseline = is_baseline(variant)
        rows = []

        with torch.no_grad():
            if baseline:
                if variant["name"] == "gru":
                    # stream the walk ONCE; every query continues from the
                    # same hidden state (identical to re-running the walk)
                    _, h_walk = model.forward_sequence(walk_obs)
                    h_walk = h_walk.view(1, 1, -1)     # (1, 1, hidden)
            else:
                # TEM: adapt online by binding during the walk
                model.reset_memory()
                for x in walk_obs:
                    model.forward(x, bind=True)

            for u, v in queries:
                if baseline:
                    if variant["name"] == "gru":
                        out = model.forward(obs_env[u], hidden=h_walk)
                        x_read = out.prediction.squeeze(0)
                    else:
                        seq = torch.cat([walk_obs, obs_env[u:u + 1]], dim=0)
                        x_read = model.forward(seq).prediction[-1]
                    x_pure = x_direct = x_read
                    alpha = conf = float("nan")
                    ratio = 1.0
                else:
                    # TEM: reset the recurrent state (memory kept), then read
                    # through the trained gated_matched formula
                    model.reset_state()
                    out = model.forward(obs_env[u], bind=False)
                    x_read = out.x_pred
                    x_pure = model.retrieve_from_memory(out.g_t)
                    x_direct = x_read
                    meta = out.metadata
                    a = meta.get("gate_alpha")
                    alpha = float(a.item()) if a is not None else float("nan")
                    conf = float(meta["confidence"].item())
                    ratio = float(meta.get("scale_ratio", 1.0))

                s, hit, nbr, cos = score(x_read, u, v, obs_env)
                s_p, hit_p, _, cos_p = score(x_pure, u, v, obs_env)
                s_j, hit_j, _, cos_j = score(
                    model.project(out.g_t) if not baseline else x_direct,
                    u, v, obs_env)
                rows.append({
                    "hit": hit, "hit_pure": hit_p, "hit_proj": hit_j,
                    "cos": cos, "cos_pure": cos_p, "cos_proj": cos_j,
                    "nbr": nbr, "covered": (u, v) in walk_edges,
                    "u": u, "v": v, "pred": s, "pred_pure": s_p,
                    "alpha": alpha, "conf": conf, "ratio": ratio,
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

        hit_maps = {k: sum(1 for r in hits if k in r["maps"])
                    for k in schedule}
        expl_maps = {k: sum(1 for r in rows if k in r["maps"])
                     for k in schedule}

        return {
            "top1": mean("hit", rows),
            "top1_pure": mean("hit_pure", rows),
            "top1_proj": mean("hit_proj", rows),
            "cos": mean("cos", rows),
            "cos_pure": mean("cos_pure", rows),
            "cos_proj": mean("cos_proj", rows),
            "nbr": mean("nbr", rows),
            "coverage": len(cov) / len(rows) if rows else float("nan"),
            "top1_cov": mean("hit", cov),
            "top1_uncov": mean("hit", unc),
            "n_hits": len(hits),
            "hit_maps": hit_maps,
            "expl_maps": expl_maps,
            # gate behaviour (TEM only; NaN for the baselines)
            "alpha": mean("alpha", rows),
            "alpha_cov": mean("alpha", cov),
            "alpha_uncov": mean("alpha", unc),
            "conf": mean("conf", rows),
            "conf_cov": mean("conf", cov),
            "conf_uncov": mean("conf", unc),
            "ratio": mean("ratio", rows),
            "samples": {
                "alpha": [r["alpha"] for r in rows],
                "conf": [r["conf"] for r in rows],
                "hit": [r["hit"] for r in rows],
                "covered": [r["covered"] for r in rows],
            },
        }

    def evaluate_zs(model, variant: dict, t_ctx: int, condition: str,
                    seed: int) -> dict:
        """Zero-shot evaluation, pooled over the novel envs E6/E7."""
        adj = adj_train if condition == "strict" else adj_full
        rows: list[dict] = []
        for env in zs_envs:
            walk = make_walk(adj, t_ctx, walk_seed(env, t_ctx, seed))
            rows += run_queries(model, variant, env, walk)
        return summarise(rows)

    def evaluate_r(model, variant: dict, env: int, condition: str,
                   seed: int) -> dict:
        """Continual probe: held-out-edge accuracy on env `env`."""
        adj = adj_train if condition == "strict" else adj_full
        t_ctx = cl_cfg["eval_context_length"]
        walk = make_walk(adj, t_ctx, walk_seed(env, t_ctx, seed))
        return summarise(run_queries(model, variant, env, walk))

    # ------------------------------------------------------------ run all
    variants = exp["variants"]
    results: dict[str, dict] = {}

    def agg(vals):
        vals = [v for v in vals if not np.isnan(v)]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (
            float("nan"), float("nan"))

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

            # --- sequential continual training with R probes after each stage
            # Probes reset/bind memory (run_queries), so snapshot the bound
            # memory and restore it: measurement must not perturb training.
            R = {c: np.zeros((len(schedule), len(schedule)))
                 for c in cl_conds}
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
                    for c in cl_conds:
                        R[c][k, j] = evaluate_r(
                            model, variant, env_j, c, seed)["top1"]
                restore_memory(model, mem_before)
                curve.record_stage(k, r_row=list(R[cl_conds[0]][k]),
                                   acc=float(np.mean(R[cl_conds[0]][k])),
                                   bwt=(float(R[cl_conds[0]][k, k - 1]
                                              - R[cl_conds[0]][k - 1, k - 1])
                                        if k > 0 else None))

            # --- validation (online binding, reset per trajectory)
            val_mse, val_cos = evaluate_val(model, variant)

            # --- zero-shot evaluation on the novel envs E6/E7
            zs = {c: {} for c in zs_conds}
            for t_ctx in ctx_lengths:
                for c in zs_conds:
                    zs[c][t_ctx] = evaluate_zs(model, variant, t_ctx, c, seed)

            params = sum(p.numel() for p in model.parameters())
            act, rho = active_params(model, variant)
            run = {"params": params, "active_params": act, "rho": rho,
                   "mask_info": minfo, "R": R, "zs": zs,
                   "stage_losses": stage_losses,
                   "val_mse": val_mse, "val_cos": val_cos,
                   "acc": {}, "bwt": {}}
            K = len(schedule)
            for c in cl_conds:
                run["acc"][c] = float(np.mean(R[c][-1, :]))
                run["bwt"][c] = float(np.mean(
                    [R[c][-1, j] - R[c][j, j] for j in range(K - 1)]))
            if not baseline:
                run["gate_gamma"] = float(model.gate_gamma.item())
                run["gate_tau"] = float(model.gate_tau.item())
            hc = zs_conds[-1] if "revealed" in zs_conds else zs_conds[0]
            z_head = zs[hc][headline_ctx]
            curve.record_stage(len(schedule) - 1,
                               acc=run["acc"][cl_conds[0]],
                               bwt=run["bwt"][cl_conds[0]],
                               zs_top1=z_head["top1"],
                               zs_cov=z_head["coverage"],
                               extra={"val_mse": val_mse,
                                      "val_cos": val_cos})
            curve_dir = Path("results/stage8_grid10x10") / "curves"
            curve_dir.mkdir(parents=True, exist_ok=True)
            (curve_dir / f"{name}_seed{seed}.json").write_text(
                json.dumps(curve.records, indent=1))
            seed_runs.append(run)
            print(f"  {name:20s} seed={seed} "
                  f"loss={stage_losses[-1]:.3f} "
                  f"valMSE={val_mse:.3f} valCos={val_cos:.3f} "
                  f"ZS(t={headline_ctx}) top1={z_head['top1']:.3f} "
                  f"top1|cov={z_head['top1_cov']:.3f} "
                  f"(cov={z_head['coverage']:.2f}) "
                  f"ACC={run['acc'][cl_conds[0]]:.3f} "
                  f"BWT={run['bwt'][cl_conds[0]]:+.3f}")

        # ---------------------------------------------------- aggregate
        c0 = cl_conds[0]
        results[name] = {
            "variant": variant,
            "params": seed_runs[0]["params"],
            "active_params": seed_runs[0]["active_params"],
            "rho": seed_runs[0]["rho"],
            "mask_info": minfo,
            "val_mse": agg([r["val_mse"] for r in seed_runs]),
            "val_cos": agg([r["val_cos"] for r in seed_runs]),
            "zs": {}, "acc": {}, "bwt": {},
            "R": {c: np.mean([r["R"][c] for r in seed_runs], axis=0)
                  for c in cl_conds},
            "stage_losses": seed_runs[0]["stage_losses"],
        }
        for c in cl_conds:
            results[name]["acc"][c] = agg([r["acc"][c] for r in seed_runs])
            results[name]["bwt"][c] = agg([r["bwt"][c] for r in seed_runs])
        for c in zs_conds:
            results[name]["zs"][c] = {}
            for t_ctx in ctx_lengths:
                zs_t = [r["zs"][c][t_ctx] for r in seed_runs]
                entry = {}
                for key in ["top1", "top1_pure", "top1_proj", "cos",
                            "cos_pure", "cos_proj", "nbr", "coverage",
                            "top1_cov", "alpha", "alpha_cov", "alpha_uncov",
                            "conf", "conf_cov", "conf_uncov", "ratio"]:
                    entry[key] = agg([z[key] for z in zs_t])
                results[name]["zs"][c][t_ctx] = entry

        # gate scalars + per-query samples (headline context, revealed)
        hc = "revealed" if "revealed" in zs_conds else zs_conds[0]
        if not baseline:
            results[name]["gate_gamma"] = agg(
                [r["gate_gamma"] for r in seed_runs])
            results[name]["gate_tau"] = agg(
                [r["gate_tau"] for r in seed_runs])
        samp = {"alpha": [], "conf": [], "hit": [], "covered": []}
        for r in seed_runs:
            s = r["zs"][hc][headline_ctx]["samples"]
            for k in samp:
                samp[k] += s[k]
        results[name]["samples"] = samp

        # strict-hit provenance at the headline context
        zs_head = [r["zs"]["strict"][headline_ctx] for r in seed_runs] \
            if "strict" in zs_conds else []
        results[name]["hit_maps"] = {
            k: sum(z["hit_maps"][k] for z in zs_head) for k in schedule}
        results[name]["expl_maps"] = {
            k: sum(z["expl_maps"][k] for z in zs_head) for k in schedule}
        results[name]["n_hits"] = sum(z["n_hits"] for z in zs_head)

        tracker.log({
            f"model/{name}/params": results[name]["params"],
            f"model/{name}/active_params": results[name]["active_params"],
            f"model/{name}/rho": results[name]["rho"],
            f"model/{name}/val_mse": results[name]["val_mse"][0],
            f"model/{name}/val_cos": results[name]["val_cos"][0],
            f"model/{name}/acc": results[name]["acc"][c0][0],
            f"model/{name}/bwt": results[name]["bwt"][c0][0],
            f"model/{name}/zs_top1_cov":
                results[name]["zs"][hc][headline_ctx]["top1_cov"][0],
            f"model/{name}/zs_coverage":
                results[name]["zs"][hc][headline_ctx]["coverage"][0],
        })

    # ------------------------------------------------------- summary tables
    def fmt(pair):
        return f"{pair[0]:.3f}±{pair[1]:.3f}"

    hc = "revealed" if "revealed" in zs_conds else zs_conds[0]
    c0 = cl_conds[0]

    # --- unified table (the Stage-8 deliverable)
    print("\n" + "=" * 118)
    print(f"  UNIFIED TABLE — 10x10 grid, {len(schedule)}-stage continual "
          f"(walks: {c0}, t={cl_cfg['eval_context_length']}), "
          f"ZS ({hc}, t={headline_ctx})")
    print("  " + "-" * 114)
    print(f"  {'Model':20s} {'Active Params':>13s} {'ρ':>5s} | "
          f"{'Val MSE':>13s} {'Val Cos':>13s} | "
          f"{'ZS Top-1|cov':>14s} | {'Continual ACC':>14s} {'BWT':>13s}")
    print("  " + "-" * 114)
    for name, r in results.items():
        z = r["zs"][hc][headline_ctx]
        print(f"  {name:20s} {r['active_params']:13d} {r['rho']:5.3f} | "
              f"{fmt(r['val_mse']):>13s} {fmt(r['val_cos']):>13s} | "
              f"{fmt(z['top1_cov']):>14s} | "
              f"{fmt(r['acc'][c0]):>14s} {fmt(r['bwt'][c0]):>13s}")
    print("  " + "-" * 114)
    print(f"  {'chance (1/100)':20s} {'-':>13s} {'-':>5s} | "
          f"{'-':>13s} {'-':>13s} | {'-':>14s} | {chance:14.3f} {'0.000':>13s}")
    print("  Active Params = total − (n_g² − entries kept by the mask); "
          "ρ = kept W_a entries / n_g².")
    print("  ZS Top-1|cov pools E6+E7 (144 directed queries); ACC/BWT come "
          "from the R[k][j] matrix.")
    print("=" * 118)

    tracker.log_table(
        "table/unified",
        ["Model", "Active Params", "rho", "Val MSE", "Val Cos",
         f"ZS Top-1|cov t{headline_ctx}", "Continual ACC", "BWT"],
        [[n, r["active_params"], round(r["rho"], 3),
          round(r["val_mse"][0], 4), round(r["val_cos"][0], 4),
          round(r["zs"][hc][headline_ctx]["top1_cov"][0], 4),
          round(r["acc"][c0][0], 4), round(r["bwt"][c0][0], 4)]
         for n, r in results.items()],
    )

    # --- Table 2: zero-shot sweep (both conditions) + pure channels
    print("\n" + "=" * 124)
    print("  TABLE 2 — zero-shot held-out-edge retrieval, pooled E6+E7 "
          "(strict = never traversed, revealed = online binding)")
    print("  " + "-" * 120)
    print(f"  {'Model':20s} | " +
          " ".join(f"{'t' + str(t) + ' Top1':>11s} "
                   f"{'t' + str(t) + ' |cov':>11s} "
                   f"{'cov':>7s}" for t in ctx_lengths) +
          f" | {'strict t' + str(headline_ctx):>16s} "
          f"{'pure mem':>10s} {'proj':>8s}")
    print("  " + "-" * 120)
    for name, r in results.items():
        cells = []
        for t in ctx_lengths:
            z = r["zs"][hc][t]
            tc = z["top1_cov"]
            tc_s = f"{tc[0]:.3f}" if not np.isnan(tc[0]) else "-"
            cov = z["coverage"][0]
            cells.append(f"{z['top1'][0]:11.3f} {tc_s:>11s} {cov:7.3f}")
        zs_st = (r["zs"]["strict"][headline_ctx]
                 if "strict" in r["zs"] else None)
        st_s = (f"{zs_st['top1'][0]:.3f}" if zs_st else "-")
        z_head = r["zs"][hc][headline_ctx]
        pure = z_head["top1_pure"][0]
        proj = z_head["top1_proj"][0]
        print(f"  {name:20s} | " + " ".join(cells) +
              f" | {st_s:>16s} {pure:10.3f} {proj:8.3f}")
    print("  " + "-" * 120)
    print(f"  {'chance (1/100)':20s} | " +
          " ".join(f"{chance:11.3f} {'-':>11s} {'-':>7s}"
                   for _ in ctx_lengths) +
          f" | {chance:16.3f} {'-':>10s} {'-':>8s}")
    print("=" * 124)

    # --- Table 3: gate discrimination (panel d of the plot)
    gated = [n for n, r in results.items() if "gate_gamma" in r]
    if gated:
        print("\n" + "=" * 104)
        print(f"  TABLE 3 — confidence gate α = σ(γ·(c − τ)) on the {hc} "
              f"walk, t={headline_ctx} (does α separate covered from "
              f"missed queries?)")
        print("  " + "-" * 100)
        print(f"  {'Model':20s} {'γ':>13s} {'τ':>13s} | {'α':>13s} "
              f"{'α|covered':>13s} {'α|missed':>13s} | {'c':>13s} "
              f"{'Δα (cov−miss)':>15s}")
        print("  " + "-" * 100)
        for name in gated:
            r = results[name]
            z = r["zs"][hc][headline_ctx]
            da = (z["alpha_cov"][0] - z["alpha_uncov"][0]
                  if not (np.isnan(z["alpha_cov"][0])
                          or np.isnan(z["alpha_uncov"][0]))
                  else float("nan"))
            da_s = f"{da:+15.3f}" if not np.isnan(da) else f"{'-':>15s}"
            print(f"  {name:20s} {fmt(r['gate_gamma']):>13s} "
                  f"{fmt(r['gate_tau']):>13s} | {fmt(z['alpha']):>13s} "
                  f"{fmt(z['alpha_cov']):>13s} {fmt(z['alpha_uncov']):>13s} "
                  f"| {fmt(z['conf']):>13s} {da_s}")
        print("  " + "-" * 100)
        print("  Δα > 0 means the gate opens wider on queries whose edge the "
              "walk actually covered.")
        print("=" * 104)

    # --- Table 4: MLP vs linear ablation (the proj_type deliverable)
    pairs = [(v["name"], v["name"] + "_mlp") for v in variants
             if v.get("proj") == "linear"
             and v["name"] + "_mlp" in results]
    if pairs:
        print("\n" + "=" * 96)
        print("  TABLE 4 — proj_type ablation: linear W_out·g vs the "
              "2-layer GELU head (everything else identical)")
        print("  " + "-" * 92)
        print(f"  {'pair':34s} {'ΔActive':>9s} {'ΔVal MSE':>11s} "
              f"{'ΔVal Cos':>11s} {'ΔZS Top-1|cov':>15s} {'ΔACC':>9s} "
              f"{'ΔBWT':>9s}")
        print("  " + "-" * 92)
        for lin, mlp in pairs:
            rl, rm = results[lin], results[mlp]
            d = [
                rm["active_params"] - rl["active_params"],
                rm["val_mse"][0] - rl["val_mse"][0],
                rm["val_cos"][0] - rl["val_cos"][0],
                rm["zs"][hc][headline_ctx]["top1_cov"][0]
                - rl["zs"][hc][headline_ctx]["top1_cov"][0],
                rm["acc"][c0][0] - rl["acc"][c0][0],
                rm["bwt"][c0][0] - rl["bwt"][c0][0],
            ]
            print(f"  {lin + ' -> mlp':34s} {d[0]:+9d} {d[1]:+11.3f} "
                  f"{d[2]:+11.3f} {d[3]:+15.3f} {d[4]:+9.3f} {d[5]:+9.3f}")
        print("  " + "-" * 92)
        print("  Δ = mlp − linear (positive ΔVal MSE = MLP is worse).")
        print("=" * 96)

    # --- sparsity accounting
    print("\n" + "=" * 84)
    print("  SPARSITY ACCOUNTING — what the small-world mask buys at "
          "n_g=128")
    print("  " + "-" * 80)
    print(f"  {'Model':20s} {'ρ':>6s} {'active W_a':>11s} {'total params':>13s} "
          f"{'active params':>14s} {'W_a FLOP share':>15s}")
    print("  " + "-" * 80)
    for name, r in results.items():
        if is_baseline(r["variant"]):
            print(f"  {name:20s} {'-':>6s} {'-':>11s} {r['params']:13d} "
                  f"{r['active_params']:14d} {'-':>15s}")
            continue
        act_wa = int(round(r["rho"] * n_g * n_g))
        print(f"  {name:20s} {r['rho']:6.3f} {act_wa:11d} {r['params']:13d} "
              f"{r['active_params']:14d} {r['rho']:15.3f}")
    print("  " + "-" * 80)
    print("  Baselines have no W_a mask, so ρ and the FLOP share are N/A; "
          "their active params = total params.")
    dense = results.get("vanilla_tem")
    if dense:
        saved = dense["params"] - results["sw_etem"]["active_params"]
        print(f"  sw_etem banks {saved} active parameters vs vanilla_tem "
              f"({saved / dense['params'] * 100:.1f}% of the model).")
    print("=" * 84)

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
            "engram_tem_mlp": "#7E57C2",
            "sw_etem_mlp": "#8BC34A",
        }
        markers = {n: ("s" if n.endswith("_mlp") else "o") for n in names}

        fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

        # (a) Val MSE vs active parameters — Pareto frontier
        ax = axes[0, 0]
        pts = sorted((results[n]["active_params"],
                      results[n]["val_mse"][0], n) for n in names)
        front = []
        for p in pts:                       # non-dominated (minimise both)
            if not front or p[1] < front[-1][1]:
                front.append(p)
        if len(front) > 1:
            ax.step([p[0] for p in front], [p[1] for p in front],
                    where="post", color="black", lw=1.2, alpha=0.55,
                    label="Pareto frontier")
        for act, mse, n in pts:
            ax.scatter(act, mse, s=95, color=colors.get(n, "#333333"),
                       marker=markers[n], zorder=3, edgecolor="white")
            ax.annotate(n, (act, mse), fontsize=7.5, xytext=(6, 4),
                        textcoords="offset points")
        ax.set_xlabel("Active parameters (dead W_a entries excluded)")
        ax.set_ylabel("Val MSE  (lower better)")
        ax.set_title("(a) Accuracy vs cost — Pareto frontier", fontsize=10)
        ax.grid(True, alpha=0.3)
        if len(front) > 1:
            ax.legend(fontsize=7)

        # (b) ZS Top-1|cov across context walk lengths (revealed)
        ax = axes[0, 1]
        for n in names:
            ys = [results[n]["zs"][hc][t]["top1_cov"][0] for t in ctx_lengths]
            es = [results[n]["zs"][hc][t]["top1_cov"][1] for t in ctx_lengths]
            ax.errorbar(ctx_lengths, ys, yerr=es, marker=markers[n],
                        color=colors.get(n, "#333333"), label=n,
                        capsize=2, lw=1.4, ms=5)
        ax.axhline(chance, color="red", ls="--", lw=1.5,
                   label=f"chance ({chance:.2f})")
        ax.set_xlabel("Context walk length t_ctx")
        ax.set_ylabel("Zero-shot Top-1 | covered")
        ax.set_title(f"(b) Zero-shot retrieval on covered queries "
                     f"({hc}, pooled E6+E7)", fontsize=10)
        ax.set_ylim(-0.02, None)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

        # (c) continual retention curves E0 -> E5
        ax = axes[1, 0]
        stages = list(range(len(schedule)))
        for n in names:
            r = results[n]
            if c0 not in r["R"]:
                continue
            ys = [float(np.mean(r["R"][c0][k, :])) for k in stages]
            ax.plot(stages, ys, marker=markers[n], ms=4.5,
                    color=colors.get(n, "#333333"), label=n, lw=1.5)
        ax.axhline(chance, color="red", ls="--", lw=1.5,
                   label=f"chance ({chance:.2f})")
        ax.set_xticks(stages)
        ax.set_xticklabels([f"E{k}" for k in stages])
        ax.set_xlabel("continual stage (after training on env)")
        ax.set_ylabel("mean held-out-edge Top-1 over envs")
        ax.set_title(f"(c) Continual retention E0→E{schedule[-1]} "
                     f"({c0} walk, t={cl_cfg['eval_context_length']})",
                     fontsize=10)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

        # (d) gate α discrimination: covered vs missed
        ax = axes[1, 1]
        gnames = [n for n in names if "gate_gamma" in results[n]]
        x = np.arange(len(gnames))
        w = 0.36
        a_cov = [results[n]["zs"][hc][headline_ctx]["alpha_cov"][0]
                 for n in gnames]
        a_mis = [results[n]["zs"][hc][headline_ctx]["alpha_uncov"][0]
                 for n in gnames]
        a_cov_e = [results[n]["zs"][hc][headline_ctx]["alpha_cov"][1]
                   for n in gnames]
        a_mis_e = [results[n]["zs"][hc][headline_ctx]["alpha_uncov"][1]
                   for n in gnames]
        ax.bar(x - w / 2, a_cov, w, yerr=a_cov_e, capsize=2, color="#4CAF50",
               alpha=0.9, label="covered by walk")
        ax.bar(x + w / 2, a_mis, w, yerr=a_mis_e, capsize=2, color="#B0BEC5",
               alpha=0.9, label="missed by walk")
        ax.set_xticks(x)
        ax.set_xticklabels(gnames, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("mean gate α = σ(γ(c − τ))")
        ax.set_title(f"(d) Gate discrimination — α on covered vs missed "
                     f"queries ({hc}, t={headline_ctx})", fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plot_path = Path("experiments/plots/step8_grid10x10.png")
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=110)
        plt.close()
        print(f"\nPlot saved: {plot_path}")
        tracker.log_artifact(plot_path)
    except ImportError:
        print("\n(matplotlib not available — skipping plot)")

    # ----------------------------------------------------- final W&B dump
    for name, r in results.items():
        for c in zs_conds:
            for t in ctx_lengths:
                zs = r["zs"][c][t]
                tracker.log({
                    f"zs/{c}/t{t}/{name}/top1": zs["top1"][0],
                    f"zs/{c}/t{t}/{name}/top1_std": zs["top1"][1],
                    f"zs/{c}/t{t}/{name}/top1_cov": zs["top1_cov"][0],
                    f"zs/{c}/t{t}/{name}/top1_pure": zs["top1_pure"][0],
                    f"zs/{c}/t{t}/{name}/top1_proj": zs["top1_proj"][0],
                    f"zs/{c}/t{t}/{name}/cos": zs["cos"][0],
                    f"zs/{c}/t{t}/{name}/coverage": zs["coverage"][0],
                    f"zs/{c}/t{t}/{name}/alpha": zs["alpha"][0],
                    f"zs/{c}/t{t}/{name}/alpha_cov": zs["alpha_cov"][0],
                    f"zs/{c}/t{t}/{name}/alpha_uncov": zs["alpha_uncov"][0],
                    f"zs/{c}/t{t}/{name}/conf": zs["conf"][0],
                })
        for c in cl_conds:
            for k in range(len(schedule)):
                for j in range(len(schedule)):
                    tracker.log({
                        f"continual/{c}/{name}/R_{k + 1}_{j + 1}":
                            float(r["R"][c][k, j]),
                    })
        if "gate_gamma" in r:
            tracker.log({f"gate/{name}/gamma": r["gate_gamma"][0],
                         f"gate/{name}/tau": r["gate_tau"][0]})
        for k in schedule:
            tracker.log({
                f"provenance/{name}/strict_hits_explained_by_E{k}":
                    r["hit_maps"][k],
                f"provenance/{name}/strict_queries_explainable_by_E{k}":
                    r["expl_maps"][k],
            })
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
