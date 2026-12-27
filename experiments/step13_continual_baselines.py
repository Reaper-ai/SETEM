# experiments/step13_continual_baselines.py
"""Step 13: continual-learning & memory-equipped baselines — fair baseline upgrade.

Stages 8-10 compared SW-ETEM against raw GRU/Transformer baselines that
were trained SEQUENTIALLY with no replay and no regularisation, so their
weak continual scores could be dismissed as a missing-technique artifact
("unfair baseline"). This stage upgrades the suite with the two standard
continual-learning fixes and one memory-equipped control, and runs all
7 arms x 3 seeds on BOTH established protocols:

  Arms
    sw_etem              Stage-8/10 recipe: TEMCore + small-world mask
    engram_tem           TEMCore dense (rho = 1)
    gru                  raw GRU (the Stage-8/10 baseline, unchanged)
    gru_ewc              GRU + Elastic Weight Consolidation: after each
                         task k the empirical diagonal Fisher F_k and the
                         consolidation point theta*_k are frozen; later
                         tasks pay (lambda/2) sum_i F_i (theta_i-theta*_i)^2
                         (lambda = 5000, calibrated on the full 6-stage
                         grid schedule: ACC 1.335 -> 1.003, forgetting
                         0.287 -> 0.004)
    transformer          raw bidirectional Transformer (unchanged)
    transformer_replay   Transformer + reservoir experience replay whose
                         FLOAT budget is capped at exactly SW-ETEM's
                         engram budget: engram_slots * (n_g + n_x)
    hopfield_transformer causal Transformer + the SAME EngramHopfield and
                         gated/scale_match readout as TEMCore, with
                         d_model = n_g so a slot holds n_p = n_g + n_x
                         floats (identical budget); isolates the value of
                         TEM's recurrent path-integrated state g_t

  Budget parity (asserted at run time, per benchmark)
    sw_etem / engram_tem / hopfield_transformer
        memory floats = engram_slots * (n_g + n_x)
                     = 20,480 (grid) / 81,920 (WN18RR)
    transformer_replay  = the same cap (capacity = cap // (traj_length*n_x))
    gru / gru_ewc / transformer = 0 (no external memory)

  Benchmarks (protocols byte-compatible with their source stages)
    grid     Stage 8: 10x10 grid, 8 envs, schedule E0..E5, ZS on novel
             E6/E7 (strict + revealed, 144 directed held-out-edge queries,
             chance 0.01), n_g 128, engram 128/8/12, 30 epochs/stage
    wn18rr   Stage 10: real WN18RR, 5 disjoint ~1,000-entity tasks,
             guided-prefix link queries pooled over tasks (chance 0.0012),
             n_g 256, engram 256/16/16, 20 epochs/stage
    (the model-chained diagnostic stays in Stage 10 — it doubles query
    cost and is not part of this stage's table)

  Unified table (one per benchmark)
    Model | Active Params | Memory Floats | Val MSE | ZS Top-1|cov |
    Continual ACC | BWT
  2x2 plot: (a) grid ZS Top-1|cov + ACC   (b) WN18RR ZS Link Top-1 + ACC
            (c) WN18RR retention E0->E4    (d) BWT grid vs WN18RR

Persistence: results/<bench>/<arm>_seed<seed>/ckpt_stage{k}.pt after every
stage (model + optimizer + memory + EWC/replay state + R so far) and
results.json on completion; a re-run skips completed pairs and resumes
mid-model from the highest checkpoint.

Run `main(config_path, demo=True)` for a <60 s smoke run (1 seed,
schedule [0,1], mock WN18RR graph, W&B disabled) that also verifies
checkpoint resumption.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

CONFIG_PATH = "configs/exp13_continual_baselines.yaml"

# ------------------------------------------------------------- arm families
GRU_ARMS = {"gru", "gru_ewc"}
TF_ARMS = {"transformer", "transformer_replay"}
SEQ_ARMS = GRU_ARMS | TF_ARMS          # forward_sequence interface, rho = 1
STATE_ARMS = {"sw_etem", "engram_tem", "hopfield_transformer"}
HOP_ARM = "hopfield_transformer"
EWC_ARM = "gru_ewc"
REPLAY_ARM = "transformer_replay"
BENCHES = ("grid", "wn18rr")


def main(config_path: str = CONFIG_PATH, demo: bool = False) -> None:
    import sys
    sys.path.insert(0, ".")

    import numpy as np
    import torch
    import torch.nn.functional as F

    from src.data.tiny_grid_world import TinyGridWorld
    from src.data.wn18rr_continual import WN18RRContinual
    from src.models.baselines import (EWCRegularizer, GRUBaseline,
                                      HopfieldTransformer,
                                      ReservoirReplayBuffer,
                                      TransformerBaseline,
                                      empirical_diagonal_fisher)
    from src.models.tem_core import TEMCore
    from src.topology.small_world import SmallWorldTopology, erdos_renyi_mask
    from src.utils.tracking import (WandbTracker, TrainingCurveLogger,
                                    load_config, top1_from_obs)

    exp = load_config(config_path)
    wandb_config = load_config("configs/wandb.yaml")
    t_start = time.time()

    from src.utils.device import get_device, place
    device = get_device()

    if demo:  # <60 s smoke run: 1 seed, schedule [0,1], no W&B
        exp["seeds"] = [42]
        g, w = exp["grid"], exp["wn18rr"]
        g["training"]["n_epochs"] = 2
        g["data"].update(n_train_trajectories=4, traj_length=12,
                         n_val_trajectories=2)
        g["zeroshot"].update(context_lengths=[50], headline_context=50)
        g["continual"].update(eval_context_length=40, schedule=[0, 1])
        w["data"].update(use_mock_graph=True, entities_per_task=150,
                         n_train_trajectories=4, n_val_trajectories=2,
                         traj_length=12)
        w["training"]["n_epochs"] = 2
        w["zeroshot"].update(context_lengths=[30], headline_context=30)
        w["continual"].update(eval_context_length=30, schedule=[0, 1])
        exp["results_dir"] = "results/stage13_continual_baselines_demo"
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
    hop_cfg = exp["hopfield"]
    cm_cfg = exp["continual_methods"]
    results_root = Path(exp["results_dir"])

    # ------------------------------------------------------ shared utilities
    def is_gru(name: str) -> bool:
        return name in GRU_ARMS

    def is_hop(name: str) -> bool:
        return name == HOP_ARM

    def build_mask(kind: str, seed: int, topo_cfg: dict):
        if kind in ("dense", "none"):
            return None, {"mask_density": 1.0}
        if kind == "random":
            m = erdos_renyi_mask(topo_cfg["_n_g"], topo_cfg["k"], seed=seed)
            return m, {"mask_density": float(m.sum() / m.numel())}
        if kind == "small_world":
            res = SmallWorldTopology(
                n=topo_cfg["_n_g"], k=topo_cfg["k"], beta=topo_cfg["beta"],
                seed=seed, n_random_controls=topo_cfg["n_random_controls"],
            ).generate()
            return res.mask, {
                "mask_density": float(res.mask.sum() / res.mask.numel()),
                "sigma_sw": res.sigma_sw, "omega": res.omega, "swi": res.swi,
                "avg_degree": res.avg_degree,
            }
        raise ValueError(f"Unknown topology: {kind}")

    def build_model(variant: dict, mask, seed: int, bcfg: dict):
        torch.manual_seed(seed)
        name = variant["name"]
        n_x, n_g = bcfg["n_x"], bcfg["n_g"]
        tem_cfg, bas_cfg = bcfg["tem"], bcfg["baselines"]
        if is_gru(name):
            return GRUBaseline(n_x=n_x, hidden_dim=bas_cfg["hidden_dim"])
        if name in TF_ARMS:
            return TransformerBaseline(
                n_x=n_x, d_model=bas_cfg["d_model"], nhead=bas_cfg["nhead"],
                num_layers=bas_cfg["num_layers"],
                dim_feedforward=bas_cfg["dim_feedforward"],
                dropout=bas_cfg["dropout"],
                max_seq_len=bas_cfg.get("max_seq_len", 512),
            )
        if name == HOP_ARM:
            # d_model = n_g so the engram slot n_p = n_g + n_x and the
            # memory budget matches sw_etem EXACTLY (budget parity).
            return HopfieldTransformer(
                n_x=n_x, d_model=n_g, nhead=hop_cfg["nhead"],
                num_layers=hop_cfg["num_layers"], dropout=hop_cfg["dropout"],
                max_seq_len=bas_cfg.get("max_seq_len", 512),
                engram_slots=tem_cfg["engram_slots"],
                engram_k_wta=tem_cfg["engram_k_wta"],
                engram_beta=tem_cfg["engram_beta"],
                engram_top_k=tem_cfg.get("engram_top_k"),
                bind_mode=tem_cfg["bind_mode"],
                memory_hint_weight=tem_cfg["memory_hint_weight"],
                normalize_pred=tem_cfg["normalize_pred"],
                readout_mode=tem_cfg["readout_mode"],
                scale_match=tem_cfg["scale_match"],
                seed=seed,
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

    def build_placed(variant: dict, mask, seed: int, bcfg: dict):
        return place(build_model(variant, mask, seed, bcfg), device)

    def active_params(model, n_g: int) -> tuple[int, float]:
        """(active parameters, rho) — dead W_a entries do not count."""
        total = sum(p.numel() for p in model.parameters())
        if not hasattr(model, "S"):        # baselines + hopfield: no mask
            return int(total), 1.0
        active_wa = float(model.S.sum().item())
        rho = active_wa / (n_g * n_g)
        return int(total - (n_g * n_g - active_wa)), rho

    def snapshot_memory(model) -> dict | None:
        """Copy of the bound memory, so probes cannot perturb training."""
        if not hasattr(model, "memory"):            # GRU / Transformer
            return None
        mem = model.memory
        return {"kind": "engram", "E": mem.E.clone(),
                "active": mem.active_mask.clone(),
                "ages": mem.slot_ages.clone(),
                "counts": mem.slot_counts.clone(), "step": mem.step}

    def restore_memory(model, snap: dict | None) -> None:
        if snap is None:
            return
        mem = model.memory
        mem.E.copy_(snap["E"])
        mem.active_mask.copy_(snap["active"])
        mem.slot_ages.copy_(snap["ages"])
        mem.slot_counts.copy_(snap["counts"])
        mem.step = snap["step"]

    def _gru_seq_loss(m, s):
        preds, _ = m.forward_sequence(s)
        return F.mse_loss(preds[:-1], s[1:])

    def train_stage(model, name: str, seqs, opt, bcfg: dict,
                    ewc=None, replay=None, epoch_cb=None) -> float:
        """Train one continual stage (replay mixed in / EWC penalty on)."""
        tr_cfg, tem_cfg = bcfg["training"], bcfg["tem"]
        r_cfg = cm_cfg["replay"]
        state_arm = name in STATE_ARMS
        gru = is_gru(name)
        last_loss = 0.0
        for ep in range(tr_cfg["n_epochs"]):
            model.train()
            epoch_loss = 0.0
            ep_preds, ep_tgts = [], []
            for seq in seqs:
                opt.zero_grad()
                if state_arm:
                    if name == HOP_ARM:
                        # teacher-forced one-pass (equivalent to the
                        # per-step loop, O(L) instead of O(L^2))
                        preds = model.forward_sequence(seq)
                        loss = (F.mse_loss(preds[:-1], seq[1:])
                                if tem_cfg["full_sequence_loss"]
                                else F.mse_loss(preds[-2], seq[-1]))
                        if epoch_cb is not None:
                            ep_preds.append(preds[:-1].detach())
                            ep_tgts.append(seq[1:].detach())
                    else:
                        model.reset_state()
                        total = torch.zeros(1, device=device)
                        last_t = None
                        for t in range(len(seq) - 1):
                            out = model.forward(seq[t], bind=True)
                            last_t = F.mse_loss(out.x_pred, seq[t + 1])
                            if epoch_cb is not None:
                                ep_preds.append(out.x_pred.detach())
                                ep_tgts.append(seq[t + 1].detach())
                            total = total + last_t
                        loss = (total / (len(seq) - 1)
                                if tem_cfg["full_sequence_loss"] else last_t)
                else:
                    if gru:
                        preds, _ = model.forward_sequence(seq)
                    else:
                        preds = model.forward(seq).prediction
                    loss = F.mse_loss(preds[:-1], seq[1:])
                    if epoch_cb is not None:
                        ep_preds.append(preds[:-1].detach())
                        ep_tgts.append(seq[1:].detach())
                    # --- experience replay: mix a reservoir minibatch
                    if replay is not None and len(replay) > 0:
                        r_seqs = replay.sample(max(int(r_cfg["ratio"]), 1))
                        r_loss = torch.zeros((), device=device)
                        for rseq in r_seqs:
                            if gru:
                                rp, _ = model.forward_sequence(rseq)
                            else:
                                rp = model.forward(rseq).prediction
                            r_loss = r_loss + F.mse_loss(rp[:-1], rseq[1:])
                        loss = (loss + float(r_cfg["weight"]) * r_loss
                                / len(r_seqs))
                # --- EWC quadratic penalty (stages after the first)
                if ewc is not None and ewc.n_terms > 0:
                    loss = loss + ewc.penalty(model)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               tr_cfg["grad_clip"])
                opt.step()
                epoch_loss += loss.item()
            last_loss = epoch_loss / len(seqs)
            if epoch_cb is not None:
                epoch_cb(ep, last_loss, ep_preds, ep_tgts)
        return last_loss

    def evaluate_val(model, name: str, val_seqs, max_trajectories=None,
                     return_top1=False, obs_bank=None):
        """Next-observation MSE / cosine / optional Top-1 on val walks."""
        state_arm = name in STATE_ARMS
        gru = is_gru(name)
        mse = cos = top1 = n = 0
        model.eval()
        with torch.no_grad():
            use = (val_seqs[:max_trajectories]
                   if max_trajectories else val_seqs)
            for seq in use:
                if state_arm:
                    model.reset_memory()
                    if name == HOP_ARM:
                        preds = model.forward_sequence(seq)[:-1]
                        tgts = seq[1:]
                    else:
                        pp, tt = [], []
                        for t in range(len(seq) - 1):
                            out = model.forward(seq[t], bind=True)
                            pp.append(out.x_pred)
                            tt.append(seq[t + 1])
                        preds, tgts = torch.stack(pp), torch.stack(tt)
                else:
                    if gru:
                        preds, _ = model.forward_sequence(seq)
                        preds = preds[:-1]
                    else:
                        preds = model.forward(seq).prediction[:-1]
                    tgts = seq[1:]
                mse += F.mse_loss(preds, tgts).item()
                cos += F.cosine_similarity(preds, tgts, dim=-1).mean().item()
                if return_top1 and obs_bank is not None:
                    top1 += top1_from_obs(preds, tgts, obs_bank)
                n += 1
        if return_top1:
            return mse / n, cos / n, top1 / n
        return mse / n, cos / n

    def run_queries(model, name: str, walk_obs, queries, score_fn) -> list:
        """Bind the context walk, then run every query (both protocols).

        Unified arm dispatch:
          gru*        stream the walk ONCE -> continue from h_walk
          transformer last-position prediction over [walk, prefix]
          state arms  bind the walk (TEM step loop / hopfield one-pass),
                      reset the recurrent state, replay the prefix with
                      bind=False, read through the trained gated formula
        """
        state_arm = name in STATE_ARMS
        gru = is_gru(name)
        rows = []
        with torch.no_grad():
            h_walk = None
            if state_arm:
                model.reset_memory()
                if name == HOP_ARM:
                    model.bind_sequence(walk_obs)     # one encode, causal
                else:
                    for x in walk_obs:
                        model.forward(x, bind=True)
            elif gru:
                _, h_walk = model.forward_sequence(walk_obs)
                h_walk = h_walk.view(1, 1, -1)

            for q in queries:
                prefix_obs = q["prefix_obs"]
                if state_arm:
                    model.reset_state()
                    out = None
                    for x in prefix_obs:
                        out = model.forward(x, bind=False)
                    x_read = out.x_pred
                    meta = out.metadata
                    a = meta.get("gate_alpha")
                    alpha = float(a.item()) if a is not None else float("nan")
                    conf = float(meta["confidence"].item())
                    ratio = float(meta.get("scale_ratio", 1.0))
                elif gru:
                    h = h_walk
                    for x in prefix_obs:
                        out = model.forward(x, hidden=h)
                        h = out.hidden
                    x_read = out.prediction.squeeze(0)
                    alpha = conf = float("nan")
                    ratio = 1.0
                else:
                    seq = torch.cat([walk_obs, prefix_obs], dim=0)
                    x_read = model.forward(seq).prediction[-1]
                    alpha = conf = float("nan")
                    ratio = 1.0
                hit, cos = score_fn(x_read, q)
                rows.append({"hit": hit, "cos": cos,
                             "covered": bool(q["covered"]),
                             "alpha": alpha, "conf": conf, "ratio": ratio})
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
            "top1_cov": mean("hit", cov),
            "top1_uncov": mean("hit", unc),
            "coverage": len(cov) / len(rows) if rows else float("nan"),
            "cos": mean("cos", rows),
            "alpha": mean("alpha", rows),
            "conf": mean("conf", rows),
            "n": len(rows),
        }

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

    # ------------------------------------------------- benchmark 1: 10x10 grid
    def grid_proto(bcfg: dict) -> dict:
        n_x = bcfg["n_x"]
        data_cfg, zs_cfg = bcfg["data"], bcfg["zeroshot"]
        cl_cfg, val_cfg = bcfg["continual"], bcfg["val"]
        schedule = cl_cfg["schedule"]

        dataset = TinyGridWorld(
            grid_size=data_cfg["grid_size"], n_envs=data_cfg["n_envs"],
            obs_dim=n_x, heldout_frac=data_cfg["heldout_frac"],
            seed=data_cfg["seed"], traj_length=data_cfg["traj_length"],
            n_train_trajectories=data_cfg["n_train_trajectories"],
            n_val_trajectories=data_cfg["n_val_trajectories"],
        ).generate()
        obs = dataset.observations            # (n_envs, N, n_x)
        adj_full, adj_train = dataset.adjacency, dataset.adjacency_train
        heldout = dataset.heldout_edges       # (36, 2)
        n_states = data_cfg["grid_size"] ** 2

        def make_walk(adj, length, wseed) -> list[int]:
            rng = np.random.RandomState(wseed)
            s = int(rng.randint(0, n_states))
            walk = [s]
            for _ in range(length - 1):
                nb = torch.where(adj[walk[-1]] > 0)[0].tolist()
                walk.append(nb[int(rng.randint(0, len(nb)))])
            return walk

        def walk_seed(env: int, t_ctx: int, seed: int) -> int:
            # no stage/model/arm component: R[k][j] changes only with the model
            return 10000 * env + 100 * t_ctx + seed

        def score_fn_for(env: int):
            obs_env = obs[env].to(device)

            def score_fn(x, q):
                sims = F.cosine_similarity(x[None], obs_env, dim=-1)
                s = int(sims.argmax())
                v = q["targets"][0]
                cos = F.cosine_similarity(x[None], obs_env[v:v + 1]).item()
                return int(s == v), cos
            return score_fn

        def part(env: int, t_ctx: int, cond: str, seed: int):
            adj = adj_train if cond == "strict" else adj_full
            walk = make_walk(adj, t_ctx, walk_seed(env, t_ctx, seed))
            obs_env = obs[env].to(device)
            walk_obs = obs_env[walk]
            walk_edges = set(zip(walk[:-1], walk[1:]))
            qs = []
            for u, v in heldout.tolist():      # both directions
                for a, b in ((u, v), (v, u)):
                    qs.append({"prefix_obs": obs_env[a:a + 1],
                               "targets": [b],
                               "covered": (a, b) in walk_edges})
            return walk_obs, qs, score_fn_for(env)

        def train_seqs(k: int):
            return [obs[k][t].to(device)
                    for t in dataset.train_trajectories]

        def val_seqs():
            return [obs[e][t].to(device) for e in val_cfg["envs"]
                    for t in dataset.val_trajectories]

        def r_probe(env: int, seed: int):
            return part(env, cl_cfg["eval_context_length"], "revealed", seed)

        def zs_entries(seed: int):
            entries = []
            for t_ctx in zs_cfg["context_lengths"]:
                for cond in zs_cfg["conditions"]:
                    parts = [part(env, t_ctx, cond, seed)
                             for env in zs_cfg["test_envs"]]
                    entries.append((t_ctx, cond, parts))
            return entries

        headline_key = (f"{zs_cfg['headline_context']}"
                        f"|{zs_cfg['conditions'][-1]}")
        print(f"\n[grid] {n_states} states, {len(heldout)} held-out edges "
              f"({2 * len(heldout)} directed queries), "
              f"{len(schedule)} stages E{schedule[0]}..E{schedule[-1]}, "
              f"ZS envs E{zs_cfg['test_envs'][0]}"
              f"..E{zs_cfg['test_envs'][-1]}, chance {1 / n_states:.3f}")
        return {"train_seqs": train_seqs, "val_seqs": val_seqs,
                "r_probe": r_probe, "zs_entries": zs_entries,
                "headline_key": headline_key, "chance": 1.0 / n_states,
                "obs_bank": (lambda e: obs[e].to(device)),
                "label": f"10x10 grid (Stage-8 protocol)"}

    # ----------------------------------------------- benchmark 2: WN18RR
    def wn18rr_proto(bcfg: dict) -> dict:
        n_x = bcfg["n_x"]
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

        def walk_seed(task: int, t_ctx: int, seed: int) -> int:
            return 10000 * task + 100 * t_ctx + seed

        def part(task: int, t_ctx: int, seed: int):
            obs_task = tasks[task].obs.to(device)
            walk = dataset.make_walk(task, t_ctx,
                                     walk_seed(task, t_ctx, seed))
            walk_obs = obs_task[walk]
            walk_edges = set(zip(walk[:-1], walk[1:]))
            qs = []
            for q in queries[task]:
                qs.append({
                    "prefix_obs": obs_task[q.prefix],
                    "targets": list(q.targets),
                    "covered": any((q.prefix[-1], t) in walk_edges
                                   for t in q.targets),
                })

            def score_fn(x, q):
                sims = F.cosine_similarity(x[None], obs_task, dim=-1)
                s = int(sims.argmax())
                hit = int(s in q["targets"])
                cos = max(F.cosine_similarity(
                    x[None], obs_task[t:t + 1]).item() for t in q["targets"])
                return hit, cos
            return walk_obs, qs, score_fn

        def train_seqs(k: int):
            return [tasks[k].obs[tr].to(device)
                    for tr in tasks[k].train_trajectories]

        def val_seqs():
            return [tasks[k].obs[tr].to(device) for k in val_cfg["tasks"]
                    for tr in tasks[k].val_trajectories]

        def r_probe(task: int, seed: int):
            return part(task, cl_cfg["eval_context_length"], seed)

        def zs_entries(seed: int):
            entries = []
            for t_ctx in zs_cfg["context_lengths"]:
                parts = [part(k, t_ctx, seed) for k in schedule]
                entries.append((t_ctx, "guided", parts))
            return entries

        chance = float(np.mean(
            [len(q.targets) / n_nodes[k]
             for k in schedule for q in queries[k]]))
        headline_key = f"{zs_cfg['headline_context']}|guided"
        print(f"\n[wn18RR] {dataset.metadata['source']} — "
              f"{dataset.metadata['n_entities_total']} entities, "
              f"{len(schedule)} disjoint tasks x {n_nodes[0]} entities, "
              f"{dataset.metadata['queries_total']} guided-prefix queries "
              f"(chance {chance:.4f})")
        return {"train_seqs": train_seqs, "val_seqs": val_seqs,
                "r_probe": r_probe, "zs_entries": zs_entries,
                "headline_key": headline_key, "chance": chance,
                "obs_bank": (lambda e: tasks[e].obs.to(device)),
                "label": "WN18RR (Stage-10 protocol)"}

    # ------------------------------------------- persistence (ckpt + resume)
    def load_run(d: Path) -> dict | None:
        try:
            return json.loads((d / "results.json").read_text())
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            return None

    def run_one(bname: str, bcfg: dict, variant: dict, seed: int, d: Path,
                mask, minfo, proto: dict) -> dict:
        """Train (or resume) one arm x seed; ckpt after every stage."""
        name = variant["name"]
        n_x, n_g = bcfg["n_x"], bcfg["n_g"]
        tr_cfg, tem_cfg = bcfg["training"], bcfg["tem"]
        schedule = bcfg["continual"]["schedule"]
        K = len(schedule)
        d.mkdir(parents=True, exist_ok=True)

        model = build_placed(variant, mask, seed, bcfg)
        opt = torch.optim.Adam(model.parameters(), lr=tr_cfg["lr"])

        ewc = (EWCRegularizer(lam=float(cm_cfg["ewc"]["lambda"]))
               if name == EWC_ARM else None)
        replay = None
        if name == REPLAY_ARM:
            # the exact float budget of the engram memory it replaces
            budget = tem_cfg["engram_slots"] * (n_g + n_x)
            floats_per_seq = int(proto["train_seqs"](schedule[0])[0].numel())
            replay = ReservoirReplayBuffer(max_floats=budget,
                                           floats_per_seq=floats_per_seq,
                                           seed=seed)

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
            restore_memory(model, ck.get("memory"))
            if ewc is not None:
                ewc.load_state_dict(ck["ewc"])
                ewc.to(device)             # ckpt tensors arrive on CPU
            if replay is not None:
                replay.load_state_dict(ck["replay"])
                replay.to(device)
            print(f"  {name:20s} seed={seed} RESUME {ckpts[-1].name} "
                  + (f"-> continue at stage {start_stage + 1}/{K}"
                     if start_stage < K else
                     f"-> all {K} stages done, re-evaluating"))

        curve = TrainingCurveLogger(
            tracker, f"{bname}_{name}", seed,
            epochs_per_stage=int(bcfg["training"]["n_epochs"]),
            start_stage=start_stage)
        for k in range(start_stage, K):
            seqs = proto["train_seqs"](schedule[k])
            def epoch_cb(ep, loss, ep_preds, ep_tgts, _k=k):
                bank = proto["obs_bank"](schedule[_k])
                tp = (top1_from_obs(torch.cat(ep_preds),
                                    torch.cat(ep_tgts), bank)
                      if ep_preds else None)
                snap = snapshot_memory(model)
                v = evaluate_val(model, name, proto["val_seqs"](),
                                 max_trajectories=2, return_top1=True,
                                 obs_bank=bank)
                restore_memory(model, snap)
                curve.record_val(_k, epoch=ep, val_mse=v[0], val_cos=v[1],
                                 val_top1=v[2])
                curve.record_epoch(_k, ep, train_loss=loss,
                                   train_top1=tp)
            stage_losses.append(train_stage(model, name, seqs, opt, bcfg,
                                            ewc=ewc, replay=replay,
                                            epoch_cb=epoch_cb))
            # --- continual bookkeeping AFTER the stage
            if ewc is not None:
                fisher = empirical_diagonal_fisher(model, seqs, _gru_seq_loss)
                ewc.consolidate(model, fisher)
            if replay is not None:
                replay.add(seqs)
            # --- R probes (snapshot/restore the bound memory)
            model.eval()
            mem_before = snapshot_memory(model)
            for j in range(K):
                walk_obs, qs, sc = proto["r_probe"](schedule[j], seed)
                rows = run_queries(model, name, walk_obs, qs, sc)
                R[k, j] = summarise(rows)["top1"]
            restore_memory(model, mem_before)
            curve.record_stage(k, r_row=list(R[k]),
                               acc=float(np.mean(R[k])),
                               bwt=(float(R[k, k - 1] - R[k - 1, k - 1])
                                    if k > 0 else None))
            if hasattr(model, "reset_state"):
                model.reset_state()
            torch.save({
                "next_stage": k + 1, "variant": name, "seed": seed,
                "model": model.state_dict(), "opt": opt.state_dict(),
                "memory": snapshot_memory(model), "R": R,
                "stage_losses": stage_losses,
                "ewc": ewc.state_dict() if ewc is not None else None,
                "replay": replay.state_dict() if replay is not None else None,
            }, d / f"ckpt_stage{k + 1}.pt")

        # --- validation (online binding, reset per trajectory)
        val_mse, val_cos = evaluate_val(model, name, proto["val_seqs"]())
        # --- zero-shot evaluation (pooled per (t_ctx, condition))
        zs = {}
        for t_ctx, cond, parts in proto["zs_entries"](seed):
            rows: list[dict] = []
            for walk_obs, qs, sc in parts:
                rows += run_queries(model, name, walk_obs, qs, sc)
            zs[f"{t_ctx}|{cond}"] = summarise(rows)

        params = sum(p.numel() for p in model.parameters())
        act, rho = active_params(model, n_g)
        if replay is not None:
            mem_floats = int(replay.max_floats)
        elif hasattr(model, "memory"):
            mem_floats = int(model.memory.E.numel())
        else:
            mem_floats = 0
        run = {"params": params, "active_params": act, "rho": rho,
               "mask_info": minfo, "memory_floats": mem_floats,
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
              f"ZS top1={z_head['top1']:.4f} top1|cov="
              f"{z_head['top1_cov']:.4f} (cov={z_head['coverage']:.3f}) "
              f"ACC={run['acc']:.4f} BWT={run['bwt']:+.4f} "
              f"mem={mem_floats}")
        tracker.log({
            f"{bname}/seed/{name}/{seed}/val_mse": val_mse,
            f"{bname}/seed/{name}/{seed}/val_cos": val_cos,
            f"{bname}/seed/{name}/{seed}/zs_top1": z_head["top1"],
            f"{bname}/seed/{name}/{seed}/zs_top1_cov": z_head["top1_cov"],
            f"{bname}/seed/{name}/{seed}/zs_coverage": z_head["coverage"],
            f"{bname}/seed/{name}/{seed}/acc": run["acc"],
            f"{bname}/seed/{name}/{seed}/bwt": run["bwt"],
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
            if name in SEQ_ARMS or variant.get("topology") in (None, "none"):
                mask, minfo = None, {"mask_density": 1.0}
            else:
                mask, minfo = build_mask(variant["topology"], seeds[0],
                                         {**bcfg["topology"], "_n_g": n_g})

            seed_runs = []
            for seed in seeds:
                d = results_root / bname / f"{name}_seed{seed}"
                run = load_run(d)
                if run is not None:
                    print(f"  {name:20s} seed={seed} complete -> skip")
                    seed_runs.append(run)
                    continue
                t0 = time.time()
                seed_runs.append(
                    run_one(bname, bcfg, variant, seed, d, mask, minfo,
                            proto))
                n_run += 1
                print(f"    ({time.time() - t0:.1f}s)")

            # ---------------------------------------------------- aggregate
            results[name] = {
                "variant": variant,
                "params": seed_runs[0]["params"],
                "active_params": seed_runs[0]["active_params"],
                "rho": seed_runs[0]["rho"],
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
                results[name]["zs"][key] = {
                    f: agg([r["zs"][key][f] for r in seed_runs])
                    for f in ("top1", "top1_cov", "top1_uncov", "coverage",
                              "cos", "alpha", "conf")
                }
            if "gate_gamma" in seed_runs[0]:
                results[name]["gate_gamma"] = agg(
                    [r["gate_gamma"] for r in seed_runs])
                results[name]["gate_tau"] = agg(
                    [r["gate_tau"] for r in seed_runs])

            z = results[name]["zs"][proto["headline_key"]]
            tracker.log({
                f"{bname}/model/{name}/params": results[name]["params"],
                f"{bname}/model/{name}/active_params":
                    results[name]["active_params"],
                f"{bname}/model/{name}/memory_floats":
                    results[name]["memory_floats"],
                f"{bname}/model/{name}/rho": results[name]["rho"],
                f"{bname}/model/{name}/val_mse": results[name]["val_mse"][0],
                f"{bname}/model/{name}/val_cos": results[name]["val_cos"][0],
                f"{bname}/model/{name}/zs_top1": z["top1"][0],
                f"{bname}/model/{name}/zs_top1_cov": z["top1_cov"][0],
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
    protos = {"grid": grid_proto(exp["grid"]),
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
        tgt = next(v for v in variants if v["name"] == "sw_etem")
        tgt_dir = results_root / "grid" / "sw_etem_seed42"
        orig = all_results["grid"]["sw_etem"]
        (tgt_dir / "results.json").unlink()
        print("\n--- resume test: deleted grid/sw_etem_seed42/results.json, "
              "rerunning (must RESUME from ckpt_stage2, no retraining) ---")
        mask, minfo = build_mask(tgt["topology"], seeds[0],
                                 {**bench_cfgs["grid"]["topology"],
                                  "_n_g": bench_cfgs["grid"]["n_g"]})
        rerun = run_one("grid", bench_cfgs["grid"], tgt, 42, tgt_dir, mask,
                        minfo, protos["grid"])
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

    # ------------------------------------- budget parity (core fairness claim)
    print("\n" + "=" * 84)
    print("  MEMORY BUDGET PARITY — sw_etem / transformer_replay / "
          "hopfield_transformer hold identical episodic float budgets")
    print("  " + "-" * 80)
    for bname in BENCHES:
        bcfg = bench_cfgs[bname]
        budget = (bcfg["tem"]["engram_slots"]
                  * (bcfg["n_g"] + bcfg["n_x"]))
        r = all_results[bname]
        got = {a: r[a]["memory_floats"]
               for a in ("sw_etem", "engram_tem", "transformer_replay",
                         "hopfield_transformer")}
        assert all(v == budget for v in got.values()), \
            f"{bname}: budget mismatch {got} != {budget}"
        for a in ("gru", "gru_ewc", "transformer"):
            assert r[a]["memory_floats"] == 0, f"{a} must have no memory"
        print(f"  {bname:7s} budget = {budget:6d} floats "
              f"(= {bcfg['tem']['engram_slots']} slots x "
              f"({bcfg['n_g']}+{bcfg['n_x']}))  "
              + "  ".join(f"{a}={v}" for a, v in got.items()) + "  ✓")
    print("=" * 84)

    # ------------------------------------------------------- summary tables
    def fmt(pair):
        return f"{pair[0]:.4f}±{pair[1]:.4f}"

    ZS_FIELDS = ("top1", "top1_cov", "coverage")

    for bname in BENCHES:
        bcfg = bench_cfgs[bname]
        proto = protos[bname]
        results = all_results[bname]
        hc = proto["headline_key"]
        chance = proto["chance"]
        K = len(bcfg["continual"]["schedule"])

        # --- unified table (the Stage-13 deliverable)
        print("\n" + "=" * 132)
        print(f"  UNIFIED TABLE — {bname.upper()} ({proto['label']}), "
              f"{K}-stage continual, ZS headline key '{hc}'")
        print("  " + "-" * 128)
        print(f"  {'Model':20s} {'Active Params':>13s} {'Memory Floats':>14s} | "
              f"{'Val MSE':>13s} | {'ZS Top-1|cov':>14s} | "
              f"{'Continual ACC':>14s} {'BWT':>13s}")
        print("  " + "-" * 128)
        for name, r in results.items():
            z = r["zs"][hc]
            print(f"  {name:20s} {r['active_params']:13d} "
                  f"{r['memory_floats']:14d} | "
                  f"{fmt(r['val_mse']):>13s} | {fmt(z['top1_cov']):>14s} | "
                  f"{fmt(r['acc']):>14s} {fmt(r['bwt']):>13s}")
        print("  " + "-" * 128)
        print(f"  {'chance':20s} {'-':>13s} {'0':>14s} | {'-':>13s} | "
              f"{chance:14.4f} | {chance:14.4f} {'0.000':>13s}")
        print("  Memory Floats = external episodic budget (engram slots x "
              "(n_g+n_x) / replay cap; 0 = stateless).")
        print("  Active Params = total - (n_g^2 - mask entries); baselines "
              "and hopfield_transformer have no W_a mask.")
        print("=" * 132)

        # --- supplementary table: raw ZS Top-1 + coverage
        print("\n" + "=" * 84)
        print(f"  TABLE 2 — {bname.upper()} zero-shot raw Top-1 / coverage "
              f"(headline context)")
        print("  " + "-" * 80)
        print(f"  {'Model':20s} {'ZS Top-1':>13s} {'coverage':>11s} "
              f"{'ZS Top-1|cov':>15s} {'cos':>9s}")
        print("  " + "-" * 80)
        for name, r in results.items():
            z = r["zs"][hc]
            print(f"  {name:20s} {fmt(z['top1']):>13s} "
                  f"{fmt(z['coverage']):>11s} {fmt(z['top1_cov']):>15s} "
                  f"{fmt(z['cos']):>9s}")
        print("  " + "-" * 80)
        print(f"  {'chance':20s} {chance:13.4f} {'-':>11s} {'-':>15s} "
              f"{'-':>9s}")
        print("=" * 84)

        tracker.log_table(
            f"table/{bname}_unified",
            ["Model", "Active Params", "Memory Floats", "Val MSE",
             f"ZS Top-1|cov t{bcfg['zeroshot']['headline_context']}",
             "Continual ACC", "BWT"],
            [[n, r["active_params"], r["memory_floats"],
              round(r["val_mse"][0], 4),
              round(r["zs"][hc]["top1_cov"][0], 4),
              round(r["acc"][0], 4), round(r["bwt"][0], 4)]
             for n, r in results.items()],
        )
        tracker.log_table(
            f"table/{bname}_zeroshot",
            ["Model", "ZS Top-1", "ZS Top-1|cov", "Coverage"],
            [[n, round(r["zs"][hc]["top1"][0], 4),
              round(r["zs"][hc]["top1_cov"][0], 4),
              round(r["zs"][hc]["coverage"][0], 4)]
             for n, r in results.items()],
        )

        # --- W&B sweep metrics
        for name, r in results.items():
            for key, z in r["zs"].items():
                t_ctx, cond = key.split("|")
                log = {f"{bname}/zs/{cond}/t{t_ctx}/{name}/{f}": z[f][0]
                       for f in ZS_FIELDS}
                log.update({f"{bname}/zs/{cond}/t{t_ctx}/{name}/{f}_std":
                            z[f][1] for f in ZS_FIELDS})
                tracker.log(log)

    # -------------------------------------------------------- visualization
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        colors = {
            "sw_etem": "#4CAF50",
            "engram_tem": "#00BCD4",
            "gru": "#FF9800",
            "gru_ewc": "#FF5722",
            "transformer": "#E91E63",
            "transformer_replay": "#9C27B0",
            "hopfield_transformer": "#3F51B5",
        }
        arms = [v["name"] for v in variants]
        g_res, w_res = all_results["grid"], all_results["wn18rr"]
        g_key = protos["grid"]["headline_key"]
        w_key = protos["wn18rr"]["headline_key"]
        g_chance, w_chance = protos["grid"]["chance"], protos["wn18rr"]["chance"]

        fig, axes = plt.subplots(2, 2, figsize=(14.5, 10))
        x = np.arange(len(arms))
        w = 0.36

        def grouped_bar(ax, series, chance_v, title, ylab):
            """series = [(label, values, errs, alpha, hatch), ...]"""
            for i, (lab, vals, errs, al, hat) in enumerate(series):
                ax.bar(x + (i - 0.5) * w, vals, w, yerr=errs, capsize=2,
                       alpha=al, hatch=hat,
                       color=[colors.get(a, "#333333") for a in arms],
                       edgecolor="black", linewidth=0.4, label=lab)
            ax.axhline(chance_v, color="red", ls="--", lw=1.4,
                       label=f"chance ({chance_v:.4f})")
            ax.set_xticks(x)
            ax.set_xticklabels(arms, rotation=30, ha="right", fontsize=8)
            ax.set_ylabel(ylab)
            ax.set_title(title, fontsize=10)
            ax.set_ylim(0, None)
            ax.legend(fontsize=7.5)
            ax.grid(True, alpha=0.3, axis="y")

        # (a) grid ZS Top-1|cov + continual ACC
        grouped_bar(
            axes[0, 0],
            [("ZS Top-1|cov",
              [g_res[a]["zs"][g_key]["top1_cov"][0] for a in arms],
              [g_res[a]["zs"][g_key]["top1_cov"][1] for a in arms],
              0.95, None),
             ("Continual ACC",
              [g_res[a]["acc"][0] for a in arms],
              [g_res[a]["acc"][1] for a in arms],
              0.45, "//")],
            g_chance,
            "(a) 10×10 grid — ZS Top-1|cov & continual ACC "
            "(Stage-8 protocol)",
            "Top-1 / ACC")

        # (b) WN18RR raw ZS link Top-1 + continual ACC
        grouped_bar(
            axes[0, 1],
            [("ZS link Top-1",
              [w_res[a]["zs"][w_key]["top1"][0] for a in arms],
              [w_res[a]["zs"][w_key]["top1"][1] for a in arms],
              0.95, None),
             ("Continual ACC",
              [w_res[a]["acc"][0] for a in arms],
              [w_res[a]["acc"][1] for a in arms],
              0.45, "//")],
            w_chance,
            "(b) WN18RR — ZS link Top-1 & continual ACC "
            "(Stage-10 protocol)",
            "Top-1 / ACC")

        # (c) WN18RR retention curves E0 -> E4
        ax = axes[1, 0]
        K_w = w_res[arms[0]]["R"].shape[0]
        stages = list(range(K_w))
        for a in arms:
            ys = [float(np.mean(w_res[a]["R"][k, :])) for k in stages]
            ax.plot(stages, ys, marker="o", ms=4.5, lw=1.5,
                    color=colors.get(a, "#333333"), label=a)
        ax.axhline(w_chance, color="red", ls="--", lw=1.4,
                   label=f"chance ({w_chance:.4f})")
        ax.set_xticks(stages)
        ax.set_xticklabels([f"E{k}" for k in stages])
        ax.set_xlabel("continual stage (after training on task)")
        ax.set_ylabel("mean link Top-1 over tasks")
        ax.set_title(f"(c) WN18RR retention E0→E{K_w - 1} "
                     f"(walk t={bench_cfgs['wn18rr']['continual']['eval_context_length']})",
                     fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

        # (d) BWT across all 7 arms, both benchmarks
        ax = axes[1, 1]
        ax.bar(x - w / 2, [g_res[a]["bwt"][0] for a in arms], w,
               yerr=[g_res[a]["bwt"][1] for a in arms], capsize=2,
               alpha=0.9, color="#4CAF50", edgecolor="black", lw=0.4,
               label="grid (10×10)")
        ax.bar(x + w / 2, [w_res[a]["bwt"][0] for a in arms], w,
               yerr=[w_res[a]["bwt"][1] for a in arms], capsize=2,
               alpha=0.9, color="#3F51B5", edgecolor="black", lw=0.4,
               label="WN18RR")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(arms, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("BWT  (R[T,j] − R[j,j], mean over j)")
        ax.set_title("(d) Backward transfer — all 7 arms, both benchmarks",
                     fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plot_path = Path("experiments/plots/step13_continual_baselines.png")
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=110)
        plt.close()
        print(f"\nPlot saved: {plot_path}")
        tracker.log_artifact(plot_path)
    except ImportError:
        print("\n(matplotlib not available — skipping plot)")

    # --------------------------------------------- final W&B dump + summary
    tracker.log({
        "chance/grid": protos["grid"]["chance"],
        "chance/wn18rr": protos["wn18rr"]["chance"],
        "ewc/lambda": float(cm_cfg["ewc"]["lambda"]),
        "replay/ratio": int(cm_cfg["replay"]["ratio"]),
        "replay/weight": float(cm_cfg["replay"]["weight"]),
        "timing/total_seconds": time.time() - t_start,
    })
    tracker.finish()

    summary = {}
    for bname in BENCHES:
        hc = protos[bname]["headline_key"]
        summary[bname] = {
            "chance": protos[bname]["chance"],
            "headline_key": hc,
            "models": {n: {"active_params": r["active_params"],
                           "rho": r["rho"],
                           "memory_floats": r["memory_floats"],
                           "val_mse": r["val_mse"][0],
                           "zs_top1": r["zs"][hc]["top1"][0],
                           "zs_top1_cov": r["zs"][hc]["top1_cov"][0],
                           "zs_coverage": r["zs"][hc]["coverage"][0],
                           "acc": r["acc"][0], "bwt": r["bwt"][0]}
                       for n, r in all_results[bname].items()}}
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
