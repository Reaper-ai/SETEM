# experiments/step11_complex_grid.py
"""Step 11: complex spatial grids — walls, doorway bottlenecks, objects.

Stages 1-10 ran on uniform lattices / static graphs. Stage 11 puts the
Stage-13 upgraded suite into a **12x12 4-room apartment**: impassable
walls with 8 single-cell doorway gaps (the only cross-room passages,
held OUT of training walks), environment-specific internal obstacles,
and 6 pickable object types whose bindings can change MID-TRAJECTORY
(interact/pickup removes the object; observe re-reads in place).

  Arms (7 x 3 seeds, memory budgets matched)
    sw_etem               TEMCore + small-world mask (rho=0.125) + engram
    engram_tem            TEMCore dense + engram
    random_sparse_etem    TEMCore random-sparse mask + engram  <- the
                          density-matched control for the SW contrast
    vanilla_tem           TEMCore dense + transient Hebbian M (n_g x n_x
                          = 6,144 floats — different memory type, not in
                          the parity set)
    gru_ewc               GRU + diagonal-Fisher EWC (lambda = 5000)
    transformer_replay    Transformer + reservoir replay capped at the
                          engram float budget (22,528)
    hopfield_transformer  causal Transformer + the SAME EngramHopfield
                          and gated/scale_match readout as TEMCore,
                          d_model = n_g (identical budget)
    Memory parity asserted at run time: sw_etem = engram_tem =
    random_sparse_etem = hopfield_transformer = transformer_replay =
    engram_slots * (n_g + n_x) = 128 * (128 + 48) = 22,528 floats.

  Protocol (data from src/data/complex_grid_world.py)
    train E0..E5 sequentially (no replay) on STRICT adjacency — doorway
    crossings are never seen at train time; val = online binding on
    strict val walks; R probes after every stage = pooled doorway +
    object queries on every seen env (revealed walk t=200); ZS on novel
    E6/E7 (novel obstacle + object layouts):
      doorway  32 directed crossing edges/env, strict + revealed walks
               (headline t=100 revealed), chance 1/|valid| = 0.0083
      object   multi-step cross-room prefix around the wall, answer =
               object TYPE at the target (headline t=100 revealed),
               chance 1/6 = 0.1667
    Plus a gate probe: mean gate alpha on object vs empty target cells
    during online-binding validation (panel d).

  Unified table (the Stage-11 deliverable):
    Model | Active Params | Memory Floats | Val MSE | ZS Object Top-1|cov |
    ZS Doorway Top-1|cov | Continual ACC | BWT
    followed by an explicit sw_etem vs random_sparse_etem doorway
    bottleneck contrast block.

  2x2 plot experiments/plots/step11_complex_grid.png:
    (a) ZS object-location Top-1|cov   (b) doorway shortcuts SW vs RS
    (c) continual retention E0->E5      (d) gate alpha object vs empty

Persistence: results/stage11_complex_grid/<arm>_seed<seed>/ckpt_stage{k}.pt
(model + optimizer + memory [engram OR hebbian] + EWC/replay + R) and
results.json; re-runs skip completed pairs and resume mid-model.

Run `main(config_path, demo=True)` for a <60 s smoke run (1 seed,
schedule [0,1], W&B disabled) that also verifies checkpoint resumption.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

CONFIG_PATH = "configs/exp11_complex_grid.yaml"

# ------------------------------------------------------------- arm families
GRU_ARMS = {"gru_ewc"}
TF_ARMS = {"transformer_replay"}
SEQ_ARMS = GRU_ARMS | TF_ARMS              # forward_sequence interface
STATE_ARMS = {"sw_etem", "engram_tem", "random_sparse_etem", "vanilla_tem",
              "hopfield_transformer"}
HOP_ARM = "hopfield_transformer"
EWC_ARM = "gru_ewc"
REPLAY_ARM = "transformer_replay"
# arms whose external memory is held to the SAME float budget
BUDGET_ARMS = {"sw_etem", "engram_tem", "random_sparse_etem",
               HOP_ARM, REPLAY_ARM}
ARM_COLORS = {
    "sw_etem": "#4CAF50",
    "engram_tem": "#00BCD4",
    "random_sparse_etem": "#CDDC39",
    "vanilla_tem": "#FFC107",
    "gru_ewc": "#FF5722",
    "transformer_replay": "#9C27B0",
    "hopfield_transformer": "#3F51B5",
}


def main(config_path: str = CONFIG_PATH, demo: bool = False) -> None:
    import sys
    sys.path.insert(0, ".")

    import numpy as np
    import torch
    import torch.nn.functional as F

    from src.data.complex_grid_world import ComplexGridWorld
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
        b = exp["benchmark"]
        b["training"]["n_epochs"] = 2
        b["data"].update(n_train_trajectories=4, traj_length=12,
                         n_val_trajectories=2, n_obstacles=4)
        b["zeroshot"].update(context_lengths=[50], headline_context=50,
                             n_paths_per_object=1, max_path_len=20)
        b["continual"].update(schedule=[0, 1], eval_context_length=40)
        exp["results_dir"] = "results/stage11_complex_grid_demo"
        wandb_config = {**wandb_config, "mode": "disabled"}
        if Path(exp["results_dir"]).exists():
            shutil.rmtree(exp["results_dir"])     # deterministic demo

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
    bcfg = exp["benchmark"]

    # ------------------------------------------------------ shared utilities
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

    def build_model(variant: dict, mask, seed: int):
        torch.manual_seed(seed)
        name = variant["name"]
        n_x, n_g = bcfg["n_x"], bcfg["n_g"]
        tem_cfg, bas_cfg = bcfg["tem"], bcfg["baselines"]
        if name in GRU_ARMS:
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
            # d_model = n_g -> slot n_p = n_g + n_x -> budget parity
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

    def build_placed(variant: dict, mask, seed: int):
        return place(build_model(variant, mask, seed), device)

    def active_params(model, n_g: int) -> tuple[int, float]:
        """(active parameters, rho) — dead W_a entries do not count."""
        total = sum(p.numel() for p in model.parameters())
        if not hasattr(model, "S"):        # baselines + hopfield: no mask
            return int(total), 1.0
        active_wa = float(model.S.sum().item())
        rho = active_wa / (n_g * n_g)
        return int(total - (n_g * n_g - active_wa)), rho

    def snapshot_memory(model) -> dict | None:
        """Copy of the bound memory (engram OR hebbian), for probe safety.

        Neither EngramHopfield nor HebbianMemory is an nn.Module, so their
        state is NOT in state_dict — checkpoints must carry it separately.
        """
        if not hasattr(model, "memory"):            # GRU / Transformer
            return None
        mem = model.memory
        if hasattr(mem, "E"):                       # EngramHopfield
            return {"kind": "engram", "E": mem.E.clone(),
                    "active": mem.active_mask.clone(),
                    "ages": mem.slot_ages.clone(),
                    "counts": mem.slot_counts.clone(), "step": mem.step}
        return {"kind": "hebbian", "M": mem.M.clone(), "step": mem.step}

    def restore_memory(model, snap: dict | None) -> None:
        if snap is None:
            return
        mem = model.memory
        if snap["kind"] == "hebbian":
            mem.M.copy_(snap["M"])
            mem.step = snap["step"]
            return
        mem.E.copy_(snap["E"])
        mem.active_mask.copy_(snap["active"])
        mem.slot_ages.copy_(snap["ages"])
        mem.slot_counts.copy_(snap["counts"])
        mem.step = snap["step"]

    # ------------------------------------------------- train / eval helpers
    def _gru_seq_loss(m, s):
        preds, _ = m.forward_sequence(s)
        return F.mse_loss(preds[:-1], s[1:])

    def train_stage(model, name: str, seqs, opt, bcfg: dict,
                    ewc=None, replay=None, epoch_cb=None) -> float:
        """Train one continual stage (replay mixed in / EWC penalty on)."""
        tr_cfg, tem_cfg = bcfg["training"], bcfg["tem"]
        r_cfg = cm_cfg["replay"]
        state_arm = name in STATE_ARMS
        gru = name in GRU_ARMS
        last_loss = 0.0
        for ep in range(tr_cfg["n_epochs"]):
            model.train()
            epoch_loss = 0.0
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
                    else:
                        model.reset_state()
                        total = torch.zeros(1, device=device)
                        last_t = None
                        for t in range(len(seq) - 1):
                            out = model.forward(seq[t], bind=True)
                            last_t = F.mse_loss(out.x_pred, seq[t + 1])
                            total = total + last_t
                        loss = (total / (len(seq) - 1)
                                if tem_cfg["full_sequence_loss"] else last_t)
                else:
                    if gru:
                        preds, _ = model.forward_sequence(seq)
                    else:
                        preds = model.forward(seq).prediction
                    loss = F.mse_loss(preds[:-1], seq[1:])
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
                epoch_cb(ep, last_loss, None)
        return last_loss

    def evaluate_val(model, name: str, val_seqs, max_trajectories=None):
        """Next-observation MSE / cosine (memory reset + online binding)."""
        state_arm = name in STATE_ARMS
        gru = name in GRU_ARMS
        mse = cos = n = 0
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
                n += 1
        return mse / n, cos / n

    def run_queries(model, name: str, walk_obs, queries, score_fn) -> list:
        """Bind the context walk, then run every query (both families).

        Unified arm dispatch:
          gru*        stream the walk ONCE -> continue from h_walk
          transformer last-position prediction over [walk, prefix]
          state arms  bind the walk (TEM step loop / hopfield one-pass),
                      reset the recurrent state, replay the prefix with
                      bind=False, read through the trained gated formula
        Every row carries q["kind"] (doorway / object) so the R probe can
        report per-family diagnostics.
        """
        state_arm = name in STATE_ARMS
        gru = name in GRU_ARMS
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
                rows.append({"hit": hit, "cos": cos, "kind": q["kind"],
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

    def mean_hit(rs: list[dict]) -> float:
        return float(np.mean([r["hit"] for r in rs])) if rs else float("nan")

    # ------------------------------------- gate probe (plot panel d)
    def gate_probe(model, name: str, val_seqs, cell_dim: int,
                   empty_vec: torch.Tensor) -> tuple[float, float]:
        """Mean gate alpha when the NEXT cell holds an object vs is empty.

        Streams every validation trajectory online (bind=True) and pairs
        each step's gate alpha with whether the target observation's
        object subspace equals the shared empty vector. Only arms with a
        gated readout return a number (GRU / Transformer arms: NaN).
        """
        if name not in STATE_ARMS:
            return float("nan"), float("nan")
        obj_a: list[float] = []
        empty_a: list[float] = []
        model.eval()
        with torch.no_grad():
            for seq in val_seqs:
                model.reset_memory()
                for t in range(len(seq) - 1):
                    out = model.forward(seq[t], bind=True)
                    a = out.metadata.get("gate_alpha")
                    if a is None:
                        continue
                    nxt = seq[t + 1][cell_dim:]
                    if torch.allclose(nxt, empty_vec, atol=1e-5):
                        empty_a.append(float(a.item()))
                    else:
                        obj_a.append(float(a.item()))
                if hasattr(model, "reset_state"):
                    model.reset_state()
        g_obj = float(np.mean(obj_a)) if obj_a else float("nan")
        g_empty = float(np.mean(empty_a)) if empty_a else float("nan")
        return g_obj, g_empty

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

    # ------------------------------------- benchmark: complex 4-room grid
    def complex_proto(bcfg: dict) -> dict:
        n_x = bcfg["n_x"]
        data_cfg, zs_cfg = bcfg["data"], bcfg["zeroshot"]
        cl_cfg, val_cfg = bcfg["continual"], bcfg["val"]
        schedule = cl_cfg["schedule"]
        cell_dim = n_x - int(data_cfg["object_dim"])
        n_objects = int(data_cfg["n_objects"])

        world = ComplexGridWorld(
            grid_size=data_cfg["grid_size"], n_envs=data_cfg["n_envs"],
            obs_dim=n_x, object_dim=data_cfg["object_dim"],
            n_objects=n_objects, n_obstacles=data_cfg["n_obstacles"],
            seed=data_cfg["seed"], traj_length=data_cfg["traj_length"],
            n_train_trajectories=data_cfg["n_train_trajectories"],
            n_val_trajectories=data_cfg["n_val_trajectories"],
            action_probs=data_cfg.get("action_probs"),
        )
        ds = world.generate()
        md = ds.metadata
        cell_vectors = ds.cell_vectors.to(device)     # (K, N, cell_dim)
        object_table = ds.object_table.to(device)     # (n_objects, object_dim)
        empty_vec = ds.empty_vec.to(device)           # (object_dim,)
        valid_idx = [torch.where(ds.valid_mask[k])[0]
                     for k in range(md["n_envs"])]
        n_valid = [int(v.numel()) for v in valid_idx]
        zs_envs = zs_cfg["test_envs"]

        def walk_seed(env: int, t_ctx: int, seed: int) -> int:
            # no stage/arm component: R[k][j] changes only with the model
            return 10000 * env + 100 * t_ctx + seed

        def make_walk(env: int, t_ctx: int, cond: str, seed: int) -> dict:
            return world.walk(env, t_ctx, walk_seed(env, t_ctx, seed),
                              strict=(cond == "strict"))

        def doorway_qs(env: int, walk: dict) -> list[dict]:
            """32 directed crossing edges (both sides of every gap cell).

            ``covered`` = the context walk actually used that directed
            edge — impossible under ``strict`` (gap cells are closed), so
            strict coverage is identically 0 by construction.
            """
            walk_edges = set(zip(walk["states"][:-1], walk["states"][1:]))
            return [{"kind": "doorway", "cells": [int(u)], "target": int(v),
                     "covered": (int(u), int(v)) in walk_edges}
                    for u, v in ds.doorway_edges.tolist()]

        def object_qs(env: int, walk: dict, seed: int) -> list[dict]:
            """Multi-step cross-room prefixes ending one hop before an
            object still PRESENT at query time (walk final map).

            ``covered`` = the context walk visited the target cell; an
            object present at the end was never picked up, so it was
            present whenever the walk saw that cell.
            """
            raw = ds.object_queries(
                env, walk, n_paths=int(zs_cfg["n_paths_per_object"]),
                seed=seed, min_path_len=int(zs_cfg["min_path_len"]),
                max_path_len=int(zs_cfg["max_path_len"]))
            visited = set(walk["states"])
            return [{"kind": "object",
                     "cells": [int(c) for c in q["path"][:-1]],
                     "target": int(q["target"]), "type": int(q["type"]),
                     "covered": int(q["target"]) in visited}
                    for q in raw]

        def ref_obs(env: int, walk: dict) -> torch.Tensor:
            # query-time observations: cell parts fixed per env, object
            # parts follow the walk's FINAL placement (pickups applied)
            return ds.scoring_obs(env, walk["final_map"])

        def score_fn_for(env: int):
            cells = cell_vectors[env]             # (N, cell_dim)
            vidx = valid_idx[env]                 # (V,)
            cell_refs = cells[vidx]               # (V, cell_dim)
            inv = torch.full((md["n_states"],), -1, dtype=torch.long)
            inv[vidx] = torch.arange(vidx.numel())

            def score_fn(x, q):
                if q["kind"] == "doorway":
                    # location readout: cosine in the CELL subspace over
                    # the environment's passable cells (chance 1/|valid|)
                    sims = F.cosine_similarity(x[:cell_dim][None], cell_refs,
                                               dim=-1)
                    s = int(vidx[int(sims.argmax())])
                    hit = int(s == q["target"])
                    cos = float(sims[int(inv[q["target"]])])
                else:
                    # object readout: cosine in the OBJECT subspace over
                    # the shared type vectors (chance 1/n_objects)
                    sims = F.cosine_similarity(x[cell_dim:][None],
                                               object_table, dim=-1)
                    s = int(sims.argmax())
                    hit = int(s == q["type"])
                    cos = float(sims[q["type"]])
                return hit, cos
            return score_fn

        def part(env: int, t_ctx: int, cond: str, seed: int,
                 family: str):
            walk = make_walk(env, t_ctx, cond, seed)
            qs = (doorway_qs(env, walk) if family == "doorway"
                  else object_qs(env, walk, seed=seed * 31 + env))
            refs = ref_obs(env, walk)
            for q in qs:
                q["prefix_obs"] = refs[q["cells"]].to(device)
            return walk["obs"].to(device), qs, score_fn_for(env)

        def train_seqs(k: int):
            return [s.to(device) for s in ds.train_observations[k]]

        def val_seqs():
            return [ob.to(device) for e in val_cfg["envs"]
                    for ob in ds.val_observations[e]]

        def r_probe(env: int, seed: int):
            """Pooled doorway + object queries on a revealed walk."""
            walk = make_walk(env, cl_cfg["eval_context_length"], "revealed",
                             seed)
            qs = doorway_qs(env, walk) + object_qs(
                env, walk, seed=seed * 31 + env)
            refs = ref_obs(env, walk)
            for q in qs:
                q["prefix_obs"] = refs[q["cells"]].to(device)
            return walk["obs"].to(device), qs, score_fn_for(env)

        def zs_entries(seed: int):
            entries = []
            for t_ctx in zs_cfg["context_lengths"]:
                for cond in zs_cfg["conditions"]:   # strict / revealed
                    parts = [part(env, t_ctx, cond, seed, "doorway")
                             for env in zs_envs]
                    entries.append((t_ctx, f"doorway|{cond}", parts))
                parts = [part(env, t_ctx, "revealed", seed, "object")
                         for env in zs_envs]
                entries.append((t_ctx, "object|revealed", parts))
            return entries

        hc = int(zs_cfg["headline_context"])
        headline_dw = f"{hc}|doorway|revealed"
        headline_obj = f"{hc}|object|revealed"

        chance_dw = float(np.mean([1.0 / n_valid[e] for e in zs_envs]))
        chance_obj = 1.0 / n_objects
        # pooled R-probe chance (reference walk, fixed seed)
        ref_pooled = []
        for env in schedule:
            w = make_walk(env, cl_cfg["eval_context_length"], "revealed", 42)
            n_dw = len(doorway_qs(env, w))
            n_ob = len(object_qs(env, w, seed=42 * 31 + env))
            ref_pooled.append(
                (n_dw / n_valid[env] + n_ob * chance_obj) / (n_dw + n_ob))
        chance_r = float(np.mean(ref_pooled))

        print(f"\n[complex grid] {md['grid_size']}x{md['grid_size']} = "
              f"{md['n_states']} cells, {md['n_gaps']} doorway gaps "
              f"{md['gap_cells']}, {md['n_obstacles_per_env']} obstacles/env, "
              f"{len(schedule)} stages E{schedule[0]}..E{schedule[-1]}, "
              f"ZS envs E{zs_envs[0]}..E{zs_envs[-1]}")
        print(f"  doorway chance {chance_dw:.4f} (1/|valid|), "
              f"object chance {chance_obj:.4f} (1/{n_objects}), "
              f"pooled R chance {chance_r:.4f}, "
              f"train action mix {md['action_stats']}")
        return {"train_seqs": train_seqs, "val_seqs": val_seqs,
                "r_probe": r_probe, "zs_entries": zs_entries,
                "headline_dw": headline_dw, "headline_obj": headline_obj,
                "chance_dw": chance_dw, "chance_obj": chance_obj,
                "chance_r": chance_r, "cell_dim": cell_dim,
                "empty_vec": empty_vec, "n_valid": n_valid,
                "label": f"{md['grid_size']}x{md['grid_size']} 4-room "
                         f"complex grid (Stage-11 protocol)"}

    # ------------------------------------------- persistence (ckpt + resume)
    def load_run(d: Path) -> dict | None:
        try:
            return json.loads((d / "results.json").read_text())
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            return None

    def nanmean0(arrs: list) -> np.ndarray:
        """Stack + nan-mean over axis 0 (all-naN slices stay NaN)."""
        st = np.stack([np.asarray(a, dtype=float) for a in arrs])
        mask = ~np.isnan(st)
        cnt = mask.sum(axis=0)
        tot = np.where(mask, st, 0.0).sum(axis=0)
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)

    def run_one(variant: dict, seed: int, d: Path, mask, minfo,
                proto: dict) -> dict:
        """Train (or resume) one arm x seed; ckpt after every stage."""
        name = variant["name"]
        n_x, n_g = bcfg["n_x"], bcfg["n_g"]
        tr_cfg, tem_cfg = bcfg["training"], bcfg["tem"]
        schedule = bcfg["continual"]["schedule"]
        K = len(schedule)
        d.mkdir(parents=True, exist_ok=True)

        model = build_placed(variant, mask, seed)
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
        r_dw = np.full((K, K), np.nan)     # doorway-only R diagnostics
        r_obj = np.full((K, K), np.nan)    # object-only R diagnostics
        stage_losses: list[float] = []
        start_stage = 0
        ckpts = sorted(d.glob("ckpt_stage*.pt"))
        if ckpts:
            ck = torch.load(ckpts[-1], map_location="cpu",
                            weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            R = np.asarray(ck["R"], dtype=float)
            r_dw = np.asarray(ck.get("r_dw", r_dw), dtype=float)
            r_obj = np.asarray(ck.get("r_obj", r_obj), dtype=float)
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
            tracker, name, seed,
            epochs_per_stage=int(bcfg['training']['n_epochs']),
            start_stage=start_stage)
        for k in range(start_stage, K):
            seqs = proto["train_seqs"](schedule[k])
            def epoch_cb(ep, loss, _tp, _k=k):
                snap = snapshot_memory(model)
                v = evaluate_val(model, name, proto["val_seqs"](),
                                 max_trajectories=2)
                restore_memory(model, snap)
                curve.record_val(_k, epoch=ep, val_mse=v[0], val_cos=v[1])
                curve.record_epoch(_k, ep, train_loss=loss)
            stage_losses.append(train_stage(model, name, seqs, opt, bcfg,
                                            ewc=ewc, replay=replay,
                                            epoch_cb=epoch_cb))
            # --- continual bookkeeping AFTER the stage
            if ewc is not None:
                fisher = empirical_diagonal_fisher(model, seqs, _gru_seq_loss)
                ewc.consolidate(model, fisher)
            if replay is not None:
                replay.add(seqs)
            # --- R probes: pooled doorway + object (snapshot/restore memory)
            model.eval()
            mem_before = snapshot_memory(model)
            for j in range(K):
                walk_obs, qs, sc = proto["r_probe"](schedule[j], seed)
                rows = run_queries(model, name, walk_obs, qs, sc)
                R[k, j] = summarise(rows)["top1"]
                r_dw[k, j] = mean_hit(
                    [r for r in rows if r["kind"] == "doorway"])
                r_obj[k, j] = mean_hit(
                    [r for r in rows if r["kind"] == "object"])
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
                "r_dw": r_dw, "r_obj": r_obj,
                "stage_losses": stage_losses,
                "ewc": ewc.state_dict() if ewc is not None else None,
                "replay": replay.state_dict() if replay is not None else None,
            }, d / f"ckpt_stage{k + 1}.pt")

        # --- validation (online binding, reset per trajectory)
        val_mse, val_cos = evaluate_val(model, name, proto["val_seqs"]())
        # --- zero-shot evaluation (pooled per (t_ctx, family|condition))
        zs = {}
        for t_ctx, cond, parts in proto["zs_entries"](seed):
            rows: list[dict] = []
            for walk_obs, qs, sc in parts:
                rows += run_queries(model, name, walk_obs, qs, sc)
            zs[f"{t_ctx}|{cond}"] = summarise(rows)
        # --- gate probe (plot panel d): alpha on object vs empty targets
        g_obj, g_empty = gate_probe(model, name, proto["val_seqs"](),
                                    proto["cell_dim"], proto["empty_vec"])

        params = sum(p.numel() for p in model.parameters())
        act, rho = active_params(model, n_g)
        if replay is not None:
            mem_floats = int(replay.max_floats)
        elif hasattr(model, "memory"):
            mem = model.memory
            mem_floats = int(mem.E.numel() if hasattr(mem, "E")
                             else mem.M.numel())
        else:
            mem_floats = 0
        run = {"params": params, "active_params": act, "rho": rho,
               "mask_info": minfo, "memory_floats": mem_floats,
               "R": R, "r_dw": r_dw, "r_obj": r_obj,
               "stage_losses": stage_losses,
               "val_mse": val_mse, "val_cos": val_cos,
               "acc": float(np.mean(R[-1, :])),
               "bwt": float(np.mean(
                   [R[-1, j] - R[j, j] for j in range(K - 1)])),
               "gate_obj": g_obj, "gate_empty": g_empty,
               "zs": zs}
        if hasattr(model, "gate_gamma"):
            run["gate_gamma"] = float(model.gate_gamma.item())
            run["gate_tau"] = float(model.gate_tau.item())

        z_h = zs[proto["headline_dw"]]
        curve.record_stage(K - 1, acc=run["acc"], bwt=run["bwt"],
                           zs_top1=z_h["top1_cov"],
                           zs_cov=z_h["coverage"],
                           extra={"val_mse": val_mse,
                                  "val_cos": val_cos})
        curve.attach(run)
        (d / "results.json").write_text(
            json.dumps(to_jsonable(run), indent=1))

        z_dw = zs[proto["headline_dw"]]
        z_ob = zs[proto["headline_obj"]]
        print(f"  {name:20s} seed={seed} "
              f"loss={stage_losses[-1]:.3f} "
              f"valMSE={val_mse:.3f} valCos={val_cos:.3f} "
              f"ZSobj top1|cov={z_ob['top1_cov']:.4f} "
              f"ZSdoor top1|cov={z_dw['top1_cov']:.4f} "
              f"(dw cov={z_dw['coverage']:.3f}) "
              f"ACC={run['acc']:.4f} BWT={run['bwt']:+.4f} "
              f"gate(a_obj={g_obj:.3f}, a_empty={g_empty:.3f}) "
              f"mem={mem_floats}")
        tracker.log({
            f"seed/{name}/{seed}/val_mse": val_mse,
            f"seed/{name}/{seed}/val_cos": val_cos,
            f"seed/{name}/{seed}/zs_object_top1": z_ob["top1"],
            f"seed/{name}/{seed}/zs_object_top1_cov": z_ob["top1_cov"],
            f"seed/{name}/{seed}/zs_doorway_top1": z_dw["top1"],
            f"seed/{name}/{seed}/zs_doorway_top1_cov": z_dw["top1_cov"],
            f"seed/{name}/{seed}/zs_doorway_coverage": z_dw["coverage"],
            f"seed/{name}/{seed}/acc": run["acc"],
            f"seed/{name}/{seed}/bwt": run["bwt"],
            f"seed/{name}/{seed}/gate_alpha_object": g_obj,
            f"seed/{name}/{seed}/gate_alpha_empty": g_empty,
        })
        return run

    def run_bench(proto: dict) -> tuple[dict, int]:
        """Run every incomplete (arm, seed); return (results, n_run)."""
        n_g = bcfg["n_g"]
        results: dict[str, dict] = {}
        n_run = 0
        print(f"\n--- {proto['label']} ---")
        for variant in variants:
            name = variant["name"]
            if name in SEQ_ARMS or variant.get("topology") in (None, "none"):
                mask, minfo = None, {"mask_density": 1.0}
            else:
                mask, minfo = build_mask(variant["topology"], seeds[0],
                                         {**bcfg["topology"], "_n_g": n_g})

            seed_runs = []
            for seed in seeds:
                d = results_root / f"{name}_seed{seed}"
                run = load_run(d)
                if run is not None:
                    print(f"  {name:20s} seed={seed} complete -> skip")
                    seed_runs.append(run)
                    continue
                t0 = time.time()
                seed_runs.append(run_one(variant, seed, d, mask, minfo,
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
                "R": nanmean0([r["R"] for r in seed_runs]),
                "r_dw": nanmean0([r["r_dw"] for r in seed_runs]),
                "r_obj": nanmean0([r["r_obj"] for r in seed_runs]),
                "gate_obj": agg([r.get("gate_obj", float("nan"))
                                 for r in seed_runs]),
                "gate_empty": agg([r.get("gate_empty", float("nan"))
                                   for r in seed_runs]),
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

            z_dw = results[name]["zs"][proto["headline_dw"]]
            z_ob = results[name]["zs"][proto["headline_obj"]]
            tracker.log({
                f"model/{name}/params": results[name]["params"],
                f"model/{name}/active_params":
                    results[name]["active_params"],
                f"model/{name}/memory_floats":
                    results[name]["memory_floats"],
                f"model/{name}/rho": results[name]["rho"],
                f"model/{name}/val_mse": results[name]["val_mse"][0],
                f"model/{name}/val_cos": results[name]["val_cos"][0],
                f"model/{name}/zs_object_top1": z_ob["top1"][0],
                f"model/{name}/zs_object_top1_cov": z_ob["top1_cov"][0],
                f"model/{name}/zs_doorway_top1": z_dw["top1"][0],
                f"model/{name}/zs_doorway_top1_cov": z_dw["top1_cov"][0],
                f"model/{name}/acc": results[name]["acc"][0],
                f"model/{name}/bwt": results[name]["bwt"][0],
                f"model/{name}/gate_alpha_object":
                    results[name]["gate_obj"][0],
                f"model/{name}/gate_alpha_empty":
                    results[name]["gate_empty"][0],
            })
            for k in range(results[name]["R"].shape[0]):
                for j in range(results[name]["R"].shape[1]):
                    tracker.log({
                        f"continual/{name}/R_{k + 1}_{j + 1}":
                            float(results[name]["R"][k, j])})
                    tracker.log({
                        f"continual/{name}/R_dw_{k + 1}_{j + 1}":
                            float(results[name]["r_dw"][k, j]),
                        f"continual/{name}/R_obj_{k + 1}_{j + 1}":
                            float(results[name]["r_obj"][k, j])})
        return results, n_run

    # ------------------------------------------------------- execute pass 1
    proto = complex_proto(bcfg)
    all_results, n_run = run_bench(proto)
    n_expected = len(variants) * len(seeds)
    print(f"pass 1 executed {n_run}/{n_expected} model-seeds")

    if demo:
        # --- checkpoint-resumption verification -------------------------
        # (i) stage-level resume: delete one results.json (ckpts remain),
        #     rerun -> must reload model/optimizer/memory and re-evaluate.
        tgt = next(v for v in variants if v["name"] == "sw_etem")
        tgt_dir = results_root / "sw_etem_seed42"
        orig = all_results["sw_etem"]
        (tgt_dir / "results.json").unlink()
        print("\n--- resume test: deleted sw_etem_seed42/results.json, "
              "rerunning (must RESUME from ckpt_stage2, no retraining) ---")
        mask, minfo = build_mask(tgt["topology"], seeds[0],
                                 {**bcfg["topology"], "_n_g": bcfg["n_g"]})
        rerun = run_one(tgt, 42, tgt_dir, mask, minfo, proto)
        assert np.allclose(np.asarray(rerun["R"]), np.asarray(orig["R"])), \
            "resumed R must match the original run"
        assert np.allclose(np.asarray(rerun["r_dw"]),
                           np.asarray(orig["r_dw"]), equal_nan=True), \
            "resumed doorway R must match"
        assert np.allclose(np.asarray(rerun["r_obj"]),
                           np.asarray(orig["r_obj"]), equal_nan=True), \
            "resumed object R must match"
        assert abs(rerun["val_mse"] - orig["val_mse"][0]) < 1e-9, \
            "re-evaluated val MSE must match (weights restored exactly)"
        # (ii) full second pass: every (arm, seed) must be skipped.
        print("\n--- pass 2 (all complete -> must skip everything) ---")
        _, n2 = run_bench(proto)
        assert n2 == 0, f"resumption failed: {n2} re-executions"
        print(f"✓ checkpoint resumption verified: pass 2 re-executed "
              f"{n2} model-seeds")

    # ------------------------------------- budget parity (core fairness claim)
    budget = bcfg["tem"]["engram_slots"] * (bcfg["n_g"] + bcfg["n_x"])
    hebb_budget = bcfg["n_g"] * bcfg["n_x"]
    print("\n" + "=" * 96)
    print("  MEMORY BUDGET PARITY — every engram-budget arm holds "
          "identical episodic float budgets")
    print("  " + "-" * 92)
    got = {a: all_results[a]["memory_floats"] for a in sorted(BUDGET_ARMS)}
    assert all(v == budget for v in got.values()), \
        f"budget mismatch {got} != {budget}"
    assert all_results["gru_ewc"]["memory_floats"] == 0, \
        "gru_ewc must have no memory"
    assert all_results["vanilla_tem"]["memory_floats"] == hebb_budget, \
        "vanilla_tem Hebbian M must be n_g x n_x"
    print(f"  budget = {budget:6d} floats "
          f"(= {bcfg['tem']['engram_slots']} slots x "
          f"({bcfg['n_g']}+{bcfg['n_x']}))  "
          + "  ".join(f"{a}={v}" for a, v in got.items()) + "  ✓")
    print(f"  vanilla_tem Hebbian M = {hebb_budget} floats "
          f"(= {bcfg['n_g']}x{bcfg['n_x']}, different memory type — "
          f"reported, outside the parity set)  ✓   gru_ewc = 0  ✓")
    print("=" * 96)

    # ------------------------------------------------------- summary tables
    def fmt(pair):
        return f"{pair[0]:.4f}±{pair[1]:.4f}"

    ZS_FIELDS = ("top1", "top1_cov", "coverage")
    results = all_results
    hdw, hobj = proto["headline_dw"], proto["headline_obj"]
    hc = int(bcfg["zeroshot"]["headline_context"])
    hstrict = f"{hc}|doorway|strict"
    K = len(bcfg["continual"]["schedule"])

    # --- unified table (the Stage-11 deliverable)
    print("\n" + "=" * 150)
    print(f"  UNIFIED TABLE — COMPLEX GRID ({proto['label']}), "
          f"{K}-stage continual E0->E{K - 1}, ZS on novel E6/E7")
    print(f"  headline keys: object '{hobj}' | doorway '{hdw}' "
          f"(strict floor '{hstrict}')")
    print("  " + "-" * 146)
    print(f"  {'Model':20s} {'Active Params':>13s} {'Memory Floats':>14s} | "
          f"{'Val MSE':>13s} | {'ZS Object Top-1|cov':>19s} | "
          f"{'ZS Doorway Top-1|cov':>20s} | {'Continual ACC':>14s} "
          f"{'BWT':>13s}")
    print("  " + "-" * 146)
    for name, r in results.items():
        z_ob, z_dw = r["zs"][hobj], r["zs"][hdw]
        print(f"  {name:20s} {r['active_params']:13d} "
              f"{r['memory_floats']:14d} | "
              f"{fmt(r['val_mse']):>13s} | {fmt(z_ob['top1_cov']):>19s} | "
              f"{fmt(z_dw['top1_cov']):>20s} | "
              f"{fmt(r['acc']):>14s} {fmt(r['bwt']):>13s}")
    print("  " + "-" * 146)
    print(f"  {'chance':20s} {'-':>13s} {'0':>14s} | {'-':>13s} | "
          f"{proto['chance_obj']:19.4f} | {proto['chance_dw']:20.4f} | "
          f"{proto['chance_r']:14.4f} {'0.000':>13s}")
    print("  Memory Floats = external episodic budget (engram slots x "
          "(n_g+n_x) / replay cap; Hebbian M for vanilla_tem; 0 = stateless).")
    print("  Active Params = total - (n_g^2 - mask entries); gru_ewc / "
          "transformer_replay / hopfield_transformer have no W_a mask.")
    print("  ACC/BWT run on the POOLED doorway+object R probe (chance "
          f"{proto['chance_r']:.4f}; per-family means in results.json).")
    print("=" * 150)

    # --- supplementary: raw ZS Top-1 / coverage, both families
    print("\n" + "=" * 104)
    print(f"  TABLE 2 — zero-shot raw Top-1 / coverage (headline t={hc})")
    print("  " + "-" * 100)
    print(f"  {'Model':20s} {'Obj Top-1':>13s} {'Obj|cov':>13s} "
          f"{'Obj cov':>9s} | {'Door Top-1':>13s} {'Door|cov':>13s} "
          f"{'Door cov':>9s} | {'Door strict':>13s}")
    print("  " + "-" * 100)
    for name, r in results.items():
        z_ob = r["zs"][hobj]
        z_dw = r["zs"][hdw]
        z_st = r["zs"][hstrict]
        print(f"  {name:20s} {fmt(z_ob['top1']):>13s} "
              f"{fmt(z_ob['top1_cov']):>13s} {fmt(z_ob['coverage']):>9s} | "
              f"{fmt(z_dw['top1']):>13s} {fmt(z_dw['top1_cov']):>13s} "
              f"{fmt(z_dw['coverage']):>9s} | {fmt(z_st['top1']):>13s}")
    print("  " + "-" * 100)
    print(f"  {'chance':20s} {proto['chance_obj']:13.4f} {'-':>13s} "
          f"{'-':>9s} | {proto['chance_dw']:13.4f} {'-':>13s} "
          f"{'-':>9s} | {proto['chance_dw']:13.4f}")
    print("  strict doorway coverage is 0 BY CONSTRUCTION (gap cells are "
          "closed in training adjacency) -> Top-1|cov undefined there.")
    print("=" * 104)

    # --- explicit SW vs random-sparse doorway-bottleneck contrast
    sw, rs = results["sw_etem"], results["random_sparse_etem"]

    def dline(label, a, b):
        da, db = a[0], b[0]
        delta = da - db if not (np.isnan(da) or np.isnan(db)) else float("nan")
        print(f"  {label:52s} sw={fmt(a)}  rs={fmt(b)}  "
              f"Δ(sw−rs)={delta:+.4f}")
        return [round(da, 4), round(db, 4),
                round(delta, 4) if not np.isnan(delta) else None]

    print("\n" + "=" * 96)
    print("  DOORWAY-BOTTLENECK CONTRAST — sw_etem (small-world) vs "
          "random_sparse_etem (density-matched random mask)")
    print("  " + "-" * 92)
    c_rows = []
    for label, key, field in (
            (f"ZS Doorway Top-1|cov (revealed, t={hc})", hdw, "top1_cov"),
            (f"ZS Doorway Top-1 (revealed, t={hc})", hdw, "top1"),
            (f"ZS Doorway Top-1 (strict floor, t={hc})", hstrict, "top1"),
            (f"ZS Doorway coverage (revealed, t={hc})", hdw, "coverage"),
            ("R-probe Doorway Top-1 (last stage, seen envs)", None, None),
            ("R-probe Object Top-1 (last stage, seen envs)", None, None),
    ):
        if key is None:
            fam = "r_dw" if "Doorway" in label else "r_obj"
            a = agg([float(np.mean(sw[fam][-1, :]))])
            b = agg([float(np.mean(rs[fam][-1, :]))])
        else:
            a, b = sw["zs"][key][field], rs["zs"][key][field]
        c_rows.append([label, *dline(label, a, b)])
    print("=" * 96)

    # --- W&B tables
    tracker.log_table(
        "table/stage11_unified",
        ["Model", "Active Params", "Memory Floats", "Val MSE",
         f"ZS Object Top-1|cov t{hc}", f"ZS Doorway Top-1|cov t{hc}",
         "Continual ACC", "BWT"],
        [[n, r["active_params"], r["memory_floats"],
          round(r["val_mse"][0], 4),
          round(r["zs"][hobj]["top1_cov"][0], 4),
          round(r["zs"][hdw]["top1_cov"][0], 4),
          round(r["acc"][0], 4), round(r["bwt"][0], 4)]
         for n, r in results.items()],
    )
    tracker.log_table(
        "table/stage11_zeroshot",
        ["Model", "ZS Object Top-1", "ZS Object Top-1|cov",
         "ZS Object coverage", "ZS Doorway Top-1", "ZS Doorway Top-1|cov",
         "ZS Doorway coverage", "ZS Doorway Top-1 (strict)"],
        [[n, round(r["zs"][hobj]["top1"][0], 4),
          round(r["zs"][hobj]["top1_cov"][0], 4),
          round(r["zs"][hobj]["coverage"][0], 4),
          round(r["zs"][hdw]["top1"][0], 4),
          round(r["zs"][hdw]["top1_cov"][0], 4),
          round(r["zs"][hdw]["coverage"][0], 4),
          round(r["zs"][hstrict]["top1"][0], 4)]
         for n, r in results.items()],
    )
    tracker.log_table(
        "table/stage11_doorway_contrast",
        ["Metric", "sw_etem", "random_sparse_etem", "delta (sw - rs)"],
        c_rows,
    )
    tracker.log_table(
        "table/stage11_gate",
        ["Model", "mean gate alpha (object target)",
         "mean gate alpha (empty target)"],
        [[n, round(r["gate_obj"][0], 4), round(r["gate_empty"][0], 4)]
         for n, r in results.items()],
    )

    # --- W&B sweep metrics
    for name, r in results.items():
        for key, z in r["zs"].items():
            t_ctx, cond = key.split("|", 1)
            log = {f"zs/{cond}/t{t_ctx}/{name}/{f}": z[f][0]
                   for f in ZS_FIELDS}
            log.update({f"zs/{cond}/t{t_ctx}/{name}/{f}_std": z[f][1]
                        for f in ZS_FIELDS})
            tracker.log(log)

    # -------------------------------------------------------- visualization
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        colors = ARM_COLORS
        arms = [v["name"] for v in variants]

        fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
        x = np.arange(len(arms))
        w = 0.38

        # (a) ZS object-location Top-1|cov (+ raw Top-1 hatched)
        ax = axes[0, 0]
        zc = [results[a]["zs"][hobj]["top1_cov"] for a in arms]
        zr = [results[a]["zs"][hobj]["top1"] for a in arms]
        ax.bar(x - w / 2, [v[0] for v in zc], w, yerr=[v[1] for v in zc],
               capsize=2, alpha=0.95, color=[colors[a] for a in arms],
               edgecolor="black", lw=0.4, label="Top-1|cov")
        ax.bar(x + w / 2, [v[0] for v in zr], w, yerr=[v[1] for v in zr],
               capsize=2, alpha=0.45, hatch="//",
               color=[colors[a] for a in arms],
               edgecolor="black", lw=0.4, label="Top-1 (raw)")
        ax.axhline(proto["chance_obj"], color="red", ls="--", lw=1.4,
                   label=f"chance ({proto['chance_obj']:.4f})")
        ax.set_xticks(x)
        ax.set_xticklabels(arms, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Top-1 accuracy")
        ax.set_title(f"(a) ZS object-location — multi-step cross-room "
                     f"navigation to a pickable object (t={hc}, revealed)",
                     fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=7.5)
        ax.grid(True, alpha=0.3, axis="y")

        # (b) doorway-crossing accuracy: sw_etem vs random_sparse_etem
        ax = axes[0, 1]
        conds = ["strict", "revealed"]
        for ai, arm in enumerate(("sw_etem", "random_sparse_etem")):
            slot = (ai - 0.5) * 0.5          # arm offset within a condition
            for ci, cond in enumerate(conds):
                z = results[arm]["zs"][f"{hc}|doorway|{cond}"]
                c = ci + slot
                ax.bar(c - 0.115, z["top1"][0], 0.23, yerr=z["top1"][1],
                       capsize=2, color=colors[arm], edgecolor="black",
                       lw=0.4, alpha=0.95,
                       label=arm if ci == 0 else None)
                cov = z["top1_cov"]
                if cond == "revealed" and not np.isnan(cov[0]):
                    ax.bar(c + 0.115, cov[0], 0.23, yerr=cov[1], capsize=2,
                           color=colors[arm], hatch="//", alpha=0.45,
                           edgecolor="black", lw=0.4,
                           label=f"{arm} Top-1|cov")
        ax.axhline(proto["chance_dw"], color="red", ls="--", lw=1.4,
                   label=f"chance ({proto['chance_dw']:.4f})")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(
            ["strict (floor)\nwalk never crosses a doorway",
             f"revealed (headline)\nwalk may cross (t={hc})"], fontsize=9)
        ax.set_ylabel("doorway-edge Top-1")
        ax.set_title("(b) Doorway-bottleneck contrast — sw_etem vs "
                     "random_sparse_etem (32 directed gap edges/env)",
                     fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=7.5)
        ax.grid(True, alpha=0.3, axis="y")

        # (c) continual retention E0 -> E{K-1}
        ax = axes[1, 0]
        stages = list(range(K))
        for a in arms:
            ys = [float(np.nanmean(results[a]["R"][k, :]))
                  for k in stages]
            ax.plot(stages, ys, marker="o", ms=4.5, lw=1.5,
                    color=colors[a], label=a)
        ax.axhline(proto["chance_r"], color="red", ls="--", lw=1.4,
                   label=f"pooled chance ({proto['chance_r']:.4f})")
        ax.set_xticks(stages)
        ax.set_xticklabels([f"E{k}" for k in stages])
        ax.set_xlabel("continual stage (after training on task)")
        ax.set_ylabel("mean pooled Top-1 (doorway + object)")
        ax.set_title(f"(c) Continual retention E0→E{K - 1} — pooled R "
                     f"probe (walk t={bcfg['continual']['eval_context_length']})",
                     fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

        # (d) gate alpha: object vs empty target cells
        ax = axes[1, 1]
        g_arms = [a for a in arms if a in STATE_ARMS]
        gx = np.arange(len(g_arms))
        gw = 0.36
        ax.bar(gx - gw / 2, [results[a]["gate_obj"][0] for a in g_arms],
               gw, yerr=[results[a]["gate_obj"][1] for a in g_arms],
               capsize=2, color="#4CAF50", edgecolor="black", lw=0.4,
               alpha=0.95, label="next cell holds an object")
        ax.bar(gx + gw / 2, [results[a]["gate_empty"][0] for a in g_arms],
               gw, yerr=[results[a]["gate_empty"][1] for a in g_arms],
               capsize=2, color="#9E9E9E", edgecolor="black", lw=0.4,
               alpha=0.95, label="next cell empty")
        ax.set_xticks(gx)
        ax.set_xticklabels(g_arms, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("mean gate α")
        ax.set_ylim(0, None)
        ax.set_title("(d) Gate α discrimination — object vs empty target "
                     "cells during online binding (5 gated arms)",
                     fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plot_path = Path("experiments/plots/step11_complex_grid.png")
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=110)
        plt.close()
        print(f"\nPlot saved: {plot_path}")
        tracker.log_artifact(plot_path)
    except ImportError:
        print("\n(matplotlib not available — skipping plot)")

    # --------------------------------------------- final W&B dump + summary
    tracker.log({
        "chance/object": proto["chance_obj"],
        "chance/doorway": proto["chance_dw"],
        "chance/r_pooled": proto["chance_r"],
        "ewc/lambda": float(cm_cfg["ewc"]["lambda"]),
        "replay/ratio": int(cm_cfg["replay"]["ratio"]),
        "replay/weight": float(cm_cfg["replay"]["weight"]),
        "budget/engram_floats": budget,
        "budget/hebbian_floats": hebb_budget,
        "timing/total_seconds": time.time() - t_start,
    })
    tracker.finish()

    def last_stage_mean(a) -> float:
        row = np.asarray(a, dtype=float)[-1, :]
        row = row[~np.isnan(row)]
        return float(np.mean(row)) if row.size else float("nan")

    summary = {
        "chance": {"object": proto["chance_obj"],
                   "doorway": proto["chance_dw"],
                   "r_pooled": proto["chance_r"]},
        "headline_keys": {"object": hobj, "doorway": hdw,
                          "doorway_strict": hstrict},
        "budget": {"engram": budget, "hebbian": hebb_budget},
        "models": {
            n: {"active_params": r["active_params"], "rho": r["rho"],
                "memory_floats": r["memory_floats"],
                "val_mse": r["val_mse"][0],
                "zs_object_top1": r["zs"][hobj]["top1"][0],
                "zs_object_top1_cov": r["zs"][hobj]["top1_cov"][0],
                "zs_object_coverage": r["zs"][hobj]["coverage"][0],
                "zs_doorway_top1": r["zs"][hdw]["top1"][0],
                "zs_doorway_top1_cov": r["zs"][hdw]["top1_cov"][0],
                "zs_doorway_coverage": r["zs"][hdw]["coverage"][0],
                "zs_doorway_strict_top1": r["zs"][hstrict]["top1"][0],
                "acc": r["acc"][0], "bwt": r["bwt"][0],
                "gate_alpha_object": r["gate_obj"][0],
                "gate_alpha_empty": r["gate_empty"][0],
                "r_dw_last_stage": last_stage_mean(r["r_dw"]),
                "r_obj_last_stage": last_stage_mean(r["r_obj"])}
            for n, r in results.items()},
    }
    results_root.mkdir(parents=True, exist_ok=True)
    (results_root / "summary.json").write_text(json.dumps(
        to_jsonable(summary), indent=1))
    print(f"Summary written: {results_root / 'summary.json'}")


if __name__ == "__main__":
    import sys
    demo = "--demo" in sys.argv
    main(CONFIG_PATH, demo=demo)
