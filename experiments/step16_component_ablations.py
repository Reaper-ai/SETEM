"""Step 16: component ablations, memory-capacity and relation-rank sweeps.

Runs single (arm, seed) WN18RR jobs under the Stage-14 relation-aware
protocol so jobs can be parallelised externally:

    PYTHONPATH=results python experiments/step16_component_ablations.py \
        --arm no_memory --seed 42

New arms extend the Stage-14 reference `sw_etem_base` (full model, full
rank, 256 slots) with one component changed at a time:

  no_memory            structural branch only (memory_type="none")
  hopfield_fifo        Hopfield top-k retrieval, FIFO overwrite instead
                       of similarity-gated competitive allocation
  hopfield_all_slots   Hopfield retrieval with no sparse top-k support
  cosine_top1          nearest-prototype cosine retrieval (no Hopfield
                       exponential kernel)
  cosine_softmax       cosine softmax with beta=1 (no beta=10 sharpening)
  budget_hebbian       fixed-budget recency-window Hebbian superposition
                       (same n_slots*(n_g+n_x) float budget, no slots
                       competition or Hopfield attention)
  no_gate_additive     gate removed: fixed additive lambda=0.25 readout
  fixed_blend_0.5      no learned confidence gate: constant alpha=0.5
  no_scale_match       learned gate without norm matching
  slots_{32,64,128,512} capacity sweep (top-k scales as slots/16)
  rank_{8,16,32,128}   factorized relation-pathway rank sweep

The Stage-14 reference arms `sw_etem_base` and `sw_etem_factorized`
(rank 64) are reused from results/stage14_tem_variations.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# `src/` under the repo root has pre-existing unrelated working-tree
# deletions; the tracked, sha-identical copy lives under results/src.
sys.path.insert(0, str(ROOT / "results"))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from src.data.wn18rr_continual import WN18RRContinual
from src.models.tem_core import TEMCore
from src.topology.small_world import SmallWorldTopology
from src.utils.device import get_device, place
from src.utils.tracking import (WandbTracker, TrainingCurveLogger,
                                load_config, top1_from_obs)

CONFIG = ROOT / "configs" / "exp14_tem_variations.yaml"
OUT_DEFAULT = ROOT / "results" / "stage16_component_ablations"


def arm_spec(arm: str) -> dict:
    """Resolve one ablation arm to model constructor overrides."""
    spec = {
        "name": arm,
        "memory": "engram",
        "readout_mode": "gated",
        "scale_match": True,
        "allocation_mode": "competitive",
        "retrieval_mode": "hopfield",
        "relation_mode": "full",
        "rel_rank": 64,
        "constant_alpha": None,
        "engram_slots": 256,
        "engram_top_k": 16,
        "memory_hint_weight": 0.25,
    }
    if arm == "no_memory":
        spec["memory"] = "none"
    elif arm == "hopfield_fifo":
        spec["allocation_mode"] = "fifo"
    elif arm == "hopfield_all_slots":
        spec["engram_top_k"] = None
    elif arm == "cosine_top1":
        spec["retrieval_mode"] = "cosine_top1"
    elif arm == "cosine_softmax":
        spec["retrieval_mode"] = "cosine_softmax"
    elif arm == "budget_hebbian":
        spec["memory"] = "budget_hebbian"
    elif arm == "no_gate_additive":
        spec["readout_mode"] = "fixed"
        spec["memory_hint_weight"] = 0.25
    elif arm == "fixed_blend_0.5":
        spec["readout_mode"] = "constant"
        spec["constant_alpha"] = 0.5
    elif arm == "no_scale_match":
        spec["scale_match"] = False
    elif arm.startswith("slots_"):
        slots = int(arm.split("_")[1])
        spec["engram_slots"] = slots
        spec["engram_top_k"] = max(1, slots // 16)
    elif arm.startswith("rank_"):
        spec["relation_mode"] = "factorized"
        spec["rel_rank"] = int(arm.split("_")[1])
    elif arm in ("sw_etem_base", "sw_etem_factorized"):
        pass
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return spec


def build_mask(kind: str, seed: int, topo: dict, n_g: int):
    if kind in ("dense", "none"):
        return None, {"mask_density": 1.0}
    if kind == "random":
        from src.topology.small_world import erdos_renyi_mask
        m = erdos_renyi_mask(n_g, topo["k"], seed=seed)
        return m, {"mask_density": float(m.sum() / m.numel())}
    res = SmallWorldTopology(
        n=n_g, k=topo["k"], beta=topo["beta"], seed=seed,
        n_random_controls=topo["n_random_controls"],
    ).generate()
    return res.mask, {
        "mask_density": float(res.mask.sum() / res.mask.numel()),
        "sigma_sw": res.sigma_sw, "omega": res.omega, "swi": res.swi,
        "avg_degree": res.avg_degree,
    }


def snapshot_memory(model):
    mem = getattr(model, "memory", None)
    if mem is None:
        return None
    if hasattr(mem, "E"):
        return {"kind": "engram", "E": mem.E.clone(),
                "active": mem.active_mask.clone(),
                "ages": mem.slot_ages.clone(),
                "counts": mem.slot_counts.clone(), "step": mem.step}
    if hasattr(mem, "keys"):
        return {"kind": "budget_hebbian", "keys": mem.keys.clone(),
                "values": mem.values.clone(),
                "active": mem.active_mask.clone(),
                "ages": mem.slot_ages.clone(),
                "counts": mem.slot_counts.clone(), "cursor": mem.cursor,
                "count": mem.count, "step": mem.step}
    return None


def restore_memory(model, snap):
    if snap is None:
        return
    mem = getattr(model, "memory", None)
    if mem is None:
        return
    if snap.get("kind") == "engram" and hasattr(mem, "E"):
        mem.E.copy_(snap["E"])
        mem.active_mask.copy_(snap["active"])
        mem.slot_ages.copy_(snap["ages"])
        mem.slot_counts.copy_(snap["counts"])
        mem.step = snap["step"]
    elif snap.get("kind") == "budget_hebbian" and hasattr(mem, "keys"):
        mem.keys.copy_(snap["keys"])
        mem.values.copy_(snap["values"])
        mem.active_mask.copy_(snap["active"])
        mem.slot_ages.copy_(snap["ages"])
        mem.slot_counts.copy_(snap["counts"])
        mem.cursor = snap["cursor"]
        mem.count = snap["count"]
        mem.step = snap["step"]


def memory_floats(model) -> int:
    mem = getattr(model, "memory", None)
    if mem is None:
        return 0
    if hasattr(mem, "E"):
        return int(mem.E.numel())
    if hasattr(mem, "keys"):
        return int(mem.keys.numel() + mem.values.numel())
    return 0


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


def run_one(arm: str, seed: int, out_root: Path, epochs: int | None = None):
    exp = load_config(str(CONFIG))
    bcfg = exp["wn18rr"]
    data_cfg = bcfg["data"]
    tr_cfg = bcfg["training"]
    tem_cfg = bcfg["tem"]
    zs_cfg = bcfg["zeroshot"]
    cl_cfg = bcfg["continual"]
    schedule = cl_cfg["schedule"]
    n_g, n_x = bcfg["n_g"], bcfg["n_x"]
    device = get_device()
    spec = arm_spec(arm)
    wandb_cfg = load_config(ROOT / 'configs' / 'wandb.yaml')
    tracker = WandbTracker(
        wandb_cfg,
        {'experiment_name': 'step16_component_ablations',
         'arm': arm, 'seed': seed, 'spec': spec})
    t0 = time.time()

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
        cache_path=str(ROOT / data_cfg["cache_path"]),
        max_prefix_len=data_cfg["max_prefix_len"],
    ).generate()
    tasks = dataset.tasks
    n_relations = int(dataset.metadata["n_directed_relations"]) + 1
    entry_rel = int(dataset.metadata["n_directed_relations"])

    mask, minfo = build_mask("small_world", 42, bcfg["topology"], n_g)
    torch.manual_seed(seed)
    # reset memory RNG deterministically per model seed as well
    model = TEMCore(
        n_g=n_g, n_x=n_x, memory_type=spec["memory"],
        topology_mask=mask, gamma=tem_cfg["gamma"],
        engram_slots=spec["engram_slots"],
        engram_k_wta=tem_cfg["engram_k_wta"],
        engram_beta=tem_cfg["engram_beta"],
        engram_top_k=spec["engram_top_k"],
        bind_mode=tem_cfg["bind_mode"],
        memory_hint_weight=spec["memory_hint_weight"],
        normalize_pred=tem_cfg["normalize_pred"],
        readout_mode=spec["readout_mode"],
        scale_match=spec["scale_match"],
        proj_type="linear",
        seed=seed,
        relation_mode=spec["relation_mode"],
        n_relations=n_relations,
        rel_rank=spec["rel_rank"],
        attractor_steps=0,
        g_top_k=None,
        allocation_mode=spec["allocation_mode"],
        retrieval_mode=spec["retrieval_mode"],
        constant_alpha=spec["constant_alpha"],
    )
    model = place(model, device)
    n_epochs = int(epochs if epochs is not None else tr_cfg["n_epochs"])
    opt = torch.optim.Adam(model.parameters(), lr=tr_cfg["lr"])

    def incoming_rels(step_rels):
        return [entry_rel] + [entry_rel if r < 0 else int(r)
                              for r in step_rels[:-1]]

    def train_seqs(k):
        return [(tasks[k].obs[tr].to(device), incoming_rels(rl.tolist()))
                for tr, rl in zip(tasks[k].train_trajectories,
                                  tasks[k].train_traj_rels)]

    def val_seqs():
        return [(tasks[k].obs[tr].to(device), incoming_rels(rl.tolist()))
                for k in bcfg["val"]["tasks"]
                for tr, rl in zip(tasks[k].val_trajectories,
                                  tasks[k].val_traj_rels)]

    def train_stage(k, epoch_cb=None):
        last_loss = 0.0
        seqs = train_seqs(k)
        obs_bank = tasks[k].obs.to(device)
        for ep in range(n_epochs):
            model.train()
            epoch_loss = 0.0
            ep_preds, ep_tgts = [], []
            for obs, in_rels in seqs:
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
                loss = total / (len(obs) - 1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               tr_cfg["grad_clip"])
                opt.step()
                epoch_loss += loss.item()
            last_loss = epoch_loss / len(seqs)
            if epoch_cb is not None:
                tp = (top1_from_obs(torch.cat(ep_preds),
                                    torch.cat(ep_tgts), obs_bank)
                      if ep_preds else None)
                epoch_cb(ep, last_loss, tp)
        return last_loss

    val_by_task_cached = [
        [(tasks[k].obs[tr].to(device), incoming_rels(rl.tolist()))
         for tr, rl in zip(tasks[k].val_trajectories,
                           tasks[k].val_traj_rels)]
        for k in bcfg['val']['tasks']]
    def evaluate_val(max_trajectories=None, return_top1=False):
        mse = cos = top1 = n = 0
        model.eval()
        with torch.no_grad():
            for k, seqs_k in zip(bcfg['val']['tasks'], val_by_task_cached):
                use = (seqs_k[:max_trajectories]
                       if max_trajectories else seqs_k)
                for obs, in_rels in use:
                    model.reset_memory()
                    pp, tt = [], []
                    for t in range(len(obs) - 1):
                        out = model.forward(obs[t], bind=True,
                                            rel_id=int(in_rels[t]))
                        pp.append(out.x_pred)
                        tt.append(obs[t + 1])
                    preds, tgts = torch.stack(pp), torch.stack(tt)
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

    def walk_seed(task, t_ctx, s):
        return 10000 * task + 100 * t_ctx + s

    def prefix_rels(task, prefix):
        out = [entry_rel]
        for i in range(1, len(prefix)):
            out.append(int(tasks[task].rel_of[(prefix[i - 1], prefix[i])]))
        return out

    def edge_rel(task, a, b):
        return int(tasks[task].rel_of.get((a, b), entry_rel))

    def score(x, targets, obs_env):
        sims = F.cosine_similarity(x[None], obs_env, dim=-1)
        s = int(sims.argmax())
        hit = int(s in targets)
        cos = max(F.cosine_similarity(x[None], obs_env[t:t + 1]).item()
                  for t in targets)
        return hit, cos

    def run_queries(task, t_ctx, s, chained=True):
        walk, step_rels = dataset.make_walk_rels(
            task, t_ctx, walk_seed(task, t_ctx, s))
        obs_env = tasks[task].obs.to(device)
        walk_obs = obs_env[walk]
        walk_edges = set(zip(walk[:-1], walk[1:]))
        rows = []
        with torch.no_grad():
            model.reset_memory()
            for x, r in zip(walk_obs, incoming_rels(step_rels)):
                model.forward(x, bind=True, rel_id=int(r))
            for q in tasks[task].queries:
                prefix = list(q.prefix)
                prefix_obs = obs_env[prefix]
                depth = len(prefix)
                model.reset_state()
                pre_in = prefix_rels(task, prefix)
                out = None
                for i, x in enumerate(prefix_obs):
                    out = model.forward(x, bind=False,
                                        rel_id=int(pre_in[i]))
                x_read = out.x_pred
                meta = out.metadata
                a = meta.get("gate_alpha")
                alpha = float(a.item()) if a is not None else float("nan")
                conf = float(meta["confidence"].item())
                ratio = float(meta.get("scale_ratio", 1.0))
                chained_hit = float("nan")
                if chained:
                    chain = [prefix[0]]
                    chain_in = [entry_rel]
                    n = prefix[0]
                    for _ in range(depth):
                        model.reset_state()
                        xc = None
                        for i, nd in enumerate(chain):
                            xc = model.forward(
                                obs_env[nd], bind=False,
                                rel_id=int(chain_in[i]))
                        x_hat = model.cleanup(xc.x_pred)
                        n = int(F.cosine_similarity(
                            x_hat[None], obs_env, dim=-1).argmax())
                        chain.append(n)
                        chain_in.append(edge_rel(task, chain[-2], n))
                    chained_hit = int(n in q.targets)
                hit, cos = score(x_read, q.targets, obs_env)
                rows.append({
                    "task": task, "depth": depth, "hit": hit,
                    "hit_chained": chained_hit, "cos": cos,
                    "covered": any((prefix[-1], t) in walk_edges
                                   for t in q.targets),
                    "alpha": alpha, "conf": conf, "ratio": ratio,
                })
        return rows

    def summarise(rows):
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
            "n_covered": len(cov), "n_queries": len(rows),
            "top1_cov": mean("hit", cov),
            "top1_uncov": mean("hit", unc),
            "alpha": mean("alpha", rows),
            "conf": mean("conf", rows),
            "ratio": mean("ratio", rows),
            "n": len(rows),
        }
        out["by_depth"] = {}
        for d in sorted({r["depth"] for r in rows}):
            rs = [r for r in rows if r["depth"] == d]
            rc = [r for r in rs if r["covered"]]
            out["by_depth"][str(d)] = {
                "n": len(rs), "top1": mean("hit", rs),
                "chained": mean("hit_chained", rs),
                "coverage": len(rc) / len(rs) if rs else float("nan"),
                "top1_cov": mean("hit", rc),
            }
        return out

    K = len(schedule)
    R = np.zeros((K, K))
    stage_losses = []
    out_dir = out_root / "wn18rr" / f"{arm}_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    curve = TrainingCurveLogger(
        tracker, arm, seed, epochs_per_stage=int(n_epochs))
    for k, task_id in enumerate(schedule):
        def epoch_cb(ep, loss, train_top1, _k=k):
            snap = snapshot_memory(model)
            v = evaluate_val(max_trajectories=2, return_top1=True)
            restore_memory(model, snap)
            curve.record_val(_k, epoch=ep, val_mse=v[0], val_cos=v[1],
                             val_top1=v[2])
            curve.record_epoch(_k, ep, train_loss=loss,
                               train_top1=train_top1)
        stage_losses.append(train_stage(task_id, epoch_cb=epoch_cb))
        model.eval()
        mem_before = snapshot_memory(model)
        for j, eval_task in enumerate(schedule):
            rows = run_queries(eval_task, cl_cfg["eval_context_length"],
                               seed, chained=False)
            R[k, j] = summarise(rows)["top1"]
        restore_memory(model, mem_before)
        model.reset_state()
        curve.record_stage(k, r_row=list(R[k]),
                           acc=float(np.mean(R[k])),
                           bwt=(float(R[k, k - 1] - R[k - 1, k - 1])
                                if k > 0 else None))
        print(f"  [{arm} seed{seed}] stage {k+1}/{K} "
              f"loss={stage_losses[-1]:.4f}")

    val_mse, val_cos = evaluate_val()
    zs = {}
    headline_key = str(zs_cfg["headline_context"])
    rows_headline = []
    for t_ctx in zs_cfg["context_lengths"]:
        rows = []
        for task_id in schedule:
            rows += run_queries(task_id, int(t_ctx), seed,
                                chained=bool(zs_cfg.get("chained", True)))
        zs[str(t_ctx)] = summarise(rows)
        if str(t_ctx) == headline_key:
            rows_headline = rows

    params = sum(p.numel() for p in model.parameters())
    if hasattr(model, "S") and model.S is not None:
        active_wa = float(model.S.sum().item())
        rho = active_wa / (n_g * n_g)
        dead = n_g * n_g - active_wa
        if getattr(model, "W_rel", None) is not None:
            dead += int(model.W_rel.shape[0]) * (n_g * n_g - active_wa)
        active = int(params - dead)
    else:
        active = int(params)
        rho = 1.0
    run = {
        "arm": arm, "seed": seed, "spec": spec,
        "params": params, "active_params": active,
        "rho": rho, "rel_params": int(model.relation_param_count()),
        "memory_floats": memory_floats(model),
        "mask_info": minfo,
        "R": R, "stage_losses": stage_losses,
        "val_mse": val_mse, "val_cos": val_cos,
        "acc": float(np.mean(R[-1, :])),
        "bwt": float(np.mean([R[-1, j] - R[j, j] for j in range(K - 1)])),
        "zs": zs,
        "elapsed_seconds": time.time() - t0,
    }
    if hasattr(model, "gate_gamma"):
        run["gate_gamma"] = float(model.gate_gamma.item())
        run["gate_tau"] = float(model.gate_tau.item())
    z_h = zs[headline_key]
    curve.record_stage(K - 1, acc=run['acc'], bwt=run['bwt'],
                       zs_top1=z_h['top1'], zs_cov=z_h['coverage'],
                       extra={'val_mse': val_mse, 'val_cos': val_cos})
    curve.attach(run)
    (out_dir / "results.json").write_text(
        json.dumps(to_jsonable(run), indent=1))
    tracker.finish()
    (out_dir / "rows_headline.json").write_text(
        json.dumps(to_jsonable(rows_headline)))
    z = zs[headline_key]
    print(f"[DONE] {arm} seed{seed} {time.time()-t0:.1f}s "
          f"raw={z['top1']:.4f} cov={z['coverage']:.4f} "
          f"covacc={z['top1_cov']:.4f} chained={z['top1_chained']:.4f} "
          f"acc={run['acc']:.4f} bwt={run['bwt']:+.4f}")
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    run_one(args.arm, args.seed, Path(args.out), args.epochs)


if __name__ == "__main__":
    main()
