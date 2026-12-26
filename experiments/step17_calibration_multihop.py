"""Step 17: gate calibration, risk-coverage and path-length / multi-hop evaluation.

Loads existing Stage-10/13/14 checkpoints (no training) and collects
per-query gate diagnostics and accuracy at different path lengths.

Outputs
-------
results/stage17_calibration_multihop/summary.json
results/stage17_calibration_multihop/rows_<bench>_<arm>_seed<seed>.json
experiments/plots/step17_calibration.png
experiments/plots/step17_path_length.png

Run:
  PYTHONPATH=results python experiments/step17_calibration_multihop.py \
      --bench all
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results"))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from src.data.tiny_grid_world import TinyGridWorld
from src.data.wn18rr_continual import WN18RRContinual
from src.models.baselines import (
    GRUBaseline, TransformerBaseline, HopfieldTransformer,
)
from src.models.tem_core import TEMCore
from src.topology.small_world import SmallWorldTopology, erdos_renyi_mask
from src.utils.device import get_device, place
from src.utils.tracking import load_config

OUT = ROOT / "results" / "stage17_calibration_multihop"
PLOTS = ROOT / "experiments" / "plots"


def to_jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return None if np.isnan(float(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    return o


# ------------------------------------------------------------------ metrics
def _auroc(scores, labels):
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0 or len(s) < 2:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0)
                 / (n_pos * n_neg))


def _pearson(a, b):
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    if len(x) < 3 or x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _ece(pred, correct, n_bins=10):
    c = np.clip(np.asarray(pred, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(correct, dtype=np.float64)
    if len(c) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        m = (c >= edges[b]) & ((c < edges[b + 1]) if b < n_bins - 1
                               else (c <= edges[b + 1]))
        if m.sum() == 0:
            continue
        ece += (m.mean()) * abs(float(y[m].mean() - c[m].mean()))
    return float(ece)


def calibration_metrics(rows):
    if not rows:
        return {}
    has_gate = all(not math.isnan(r["alpha"]) for r in rows)
    conf = np.array([r["conf"] for r in rows], dtype=float)
    alpha = np.array([r["alpha"] for r in rows], dtype=float)
    cov = np.array([bool(r["covered"]) for r in rows])
    hit = np.array([bool(r["hit"]) for r in rows])
    n = len(rows)
    out = {
        "n": n, "coverage": float(cov.mean()), "hit_rate": float(hit.mean()),
        "hit_cov": float(hit[cov].mean()) if cov.any() else float("nan"),
        "hit_uncov": float(hit[~cov].mean()) if (~cov).any() else float("nan"),
    }
    if not has_gate:
        out.update({"has_gate": False})
        return out
    a = np.clip(alpha, 0.0, 1.0)
    out.update({
        "has_gate": True,
        "auroc_cov": _auroc(conf, cov),
        "auroc_hit": _auroc(alpha, hit),
        "auroc_hit_conf": _auroc(conf, hit),
        "ece_alpha": _ece(alpha, hit),
        "brier_alpha": float(np.mean((a - hit) ** 2)),
        "ece_conf": _ece(conf, hit),
        "brier_conf": float(np.mean((np.clip(conf, 0, 1) - hit) ** 2)),
        "alpha_acc_corr": _pearson(alpha, hit),
        "conf_acc_corr": _pearson(conf, hit),
        "mean_alpha": float(alpha.mean()),
        "mean_conf": float(conf.mean()),
        "mean_alpha_cov": float(alpha[cov].mean()) if cov.any() else float("nan"),
        "mean_alpha_uncov": float(alpha[~cov].mean()) if (~cov).any() else float("nan"),
        "mean_conf_cov": float(conf[cov].mean()) if cov.any() else float("nan"),
        "mean_conf_uncov": float(conf[~cov].mean()) if (~cov).any() else float("nan"),
    })
    # reliability bins (10 quantile-ish equal-width bins)
    edges = np.linspace(0.0, 1.0, 11)
    bins = []
    for b in range(10):
        m = (a >= edges[b]) & ((a < edges[b + 1]) if b < 9
                               else (a <= edges[b + 1]))
        if m.sum() == 0:
            continue
        bins.append({
            "lo": float(edges[b]), "hi": float(edges[b + 1]),
            "n": int(m.sum()), "mean_alpha": float(a[m].mean()),
            "accuracy": float(hit[m].mean()),
        })
    out["reliability_bins"] = bins
    # risk-coverage curve: accept highest-alpha queries first
    order = np.argsort(-a, kind="mergesort")
    hs = hit[order]
    covs = np.linspace(0.02, 1.0, 50)
    rc = []
    for frac in covs:
        k = max(1, int(round(frac * n)))
        acc = float(hs[:k].mean())
        rc.append({"coverage": float(k / n), "accuracy": acc,
                   "risk": 1.0 - acc, "n": int(k)})
    out["risk_coverage"] = rc
    out["acc_at_cov10"] = rc[min(len(rc) - 1, 4)]["accuracy"]
    out["acc_at_cov20"] = rc[min(len(rc) - 1, 9)]["accuracy"]
    out["acc_at_cov50"] = rc[min(len(rc) - 1, 24)]["accuracy"]
    # aurc (area under risk-coverage)
    xs = np.array([p["coverage"] for p in rc])
    ys = np.array([p["risk"] for p in rc])
    out["aurc"] = float(np.trapz(ys, xs)) if hasattr(np, "trapz") else float(np.trapezoid(ys, xs))
    # accuracy by alpha quartile
    qs = np.quantile(a, [0.25, 0.5, 0.75])
    quart = []
    for name, m in [
        ("q1", a <= qs[0]), ("q2", (a > qs[0]) & (a <= qs[1])),
        ("q3", (a > qs[1]) & (a <= qs[2])), ("q4", a > qs[2]),
    ]:
        if m.any():
            quart.append({"bin": name, "n": int(m.sum()),
                          "mean_alpha": float(a[m].mean()),
                          "accuracy": float(hit[m].mean())})
    out["alpha_quartiles"] = quart
    return out


def depth_metrics(rows):
    def bucket(d):
        d = int(d)
        if d <= 1:
            return "1"
        if d == 2:
            return "2"
        if d == 3:
            return "3"
        if d == 4:
            return "4"
        return "5+"
    out = {}
    for b in ["1", "2", "3", "4", "5+"]:
        rs = [r for r in rows if bucket(r["depth"]) == b]
        if not rs:
            continue
        cov = [r for r in rs if r["covered"]]
        ch = [r["hit_chained"] for r in rs
              if not (isinstance(r.get("hit_chained"), float)
                      and math.isnan(r["hit_chained"]))]
        out[b] = {
            "n": len(rs),
            "coverage": len(cov) / len(rs),
            "guided_top1": float(np.mean([r["hit"] for r in rs])),
            "guided_top1_cov": (float(np.mean([r["hit"] for r in cov]))
                                if cov else float("nan")),
            "chained_top1": float(np.mean(ch)) if ch else float("nan"),
        }
    return out


# ---------------------------------------------------------- model builders
class Context:
    def __init__(self):
        self.device = get_device()
        self._masks = {}

    def mask(self, kind, seed, n_g, topo):
        key = (kind, int(seed), int(n_g))
        if key in self._masks:
            return self._masks[key]
        if kind in ("dense", "none", None):
            m = None
        elif kind == "random":
            m = erdos_renyi_mask(n_g, topo["k"], seed=seed)
        elif kind == "small_world":
            m = SmallWorldTopology(
                n=n_g, k=topo["k"], beta=topo["beta"], seed=seed,
                n_random_controls=topo.get("n_random_controls", 10),
            ).generate().mask
        else:
            raise ValueError(kind)
        self._masks[key] = m
        return m


def build_stage13_model(variant, bcfg, mask, seed, device, hop_cfg, exp):
    torch.manual_seed(seed)
    name = variant["name"]
    n_x, n_g = bcfg["n_x"], bcfg["n_g"]
    tem_cfg, bas_cfg = bcfg["tem"], bcfg["baselines"]
    if name in ("gru", "gru_ewc"):
        return GRUBaseline(n_x=n_x, hidden_dim=bas_cfg["hidden_dim"])
    if name in ("transformer", "transformer_replay"):
        return TransformerBaseline(
            n_x=n_x, d_model=bas_cfg["d_model"], nhead=bas_cfg["nhead"],
            num_layers=bas_cfg["num_layers"],
            dim_feedforward=bas_cfg["dim_feedforward"],
            dropout=bas_cfg["dropout"],
            max_seq_len=bas_cfg.get("max_seq_len", 512),
        )
    if name == "hopfield_transformer":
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


def load_ckpt_model(model, ckpt_path, device, memory_mode="restore"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model = place(model, device)
    if memory_mode == "restore" and ck.get("memory") is not None:
        mem_snap = ck["memory"]
        mem = getattr(model, "memory", None)
        if mem is not None and hasattr(mem, "E"):
            mem.E.copy_(mem_snap["E"].to(device))
            mem.active_mask.copy_(mem_snap["active"].to(device))
            mem.slot_ages.copy_(mem_snap["ages"].to(device))
            mem.slot_counts.copy_(mem_snap["counts"].to(device))
            mem.step = int(mem_snap.get("step", 0))
    model.eval()
    return model


def run_stage13_queries(model, name, walk_obs, queries, obs_env):
    """Collect rows for one context; mirrors Stage-13 run_queries."""
    state_arm = name not in ("gru", "gru_ewg", "gru_ewc", "transformer",
                             "transformer_replay")
    gru = name in ("gru", "gru_ewc")
    rows = []
    with torch.no_grad():
        h_walk = None
        if state_arm:
            model.reset_memory()
            if name == "hopfield_transformer":
                model.bind_sequence(walk_obs)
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
            elif gru:
                h = h_walk
                for x in prefix_obs:
                    out = model.forward(x, hidden=h)
                    h = out.hidden
                x_read = out.prediction.squeeze(0)
                alpha = conf = float("nan")
            else:
                seq = torch.cat([walk_obs, prefix_obs], dim=0)
                x_read = model.forward(seq).prediction[-1]
                alpha = conf = float("nan")
            sims = F.cosine_similarity(x_read[None], obs_env, dim=-1)
            pred = int(sims.argmax())
            hit = int(pred in q["targets"])
            rows.append({
                "task": q.get("task"), "depth": int(q["depth"]),
                "hit": hit, "covered": bool(q["covered"]),
                "alpha": alpha, "conf": conf,
                "hit_chained": float("nan"),
            })
    return rows


def stage13_wn18rr(ctx: Context):
    exp = load_config(str(ROOT / "configs" / "exp13_continual_baselines.yaml"))
    bcfg = exp["wn18rr"]
    dcfg, zcfg, ccfg = bcfg["data"], bcfg["zeroshot"], bcfg["continual"]
    dataset = WN18RRContinual(
        n_tasks=dcfg["n_tasks"],
        entities_per_task=dcfg["entities_per_task"],
        obs_dim=dcfg["obs_dim"], holdout_frac=dcfg["holdout_frac"],
        p_jump=dcfg["p_jump"], seed=dcfg["seed"],
        traj_length=dcfg["traj_length"],
        n_train_trajectories=dcfg["n_train_trajectories"],
        n_val_trajectories=dcfg["n_val_trajectories"],
        use_mock_graph=dcfg["use_mock_graph"],
        hf_dataset_id=dcfg["hf_dataset_id"],
        hf_fallback_ids=dcfg["hf_fallback_ids"],
        cache_path=str(ROOT / dcfg["cache_path"]),
        max_prefix_len=dcfg["max_prefix_len"],
    ).generate()
    tasks = dataset.tasks
    schedule = ccfg["schedule"]
    t_ctx = zcfg["headline_context"]
    out = {}
    for variant in exp["variants"]:
        name = variant["name"]
        mask = (None if name in ("gru", "gru_ewc", "transformer",
                                 "transformer_replay")
                else ctx.mask(variant.get("topology", "small_world"),
                              exp["seeds"][0], bcfg["n_g"],
                              bcfg["topology"]))
        per_seed = {}
        for seed in exp["seeds"]:
            d = ROOT / "results" / "stage13_continual_baselines" / "wn18rr" \
                / f"{name}_seed{seed}"
            ckpt = d / "ckpt_stage5.pt"
            if not ckpt.exists():
                continue
            model = build_stage13_model(variant, bcfg, mask, seed,
                                        ctx.device, exp["hopfield"], exp)
            model = load_ckpt_model(model, ckpt, ctx.device)
            rows = []
            for k in schedule:
                obs_task = tasks[k].obs.to(ctx.device)
                walk = dataset.make_walk(
                    k, t_ctx, 10000 * k + 100 * t_ctx + seed)
                walk_obs = obs_task[walk]
                walk_edges = set(zip(walk[:-1], walk[1:]))
                qs = []
                for q in tasks[k].queries:
                    qs.append({
                        "task": k, "depth": len(q.prefix),
                        "prefix_obs": obs_task[q.prefix],
                        "targets": list(q.targets),
                        "covered": any((q.prefix[-1], t) in walk_edges
                                       for t in q.targets),
                    })
                rows += run_stage13_queries(model, name, walk_obs, qs,
                                            obs_task)
            (OUT / f"rows_stage13_wn18rr_{name}_seed{seed}.json").write_text(
                json.dumps(to_jsonable(rows)))
            per_seed[str(seed)] = {
                "calibration": calibration_metrics(rows),
                "by_depth": depth_metrics(rows),
            }
        # pooled across seeds
        all_rows = []
        for seed in exp["seeds"]:
            p = OUT / f"rows_stage13_wn18rr_{name}_seed{seed}.json"
            if p.exists():
                all_rows += json.loads(p.read_text())
        out[name] = {
            "per_seed": per_seed,
            "pooled_calibration": calibration_metrics(all_rows),
            "pooled_by_depth": depth_metrics(all_rows),
        }
    return out


def stage14_wn18rr(ctx: Context):
    exp = load_config(str(ROOT / "configs" / "exp14_tem_variations.yaml"))
    bcfg = exp["wn18rr"]
    dcfg, zcfg, ccfg = bcfg["data"], bcfg["zeroshot"], bcfg["continual"]
    dataset = WN18RRContinual(
        n_tasks=dcfg["n_tasks"],
        entities_per_task=dcfg["entities_per_task"],
        obs_dim=dcfg["obs_dim"], holdout_frac=dcfg["holdout_frac"],
        p_jump=dcfg["p_jump"], seed=dcfg["seed"],
        traj_length=dcfg["traj_length"],
        n_train_trajectories=dcfg["n_train_trajectories"],
        n_val_trajectories=dcfg["n_val_trajectories"],
        use_mock_graph=dcfg["use_mock_graph"],
        hf_dataset_id=dcfg["hf_dataset_id"],
        hf_fallback_ids=dcfg["hf_fallback_ids"],
        cache_path=str(ROOT / dcfg["cache_path"]),
        max_prefix_len=dcfg["max_prefix_len"],
    ).generate()
    tasks = dataset.tasks
    schedule = ccfg["schedule"]
    t_ctx = zcfg["headline_context"]
    entry_rel = int(dataset.metadata["n_directed_relations"])
    n_rel = entry_rel + 1
    rel_rank = int(exp["variations"]["rel_rank"])
    gk_frac = float(exp["variations"]["g_top_k_frac"])
    out = {}
    for variant in exp["variants"]:
        name = variant["name"]
        mask = ctx.mask(variant["topology"], exp["seeds"][0],
                        bcfg["n_g"], bcfg["topology"])
        gk = int(round(gk_frac * bcfg["n_g"])) if variant.get("g_top_k") \
            else None
        per_seed = {}
        for seed in exp["seeds"]:
            d = ROOT / "results" / "stage14_tem_variations" / "wn18rr" \
                / f"{name}_seed{seed}"
            ckpt = d / "ckpt_stage5.pt"
            if not ckpt.exists():
                continue
            torch.manual_seed(seed)
            tem_cfg = bcfg["tem"]
            model = TEMCore(
                n_g=bcfg["n_g"], n_x=bcfg["n_x"],
                memory_type=variant["memory"], topology_mask=mask,
                gamma=tem_cfg["gamma"],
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
                attractor_steps=int(variant.get("attractor_steps", 0)),
                g_top_k=gk,
                relation_mode=str(variant.get("relation_mode", "full")),
                n_relations=n_rel, rel_rank=rel_rank,
            )
            model = load_ckpt_model(model, ckpt, ctx.device)

            def in_rels(step_rels):
                return [entry_rel] + [entry_rel if r < 0 else int(r)
                                      for r in step_rels[:-1]]

            def pre_rels(k, prefix):
                r = [entry_rel]
                for i in range(1, len(prefix)):
                    r.append(int(tasks[k].rel_of[(prefix[i - 1],
                                                  prefix[i])]))
                return r

            def edge_rel(k, a, b):
                return int(tasks[k].rel_of.get((a, b), entry_rel))

            rows = []
            with torch.no_grad():
                for k in schedule:
                    obs_env = tasks[k].obs.to(ctx.device)
                    walk, step_rels = dataset.make_walk_rels(
                        k, t_ctx, 10000 * k + 100 * t_ctx + seed)
                    walk_obs = obs_env[walk]
                    walk_edges = set(zip(walk[:-1], walk[1:]))
                    model.reset_memory()
                    for x, r in zip(walk_obs, in_rels(step_rels)):
                        model.forward(x, bind=True, rel_id=int(r))
                    for q in tasks[k].queries:
                        prefix = list(q.prefix)
                        depth = len(prefix)
                        prefix_obs = obs_env[prefix]
                        model.reset_state()
                        out_step = None
                        pre_in = pre_rels(k, prefix)
                        for i, x in enumerate(prefix_obs):
                            out_step = model.forward(
                                x, bind=False, rel_id=int(pre_in[i]))
                        x_read = out_step.x_pred
                        meta = out_step.metadata
                        a = meta.get("gate_alpha")
                        alpha = float(a.item()) if a is not None \
                            else float("nan")
                        conf = float(meta["confidence"].item())
                        # chained rollout (model picks own hops)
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
                            chain_in.append(edge_rel(k, chain[-2], n))
                        chained_hit = int(n in q.targets)
                        sims = F.cosine_similarity(
                            x_read[None], obs_env, dim=-1)
                        hit = int(int(sims.argmax()) in q.targets)
                        rows.append({
                            "task": k, "depth": depth, "hit": hit,
                            "hit_chained": chained_hit,
                            "covered": any((q.prefix[-1], t) in walk_edges
                                           for t in q.targets),
                            "alpha": alpha, "conf": conf,
                        })
            (OUT / f"rows_stage14_wn18rr_{name}_seed{seed}.json").write_text(
                json.dumps(to_jsonable(rows)))
            per_seed[str(seed)] = {
                "calibration": calibration_metrics(rows),
                "by_depth": depth_metrics(rows),
            }
        all_rows = []
        for seed in exp["seeds"]:
            p = OUT / f"rows_stage14_wn18rr_{name}_seed{seed}.json"
            if p.exists():
                all_rows += json.loads(p.read_text())
        out[name] = {
            "per_seed": per_seed,
            "pooled_calibration": calibration_metrics(all_rows),
            "pooled_by_depth": depth_metrics(all_rows),
        }
    return out


def stage10_wn18rr(ctx: Context):
    exp = load_config(str(ROOT / "configs" / "exp10_wn18rr.yaml"))
    dcfg, zcfg, ccfg = exp["data"], exp["zeroshot"], exp["continual"]
    dataset = WN18RRContinual(
        n_tasks=dcfg["n_tasks"],
        entities_per_task=dcfg["entities_per_task"],
        obs_dim=dcfg["obs_dim"], holdout_frac=dcfg["holdout_frac"],
        p_jump=dcfg["p_jump"], seed=dcfg["seed"],
        traj_length=dcfg["traj_length"],
        n_train_trajectories=dcfg["n_train_trajectories"],
        n_val_trajectories=dcfg["n_val_trajectories"],
        use_mock_graph=dcfg["use_mock_graph"],
        hf_dataset_id=dcfg["hf_dataset_id"],
        hf_fallback_ids=dcfg["hf_fallback_ids"],
        cache_path=str(ROOT / dcfg["cache_path"]),
        max_prefix_len=dcfg["max_prefix_len"],
    ).generate()
    tasks = dataset.tasks
    schedule = ccfg["schedule"]
    t_ctx = zcfg["headline_context"]
    out = {}
    only = {"sw_etem", "sw_tem", "vanilla_tem", "engram_tem", "random_sparse_etem"}
    for variant in exp["variants"]:
        name = variant["name"]
        if name not in only:
            continue
        mask = (None if name in ("gru", "transformer")
                else ctx.mask(variant.get("topology", "small_world"),
                              exp["seeds"][0], exp["n_g"],
                              exp["topology"]))
        per_seed = {}
        for seed in exp["seeds"]:
            d = ROOT / "results" / "stage10_wn18rr" / f"{name}_seed{seed}"
            ckpt = d / "ckpt_stage5.pt"
            if not ckpt.exists():
                continue
            torch.manual_seed(seed)
            tem_cfg = exp["tem"]
            model = TEMCore(
                n_g=exp["n_g"], n_x=exp["n_x"],
                memory_type=variant["memory"], topology_mask=mask,
                gamma=tem_cfg["gamma"],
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
            model = load_ckpt_model(model, ckpt, ctx.device)
            # stage10 ckpts do not snapshot memory: replay training memory
            model.eval()
            with torch.no_grad():
                for k in schedule:
                    for tr in tasks[k].train_trajectories:
                        model.reset_state()
                        seq = tasks[k].obs[tr].to(ctx.device)
                        for x in seq:
                            model.forward(x, bind=True)
            rows = []
            for k in schedule:
                obs_task = tasks[k].obs.to(ctx.device)
                walk = dataset.make_walk(
                    k, t_ctx, 10000 * k + 100 * t_ctx + seed)
                walk_obs = obs_task[walk]
                walk_edges = set(zip(walk[:-1], walk[1:]))
                qs = [{"task": k, "depth": len(q.prefix),
                       "prefix_obs": obs_task[q.prefix],
                       "targets": list(q.targets),
                       "covered": any((q.prefix[-1], t) in walk_edges
                                      for t in q.targets)}
                      for q in tasks[k].queries]
                rows += run_stage13_queries(model, name, walk_obs, qs,
                                            obs_task)
            (OUT / f"rows_stage10_wn18rr_{name}_seed{seed}.json").write_text(
                json.dumps(to_jsonable(rows)))
            per_seed[str(seed)] = {
                "calibration": calibration_metrics(rows),
                "by_depth": depth_metrics(rows),
            }
        all_rows = []
        for seed in exp["seeds"]:
            p = OUT / f"rows_stage10_wn18rr_{name}_seed{seed}.json"
            if p.exists():
                all_rows += json.loads(p.read_text())
        out[name] = {
            "per_seed": per_seed,
            "pooled_calibration": calibration_metrics(all_rows),
            "pooled_by_depth": depth_metrics(all_rows),
        }
    return out


# ----------------------------------------------------------------- plots
def plot_results(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOTS.mkdir(parents=True, exist_ok=True)

    # --- 1. calibration / risk-coverage (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    # choose representative WN18RR arms
    reps = [("sw_etem", "SW-ETEM (Stage 13)"),
            ("engram_tem", "Engram TEM"),
            ("hopfield_transformer", "Hopfield Transformer")]
    s13 = summary.get("stage13_wn18rr", {})
    colors = {"sw_etem": "#1f77b4", "engram_tem": "#ff7f0e",
              "hopfield_transformer": "#2ca02c"}
    for name, label in reps:
        if name not in s13:
            continue
        cal = s13[name]["pooled_calibration"]
        if not cal.get("has_gate"):
            continue
        cols = colors.get(name, None)
        # reliability
        bins = cal["reliability_bins"]
        if bins:
            axes[0, 0].plot([b["mean_alpha"] for b in bins],
                            [b["accuracy"] for b in bins],
                            marker="o", ms=3, label=label, color=cols)
        rc = cal["risk_coverage"]
        axes[0, 1].plot([p["coverage"] for p in rc],
                        [p["accuracy"] for p in rc], label=label, color=cols)
        qs = cal["alpha_quartiles"]
        axes[1, 0].plot([q["mean_alpha"] for q in qs],
                        [q["accuracy"] for q in qs],
                        marker="o", label=label, color=cols)
    axes[0, 0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0, 0].set_xlabel("Mean gate alpha in bin")
    axes[0, 0].set_ylabel("Top-1 accuracy")
    axes[0, 0].set_title("(a) Reliability diagram (WN18RR)")
    axes[0, 1].set_xlabel("Coverage (highest alpha first)")
    axes[0, 1].set_ylabel("Accepted Top-1 accuracy")
    axes[0, 1].set_title("(b) Risk-coverage / selective accuracy")
    axes[1, 0].set_xlabel("Mean gate alpha in quartile")
    axes[1, 0].set_ylabel("Top-1 accuracy")
    axes[1, 0].set_title("(c) Accuracy vs gate alpha")
    for ax in axes.flat[:3]:
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    # panel (d): AUROC cov vs hit and ECE
    names = list(s13.keys())
    x = np.arange(len(names))
    auc_cov = [s13[n]["pooled_calibration"].get("auroc_cov", np.nan)
               for n in names]
    auc_hit = [s13[n]["pooled_calibration"].get("auroc_hit", np.nan)
               for n in names]
    axes[1, 1].bar(x - 0.18, auc_cov, 0.36, label="covered vs uncovered")
    axes[1, 1].bar(x + 0.18, auc_hit, 0.36, label="correct vs incorrect")
    axes[1, 1].axhline(0.5, color="k", ls="--", lw=1)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    axes[1, 1].set_ylabel("AUROC")
    axes[1, 1].set_title("(d) Gate AUROC (Stage 13 WN18RR)")
    axes[1, 1].legend(fontsize=7)
    axes[1, 1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(PLOTS / "step17_calibration.png", dpi=160)
    plt.close(fig)

    # --- 2. path length / multi-hop (Stage 14 WN18RR)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    s14 = summary.get("stage14_wn18rr", {})
    depths = ["1", "2", "3", "4", "5+"]
    show_arms = ["sw_etem_base", "sw_etem_attractor2",
                 "sw_etem_factorized", "sw_etem_gk_sparse"]
    arm_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for arm, col in zip(show_arms, arm_colors):
        if arm not in s14:
            continue
        bd = s14[arm]["pooled_by_depth"]
        xs, ys, yc, covs = [], [], [], []
        for d in depths:
            if d in bd:
                xs.append(d)
                ys.append(bd[d]["guided_top1_cov"])
                yc.append(bd[d]["chained_top1"])
                covs.append(bd[d]["coverage"])
        axes[0].plot(xs, ys, marker="o", label=arm, color=col)
        axes[1].plot(xs, yc, marker="o", label=arm, color=col)
    axes[0].set_xlabel("Path length (hops)")
    axes[0].set_ylabel("Guided Top-1 | covered")
    axes[0].set_title("(a) Guided-prefix retrieval vs path length")
    axes[1].set_xlabel("Path length (hops)")
    axes[1].set_ylabel("Autonomous chained Top-1")
    axes[1].set_title("(b) Model-chained multi-hop accuracy")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / "step17_path_length.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="all",
                    choices=["all", "stage13_wn18rr", "stage14_wn18rr",
                             "stage10_wn18rr"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = Context()
    summary_path = OUT / "summary.json"
    summary = json.loads(summary_path.read_text()) \
        if summary_path.exists() else {}
    t0 = time.time()
    if args.bench in ("all", "stage13_wn18rr"):
        print("[step17] Stage13 WN18RR calibration ...", flush=True)
        summary["stage13_wn18rr"] = stage13_wn18rr(ctx)
        summary_path.write_text(json.dumps(to_jsonable(summary), indent=1))
    if args.bench in ("all", "stage14_wn18rr"):
        print("[step17] Stage14 WN18RR path-length / chaining ...", flush=True)
        summary["stage14_wn18rr"] = stage14_wn18rr(ctx)
        summary_path.write_text(json.dumps(to_jsonable(summary), indent=1))
    if args.bench in ("all", "stage10_wn18rr"):
        print("[step17] Stage10 WN18RR Hebbian controls ...", flush=True)
        summary["stage10_wn18rr"] = stage10_wn18rr(ctx)
        summary_path.write_text(json.dumps(to_jsonable(summary), indent=1))
    plot_results(summary)
    print(f"[step17] done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
