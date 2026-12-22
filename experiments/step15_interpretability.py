# experiments/step15_interpretability.py
"""Step 15: mechanistic interpretability & neural representation suite.

Stages 8-14 established *what* SW-ETEM achieves; this stage documents
*how* it works, with publication-grade diagnostics computed from the
EXISTING Stage 10/11/13/14 checkpoints (no training, except one graceful
fallback — see below). All analysis lives in the checkpoint-agnostic
utilities of src/utils/interpretability.py:

  1. SPATIAL RATE MAPS   per-cell mean g_t activation over seeded
                         exploration walks -> Skaggs spatial information,
                         state-active fraction, rotation gridness.
                         Benchmarks: open 10x10 grid (Stage 13 ckpts) and
                         the 4-room obstacle grid (Stage 11 ckpts).
  2. ENGRAM ORTHOGONALITY
                         per-task EngramHopfield slot-activation
                         histograms + pairwise cosine matrix of slot keys
                         grouped by activating task, within/cross-task
                         cosine and Jaccard overlap across WN18RR
                         E0..E4 (exact per-stage memory snapshots from
                         Stage 13 ckpts; Hebbian control = N/A row).
  3. GATE CALIBRATION    (alpha, confidence, covered, correct) tuples ->
                         AUROC (covered vs uncovered), ECE, mean
                         alpha|cov / alpha|miss, alpha-accuracy
                         correlation. Benchmarks: grid (3 arms) and
                         WN18RR (sw_etem, sw_tem, vanilla_tem,
                         hopfield_transformer).
  4. ROLLOUT DRIFT       per-hop cosine of guided-prefix vs model-chained
                         readouts against ground truth, for the
                         Stage-14 attractor arms {0, 2, 3} on WN18RR
                         (cleanup runs only in the chained loop).

Checkpoints (seed 42; provenance printed for every model):
  grid10x10     Stage 13 grid      sw_etem, engram_tem,
                                   random_sparse_etem -> FALLBACK-TRAINED
                                   here (Stage 13 has no such arm)
  complex_grid  Stage 11           sw_etem, engram_tem, random_sparse_etem
  wn18rr gate   Stage 10           sw_etem, sw_tem, vanilla_tem
                  + Stage 13       hopfield_transformer
  orthogonality Stage 13 wn18rr    sw_etem, hopfield_transformer
                                   (ckpt_stage1..5 memory snapshots)
  drift         Stage 14 wn18rr    sw_etem_base / _attractor2 / _attractor3

Outputs:
  stdout   four diagnostic tables (headers exactly as specified below)
    T1  Model | Mean Spatial Info | Active g_t Frac | Gridness Top-10 Mean
    T2  Model | Within-Task Slot Cos | Cross-Task Slot Cos |
        Off-Diag Slot Overlap
    T3  Model | Gate AUROC (cov vs miss) | Mean a|cov | Mean a|miss |
        a-Accuracy Corr
    T4  Rollout Mode | Hop-1 Cos | Hop-2 Cos | Hop-3 Cos | Hop-4+ Cos
  plots    experiments/plots/step15_interpretability.png   (2x2 flagship:
             a rate maps, b slot orthogonality, c gate calibration,
             d rollout drift)
           experiments/plots/step15_engram_vs_hebbian.png  (appendix:
             engram slot-separated retention vs Hebbian interference,
             E0..E4)
  results  results/stage15_interpretability/summary.json (all metrics +
             per-model provenance)
  W&B      all four tables, scalar metrics, both figure artifacts

Run `main(config_path, demo=True)` for a <60 s smoke run (tiny mock
WN18RR graph + synthetic grid, random-init models, W&B disabled, fresh
demo results dir) that exercises every analysis, both figure builders
and the summary writer.

Run (full, uses real checkpoints):
  uv run python experiments/step15_interpretability.py
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

CONFIG_PATH = "configs/exp15_interpretability.yaml"


def main(config_path: str = CONFIG_PATH, demo: bool = False) -> None:
    import sys
    sys.path.insert(0, ".")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    import numpy as np
    import torch
    import torch.nn.functional as F

    from src.data.complex_grid_world import ComplexGridWorld
    from src.data.tiny_grid_world import TinyGridWorld
    from src.data.wn18rr_continual import WN18RRContinual
    from src.models.baselines import HopfieldTransformer
    from src.models.tem_core import TEMCore
    from src.topology.small_world import SmallWorldTopology, erdos_renyi_mask
    from src.utils.device import get_device, place
    from src.utils.interpretability import (
        compute_engram_orthogonality,
        compute_gate_calibration,
        compute_rollout_drift,
        compute_spatial_rate_maps,
    )
    from src.utils.tracking import WandbTracker, load_config

    exp = load_config(config_path)
    wandb_config = load_config("configs/wandb.yaml")
    device = get_device()
    t_start = time.time()

    # ---------------------------------------------------------- demo mode
    if demo:
        exp["results_dir"] = "results/stage15_interpretability_demo"
        exp["plots"] = {
            "main": str(Path(exp["results_dir"])
                        / "step15_interpretability.png"),
            "appendix": str(Path(exp["results_dir"])
                            / "step15_engram_vs_hebbian.png"),
        }
        wandb_config = {**wandb_config, "mode": "disabled"}
        if Path(exp["results_dir"]).exists():
            shutil.rmtree(exp["results_dir"])

    print("=" * 78)
    print(f"Experiment: {exp.get('experiment_name', 'unknown')}"
          + ("   [DEMO]" if demo else "")
          + f"   device={device}")
    print("=" * 78)

    tracker = WandbTracker(wandb_config, exp)
    results_root = Path(exp["results_dir"])
    results_root.mkdir(parents=True, exist_ok=True)
    ana = exp["analysis"]
    seeds = exp["seeds"]
    ana_seed = int(seeds[0])

    # ====================================================== helpers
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

    def fmt(v, nd: int = 4) -> str:
        if v is None:
            return "—"
        if isinstance(v, float):
            if np.isnan(v):
                return "—"
            return f"{v:.{nd}f}"
        return str(v)

    def print_table(title: str, columns: list[str],
                    rows: list[list]) -> None:
        cells = [[fmt(c) if isinstance(c, float) else str(c) for c in r]
                 for r in rows]
        widths = [max(len(str(c)), len(col))
                  for c, col in zip(zip(*cells) if cells else
                                    [()] * len(columns), columns)]
        line = "  ".join("-" * w for w in widths)
        print(f"\n{title}")
        print(line)
        print("  ".join(str(c).ljust(w) for c, w in zip(columns, widths)))
        print(line)
        for r in cells:
            print("  ".join(str(c).ljust(w)
                            for c, w in zip(r, widths)))
        print(line)

    def section_cfg(src: dict) -> tuple[dict, dict]:
        """(full source config, benchmark section) for a sources entry."""
        scfg = load_config(src["config"])
        bcfg = scfg if src["section"] == "self" else scfg[src["section"]]
        return scfg, bcfg

    _mask_cache: dict = {}

    def build_mask(kind: str, seed: int, topo: dict, n_g: int):
        """Deterministic per (kind, seed, n_g) — built once, reused."""
        key = (kind, int(seed), int(n_g))
        if key in _mask_cache:
            return _mask_cache[key]
        if kind in ("dense", "none"):
            out = (None, {"mask_density": 1.0})
        elif kind == "random":
            m = erdos_renyi_mask(n_g, topo["k"], seed=seed)
            out = (m, {"mask_density": float(m.sum() / m.numel())})
        elif kind == "small_world":
            res = SmallWorldTopology(
                n=n_g, k=topo["k"], beta=topo["beta"], seed=seed,
                n_random_controls=topo["n_random_controls"],
            ).generate()
            out = (res.mask, {"mask_density": float(res.mask.sum()
                                                    / res.mask.numel())})
        else:
            raise ValueError(f"Unknown topology: {kind}")
        _mask_cache[key] = out
        return out

    def find_variant(scfg: dict, name: str) -> dict | None:
        for v in scfg.get("variants", []):
            if v["name"] == name:
                return v
        return None

    def build_model(variant: dict, mask, seed: int, bcfg: dict,
                    scfg: dict, flags: dict | None = None):
        """TEMCore (or HopfieldTransformer) exactly as the source stage
        built it; `flags` adds the Stage-14 levers (drift arms only)."""
        torch.manual_seed(seed)
        tem_cfg = bcfg["tem"]
        name = variant["name"]
        if name == "hopfield_transformer":
            hop = scfg["hopfield"]
            bas = bcfg["baselines"]
            return HopfieldTransformer(
                n_x=bcfg["n_x"], d_model=bcfg["n_g"], nhead=hop["nhead"],
                num_layers=hop["num_layers"], dropout=hop["dropout"],
                max_seq_len=bas.get("max_seq_len", 512),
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
        kw = {}
        if flags:
            kw = dict(attractor_steps=flags["attractor_steps"],
                      g_top_k=flags["g_top_k"],
                      relation_mode=flags["relation_mode"],
                      n_relations=flags["n_relations"],
                      rel_rank=flags["rel_rank"])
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
            **kw,
        )

    def snapshot_memory(model) -> dict:
        mem = model.memory
        return {"kind": "engram", "E": mem.E.clone(),
                "active": mem.active_mask.clone(),
                "ages": mem.slot_ages.clone(),
                "counts": mem.slot_counts.clone(), "step": mem.step}

    def restore_memory(model, snap: dict | None) -> None:
        if snap is None or not hasattr(model, "memory"):
            return
        mem = model.memory
        if not hasattr(mem, "E") or "E" not in snap:
            return
        mem.E.copy_(snap["E"])
        mem.active_mask.copy_(snap["active"])
        mem.slot_ages.copy_(snap["ages"])
        mem.slot_counts.copy_(snap["counts"])
        mem.step = snap["step"]

    # ------------------------------------------- fallback training
    def train_fallback(key: str, fspec: dict) -> Path:
        """Train ONE missing model under the source protocol (seed 42)."""
        out_dir = Path(exp["fallback_training"]["dir"]) / key.replace("/", "_")
        final_stage = int(fspec["final_stage"])
        done = out_dir / f"ckpt_stage{final_stage}.pt"
        if done.exists():
            print(f"  [fallback] {key}: reusing cached {done}")
            return done

        scfg = load_config(fspec["config"])
        bcfg = scfg if fspec["section"] == "self" else scfg[fspec["section"]]
        variant = fspec["variant"]
        d = bcfg["data"]
        print("!" * 78)
        print(f"PROVENANCE: checkpoint for '{key}' not found in its source")
        print(f"  stage -> FALLBACK TRAINING this one model here.")
        print(f"  protocol: {fspec['config']} [{fspec['section']}], "
              f"seed 42, {bcfg['training']['n_epochs']} epochs/stage, "
              f"schedule {bcfg['continual']['schedule']}")
        print(f"  saving to {done}")
        print("!" * 78)

        ds = TinyGridWorld(
            grid_size=d["grid_size"], n_envs=d["n_envs"], obs_dim=bcfg["n_x"],
            heldout_frac=d["heldout_frac"], seed=d["seed"],
            traj_length=d["traj_length"],
            n_train_trajectories=d["n_train_trajectories"],
            n_val_trajectories=d["n_val_trajectories"],
        ).generate()
        obs = ds.observations
        mask, _ = build_mask(variant["topology"], ana_seed,
                             bcfg["topology"], bcfg["n_g"])
        model = place(build_model(variant, mask, ana_seed, bcfg, scfg),
                      device)
        opt = torch.optim.Adam(model.parameters(),
                               lr=bcfg["training"]["lr"])
        tr = bcfg["training"]
        schedule = bcfg["continual"]["schedule"]
        stage_losses: list[float] = []
        out_dir.mkdir(parents=True, exist_ok=True)
        for k in range(final_stage):
            seqs = [obs[schedule[k]][t].to(device)
                    for t in ds.train_trajectories]
            last = 0.0
            for _ in range(tr["n_epochs"]):
                model.train()
                epoch = 0.0
                for seq in seqs:
                    opt.zero_grad()
                    model.reset_state()
                    total = torch.zeros(1, device=device)
                    last_t = None
                    for t in range(len(seq) - 1):
                        out = model.forward(seq[t], bind=True)
                        last_t = F.mse_loss(out.x_pred, seq[t + 1])
                        total = total + last_t
                    loss = (total / (len(seq) - 1)
                            if bcfg["tem"]["full_sequence_loss"]
                            else last_t)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   tr["grad_clip"])
                    opt.step()
                    epoch += loss.item()
                last = epoch / len(seqs)
            stage_losses.append(last)
            torch.save({
                "next_stage": k + 1, "variant": variant["name"],
                "seed": ana_seed, "model": model.state_dict(),
                "opt": opt.state_dict(),
                "memory": (snapshot_memory(model)
                           if hasattr(model, "memory") else None),
                "R": np.zeros((len(schedule), len(schedule))),
                "stage_losses": stage_losses,
            }, out_dir / f"ckpt_stage{k + 1}.pt")
            print(f"    fallback stage {k + 1}/{len(schedule)} "
                  f"loss={last:.3f}")
        return done

    def load_arm(src_name: str, arm: str,
                 flags: dict | None = None) -> tuple:
        """Build + load one (source, arm) checkpoint.

        Returns (model on device, provenance string, variant). Missing
        files trigger the configured graceful fallback (or raise when
        fallback is disabled).
        """
        src = exp["sources"][src_name]
        scfg, bcfg = section_cfg(src)
        path = (Path(src["dir"]) / f"{arm}_seed{src['seed']}"
                / f"ckpt_stage{src['final_stage']}.pt")
        provenance = str(path)
        variant = find_variant(scfg, arm)
        if not path.exists():
            key = f"{src_name}/{arm}"
            fspec = exp["fallback_training"]["arms"].get(key)
            if fspec is None or not exp["fallback_training"]["enabled"]:
                raise FileNotFoundError(
                    f"checkpoint missing and no fallback configured: {path}")
            path = train_fallback(key, fspec)
            provenance = f"FALLBACK-TRAINED -> {path}"
            variant = fspec["variant"]
            scfg = load_config(fspec["config"])
            bcfg = (scfg if fspec["section"] == "self"
                    else scfg[fspec["section"]])
        assert variant is not None, f"variant '{arm}' not in {src['config']}"
        mask, _ = build_mask(variant.get("topology", "none"), ana_seed,
                             bcfg["topology"], bcfg["n_g"])
        model = place(build_model(variant, mask, ana_seed, bcfg, scfg,
                                  flags), device)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        restore_memory(model, ck.get("memory"))
        model.eval()
        return model, provenance, variant

    # ================================================== demo scaffolding
    def demo_everything() -> dict:
        """Tiny synthetic stand-ins for every analysis (<60 s total)."""
        torch.manual_seed(ana_seed)
        tiny_tem = {
            "gamma": 0.9, "engram_slots": 24, "engram_k_wta": 4,
            "engram_beta": 10.0, "engram_top_k": 4,
            "bind_mode": "successor", "memory_hint_weight": 0.25,
            "normalize_pred": False, "readout_mode": "gated",
            "scale_match": True, "full_sequence_loss": True,
        }
        tiny = {"n_x": 32, "n_g": 24, "tem": tiny_tem,
                "baselines": {"max_seq_len": 512}}
        topo = {"k": 8, "beta": 0.1, "n_random_controls": 5}

        def tiny_model(kind: str, mem: str = "engram",
                       attractor: int = 0, n_rel: int = 0):
            mask, _ = build_mask(kind, ana_seed, topo, 24)
            variant = {"name": f"demo_{kind}", "topology": kind,
                       "memory": mem, "proj": "linear"}
            flags = {"attractor_steps": attractor, "g_top_k": None,
                     "relation_mode": "full", "n_relations": n_rel,
                     "rel_rank": 8} if n_rel else None
            return place(build_model(variant, mask, ana_seed, tiny,
                                     {}, flags), device)

        # --- mock WN18RR-style dataset (real query/walk machinery) -----
        mock = WN18RRContinual(
            n_tasks=3, entities_per_task=80, obs_dim=32,
            holdout_frac=0.15, p_jump=0.15, max_prefix_len=6, seed=42,
            traj_length=12, n_train_trajectories=4, n_val_trajectories=2,
            use_mock_graph=True, hf_dataset_id="", hf_fallback_ids=[],
            cache_path="",
        ).generate()
        return {"tiny": tiny, "topo": topo, "tiny_model": tiny_model,
                "mock": mock}

    # ============================================ analysis 1: rate maps
    def grid_env(bcfg: dict, kind: str, env_idx: int = 6):
        """(rate-map env adapter, dataset) for the open or 4-room grid."""
        d = bcfg["data"]
        if kind == "grid10x10":
            ds = TinyGridWorld(
                grid_size=d["grid_size"], n_envs=d["n_envs"],
                obs_dim=bcfg["n_x"], heldout_frac=d["heldout_frac"],
                seed=d["seed"], traj_length=d["traj_length"],
                n_train_trajectories=d["n_train_trajectories"],
                n_val_trajectories=d["n_val_trajectories"],
            ).generate()
            g = d["grid_size"]
            env = {
                "obs": ds.observations[env_idx],
                "positions": torch.tensor([[r, c] for r in range(g)
                                           for c in range(g)]),
                "adjacency": ds.adjacency,
            }
            return env, ds
        world = ComplexGridWorld(
            grid_size=d["grid_size"], n_envs=d["n_envs"], obs_dim=bcfg["n_x"],
            object_dim=d["object_dim"], n_objects=d["n_objects"],
            n_obstacles=d["n_obstacles"], seed=d["seed"],
            traj_length=d["traj_length"],
            n_train_trajectories=d["n_train_trajectories"],
            n_val_trajectories=d["n_val_trajectories"],
            action_probs=d.get("action_probs"),
        )
        ds = world.generate()
        g = d["grid_size"]
        env = {
            "obs": ds.scoring_obs(env_idx, ds.object_map[env_idx]),
            "positions": torch.tensor([[r, c] for r in range(g)
                                       for c in range(g)]),
            "adjacency": ds.adjacency[env_idx],
        }
        return env, ds

    def run_rate_maps() -> tuple[list[dict], dict]:
        cfg = ana["rate_maps"]
        rows: list[dict] = []
        refs: dict = {}
        print("\n--- analysis 1: spatial rate maps ---")
        for bench, src_name, kind in (
                ("grid10x10 (Stage 13)", "grid10x10", "grid10x10"),
                ("multi-room 4-grid (Stage 11)", "complex_grid", "complex")):
            src = exp["sources"][src_name]
            scfg, bcfg = section_cfg(src)
            env, _ = grid_env(bcfg, kind, env_idx=6)
            for arm in src["arms"]:
                model, prov, _ = load_arm(src_name, arm)
                rm = compute_spatial_rate_maps(
                    model, env, n_walks=int(cfg["n_walks"]),
                    walk_len=int(cfg["walk_len"]), seed=ana_seed)
                row = {"bench": bench, "arm": arm, "provenance": prov,
                       "mean_spatial_info": rm["mean_spatial_info"],
                       "active_frac": rm["active_frac"],
                       "gridness_top10": rm["gridness_top10"],
                       "spatial_frac": rm["spatial_frac"],
                       "visited_cells": rm["visited_cells"]}
                rows.append(row)
                if src_name == "grid10x10" and arm == "sw_etem":
                    refs["rate_maps"] = rm
                print(f"  {bench:32s} {arm:20s} "
                      f"info={rm['mean_spatial_info']:.4f} "
                      f"active={rm['active_frac']:.3f} "
                      f"grid10={fmt(rm['gridness_top10'])}")
        return rows, refs

    # ======================================= analysis 2: engram orthogonality
    def make_ortho_tasks(mock_tasks, schedule: list[int]) -> list[dict]:
        return [{"seqs": [mock_tasks[k].obs[tr]
                          for tr in mock_tasks[k].train_trajectories]}
                for k in schedule]

    def run_orthogonality(mock_tasks=None, schedule=None,
                          snaps_by_arm=None, demo_models=None) -> tuple:
        rows: list[dict] = []
        refs: dict = {}
        print("\n--- analysis 2: engram slot orthogonality (E0..E4) ---")
        walk_len = int(ana["orthogonality"]["walk_len"])

        if demo:                                   # synthetic stand-ins
            tasks = make_ortho_tasks(mock_tasks, schedule)
            for name, model, snaps in demo_models:
                ortho = compute_engram_orthogonality(
                    model, tasks, walk_len=walk_len, snapshots=snaps)
                rows.append(_ortho_row(name, ortho, "demo"))
                if ortho is not None and name == "sw_etem":
                    refs["ortho"] = ortho
                print(f"  [demo] {name:24s} within="
                      f"{fmt(ortho['within_task_cos'])} cross="
                      f"{fmt(ortho['cross_task_cos'])} "
                      f"active={ortho['n_active']}/{ortho['n_slots']} "
                      f"[{ortho['mode']}]")
            return rows, refs

        src = exp["sources"]["engram_stages"]
        scfg, bcfg = section_cfg(src)
        dataset = mock_tasks                       # real dataset (5 tasks)
        schedule = bcfg["continual"]["schedule"]
        tasks = make_ortho_tasks(dataset, schedule)
        for arm in src["arms"]:
            snaps = []
            for k in src["stages"]:
                p = (Path(src["dir"]) / f"{arm}_seed{src['seed']}"
                     / f"ckpt_stage{k}.pt")
                ck = torch.load(p, map_location="cpu", weights_only=False)
                snaps.append(ck["memory"])
            model, prov, _ = load_arm("engram_stages", arm)
            ortho = compute_engram_orthogonality(
                model, tasks, walk_len=walk_len, snapshots=snaps)
            row = _ortho_row(arm, ortho, prov)
            rows.append(row)
            if arm == "sw_etem":
                refs["ortho"] = ortho
            print(f"  {arm:24s} within={fmt(ortho['within_task_cos'])} "
                  f"cross={fmt(ortho['cross_task_cos'])} "
                  f"overlap={fmt(ortho['offdiag_overlap'])} "
                  f"active={ortho['n_active']}/{ortho['n_slots']} "
                  f"[{ortho['mode']}]")
        # Hebbian control: no slot memory -> explicit N/A row
        heb_model, heb_prov, _ = load_arm("wn18rr_tem", "vanilla_tem")
        heb = compute_engram_orthogonality(heb_model, tasks,
                                           walk_len=walk_len)
        assert heb is None, "Hebbian model unexpectedly has slot memory"
        rows.append(_ortho_row("vanilla_tem (Hebbian)", None, heb_prov))
        print(f"  vanilla_tem (Hebbian)        no slot memory -> N/A "
              f"(interference shown in the appendix figure)")
        return rows, refs

    def _ortho_row(name: str, ortho: dict | None, prov: str) -> dict:
        if ortho is None:
            return {"arm": name, "provenance": prov,
                    "within_task_cos": float("nan"),
                    "cross_task_cos": float("nan"),
                    "offdiag_overlap": float("nan"),
                    "n_active": None, "mode": "n/a"}
        return {"arm": name, "provenance": prov,
                "within_task_cos": ortho["within_task_cos"],
                "cross_task_cos": ortho["cross_task_cos"],
                "offdiag_overlap": ortho["offdiag_overlap"],
                "n_active": ortho["n_active"], "n_slots": ortho["n_slots"],
                "mode": ortho["mode"]}

    # ============================================ analysis 3: gate calibration
    def walk_seed(task: int, t_ctx: int, seed: int) -> int:
        return 10000 * task + 100 * t_ctx + seed

    def grid_gate_queries(ds, bcfg: dict, limit: int) -> list[dict]:
        """Stage-8 headline ZS: revealed walk on novel envs, both
        directions of every held-out edge (first query of each env
        carries the walk -> the utility binds it once)."""
        zs = bcfg["zeroshot"]
        t_ctx = int(zs["headline_context"])
        n_states = bcfg["data"]["grid_size"] ** 2
        rng_walk = lambda env: _grid_walk(ds.adjacency, t_ctx,  # noqa: E731
                                          walk_seed(env, t_ctx, ana_seed),
                                          n_states)
        qs: list[dict] = []
        for env in zs["test_envs"]:
            walk = rng_walk(env)
            walk_edges = set(zip(walk[:-1], walk[1:]))
            walk_obs = ds.observations[env][walk]
            n_env = 0
            for u, v in ds.heldout_edges.tolist():
                for a, b in ((u, v), (v, u)):
                    if limit and n_env >= limit:
                        break
                    qs.append({
                        "prefix_obs": ds.observations[env][a:a + 1],
                        "obs_env": ds.observations[env],
                        "targets": [b],
                        "covered": (a, b) in walk_edges,
                        "walk_obs": walk_obs if n_env == 0 else None,
                    })
                    n_env += 1
        return qs

    def _grid_walk(adj, length: int, wseed: int, n_states: int) -> list[int]:
        rng = np.random.RandomState(wseed)
        s = int(rng.randint(0, n_states))
        walk = [s]
        for _ in range(length - 1):
            nb = torch.where(adj[walk[-1]] > 0)[0].tolist()
            walk.append(nb[int(rng.randint(0, len(nb)))])
        return walk

    def wn_gate_queries(dataset, bcfg: dict, limit: int) -> list[dict]:
        """Stage-10 headline ZS: guided-prefix link queries, all tasks."""
        zs = bcfg["zeroshot"]
        t_ctx = int(zs["headline_context"])
        schedule = bcfg["continual"]["schedule"]
        qs: list[dict] = []
        for k in schedule:
            walk = dataset.make_walk(k, t_ctx,
                                     walk_seed(k, t_ctx, ana_seed))
            obs_k = dataset.tasks[k].obs
            walk_edges = set(zip(walk[:-1], walk[1:]))
            walk_obs = obs_k[walk]
            n_k = 0
            for q in dataset.tasks[k].queries:
                if limit and n_k >= limit:
                    break
                qs.append({
                    "prefix_obs": obs_k[q.prefix],
                    "obs_env": obs_k,
                    "targets": list(q.targets),
                    "covered": any((q.prefix[-1], t) in walk_edges
                                   for t in q.targets),
                    "walk_obs": walk_obs if n_k == 0 else None,
                })
                n_k += 1
        return qs

    def run_gate(grid_ds, grid_bcfg, wn_dataset, wn_bcfg) -> tuple:
        rows: list[dict] = []
        refs: dict = {}
        limit = int(ana["gate"]["max_queries_per_task"])
        print("\n--- analysis 3: confidence-gate calibration ---")

        gq = grid_gate_queries(grid_ds, grid_bcfg, limit)
        for arm in exp["sources"]["grid10x10"]["arms"]:
            model, prov, _ = load_arm("grid10x10", arm)
            cal = compute_gate_calibration(model, gq)
            rows.append(_gate_row("grid10x10", arm, cal, prov))
            if arm == "sw_etem":
                refs["gate_grid"] = cal
            print(f"  grid10x10     {arm:20s} AUROC={fmt(cal['auroc_cov'])} "
                  f"a|cov={fmt(cal['mean_alpha_cov'])} "
                  f"a|unc={fmt(cal['mean_alpha_uncov'])} "
                  f"corr={fmt(cal['alpha_acc_corr'])} "
                  f"n={cal['n']}")

        wq = wn_gate_queries(wn_dataset, wn_bcfg, limit)
        for src_name in ("wn18rr_tem", "wn18rr_hop"):
            for arm in exp["sources"][src_name]["arms"]:
                model, prov, _ = load_arm(src_name, arm)
                cal = compute_gate_calibration(model, wq)
                rows.append(_gate_row("wn18rr", arm, cal, prov))
                if arm == "sw_etem":
                    refs["gate_wn"] = cal
                if arm == "sw_tem":
                    refs["gate_sw_tem"] = cal
                print(f"  wn18rr        {arm:20s} "
                      f"AUROC={fmt(cal['auroc_cov'])} "
                      f"a|cov={fmt(cal['mean_alpha_cov'])} "
                      f"a|unc={fmt(cal['mean_alpha_uncov'])} "
                      f"corr={fmt(cal['alpha_acc_corr'])} "
                      f"n={cal['n']}")
        return rows, refs

    def _gate_row(bench: str, arm: str, cal: dict, prov: str) -> dict:
        return {"bench": bench, "arm": arm, "provenance": prov,
                "auroc_cov": cal["auroc_cov"],
                "mean_alpha_cov": cal["mean_alpha_cov"],
                "mean_alpha_uncov": cal["mean_alpha_uncov"],
                "alpha_acc_corr": cal["alpha_acc_corr"],
                "ece": cal["ece"], "hit_rate": cal["hit_rate"],
                "n": cal["n"]}

    # ============================================== analysis 4: rollout drift
    def run_drift(mock_ds=None, demo_models=None) -> tuple:
        rows: list[dict] = []
        refs: dict = {}
        max_hops = int(ana["drift"]["max_hops"])
        limit = int(ana["drift"]["max_queries_per_task"])
        print("\n--- analysis 4: multi-hop rollout drift ---")

        if demo:
            schedule = list(range(mock_ds.metadata["n_tasks"]))
            t_ctx = 30
            entry_rel = int(mock_ds.metadata["n_directed_relations"])
            ctxs = _drift_ctxs(mock_ds, schedule, t_ctx, entry_rel, limit)
            for name, model in demo_models:
                row = _drift_arm(name, model, ctxs, max_hops)
                rows.append(row)
                print(f"  [demo] {name:24s} "
                      f"guided[1]={fmt(row['guided'][0][0])} "
                      f"chained[1]={fmt(row['chained'][0][0])}")
                if name == "chained_attractor0":
                    refs["drift_guided"] = row
            return rows, refs

        src = exp["sources"]["drift"]
        scfg, bcfg = section_cfg(src)
        schedule = bcfg["continual"]["schedule"]
        t_ctx = int(bcfg["zeroshot"]["headline_context"])
        entry_rel = int(mock_ds.metadata["n_directed_relations"])
        ctxs = _drift_ctxs(mock_ds, schedule, t_ctx, entry_rel, limit)
        print(f"  contexts: {len(ctxs)} tasks x {len(ctxs[0]['queries'])} "
              f"path queries (t_ctx={t_ctx}, max_hops={max_hops})")

        g0 = None
        for arm in src["arms"]:
            variant = find_variant(scfg, arm)
            lev = scfg["variations"]
            n_g = bcfg["n_g"]
            gk = (int(round(float(lev["g_top_k_frac"]) * n_g))
                  if variant.get("g_top_k") else None)
            flags = {
                "attractor_steps": int(variant.get("attractor_steps", 0)),
                "relation_mode": str(variant.get("relation_mode", "full")),
                "g_top_k": gk,
                "n_relations": entry_rel + 1,
                "rel_rank": int(lev["rel_rank"]),
            }
            model, prov, _ = load_arm("drift", arm, flags=flags)
            row = _drift_arm(arm, model, ctxs, max_hops)
            row["provenance"] = prov
            row["attractor_steps"] = flags["attractor_steps"]
            rows.append(row)
            print(f"  {arm:24s} guided[1]={fmt(row['guided'][0][0])} "
                  f"chained[1]={fmt(row['chained'][0][0])} "
                  f"chained[3]={fmt(row['chained'][2][0])} "
                  f"(attractor={flags['attractor_steps']})")
            if g0 is None:
                g0 = row
                refs["drift_guided"] = row
        # design check: guided must be identical across attractor arms
        # (cleanup runs only inside the chained loop)
        base_g = np.array([h[0] for h in g0["guided"]])
        for row in rows[1:]:
            other = np.array([h[0] for h in row["guided"]])
            d = float(np.nanmax(np.abs(base_g - other)))
            print(f"  design check: guided bit-parity {row['arm']} vs base "
                  f"-> max|d| = {d:.2e}")
            row["guided_parity_maxdiff"] = d
        return rows, refs

    def _drift_ctxs(dataset, schedule: list[int], t_ctx: int,
                    entry_rel: int, limit: int) -> list[dict]:
        """Per-task context: bound walk + ground-truth path queries."""
        ctxs = []
        for k in schedule:
            walk, step_rels = dataset.make_walk_rels(
                k, t_ctx, walk_seed(k, t_ctx, ana_seed))
            obs_k = dataset.tasks[k].obs
            in_rels = [entry_rel] + [entry_rel if r < 0 else int(r)
                                     for r in step_rels[:-1]]
            rel_of = dataset.tasks[k].rel_of
            qs = []
            for q in dataset.tasks[k].queries[:limit]:
                path = list(q.prefix) + [int(q.targets[0])]

                def pre_rels(nodes, _ro=rel_of, _e=entry_rel):
                    return [_e] + [int(_ro[(a, b)])
                                   for a, b in zip(nodes, nodes[1:])]

                def edge_rel(a, b, _ro=rel_of, _e=entry_rel):
                    return int(_ro.get((a, b), _e))

                qs.append({"path": path, "obs_env": obs_k,
                           "prefix_rels": pre_rels, "entry_rel": entry_rel,
                           "edge_rel": edge_rel})
            ctxs.append({"walk_obs": obs_k[walk], "in_rels": in_rels,
                         "queries": qs})
        return ctxs

    def _drift_arm(name: str, model, ctxs: list[dict],
                   max_hops: int) -> dict:
        guided_raw: list[list[float]] = [[] for _ in range(max_hops)]
        chained_raw: list[list[float]] = [[] for _ in range(max_hops)]
        with torch.no_grad():
            for ctx in ctxs:
                model.reset_memory()
                walk_obs = ctx["walk_obs"].to(device)
                for x, r in zip(walk_obs, ctx["in_rels"]):
                    model.forward(x, bind=True, rel_id=int(r))
                dr = compute_rollout_drift(model, ctx["queries"],
                                           max_hops=max_hops)
                for h in range(max_hops):
                    guided_raw[h] += dr["guided_raw"][h]
                    chained_raw[h] += dr["chained_raw"][h]

        def agg(raw):
            out = []
            for hop in raw:
                if not hop:
                    out.append((float("nan"), float("nan"), 0))
                    continue
                v = np.asarray(hop)
                sem = float(v.std() / np.sqrt(len(v))) if len(v) > 1 else 0.0
                out.append((float(v.mean()), sem, len(v)))
            return out

        return {"arm": name, "guided": agg(guided_raw),
                "chained": agg(chained_raw)}

    # ================================================== figures
    def roc_xy(rows: list[dict], score: str = "conf") -> tuple:
        pts = [(r[score], bool(r["covered"])) for r in rows
               if not (isinstance(r[score], float) and np.isnan(r[score]))]
        if not pts:
            return np.array([0.0, 1.0]), np.array([0.0, 1.0]), float("nan")
        pts.sort(key=lambda t: -t[0])
        ys = np.array([p[1] for p in pts], dtype=float)
        tp = np.cumsum(ys)
        fp = np.cumsum(1.0 - ys)
        tpr = np.concatenate([[0.0], tp / max(tp[-1], 1.0)])
        fpr = np.concatenate([[0.0], fp / max(fp[-1], 1.0)])
        auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") \
            else float(np.trapz(tpr, fpr))
        return fpr, tpr, auc

    def make_main_figure(rate_ref: dict | None, ortho_ref: dict | None,
                         gate_ref: dict | None, gate_tem_ref: dict | None,
                         drift_guided: dict | None,
                         drift_rows: list[dict], path: str) -> None:
        fig = plt.figure(figsize=(13.5, 10.5))
        gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.28,
                              left=0.07, right=0.97, top=0.93, bottom=0.06)

        # (a) top-g_t spatial firing rate maps -------------------------
        ax_a = fig.add_subplot(gs[0, 0])
        if rate_ref is not None:
            rm = rate_ref
            maps = rm["rate_maps"]
            sub = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, 0],
                                          wspace=0.08, hspace=0.22)
            for i, u in enumerate(rm["top_units"]):
                ax = fig.add_subplot(sub[i])
                m = maps[u].numpy()
                im = ax.imshow(np.ma.masked_invalid(m), cmap="viridis",
                               origin="lower")
                info = float(rm["spatial_info"][u])
                gd = float(rm["gridness"][u])
                ax.set_title(f"unit {u}  I={info:.2f}  g={gd:+.2f}",
                             fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
            fig.colorbar(im, ax=[fig.axes[-1]], fraction=0.046,
                         pad=0.02).set_label("mean $g_t$", fontsize=8)
            ax_a.text(0.5, -0.03,
                      f"(a) SW-ETEM $g_t$ spatial rate maps "
                      f"(10$\\times$10 grid, top {len(rm['top_units'])}"
                      " units by spatial info)",
                      transform=ax_a.transAxes, ha="center", va="top",
                      fontsize=10)
            ax_a.axis("off")
        else:
            ax_a.set_title("(a) rate maps — n/a", fontsize=10)

        # (b) engram slot orthogonality --------------------------------
        ax_b = fig.add_subplot(gs[0, 1])
        if ortho_ref is not None:
            C = ortho_ref["cos_matrix"].numpy()
            im = ax_b.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
            k = C.shape[0]
            ax_b.set_xticks(range(k), [f"E{i}" for i in range(k)],
                            fontsize=9)
            ax_b.set_yticks(range(k), [f"E{i}" for i in range(k)],
                            fontsize=9)
            for i in range(k - 1):
                ax_b.axhline(i + 0.5, color="k", lw=1.2)
                ax_b.axvline(i + 0.5, color="k", lw=1.2)
            for i in range(k):
                for j in range(k):
                    if not np.isnan(C[i, j]):
                        ax_b.text(j, i, f"{C[i, j]:.3f}", ha="center",
                                  va="center", fontsize=8,
                                  color="white" if abs(C[i, j]) > 0.6
                                  else "black")
            ax_b.set_title("(b) engram slot-key cosine by task "
                           "(WN18RR E0$\\to$E4)", fontsize=10, loc="left")
            fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.03)
            # inset: slot utilization histogram
            axx = ax_b.inset_axes([0.58, 0.05, 0.40, 0.34])
            util = np.asarray(ortho_ref["utilization"], dtype=float)
            axx.hist(util[util > 0], bins=20, color="#4c72b0", lw=0)
            axx.set_title("slot uses", fontsize=7)
            axx.tick_params(labelsize=6)
        else:
            ax_b.set_title("(b) orthogonality — n/a", fontsize=10)

        # (c) gate calibration ------------------------------------------
        ax_c = fig.add_subplot(gs[1, 0])
        if gate_ref is not None:
            cov = [r["alpha"] for r in gate_ref["rows"]
                   if r["covered"] and not np.isnan(r["alpha"])]
            unc = [r["alpha"] for r in gate_ref["rows"]
                   if not r["covered"] and not np.isnan(r["alpha"])]
            bins = np.linspace(0, 1, 21)
            ax_c.hist(unc, bins=bins, density=True, alpha=0.55,
                      color="#c44e52", label="uncovered")
            ax_c.hist(cov, bins=bins, density=True, alpha=0.55,
                      color="#55a868", label="covered")
            ax_c.set_xlabel(r"gate weight $\alpha_t$", fontsize=9)
            ax_c.set_ylabel("density", fontsize=9)
            ax_c.legend(fontsize=8)
            # inset ROC: sw_etem vs sw_tem
            axr = ax_c.inset_axes([0.57, 0.06, 0.42, 0.42])
            for ref, col, lab in (
                    (gate_ref, "#4c72b0", "sw_etem"),
                    (gate_tem_ref, "#c44e52", "sw_tem (Hebbian)")):
                if ref is None:
                    continue
                fpr, tpr, auc = roc_xy(ref["rows"])
                axr.plot(fpr, tpr, color=col, lw=1.4,
                         label=f"{lab} AUC={auc:.2f}")
            axr.plot([0, 1], [0, 1], "k--", lw=0.7)
            axr.set_xlim(0, 1)
            axr.set_ylim(0, 1)
            axr.legend(fontsize=6, loc="lower right")
            axr.set_title("ROC: covered vs not", fontsize=7)
            axr.tick_params(labelsize=6)
            ax_c.set_title("(c) confidence-gate calibration "
                           "(WN18RR guided ZS)", fontsize=10, loc="left")
        else:
            ax_c.set_title("(c) gate calibration — n/a", fontsize=10)

        # (d) multi-hop rollout drift -----------------------------------
        ax_d = fig.add_subplot(gs[1, 1])
        if drift_guided is not None:
            def xy(hops):
                xs = [i + 1 for i, h in enumerate(hops)
                      if not np.isnan(h[0])]
                ys = [h[0] for h in hops if not np.isnan(h[0])]
                se = [h[1] for h in hops if not np.isnan(h[0])]
                return xs, ys, se

            xs, ys, se = xy(drift_guided["guided"])
            ax_d.errorbar(xs, ys, yerr=se, marker="o", color="#55a868",
                          lw=1.6, capsize=2, label="guided prefix")
            for row, col in zip(drift_rows,
                                ("#4c72b0", "#dd8452", "#8172b3")):
                lab = (f"chained, attractor="
                       f"{row.get('attractor_steps', '?')}")
                xs, ys, se = xy(row["chained"])
                ax_d.errorbar(xs, ys, yerr=se, marker="s", color=col,
                              lw=1.6, capsize=2, label=lab)
            ax_d.set_xticks(range(1, len(drift_guided["guided"]) + 1))
            ax_d.set_xlabel("hop depth h", fontsize=9)
            ax_d.set_ylabel(r"cos(readout, true entity$_h$)", fontsize=9)
            ax_d.legend(fontsize=8)
            ax_d.set_title("(d) multi-hop rollout drift (WN18RR, "
                           "Stage-14 arms)", fontsize=10, loc="left")
        else:
            ax_d.set_title("(d) rollout drift — n/a", fontsize=10)

        fig.suptitle("SW-ETEM — mechanistic interpretability suite "
                     "(Stage 15)", fontsize=13, y=0.985)
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print(f"  saved {path}")

    def make_appendix_figure(ortho_ref: dict | None, retention: dict,
                             path: str) -> None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

        # left: continual retention curves E0..E4 (Stage-10 R matrices)
        styles = {"sw_etem": ("#4c72b0", "-"),
                  "sw_tem": ("#c44e52", "--"),
                  "vanilla_tem": ("#55a868", ":")}
        for arm, (col, ls) in styles.items():
            if arm not in retention:
                continue
            acc = retention[arm]["acc"]
            e0 = retention[arm]["e0"]
            xs = list(range(1, len(acc) + 1))
            ax1.plot(xs, acc, ls, color=col, marker="o", lw=1.7,
                     label=f"{arm}: mean retention")
            ax1.plot(xs, e0, ls, color=col, marker=".", lw=1.0,
                     alpha=0.6, label=f"{arm}: E0 retention")
        ax1.set_xticks(range(1, 6), [f"E{k}" for k in range(5)])
        ax1.set_xlabel("continual stage (after training task k)")
        ax1.set_ylabel("Top-1 retention")
        ax1.set_title("Engram holds; Hebbian interferes "
                      "(WN18RR E0$\\to$E4)", fontsize=10, loc="left")
        if retention:
            ax1.legend(fontsize=7, ncol=2)

        # right: slot-overlap structure (block diagonal = separated)
        if ortho_ref is not None:
            O = ortho_ref["overlap"].numpy()
            im = ax2.imshow(O, cmap="Blues", vmin=0, vmax=1)
            k = O.shape[0]
            off = O[~np.eye(k, dtype=bool)]
            off = off[~np.isnan(off)]
            mean_off = float(off.mean()) if len(off) else float("nan")
            ax2.set_xticks(range(k), [f"E{i}" for i in range(k)])
            ax2.set_yticks(range(k), [f"E{i}" for i in range(k)])
            for i in range(k - 1):
                ax2.axhline(i + 0.5, color="k", lw=1.0)
                ax2.axvline(i + 0.5, color="k", lw=1.0)
            for i in range(k):
                for j in range(k):
                    if not np.isnan(O[i, j]):
                        ax2.text(j, i, f"{O[i, j]:.2f}", ha="center",
                                 va="center", fontsize=8)
            fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
            ax2.set_title("Engram slot Jaccard overlap by task "
                          f"(off-diag mean {mean_off:.2f})",
                          fontsize=10, loc="left")
        fig.suptitle("Stage 15 appendix — engram slot-separated retention "
                     "vs Hebbian interference", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print(f"  saved {path}")

    # ================================================== retention curves
    def stage10_retention() -> dict:
        """ACC_k and E0-retention per stage from Stage-10 R matrices
        (5 seeds), the Hebbian-vs-engram forgetting comparison."""
        out: dict = {}
        root = Path(exp["sources"]["wn18rr_tem"]["dir"])
        for arm in ("sw_etem", "sw_tem", "vanilla_tem"):
            accs, e0s = [], []
            for seed in (42, 43, 44, 45, 46):
                curves_acc, curves_e0 = [], []
                for k in range(1, 6):
                    p = root / f"{arm}_seed{seed}" / f"ckpt_stage{k}.pt"
                    if not p.exists():
                        break
                    ck = torch.load(p, map_location="cpu",
                                    weights_only=False)
                    R = np.asarray(ck["R"], dtype=float)
                    curves_acc.append(float(np.mean(R[k - 1, :k])))
                    curves_e0.append(float(R[k - 1, 0]))
                if len(curves_acc) == 5:
                    accs.append(curves_acc)
                    e0s.append(curves_e0)
            if accs:
                out[arm] = {"acc": np.mean(accs, axis=0).tolist(),
                            "e0": np.mean(e0s, axis=0).tolist(),
                            "n_seeds": len(accs)}
        return out

    # ================================================== tables + emit
    def emit(rate_rows, ortho_rows, gate_rows, drift_rows) -> None:
        t1g = [r for r in rate_rows if r["bench"].startswith("grid10x10")]
        t1c = [r for r in rate_rows if r["bench"].startswith("multi-room")]
        cols1 = ["Model", "Mean Spatial Info", "Active g_t Frac",
                 "Gridness Top-10 Mean"]
        print_table("TABLE 1a — Spatial rate maps: grid10x10 "
                    "(Stage-8 protocol, novel env E6)", cols1,
                    [[r["arm"], r["mean_spatial_info"], r["active_frac"],
                      r["gridness_top10"]] for r in t1g])
        print_table("TABLE 1b — Spatial rate maps: multi-room 4-grid "
                    "(Stage-11 protocol, env E6)", cols1,
                    [[r["arm"], r["mean_spatial_info"], r["active_frac"],
                      r["gridness_top10"]] for r in t1c])

        print_table("TABLE 2 — Engram slot orthogonality (WN18RR "
                    "E0→E4, Stage-13 per-stage memory snapshots)",
                    ["Model", "Within-Task Slot Cos",
                     "Cross-Task Slot Cos", "Off-Diag Slot Overlap"],
                    [[r["arm"], r["within_task_cos"], r["cross_task_cos"],
                      r["offdiag_overlap"]] for r in ortho_rows])

        cols3 = ["Model", "Gate AUROC (cov vs miss)", "Mean α|cov",
                 "Mean α|miss", "α-Accuracy Corr"]
        for bench, tag in (("grid10x10", "grid"), ("wn18rr", "wn18rr")):
            sel = [r for r in gate_rows if r["bench"] == bench]
            print_table(f"TABLE 3{'ab'[tag == 'wn18rr']} — Confidence-gate "
                        f"calibration: {bench}", cols3,
                        [[r["arm"], r["auroc_cov"], r["mean_alpha_cov"],
                          r["mean_alpha_uncov"],
                          r["alpha_acc_corr"]] for r in sel])

        guided = next((r for r in drift_rows
                       if r["arm"] == "sw_etem_base"), drift_rows[0])
        t4 = [["guided (prefix replay)"] + [h[0] for h in guided["guided"]]]
        for r in drift_rows:
            if r["arm"] in ("sw_etem_base", "chained_attractor0"):
                lab = "chained, attractor=0"
            elif "attractor2" in r["arm"]:
                lab = "chained, attractor=2"
            elif "attractor3" in r["arm"]:
                lab = "chained, attractor=3"
            else:
                lab = f"chained ({r['arm']})"
            t4.append([lab] + [h[0] for h in r["chained"]])
        print_table("TABLE 4 — Multi-hop rollout drift: cosine to ground "
                    "truth per hop (WN18RR, t_ctx=200; Hop-4+ = hop 4)",
                    ["Rollout Mode", "Hop-1 Cos", "Hop-2 Cos", "Hop-3 Cos",
                     "Hop-4+ Cos"], t4)

        # ---- W&B ----
        try:
            tracker.log_table("table/rate_maps",
                              ["Bench", *cols1],
                              [[r["bench"], r["arm"],
                                r["mean_spatial_info"], r["active_frac"],
                                r["gridness_top10"]]
                               for r in rate_rows])
            tracker.log_table("table/engram_orthogonality",
                              ["Model", "Within-Task Slot Cos",
                               "Cross-Task Slot Cos",
                               "Off-Diag Slot Overlap"],
                              [[r["arm"], r["within_task_cos"],
                                r["cross_task_cos"], r["offdiag_overlap"]]
                               for r in ortho_rows])
            tracker.log_table("table/gate_calibration",
                              ["Bench", *cols3],
                              [[r["bench"], r["arm"], r["auroc_cov"],
                                r["mean_alpha_cov"], r["mean_alpha_uncov"],
                                r["alpha_acc_corr"]]
                               for r in gate_rows])
            tracker.log_table("table/rollout_drift",
                              ["Rollout Mode", "Hop-1 Cos", "Hop-2 Cos",
                               "Hop-3 Cos", "Hop-4+ Cos"], t4)
        except Exception as e:            # pragma: no cover
            print(f"  (W&B table logging skipped: {e})")

        flat: dict[str, float] = {}
        for r in rate_rows:
            b = r["bench"].split(" ")[0]
            for k in ("mean_spatial_info", "active_frac", "gridness_top10"):
                if r[k] is not None and not np.isnan(r[k]):
                    flat[f"rate_maps/{b}/{r['arm']}/{k}"] = float(r[k])
        for r in ortho_rows:
            for k in ("within_task_cos", "cross_task_cos",
                      "offdiag_overlap"):
                if not np.isnan(r[k]):
                    flat[f"ortho/{r['arm']}/{k}"] = float(r[k])
        for r in gate_rows:
            for k in ("auroc_cov", "mean_alpha_cov", "mean_alpha_uncov",
                      "alpha_acc_corr", "ece"):
                if not np.isnan(r[k]):
                    flat[f"gate/{r['bench']}/{r['arm']}/{k}"] = float(r[k])
        for r in drift_rows:
            for i, h in enumerate(r["chained"]):
                if not np.isnan(h[0]):
                    flat[f"drift/{r['arm']}/chained_hop{i + 1}"] = h[0]
            for i, h in enumerate(r["guided"]):
                if not np.isnan(h[0]):
                    flat[f"drift/{r['arm']}/guided_hop{i + 1}"] = h[0]
        try:
            tracker.log(flat)
        except Exception as e:            # pragma: no cover
            print(f"  (W&B metric logging skipped: {e})")

    # ======================================================== main flow
    if demo:
        dd = demo_everything()
        tiny, tiny_model, mock = dd["tiny"], dd["tiny_model"], dd["mock"]
        mock_tasks = mock.tasks
        schedule = list(range(mock.metadata["n_tasks"]))

        # 1: rate maps on a synthetic open grid
        g = 10
        adj = torch.zeros(g * g, g * g)
        for r in range(g):
            for c in range(g):
                u = r * g + c
                for rr, cc in ((r, c + 1), (r + 1, c)):
                    if rr < g and cc < g:
                        v = rr * g + cc
                        adj[u, v] = adj[v, u] = 1.0
        gen = torch.Generator().manual_seed(7)
        demo_env = {"obs": torch.randn(g * g, 32, generator=gen),
                    "positions": torch.tensor([[r, c] for r in range(g)
                                               for c in range(g)]),
                    "adjacency": adj}
        rate_rows, rate_refs = [], {}
        for arm, kind in (("sw_etem", "small_world"), ("engram_tem", "dense"),
                          ("random_sparse_etem", "random")):
            m = tiny_model(kind)
            rm = compute_spatial_rate_maps(m, demo_env, n_walks=6,
                                           walk_len=50, seed=ana_seed)
            rate_rows.append({"bench": "grid10x10 (demo)", "arm": arm,
                              "provenance": "demo random-init",
                              "mean_spatial_info": rm["mean_spatial_info"],
                              "active_frac": rm["active_frac"],
                              "gridness_top10": rm["gridness_top10"],
                              "spatial_frac": rm["spatial_frac"],
                              "visited_cells": rm["visited_cells"]})
            if arm == "sw_etem":
                rate_refs["rate_maps"] = rm
            print(f"  [demo] rate maps {arm:20s} "
                  f"info={rm['mean_spatial_info']:.4f} "
                  f"active={rm['active_frac']:.3f}")

        # 2: orthogonality — snapshot path + replay path + N/A row
        snaps_model = tiny_model("small_world")
        snaps = []
        for k in schedule:
            for seq in mock_tasks[k].train_trajectories:
                x = mock_tasks[k].obs[seq].to(device)
                snaps_model.reset_state()
                for t in range(len(x) - 1):
                    snaps_model.forward(x[t], bind=True)
            snaps.append(snapshot_memory(snaps_model))
        replay_model = tiny_model("dense")
        ortho_rows, ortho_refs = run_orthogonality(
            mock_tasks=mock_tasks, schedule=schedule,
            demo_models=[("sw_etem", snaps_model, snaps),
                         ("engram_tem", replay_model, None)])
        ortho_rows.append(_ortho_row("vanilla_tem (Hebbian)", None,
                                     "demo (no slot memory)"))

        # 3: gate calibration (mock WN18RR queries)
        gate_rows, gate_refs = [], {}
        gq = wn_gate_queries(mock, {"zeroshot": {"headline_context": 30},
                                    "continual": {"schedule": schedule}},
                             limit=15)
        for arm, mem in (("sw_etem", "engram"), ("sw_tem", "hebbian")):
            m = tiny_model("small_world", mem=mem)
            cal = compute_gate_calibration(m, gq)
            gate_rows.append(_gate_row("wn18rr", arm, cal,
                                       "demo random-init"))
            gate_refs[arm] = cal
            print(f"  [demo] gate {arm:20s} AUROC={fmt(cal['auroc_cov'])} "
                  f"a|cov={fmt(cal['mean_alpha_cov'])} "
                  f"a|unc={fmt(cal['mean_alpha_uncov'])} "
                  f"n={cal['n']}")

        # 4: rollout drift (attractor 0 vs 2, relation-aware)
        drift_rows, drift_refs = run_drift(
            mock_ds=mock,
            demo_models=[("chained_attractor0",
                          tiny_model("small_world", attractor=0, n_rel=23)),
                         ("chained_attractor2",
                          tiny_model("small_world", attractor=2, n_rel=23))])
        for r in drift_rows:
            r.setdefault("attractor_steps",
                         2 if "attractor2" in r["arm"] else 0)
        drift_refs["drift_guided"] = drift_rows[0]

        # retention curves: skip in demo (needs 5-seed Stage-10 ckpts)
        retention: dict = {}
    else:
        # ---------------- full run on real checkpoints ----------------
        # shared datasets (built once, reused across analyses)
        _, grid_bcfg = section_cfg(exp["sources"]["grid10x10"])
        grid_ds_env, grid_ds = grid_env(grid_bcfg, "grid10x10", env_idx=6)
        del grid_ds_env                      # rate maps rebuild it per arm
        _, wn_bcfg = section_cfg(exp["sources"]["wn18rr_tem"])
        wd = wn_bcfg["data"]
        print(f"\n[wn18RR] building dataset ({wd['entities_per_task']} "
              f"entities x {wd['n_tasks']} tasks, mock="
              f"{wd['use_mock_graph']}) ...")
        wn_dataset = WN18RRContinual(
            n_tasks=wd["n_tasks"], entities_per_task=wd["entities_per_task"],
            obs_dim=wd["obs_dim"], holdout_frac=wd["holdout_frac"],
            p_jump=wd["p_jump"], seed=wd["seed"],
            traj_length=wd["traj_length"],
            n_train_trajectories=wd["n_train_trajectories"],
            n_val_trajectories=wd["n_val_trajectories"],
            use_mock_graph=wd["use_mock_graph"],
            hf_dataset_id=wd["hf_dataset_id"],
            hf_fallback_ids=wd["hf_fallback_ids"],
            cache_path=wd["cache_path"],
            max_prefix_len=wd["max_prefix_len"],
        ).generate()
        print(f"  {wn_dataset.metadata['source']} — "
              f"{wn_dataset.metadata['n_entities_total']} entities, "
              f"{wn_dataset.metadata['queries_total']} guided queries")

        rate_rows, rate_refs = run_rate_maps()
        ortho_rows, ortho_refs = run_orthogonality(
            mock_tasks=wn_dataset.tasks)    # real dataset, 5 tasks
        gate_rows, gate_refs = run_gate(grid_ds, grid_bcfg,
                                        wn_dataset, wn_bcfg)
        drift_rows, drift_refs = run_drift(mock_ds=wn_dataset)
        retention = stage10_retention()
        for arm, r in retention.items():
            print(f"  retention[{arm}]: acc="
                  + " ".join(f"{v:.3f}" for v in r["acc"])
                  + f"  ({r['n_seeds']} seeds)")

    # ------------------------------------------------------ figures
    print("\n--- figures ---")
    make_main_figure(
        rate_ref=rate_refs.get("rate_maps"),
        ortho_ref=ortho_refs.get("ortho"),
        gate_ref=gate_refs.get("gate_wn") or gate_refs.get("sw_etem"),
        gate_tem_ref=(gate_refs.get("gate_sw_tem")
                      or gate_refs.get("sw_tem")),
        drift_guided=drift_refs.get("drift_guided"),
        drift_rows=[r for r in drift_rows
                    if not r["arm"].startswith("chained_attractor0")]
        or drift_rows,
        path=exp["plots"]["main"])
    make_appendix_figure(ortho_ref=ortho_refs.get("ortho"),
                         retention=retention,
                         path=exp["plots"]["appendix"])

    # ------------------------------------------------------ tables
    emit(rate_rows, ortho_rows, gate_rows, drift_rows)

    # ------------------------------------------------------ summary
    summary = {
        "demo": bool(demo),
        "seed": ana_seed,
        "rate_maps": rate_rows,
        "engram_orthogonality": ortho_rows,
        "gate_calibration": gate_rows,
        "rollout_drift": [{k: v for k, v in r.items()}
                          for r in drift_rows],
        "retention_stage10": retention,
        "plots": exp["plots"],
    }
    out = results_root / "summary.json"
    out.write_text(json.dumps(to_jsonable(summary), indent=1))
    print(f"\n  summary -> {out}")

    for p in (exp["plots"]["main"], exp["plots"]["appendix"]):
        try:
            tracker.log_artifact(p)
        except Exception as e:            # pragma: no cover
            print(f"  (artifact {p} not logged: {e})")
    tracker.finish()

    elapsed = time.time() - t_start
    print(f"\nElapsed: {elapsed:.1f}s ({'DEMO' if demo else 'FULL'} run)")
    print("\n✓ Experiment complete.")


if __name__ == "__main__":
    main(CONFIG_PATH)
