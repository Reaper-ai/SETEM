# experiments/step7b_gated_readout.py
"""Step 7.5: confidence-gated memory readout vs the fixed λ readout.

Stage 7 found that the bound memory already holds the right answer when the
context walk covered the queried edge (pure-memory readout: Top-1|covered =
0.509 on engram_tem) while the *trained* formula

    x̂ = W_out·g + λ·mem,  λ = 0.25

scored ≈ 0 on the same queries — the learned linear projection drowns a
strong recall. Stage 7.5 replaces the fixed blend with a confidence gate

    α_t = σ(γ · (c_t − τ)),    x̂ = (1 − α_t)·W_out·g_t + α_t·mem_t

where c ∈ [0, 1] is the memory's retrieval confidence (peak Hopfield
attention for the Engram, normalized query-key match strength for the
Hebbian) and γ (sharpness), τ (threshold) are learnable scalars.

Mechanism probes (Stage 7.5) showed the raw blend is also SCALE-ASYNMMETRIC:
‖W_out·g‖ ≈ 2.0–2.4 vs ‖mem‖ ≈ 0.4–0.5 (2–5×), so any blend weight below 1
leaves the prediction projection-dominated — the actual dilution behind
Stage 7's λ = 0.25 collapse. The benchmark therefore runs a 2 × 2 factorial
over readout mode × scale matching:

    fixed            x̂ = W_out·g + λ·mem                    (Stage 4–7)
    gated            x̂ = (1−α)·W_out·g + α·mem              (the spec)
    fixed_matched    x̂ = W_out·g + λ·(‖p‖/‖m‖)·mem
    gated_matched    x̂ = (1−α)·W_out·g + α·(‖p‖/‖m‖)·mem

`fixed` vs `gated` is the Stage-7.5 headline comparison; the *_matched arms
isolate the scale effect (a positive scalar leaves cosine Top-1 endpoints
unchanged, so α = 0 → pure projection and α = 1 → pure memory).

The benchmark is the exact Stage-7 protocol, restricted to the 4 TEM
variants (a GRU/Transformer has no memory readout to gate) × 4 arms ×
3 seeds:

    sequential E0 -> E1 -> E2 (no replay), R[k][j] probes -> ACC / BWT,
    then zero-shot held-out-edge queries on novel env E3 after a context
    walk t_ctx in {10, 20, 40}, under both walk conditions.

Every arm is trained separately with identical data, walks, seeds,
schedule and budget — only the readout differs.

Reported per arm:
    ZS Top-1 | covered        (revealed, t_ctx = 40)
    ZS Top-1                  (revealed, t_ctx = 40)
    Continual ACC / BWT
    mean gate α on covered vs missed queries
    the ACHIEVABLE GATE CURVE: Top-1|covered of the blend swept over
        α ∈ {0, .25, .5, .75, 1} at eval — what a perfect gate could get —
        with the learned gate's operating point marked
    gate / confidence / scale-ratio distributions (plot)
"""

from __future__ import annotations

from pathlib import Path

CONFIG_PATH = "configs/exp7b_gated_readout.yaml"

# blend weights swept at eval to draw the achievable-gate curve
SWEEP = [0.0, 0.25, 0.5, 0.75, 1.0]


def main(config_path: str = CONFIG_PATH, demo: bool = False) -> None:
    import sys
    sys.path.insert(0, ".")

    import numpy as np
    import torch
    import torch.nn.functional as F

    from src.data.tiny_grid_world import TinyGridWorld
    from src.models.tem_core import TEMCore
    from src.topology.small_world import SmallWorldTopology, erdos_renyi_mask
    from src.utils.tracking import WandbTracker, load_config

    exp = load_config(config_path)
    wandb_config = load_config("configs/wandb.yaml")

    from src.utils.device import get_device, place
    device = get_device()

    if demo:  # <60 s smoke run: tiny budget, no W&B
        exp["seeds"] = [42]
        exp["variants"] = exp["variants"][:2]
        exp["training"]["n_epochs"] = 4
        exp["training"]["n_sequences"] = 6
        exp["zeroshot"]["context_lengths"] = [40]
        exp["conditions"] = ["revealed"]
        wandb_config = {**wandb_config, "mode": "disabled"}

    print("=" * 78)
    print(f"Experiment: {exp.get('experiment_name', 'unknown')}")
    print("=" * 78)

    tracker = WandbTracker(wandb_config, exp)

    # ------------------------------------------------------------------ data
    n_x, n_g = exp["n_x"], exp["n_g"]
    data_cfg, tr_cfg = exp["data"], exp["training"]
    tem_cfg = exp["tem"]
    zs_cfg, cl_cfg = exp["zeroshot"], exp["continual"]
    seeds = exp["seeds"]
    conditions = exp["conditions"]
    arms = exp["readout_arms"]
    arm_names = [a["name"] for a in arms]
    schedule = cl_cfg["schedule"]
    zs_env = zs_cfg["test_env"]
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

    obs = dataset.observations                     # (n_envs, 25, n_x)
    adj_full = dataset.adjacency
    adj_train = dataset.adjacency_train
    heldout = dataset.heldout_edges                # (8, 2)
    perms = dataset.env_permutations               # per-env label reshuffle

    queries: list[tuple[int, int]] = []
    for u, v in heldout.tolist():
        queries += [(u, v), (v, u)]
    neighbors = [
        set(torch.where(adj_full[s] > 0)[0].tolist()) for s in range(n_states)
    ]

    train_by_env = {
        e: [obs[e][t].to(device) for t in dataset.train_trajectories]
        for e in range(data_cfg["n_envs"])
    }

    chance = 1.0 / n_states
    print(f"\nData: {n_states} states, {len(heldout)} held-out edges "
          f"({len(queries)} directed queries), {len(schedule)} continual "
          f"stages + ZS env E{zs_env}")
    print(f"Readout arms = {arm_names}   conditions = {conditions}   "
          f"seeds = {seeds}")
    print(f"Chance Top-1 = {chance:.3f}")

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
        # no stage/model/arm component: every arm sees the SAME walk
        return 10000 * env + 100 * t_ctx + seed

    def score(x: torch.Tensor, u: int, v: int, obs_env: torch.Tensor):
        """Top-1 = nearest of the 25 room observations (cosine)."""
        sims = F.cosine_similarity(x[None], obs_env, dim=-1)
        s = int(sims.argmax())
        cos = F.cosine_similarity(x[None], obs_env[v:v + 1]).item()
        return s, int(s == v), int(s in neighbors[u]), cos

    def env_map_explains(u: int, s_pred: int, env: int, k: int) -> bool:
        inv_env = torch.argsort(perms[env])
        inv_k = torch.argsort(perms[k])
        r_u = int(inv_k[perms[env][u]])
        for sp in torch.where(adj_train[r_u] > 0)[0].tolist():
            if int(inv_env[perms[k][sp]]) == s_pred:
                return True
        return False

    # ------------------------------------------------------------ model utils
    def snapshot_memory(model) -> dict | None:
        if not hasattr(model, "memory"):
            return None
        mem = model.memory
        if hasattr(mem, "M"):
            return {"kind": "hebbian", "M": mem.M.clone(), "step": mem.step}
        return {"kind": "engram", "E": mem.E.clone(),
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

    def build_model(variant: dict, mask, seed: int, arm: dict) -> TEMCore:
        torch.manual_seed(seed)
        return place(TEMCore(
            n_g=n_g, n_x=n_x, memory_type=variant["memory"],
            topology_mask=mask, gamma=tem_cfg["gamma"],
            engram_slots=tem_cfg["engram_slots"],
            engram_k_wta=tem_cfg["engram_k_wta"],
            engram_beta=tem_cfg["engram_beta"],
            bind_mode=tem_cfg["bind_mode"],
            memory_hint_weight=tem_cfg["memory_hint_weight"],
            normalize_pred=tem_cfg["normalize_pred"],
            readout_mode=arm["readout_mode"],
            scale_match=arm.get("scale_match", False),
            seed=seed,
        ), device)

    def train_stage(model, env: int, opt) -> float:
        seqs = train_by_env[env]
        last_loss = 0.0
        for _ in range(tr_cfg["n_epochs"]):
            model.train()
            epoch_loss = 0.0
            for seq in seqs:
                opt.zero_grad()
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
    def run_queries(model, env: int, walk: list[int]) -> list[dict]:
        """Query every held-out edge after the context walk.

        Primary readout = the arm's own trained formula. The pure-memory
        channel and the pure projection are logged as diagnostics — the
        Stage-7 finding was that these two disagree sharply.

        Each query also scores the blend swept over α ∈ SWEEP, both with
        the raw memory term (spec) and the scale-matched one: that curve is
        the ACHIEVABLE GATE CURVE (what a perfect gate could achieve) and
        the learned gate's operating point is compared against it.
        """
        obs_env = obs[env].to(device)
        walk_obs = obs_env[walk]
        walk_edges = set(zip(walk[:-1], walk[1:]))
        rows = []

        with torch.no_grad():
            model.reset_memory()
            for x in walk_obs:
                model.forward(x, bind=True)

            for u, v in queries:
                # reset the recurrent state (memory kept), read the bound
                # memory with cue g(x_u) through the trained readout
                model.reset_state()
                out = model.forward(obs_env[u], bind=False)
                g_t = out.g_t
                x_read = out.x_pred                                   # primary
                x_pure = model.retrieve_from_memory(g_t)              # memory only
                p = model.W_out @ g_t                                 # W_out·g only

                # raw channels for the achievable-gate sweep
                m_raw = x_pure
                m_norm = float(m_raw.norm())
                p_norm = float(p.norm())
                ratio = p_norm / max(m_norm, 1e-8)
                tops_spec, tops_matched = [], []
                if m_norm > 1e-8:
                    for a in SWEEP:
                        x_s = (1.0 - a) * p + a * m_raw
                        x_m = (1.0 - a) * p + a * (m_raw * ratio)
                        tops_spec.append(int(score(x_s, u, v, obs_env)[1]))
                        tops_matched.append(int(score(x_m, u, v, obs_env)[1]))
                else:
                    tops_spec = tops_matched = [0] * len(SWEEP)

                meta = out.metadata
                a = meta.get("gate_alpha")
                alpha = float(a.item()) if a is not None else float("nan")
                conf = float(meta["confidence"].item())

                s, hit, nbr, cos = score(x_read, u, v, obs_env)
                s_p, hit_p, _, cos_p = score(x_pure, u, v, obs_env)
                s_j, hit_j, _, cos_j = score(p, u, v, obs_env)
                rows.append({
                    "hit": hit, "hit_pure": hit_p, "hit_proj": hit_j,
                    "cos": cos, "cos_pure": cos_p, "cos_proj": cos_j,
                    "nbr": nbr, "covered": (u, v) in walk_edges,
                    "u": u, "v": v, "pred": s, "pred_pure": s_p,
                    "alpha": alpha, "conf": conf, "ratio": ratio,
                    "tops_spec": tops_spec, "tops_matched": tops_matched,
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

        hit_maps = {k: sum(1 for r in hits if k in r["maps"]) for k in schedule}
        expl_maps = {k: sum(1 for r in rows if k in r["maps"]) for k in schedule}

        return {
            "top1": mean("hit", rows),
            "top1_pure": mean("hit_pure", rows),
            "top1_proj": mean("hit_proj", rows),
            "cos": mean("cos", rows),
            "cos_pure": mean("cos_pure", rows),
            "cos_proj": mean("cos_proj", rows),
            "nbr": mean("nbr", rows),
            "coverage": len(cov) / len(rows),
            "top1_cov": mean("hit", cov),
            "top1_uncov": mean("hit", unc),
            "n_hits": len(hits),
            "hit_maps": hit_maps,
            "expl_maps": expl_maps,
            # gate behaviour: does the gate open more on covered queries?
            "alpha": mean("alpha", rows),
            "alpha_cov": mean("alpha", cov),
            "alpha_uncov": mean("alpha", unc),
            "conf": mean("conf", rows),
            "conf_cov": mean("conf", cov),
            "conf_uncov": mean("conf", unc),
            "ratio": mean("ratio", rows),
            # per-query samples for the distribution plots
            "samples": {
                "alpha": [r["alpha"] for r in rows],
                "conf": [r["conf"] for r in rows],
                "ratio": [r["ratio"] for r in rows],
                "hit": [r["hit"] for r in rows],
                "covered": [r["covered"] for r in rows],
            },
            "rows": rows,          # raw rows (for the achievable-gate curve)
        }

    def evaluate_seed(model, env: int, t_ctx: int, condition: str,
                      seed: int) -> dict:
        adj = adj_train if condition == "strict" else adj_full
        walk = make_walk(adj, t_ctx, walk_seed(env, t_ctx, seed))
        return summarise(run_queries(model, env, walk))

    # ------------------------------------------------------------ run all
    variants = exp["variants"]
    tasks = [(v, a) for v in variants for a in arms]
    results: dict[str, dict] = {}

    def agg(vals):
        vals = [v for v in vals if not np.isnan(v)]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (
            float("nan"), float("nan"))

    hc = "revealed" if "revealed" in conditions else conditions[-1]

    for variant, arm in tasks:
        name = f"{variant['name']}/{arm['name']}"
        if variant["topology"] in ("dense",):
            mask, minfo = build_mask("dense", seeds[0])
        else:
            mask, minfo = build_mask(variant["topology"], seeds[0])

        seed_runs = []
        for seed in seeds:
            model = build_model(variant, mask, seed, arm)
            opt = torch.optim.Adam(model.parameters(), lr=tr_cfg["lr"])

            # --- sequential continual training with R probes after each stage
            # Probes reset/bind memory, so snapshot and restore the bound
            # memory: measurement must not perturb training.
            R = {c: np.zeros((len(schedule), len(schedule)))
                 for c in conditions}
            stage_losses = []
            for k, env in enumerate(schedule):
                stage_losses.append(train_stage(model, env, opt))
                model.eval()
                mem_before = snapshot_memory(model)
                for j, env_j in enumerate(schedule):
                    for c in conditions:
                        m = evaluate_seed(model, env_j,
                                          cl_cfg["eval_context_length"],
                                          c, seed)
                        R[c][k, j] = m["top1"]
                restore_memory(model, mem_before)

            # --- zero-shot evaluation on the novel env E3
            zs = {c: {} for c in conditions}
            for t_ctx in ctx_lengths:
                for c in conditions:
                    zs[c][t_ctx] = evaluate_seed(model, zs_env, t_ctx, c, seed)

            params = sum(p.numel() for p in model.parameters())
            run = {"params": params, "mask_info": minfo,
                   "R": R, "zs": zs, "stage_losses": stage_losses,
                   "acc": {}, "bwt": {},
                   "gate_gamma": float(model.gate_gamma.item()),
                   "gate_tau": float(model.gate_tau.item())}
            K = len(schedule)
            for c in conditions:
                run["acc"][c] = float(np.mean(R[c][-1, :]))
                run["bwt"][c] = float(np.mean(
                    [R[c][-1, j] - R[c][j, j] for j in range(K - 1)]))
            # covered queries at the headline context → achievable-gate curve
            run["sweep_rows"] = [r for r in zs[hc][headline_ctx]["rows"]
                                 if r["covered"]]
            seed_runs.append(run)

            z_head = zs[hc][headline_ctx]
            a_txt = (f"α={z_head['alpha']:.3f}"
                     if not np.isnan(z_head["alpha"]) else "α=-")
            print(f"  {name:26s} seed={seed} "
                  f"loss={stage_losses[-1]:.3f} "
                  f"ZS(t={headline_ctx}) top1={z_head['top1']:.3f} "
                  f"cov={z_head['coverage']:.2f} "
                  f"top1|cov={z_head['top1_cov']:.3f} "
                  f"{a_txt} "
                  f"ACC={run['acc'][hc]:.3f}")

        # ---------------------------------------------------- aggregate
        results[name] = {
            "arm": arm,
            "params": seed_runs[0]["params"],
            "mask_info": minfo, "zs": {}, "acc": {}, "bwt": {},
            "R": {c: np.mean([r["R"][c] for r in seed_runs], axis=0)
                  for c in conditions},
            "gate_gamma": agg([r["gate_gamma"] for r in seed_runs]),
            "gate_tau": agg([r["gate_tau"] for r in seed_runs]),
        }
        for c in conditions:
            results[name]["acc"][c] = agg([r["acc"][c] for r in seed_runs])
            results[name]["bwt"][c] = agg([r["bwt"][c] for r in seed_runs])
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

        # samples + achievable-gate curve at the headline context (revealed)
        samp = {"alpha": [], "conf": [], "ratio": [], "hit": [], "covered": []}
        for r in seed_runs:
            s = r["zs"][hc][headline_ctx]["samples"]
            for k in samp:
                samp[k] += s[k]
        results[name]["samples"] = samp

        pooled = {"spec": [[] for _ in SWEEP], "matched": [[] for _ in SWEEP]}
        for r in seed_runs:
            for row in r["sweep_rows"]:
                for i in range(len(SWEEP)):
                    pooled["spec"][i].append(row["tops_spec"][i])
                    pooled["matched"][i].append(row["tops_matched"][i])
        results[name]["sweep_cov"] = {
            k: [float(np.mean(v)) if v else float("nan") for v in vv]
            for k, vv in pooled.items()}
        results[name]["n_sweep"] = len(pooled["spec"][0])

        # hit provenance at the headline context
        zs_head = [r["zs"][hc][headline_ctx] for r in seed_runs]
        results[name]["hit_maps"] = {
            k: sum(z["hit_maps"][k] for z in zs_head) for k in schedule}
        results[name]["expl_maps"] = {
            k: sum(z["expl_maps"][k] for z in zs_head) for k in schedule}
        results[name]["n_hits"] = sum(z["n_hits"] for z in zs_head)

        tracker.log({
            f"model/{name}/params": results[name]["params"],
            f"model/{name}/acc": results[name]["acc"][hc][0],
            f"model/{name}/bwt": results[name]["bwt"][hc][0],
            f"model/{name}/zs_top1":
                results[name]["zs"][hc][headline_ctx]["top1"][0],
            f"model/{name}/zs_top1_cov":
                results[name]["zs"][hc][headline_ctx]["top1_cov"][0],
            f"model/{name}/gate_gamma": results[name]["gate_gamma"][0],
            f"model/{name}/gate_tau": results[name]["gate_tau"][0],
        })

    # ------------------------------------------------------- summary tables
    def fmt(pair):
        return f"{pair[0]:.3f}±{pair[1]:.3f}"

    # --- Table A: headline metrics for every variant × arm
    print("\n" + "=" * 118)
    print(f"  TABLE A — zero-shot held-out-edge retrieval, {hc} walk, "
          f"t_ctx={headline_ctx} (all readout arms)")
    print("  " + "-" * 114)
    print(f"  {'Model / arm':28s} {'ZS Top-1':>16s} {'Top-1|cov':>16s} "
          f"| {'pure mem':>16s} {'W_out·g':>16s} | {'α':>13s} {'α|cov':>13s} "
          f"{'α|miss':>13s} {'‖p‖/‖m‖':>9s}")
    print("  " + "-" * 114)
    for name, r in results.items():
        z = r["zs"][hc][headline_ctx]
        a_txt = fmt(z["alpha"]) if not np.isnan(z["alpha"][0]) else "     -"
        ac_txt = fmt(z["alpha_cov"]) if not np.isnan(z["alpha_cov"][0]) else "     -"
        au_txt = fmt(z["alpha_uncov"]) if not np.isnan(z["alpha_uncov"][0]) else "     -"
        print(f"  {name:28s} {fmt(z['top1']):>16s} "
              f"{fmt(z['top1_cov']):>16s} | "
              f"{fmt(z['top1_pure']):>16s} {fmt(z['top1_proj']):>16s} | "
              f"{a_txt:>13s} {ac_txt:>13s} {au_txt:>13s} "
              f"{fmt(z['ratio']):>9s}")
    print("  " + "-" * 114)
    print(f"  chance (1/25)  {'':28s} {chance:16.3f} {'-':>16s} | "
          f"{'-':>16s} {'-':>16s} |")
    print("=" * 118)

    # --- Table B: 2×2 factorial effects on the headline metrics
    def arm_key(vn, an):
        k = f"{vn}/{an}"
        return k if k in results else None

    print("\n" + "=" * 106)
    print("  TABLE B — 2×2 factorial effects (gated − fixed readout, "
          "matched − raw scale)")
    print("  " + "-" * 102)
    print(f"  {'Model':16s} | {'gate effect':>15s} {'gate|matched':>15s} "
          f"| {'scale (fixed)':>15s} {'scale (gated)':>15s} | "
          f"{'best arm':>16s} {'best Top1|cov':>15s}")
    print("  " + "-" * 102)
    for variant in variants:
        vn = variant["name"]
        kf, kg = arm_key(vn, "fixed"), arm_key(vn, "gated")
        kfm, kgm = arm_key(vn, "fixed_matched"), arm_key(vn, "gated_matched")
        if not all([kf, kg, kfm, kgm]):
            continue

        def tcov(k):
            return results[k]["zs"][hc][headline_ctx]["top1_cov"][0]

        gate = tcov(kg) - tcov(kf)
        gate_m = tcov(kgm) - tcov(kfm)
        scale_f = tcov(kfm) - tcov(kf)
        scale_g = tcov(kgm) - tcov(kg)
        best_k = max([kf, kg, kfm, kgm], key=tcov)
        print(f"  {vn:16s} | {gate:+15.3f} {gate_m:+15.3f} | "
              f"{scale_f:+15.3f} {scale_g:+15.3f} | "
              f"{best_k.split('/')[1]:>16s} {tcov(best_k):15.3f}")
    print("  " + "-" * 102)
    print("  gate effect = gated − fixed at the same scale;  scale effect = "
          "matched − raw at the same readout.")
    print("  Headline (spec) comparison = 'gate effect' column: positive "
          "means the confidence gate beats λ=0.25.")
    print("=" * 106)

    # --- Table C: continual retention
    print("\n" + "=" * 86)
    print(f"  TABLE C — continual E0→E1→E2 (no replay), {hc} walk "
          "(all readout arms)")
    print("  " + "-" * 82)
    print(f"  {'Model / arm':28s} {'ACC':>16s} {'BWT':>16s}")
    print("  " + "-" * 82)
    for name, r in results.items():
        print(f"  {name:28s} {fmt(r['acc'][hc]):>16s} "
              f"{fmt(r['bwt'][hc]):>16s}")
    print("  " + "-" * 82)
    print(f"  chance (1/25)      {'':28s} {chance:16.3f} {'0.000':>16s}")
    print("=" * 86)

    # --- Table D: achievable-gate curve (what a perfect gate could get)
    print("\n" + "=" * 76)
    print("  TABLE D — achievable gate curve: Top-1|covered of the blend "
          "swept over α")
    print("  " + "-" * 72)
    print(f"  {'α (blend weight)':22s} {'spec blend':>20s} "
          f"{'scale-matched blend':>24s}")
    print("  " + "-" * 72)
    for i, a in enumerate(SWEEP):
        lab = f"{a:.2f}" + ("  (pure projection)" if a == 0 else
                            ("  (pure memory)" if a == 1 else ""))
        spec = np.nanmean([results[k]["sweep_cov"]["spec"][i]
                           for k in results])
        mat = np.nanmean([results[k]["sweep_cov"]["matched"][i]
                          for k in results])
        print(f"  {lab:22s} {spec:20.3f} {mat:24.3f}")
    print("  " + "-" * 72)
    for an in arm_names:
        if not an.startswith("gated"):
            continue
        ks = [f"{v['name']}/{an}" for v in variants if f"{v['name']}/{an}" in results]
        if not ks:
            continue
        a_learned = np.nanmean([results[k]["zs"][hc][headline_ctx]["alpha"][0]
                                for k in ks])
        t_cov = np.nanmean([results[k]["zs"][hc][headline_ctx]["top1_cov"][0]
                            for k in ks])
        t_all = np.nanmean([results[k]["zs"][hc][headline_ctx]["top1"][0]
                            for k in ks])
        print(f"  learned gate '{an}': α = {a_learned:.3f}  ->  "
              f"Top-1|cov = {t_cov:.3f}, Top-1 = {t_all:.3f}")
    print("=" * 76)

    # --- learned gate scalars
    gated_arms = [an for an in arm_names if an.startswith("gated")]
    if gated_arms:
        print("\n" + "=" * 74)
        print("  Learned gate scalars (α = σ(γ·(c − τ))) — gated arms only")
        print("  " + "-" * 70)
        print(f"  {'Model / arm':28s} {'γ (sharpness)':>16s} "
              f"{'τ (threshold)':>16s}")
        print("  " + "-" * 70)
        for name, r in results.items():
            if not name.split("/")[1].startswith("gated"):
                continue
            print(f"  {name:28s} {fmt(r['gate_gamma']):>16s} "
                  f"{fmt(r['gate_tau']):>16s}")
        print("  " + "-" * 70)
        print("=" * 74)

    # -------------------------------------------------------- visualization
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        variants_names = [v["name"] for v in variants]
        arm_colors = {"fixed": "#9E9E9E", "gated": "#2196F3",
                      "fixed_matched": "#FF9800",
                      "gated_matched": "#4CAF50"}
        for an in arm_names:
            arm_colors.setdefault(an, "#7E57C2")

        fig, axes = plt.subplots(3, 3, figsize=(17, 14))

        # (0,0) ZS Top-1 vs context length, one line per arm (mean over
        # variants ± std) — the spec comparison plus the scale-corrected arms
        for an in arm_names:
            ks = [f"{v}/{an}" for v in variants_names if f"{v}/{an}" in results]
            if not ks:
                continue
            ys, es = [], []
            for t in ctx_lengths:
                vals = [results[k]["zs"][hc][t]["top1"][0] for k in ks]
                stds = [results[k]["zs"][hc][t]["top1"][1] for k in ks]
                ys.append(float(np.mean(vals)))
                es.append(float(np.mean(stds)))
            axes[0, 0].errorbar(ctx_lengths, ys, yerr=es, marker="o",
                                color=arm_colors[an], label=an, capsize=2,
                                lw=1.6)
        axes[0, 0].axhline(chance, color="red", ls="--", lw=1.5,
                           label=f"chance ({chance:.2f})")
        axes[0, 0].set_xlabel("Context walk length t_ctx")
        axes[0, 0].set_ylabel("Zero-shot Top-1 accuracy (mean over variants)")
        axes[0, 0].set_title(f"Zero-shot Top-1 vs context — {hc} walk")
        axes[0, 0].legend(fontsize=8, ncol=2)
        axes[0, 0].grid(True, alpha=0.3)

        def grouped_bars(ax, title, getter, ylabel, ylim=None):
            x = np.arange(len(variants_names))
            w = 0.2
            for ai, an in enumerate(arm_names):
                vals, errs = [], []
                for vn in variants_names:
                    k = f"{vn}/{an}"
                    if k not in results:
                        vals.append(float("nan")); errs.append(0.0); continue
                    pair = getter(results[k])
                    vals.append(pair[0]); errs.append(pair[1])
                ax.bar(x + (ai - (len(arm_names) - 1) / 2) * w, vals, w,
                       yerr=errs, capsize=1.5, label=an,
                       color=arm_colors[an], alpha=0.9)
            ax.set_xticks(x)
            ax.set_xticklabels(variants_names, rotation=20, ha="right",
                               fontsize=8)
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=10)
            ax.legend(fontsize=7, ncol=2)
            ax.grid(True, alpha=0.3, axis="y")
            if ylim is not None:
                ax.set_ylim(*ylim)

        grouped_bars(axes[0, 1],
                     f"Top-1 | covered ({hc}, t={headline_ctx})",
                     lambda r: r["zs"][hc][headline_ctx]["top1_cov"],
                     "Top-1 accuracy", ylim=(0, None))
        axes[0, 1].axhline(chance, color="red", ls="--", lw=1.5)
        grouped_bars(axes[0, 2],
                     f"Zero-shot Top-1 ({hc}, t={headline_ctx})",
                     lambda r: r["zs"][hc][headline_ctx]["top1"],
                     "Top-1 accuracy", ylim=(0, None))
        axes[0, 2].axhline(chance, color="red", ls="--", lw=1.5)
        grouped_bars(axes[1, 0], "Continual ACC (final row mean)",
                     lambda r: r["acc"][hc], "Continual ACC", ylim=(0, None))
        axes[1, 0].axhline(chance, color="red", ls="--", lw=1.5)
        grouped_bars(axes[1, 1], "Backward transfer BWT",
                     lambda r: r["bwt"][hc], "BWT")
        axes[1, 1].axhline(0.0, color="red", ls="--", lw=1.5)

        # (1,2) ACHIEVABLE GATE CURVE: Top-1|covered vs α, both blends
        spec_curve = [float(np.nanmean([results[k]["sweep_cov"]["spec"][i]
                                        for k in results]))
                      for i in range(len(SWEEP))]
        mat_curve = [float(np.nanmean([results[k]["sweep_cov"]["matched"][i]
                                       for k in results]))
                     for i in range(len(SWEEP))]
        axes[1, 2].plot(SWEEP, spec_curve, marker="o", color="#2196F3",
                        label="spec blend (1−α)p + α·m", lw=1.8)
        axes[1, 2].plot(SWEEP, mat_curve, marker="s", color="#4CAF50",
                        label="scale-matched blend", lw=1.8)
        for an in gated_arms:
            ks = [f"{v}/{an}" for v in variants_names
                  if f"{v}/{an}" in results]
            if not ks:
                continue
            a_learned = float(np.nanmean(
                [results[k]["zs"][hc][headline_ctx]["alpha"][0] for k in ks]))
            t_cov = float(np.nanmean(
                [results[k]["zs"][hc][headline_ctx]["top1_cov"][0] for k in ks]))
            axes[1, 2].scatter([a_learned], [t_cov], s=90, marker="*",
                               color=arm_colors[an], zorder=5,
                               label=f"learned gate '{an}' "
                                     f"(α={a_learned:.2f})")
        axes[1, 2].axhline(chance, color="red", ls="--", lw=1.2,
                           label=f"chance ({chance:.2f})")
        axes[1, 2].set_xlabel("blend weight α  (0 = projection, 1 = memory)")
        axes[1, 2].set_ylabel("Top-1 | covered")
        axes[1, 2].set_title("Achievable gate curve vs learned operating "
                             "point", fontsize=10)
        axes[1, 2].legend(fontsize=7)
        axes[1, 2].grid(True, alpha=0.3)

        # (2,0) gate α distribution: covered vs missed, gated arms
        first = True
        for an in gated_arms:
            for vn in variants_names:
                k = f"{vn}/{an}"
                if k not in results:
                    continue
                s = results[k]["samples"]
                a_cov = [a for a, c in zip(s["alpha"], s["covered"])
                         if c and not np.isnan(a)]
                a_mis = [a for a, c in zip(s["alpha"], s["covered"])
                         if not c and not np.isnan(a)]
                col = arm_colors[an]
                axes[2, 0].hist(a_cov, bins=20, range=(0, 1), alpha=0.35,
                                color=col,
                                label=f"{an} covered" if first else None)
                axes[2, 0].hist(a_mis, bins=20, range=(0, 1), alpha=0.25,
                                color=col, ls=":", histtype="step",
                                linewidth=1.3,
                                label=f"{an} missed" if first else None)
                first = False
        axes[2, 0].set_xlabel("gate α = σ(γ(c − τ))")
        axes[2, 0].set_ylabel("query count")
        axes[2, 0].set_title("Gate distribution (gated arms) — solid="
                             "covered, dotted=missed", fontsize=10)
        axes[2, 0].legend(fontsize=7)
        axes[2, 0].grid(True, alpha=0.3)

        # (2,1) retrieval confidence distribution by arm
        for an in arm_names:
            for vn in variants_names:
                k = f"{vn}/{an}"
                if k not in results:
                    continue
                s = results[k]["samples"]
                axes[2, 1].hist(s["conf"], bins=20, range=(0, 1), alpha=0.3,
                                color=arm_colors[an], histtype="step",
                                linewidth=1.2, label=an)
        axes[2, 1].set_xlabel("retrieval confidence c")
        axes[2, 1].set_ylabel("query count")
        axes[2, 1].set_title("Memory retrieval confidence by arm",
                             fontsize=10)
        handles, labels = axes[2, 1].get_legend_handles_labels()
        seen = dict(zip(labels, handles))
        axes[2, 1].legend(seen.values(), seen.keys(), fontsize=7, ncol=2)
        axes[2, 1].grid(True, alpha=0.3)

        # (2,2) scale ratio ‖W_out·g‖/‖mem‖ — the dilution mechanism
        for an in arm_names:
            for vn in variants_names:
                k = f"{vn}/{an}"
                if k not in results:
                    continue
                s = results[k]["samples"]
                axes[2, 2].hist(s["ratio"], bins=25, alpha=0.3,
                                color=arm_colors[an], histtype="step",
                                linewidth=1.2, label=an)
        axes[2, 2].axvline(1.0, color="red", ls="--", lw=1.4,
                           label="balanced (ratio = 1)")
        axes[2, 2].set_xlabel("‖W_out·g‖ / ‖mem‖")
        axes[2, 2].set_ylabel("query count")
        axes[2, 2].set_title("Scale asymmetry of the two readout channels",
                             fontsize=10)
        handles, labels = axes[2, 2].get_legend_handles_labels()
        seen = dict(zip(labels, handles))
        axes[2, 2].legend(seen.values(), seen.keys(), fontsize=7)
        axes[2, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = Path("experiments/plots/step7b_gated_readout.png")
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
                    f"zs/{c}/t{t}/{name}/top1_cov": zs["top1_cov"][0],
                    f"zs/{c}/t{t}/{name}/top1_pure": zs["top1_pure"][0],
                    f"zs/{c}/t{t}/{name}/top1_proj": zs["top1_proj"][0],
                    f"zs/{c}/t{t}/{name}/cos": zs["cos"][0],
                    f"zs/{c}/t{t}/{name}/coverage": zs["coverage"][0],
                    f"zs/{c}/t{t}/{name}/alpha": zs["alpha"][0],
                    f"zs/{c}/t{t}/{name}/alpha_cov": zs["alpha_cov"][0],
                    f"zs/{c}/t{t}/{name}/alpha_uncov": zs["alpha_uncov"][0],
                    f"zs/{c}/t{t}/{name}/conf": zs["conf"][0],
                    f"zs/{c}/t{t}/{name}/scale_ratio": zs["ratio"][0],
                })
            for k in range(len(schedule)):
                for j in range(len(schedule)):
                    tracker.log({
                        f"continual/{c}/{name}/R_{k + 1}_{j + 1}":
                            float(r["R"][c][k, j]),
                    })
        for i, a in enumerate(SWEEP):
            tracker.log({
                f"sweep/{name}/spec/a{a}": r["sweep_cov"]["spec"][i],
                f"sweep/{name}/matched/a{a}": r["sweep_cov"]["matched"][i],
            })
    tracker.log({"chance/top1": chance})
    tracker.finish()
    print("\n✓ Experiment complete.")


if __name__ == "__main__":
    main(CONFIG_PATH)
