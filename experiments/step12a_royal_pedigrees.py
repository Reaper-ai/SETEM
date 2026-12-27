# experiments/step12a_royal_pedigrees.py
"""Step 12a: European royal lineages — transitive queries on real pedigrees.

Stage 9 proved guided-prefix transitive inference on small synthetic family
trees (36 individuals, one shared algebra). Stage 12a scales to REAL
historical pedigrees fetched from Wikidata and cached to
data/royal_pedigrees_cache.npz: six dynasties (Habsburg, Windsor/Hanover,
Capetian, Tudor/Stuart, Romanov, Hohenzollern), 250 individuals each, with
half-siblings, remarriage and royal cousin marriages (consanguinity makes
some transitive pairs coincide with a walkable spouse edge — those targets
are dropped, Stage-9 rule). A deterministic multi-dynasty mock fallback
(use_mock_graph: true) keeps offline demos hermetic.

Walk algebra (DIRECTED, src/data/royal_pedigrees.py):
    walked    parent, child, spouse, sibling, half_sibling, grandparent,
              grandchild, niece_nephew (aunt -> niece only) + jump_reset
              teleport (p=0.15; replaces Stage-9 self_stay)
    held out  great_grandparent, uncle_aunt, cousin — never walked, so the
              shortcut edge itself cannot be read off the context walk.
    queries   guided prefix (model sees prefix observations only, no
              relation label; predicts the FINAL hop):
                great_grandparent  [x, line, gp] -> parents(gp)
                uncle_aunt         [x, line]     -> siblings(line)
                cousin             [x, line, s]  -> children(s)
    covered   the final-hop edge (prefix[-1] -> target) was actually
              traversed by the context walk (jump steps to non-edges never
              count).

Arms (7 x 3 seeds, memory budgets matched):
    sw_etem               TEMCore + small-world mask (rho=0.125) + engram
    engram_tem            TEMCore dense + engram
    random_sparse_etem    TEMCore random-sparse mask + engram  <- the
                          density-matched control for the SW contrast
    vanilla_tem           TEMCore dense + transient Hebbian M (n_g x n_x
                          = 8,192 floats — different memory type, not in
                          the parity set)
    gru_ewc               GRU + diagonal-Fisher EWC (lambda = 5000)
    transformer_replay    Transformer + reservoir replay capped at the
                          engram float budget (24,576)
    hopfield_transformer  causal Transformer + the SAME EngramHopfield
                          and gated/scale_match readout as TEMCore,
                          d_model = n_g (identical budget)
    Memory parity asserted at run time: sw_etem = engram_tem =
    random_sparse_etem = hopfield_transformer = transformer_replay =
    engram_slots * (n_g + n_x) = 128 * (128 + 64) = 24,576 floats.

Protocol (data from src/data/royal_pedigrees.py):
    train E0..E3 sequentially (no replay) on directed kinship walks;
    val = online binding on held-out val walks (E0..E3); R probes after
    every stage = all transitive queries of every seen dynasty (walk
    t=200, jump_reset active); ZS on novel E4/E5 (pooled) for
    t_ctx in {50, 100, 200}. Chance Top-1 = 1/250 = 0.004.

Unified table (the Stage-12a deliverable):
    Model | Active Params | Memory Floats | Val MSE | ZS Transitive Top-1 |
    ZS Top-1|cov | Continual ACC | BWT
Table 2: per-relation breakdown (great_grandparent / uncle_aunt / cousin).

2x2 plot experiments/plots/step12a_royal_pedigrees.png:
    (a) ZS transitive Top-1 by relation type   (b) context-walk scaling
    (c) continual retention E0->E3             (d) SW vs Random-Sparse

Persistence: results/stage12a_royal_pedigrees/<arm>_seed<seed>/ckpt_stage{k}.pt
(model + optimizer + memory [engram OR hebbian] + EWC/replay + R) and
results.json; re-runs skip completed pairs and resume mid-model.

Run `main(config_path, demo=True)` for a <60 s smoke run (mock pedigrees,
1 seed, schedule [0,1], W&B disabled) that also verifies checkpoint
resumption.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

CONFIG_PATH = "configs/exp12a_royal_pedigrees.yaml"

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
REL_COLORS = {"great_grandparent": "#1565C0",
              "uncle_aunt": "#EF6C00",
              "cousin": "#2E7D32"}


def main(config_path: str = CONFIG_PATH, demo: bool = False) -> None:
    import sys
    sys.path.insert(0, ".")

    import numpy as np
    import torch
    import torch.nn.functional as F

    from src.data.royal_pedigrees import RoyalPedigrees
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

    if demo:  # <60 s smoke run: mock pedigrees, 1 seed, schedule [0,1]
        exp["seeds"] = [42]
        b = exp["benchmark"]
        b["training"]["n_epochs"] = 2
        b["data"].update(use_mock_graph=True, n_train_trajectories=4,
                         traj_length=12, n_val_trajectories=2)
        b["zeroshot"].update(context_lengths=[50], headline_context=50)
        b["continual"].update(schedule=[0, 1], eval_context_length=40)
        exp["results_dir"] = "results/stage12a_royal_pedigrees_demo"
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
    n_x, n_g = bcfg["n_x"], bcfg["n_g"]
    data_cfg, tr_cfg = bcfg["data"], bcfg["training"]
    tem_cfg, bas_cfg = bcfg["tem"], bcfg["baselines"]
    zs_cfg, cl_cfg, val_cfg = bcfg["zeroshot"], bcfg["continual"], bcfg["val"]
    schedule = cl_cfg["schedule"]
    zs_dyns = zs_cfg["test_dynasties"]
    ctx_lengths = zs_cfg["context_lengths"]
    headline_ctx = zs_cfg["headline_context"]
    rels = zs_cfg["relations"]
    p_jump = data_cfg["p_jump"]

    # ------------------------------------------------------------------ data
    dataset = RoyalPedigrees(
        n_dynasties=data_cfg["n_dynasties"],
        use_mock_graph=data_cfg["use_mock_graph"],
        obs_dim=data_cfg["obs_dim"],
        seed=data_cfg["seed"],
        traj_length=data_cfg["traj_length"],
        n_train_trajectories=data_cfg["n_train_trajectories"],
        n_val_trajectories=data_cfg["n_val_trajectories"],
        p_jump=p_jump,
        max_nodes=data_cfg["max_nodes"],
        cache_path=data_cfg["cache_path"],
    ).generate()

    n_nodes = dataset.n_nodes                 # per dynasty (250 real)
    obs = dataset.observations                # per dynasty (N, 64)
    adj_train = dataset.adjacency_train       # directed walkable graph
    queries = dataset.queries                 # per dynasty guided-prefix qs
    if demo:  # deterministic subsample keeps the smoke run < 60 s
        cap = 60
        queries = [qs[::max(1, len(qs) // cap)][:cap] for qs in queries]

    train_by_env = {k: [obs[k][tr].to(device)
                        for tr in dataset.train_trajectories[k]]
                    for k in schedule}
    val_seqs = [obs[e][tr].to(device) for e in val_cfg["dynasties"]
                for tr in dataset.val_trajectories[e]]

    chance_zs = float(np.mean([1.0 / n_nodes[k] for k in zs_dyns]))
    chance_r = float(np.mean([1.0 / n_nodes[k] for k in schedule]))
    print(f"\nData: {len(n_nodes)} dynasties "
          f"({', '.join(dataset.dynasty_names)})")
    print(f"  sizes={n_nodes}  queries/dynasty="
          f"{[len(q) for q in dataset.queries]}  "
          f"{dataset.metadata['query_counts']}")
    print(f"  source={dataset.metadata['source']}  "
          f"mean_prefix_len={dataset.metadata['mean_prefix_len']}  "
          f"p_jump={p_jump}")
    print(f"  ZS dynasties E{zs_dyns[0]}..E{zs_dyns[-1]} (pooled), "
          f"R schedule E{schedule[0]}..E{schedule[-1]}")
    print(f"  chance Top-1: ZS={chance_zs:.4f}  R-probe={chance_r:.4f} "
          f"(1/250 = 0.004)")
    print(f"Arms = {[v['name'] for v in variants]}   seeds = {seeds}")

    # ---------------------------------------------------------------- masks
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

    # ------------------------------------------------------------ model utils
    def build_model(variant: dict, mask, seed: int):
        torch.manual_seed(seed)
        name = variant["name"]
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

    def active_params(model) -> tuple[int, float]:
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

    def train_stage(model, name: str, seqs, opt, ewc=None,
                    replay=None, epoch_cb=None) -> float:
        """Train one continual stage (replay mixed in / EWC penalty on)."""
        r_cfg = cm_cfg["replay"]
        state_arm = name in STATE_ARMS
        gru = name in GRU_ARMS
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

    def evaluate_val(model, name: str, max_trajectories=None,
                     return_top1=False, obs_bank=None):
        """Next-observation MSE / cosine / optional Top-1 on val walks."""
        state_arm = name in STATE_ARMS
        gru = name in GRU_ARMS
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

    # ------------------------------------------------------------ walk utils
    def make_walk(env: int, t_ctx: int, seed: int) -> list[int]:
        """Seeded random walk on dynasty `env`'s directed walk graph with
        jump_reset teleports (mirrors the data module's trajectory walk);
        identical for every model at a seed."""
        adj = adj_train[env]
        rng = np.random.RandomState(10000 * env + 100 * t_ctx + seed)
        n = adj.shape[0]
        state = int(rng.randint(n))
        walk = [state]
        for _ in range(t_ctx - 1):
            nb = torch.where(adj[state] > 0)[0]
            if rng.rand() < p_jump or len(nb) == 0:
                state = int(rng.randint(n))        # jump_reset teleport
            else:
                state = int(nb[rng.randint(len(nb))])
            walk.append(state)
        return walk

    def score(x: torch.Tensor, targets: list[int], obs_env: torch.Tensor):
        """Top-1 = nearest of the dynasty's observations (cosine).

        Returns (argmin node, hit, cosine to the best target).
        """
        x = x.reshape(1, -1)
        sims = F.cosine_similarity(x, obs_env, dim=-1)
        s = int(sims.argmax())
        hit = int(s in targets)
        cos = max(F.cosine_similarity(x, obs_env[t:t + 1]).item()
                  for t in targets)
        return s, hit, cos

    # ---------------------------------------------------------- query engine
    def run_queries(model, name: str, env: int, walk: list[int]) -> list[dict]:
        """Bind the context walk, then run every transitive query of `env`.

        Unified arm dispatch:
          gru*        stream the walk ONCE -> continue from h_walk
          transformer last-position prediction over [walk, prefix]
          state arms  bind the walk (TEM step loop / hopfield one-pass),
                      reset the recurrent state, replay the prefix with
                      bind=False, read through the trained gated formula
        Every row carries rel / depth / covered (final-hop edge actually
        traversed by the walk) so summarise() can report per-relation.
        """
        obs_env = obs[env].to(device)
        walk_obs = obs_env[walk]
        # jump steps land off-graph; only real edge traversals count
        walk_edges = {(u, v) for u, v in zip(walk[:-1], walk[1:])
                      if adj_train[env][u, v] > 0}
        rows: list[dict] = []
        with torch.no_grad():
            h_walk = None
            if name in STATE_ARMS:
                model.reset_memory()
                if name == HOP_ARM:
                    model.bind_sequence(walk_obs)     # one encode, causal
                else:
                    for x in walk_obs:
                        model.forward(x, bind=True)
            elif name in GRU_ARMS:
                _, h_walk = model.forward_sequence(walk_obs)
                h_walk = h_walk.view(1, 1, -1)

            for q in queries[env]:
                prefix_obs = obs_env[q.prefix]
                if name in STATE_ARMS:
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
                elif name in GRU_ARMS:
                    h = h_walk
                    for x in prefix_obs:
                        out = model.forward(x, hidden=h)
                        h = out.hidden
                    x_read = out.prediction.squeeze(0)
                    x_pure = x_proj = x_read
                    alpha = conf = float("nan")
                    ratio = 1.0
                else:
                    seq = torch.cat([walk_obs, prefix_obs], dim=0)
                    x_read = model.forward(seq).prediction[-1]
                    x_pure = x_proj = x_read
                    alpha = conf = float("nan")
                    ratio = 1.0

                s, hit, cos = score(x_read, q.targets, obs_env)
                _, hit_p, _ = score(x_pure, q.targets, obs_env)
                _, hit_j, _ = score(x_proj, q.targets, obs_env)
                rows.append({
                    "rel": q.rel, "depth": len(q.prefix),
                    "hit": hit, "hit_pure": hit_p, "hit_proj": hit_j,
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

        by_rel = {}
        for rel in rels:
            rs = [r for r in rows if r["rel"] == rel]
            rc = [r for r in rs if r["covered"]]
            by_rel[rel] = {
                "top1": mean("hit", rs),
                "coverage": len(rc) / len(rs) if rs else float("nan"),
                "top1_cov": mean("hit", rc),
                "n": len(rs),
            }

        return {
            "top1": mean("hit", rows),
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
        }

    def evaluate_zs(model, name: str, t_ctx: int, seed: int) -> dict:
        """Zero-shot evaluation, pooled over the novel dynasties E4/E5."""
        rows: list[dict] = []
        for env in zs_dyns:
            rows += run_queries(model, name, env,
                                make_walk(env, t_ctx, seed))
        return summarise(rows)

    def evaluate_r(model, name: str, env: int, seed: int) -> dict:
        """Continual probe: transitive-query accuracy on dynasty `env`."""
        t_ctx = cl_cfg["eval_context_length"]
        return summarise(run_queries(model, name, env,
                                     make_walk(env, t_ctx, seed)))

    # ------------------------------------- persistence (ckpt + resume)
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
        """Train (or resume) one arm x seed; ckpt after every stage."""
        name = variant["name"]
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
            floats_per_seq = int(train_by_env[schedule[0]][0].numel())
            replay = ReservoirReplayBuffer(max_floats=budget,
                                           floats_per_seq=floats_per_seq,
                                           seed=seed)

        R = np.zeros((K, K))
        R_rel = {rel: np.full((K, K), np.nan) for rel in rels}
        stage_losses: list[float] = []
        start_stage = 0
        ckpts = sorted(d.glob("ckpt_stage*.pt"))
        if ckpts:
            ck = torch.load(ckpts[-1], map_location="cpu",
                            weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            R = np.asarray(ck["R"], dtype=float)
            for rel in rels:
                if rel in ck.get("R_rel", {}):
                    R_rel[rel] = np.asarray(ck["R_rel"][rel], dtype=float)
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
            epochs_per_stage=int(tr_cfg['n_epochs']),
            start_stage=start_stage)
        for k in range(start_stage, K):
            seqs = train_by_env[schedule[k]]
            def epoch_cb(ep, loss, ep_preds, ep_tgts, _k=k):
                bank = obs[schedule[_k]].to(device)
                tp = (top1_from_obs(torch.cat(ep_preds),
                                    torch.cat(ep_tgts), bank)
                      if ep_preds else None)
                snap = snapshot_memory(model)
                v = evaluate_val(model, name, max_trajectories=2,
                                 return_top1=True, obs_bank=bank)
                restore_memory(model, snap)
                curve.record_val(_k, epoch=ep, val_mse=v[0], val_cos=v[1],
                                 val_top1=v[2])
                curve.record_epoch(_k, ep, train_loss=loss,
                                   train_top1=tp)
            stage_losses.append(train_stage(model, name, seqs, opt,
                                            ewc=ewc, replay=replay,
                                            epoch_cb=epoch_cb))
            # --- continual bookkeeping AFTER the stage
            if ewc is not None:
                fisher = empirical_diagonal_fisher(model, seqs, _gru_seq_loss)
                ewc.consolidate(model, fisher)
            if replay is not None:
                replay.add(seqs)
            # --- R probes: all queries of every seen dynasty
            # (snapshot/restore memory: measurement must not perturb)
            model.eval()
            mem_before = snapshot_memory(model)
            for j in range(K):
                s = evaluate_r(model, name, schedule[j], seed)
                R[k, j] = s["top1"]
                for rel in rels:
                    R_rel[rel][k, j] = s["by_rel"][rel]["top1"]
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
                "memory": snapshot_memory(model), "R": R, "R_rel": R_rel,
                "stage_losses": stage_losses,
                "ewc": ewc.state_dict() if ewc is not None else None,
                "replay": replay.state_dict() if replay is not None else None,
            }, d / f"ckpt_stage{k + 1}.pt")

        # --- validation (online binding, reset per trajectory)
        val_mse, val_cos = evaluate_val(model, name)
        # --- zero-shot evaluation (pooled per t_ctx over E4/E5)
        zs = {str(t): evaluate_zs(model, name, t, seed)
              for t in ctx_lengths}

        params = sum(p.numel() for p in model.parameters())
        act, rho = active_params(model)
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
               "R": R, "R_rel": R_rel, "stage_losses": stage_losses,
               "val_mse": val_mse, "val_cos": val_cos,
               "acc": float(np.mean(R[-1, :])),
               "bwt": float(np.mean(
                   [R[-1, j] - R[j, j] for j in range(K - 1)])),
               "zs": zs}
        if hasattr(model, "gate_gamma"):
            run["gate_gamma"] = float(model.gate_gamma.item())
            run["gate_tau"] = float(model.gate_tau.item())

        z_h = zs[str(headline_ctx)]
        curve.record_stage(K - 1, acc=run["acc"], bwt=run["bwt"],
                           zs_top1=z_h["top1"], zs_cov=z_h["coverage"],
                           extra={"val_mse": val_mse,
                                  "val_cos": val_cos})
        curve.attach(run)
        (d / "results.json").write_text(
            json.dumps(to_jsonable(run), indent=1))

        z_head = zs[str(headline_ctx)]
        rel_str = ", ".join(
            f"{r}:{z_head['by_rel'][r]['top1']:.3f}" for r in rels)
        print(f"  {name:20s} seed={seed} "
              f"loss={stage_losses[-1]:.3f} "
              f"valMSE={val_mse:.3f} valCos={val_cos:.3f} "
              f"ZS(t={headline_ctx}) top1={z_head['top1']:.4f} "
              f"by_rel=[{rel_str}] "
              f"(cov={z_head['coverage']:.2f}) "
              f"ACC={run['acc']:.4f} BWT={run['bwt']:+.4f} "
              f"mem={mem_floats}")
        tracker.log({
            f"seed/{name}/{seed}/val_mse": val_mse,
            f"seed/{name}/{seed}/val_cos": val_cos,
            f"seed/{name}/{seed}/zs_top1": z_head["top1"],
            f"seed/{name}/{seed}/zs_top1_cov": z_head["top1_cov"],
            f"seed/{name}/{seed}/zs_coverage": z_head["coverage"],
            f"seed/{name}/{seed}/acc": run["acc"],
            f"seed/{name}/{seed}/bwt": run["bwt"],
        })
        return run

    def run_bench() -> tuple[dict, int]:
        """Run every incomplete (arm, seed); return (results, n_run)."""
        results: dict[str, dict] = {}
        n_run = 0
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
                seed_runs.append(run_one(variant, seed, d, mask, minfo))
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
                "R_rel": {rel: nanmean0([r["R_rel"][rel]
                                         for r in seed_runs])
                          for rel in rels},
                "stage_losses": seed_runs[0]["stage_losses"],
                "zs": {},
            }
            for key in seed_runs[0]["zs"]:
                results[name]["zs"][key] = {
                    f: agg([r["zs"][key][f] for r in seed_runs])
                    for f in ("top1", "top1_pure", "top1_proj", "cos",
                              "coverage", "top1_cov", "top1_uncov",
                              "alpha", "alpha_cov", "alpha_uncov",
                              "conf", "ratio")
                }
                results[name]["zs"][key]["by_rel"] = {
                    rel: {f: agg([r["zs"][key]["by_rel"][rel][f]
                                  for r in seed_runs])
                          for f in ("top1", "coverage", "top1_cov", "n")}
                    for rel in rels
                }
            if "gate_gamma" in seed_runs[0]:
                results[name]["gate_gamma"] = agg(
                    [r["gate_gamma"] for r in seed_runs])
                results[name]["gate_tau"] = agg(
                    [r["gate_tau"] for r in seed_runs])

            z_head = results[name]["zs"][str(headline_ctx)]
            tracker.log({
                f"model/{name}/params": results[name]["params"],
                f"model/{name}/active_params":
                    results[name]["active_params"],
                f"model/{name}/memory_floats":
                    results[name]["memory_floats"],
                f"model/{name}/rho": results[name]["rho"],
                f"model/{name}/val_mse": results[name]["val_mse"][0],
                f"model/{name}/val_cos": results[name]["val_cos"][0],
                f"model/{name}/zs_top1": z_head["top1"][0],
                f"model/{name}/zs_top1_cov": z_head["top1_cov"][0],
                f"model/{name}/acc": results[name]["acc"][0],
                f"model/{name}/bwt": results[name]["bwt"][0],
            })
            for k in range(results[name]["R"].shape[0]):
                for j in range(results[name]["R"].shape[1]):
                    tracker.log({
                        f"continual/{name}/R_{k + 1}_{j + 1}":
                            float(results[name]["R"][k, j])})
        return results, n_run

    def agg(vals):
        vals = [v for v in vals if not np.isnan(v)]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (
            float("nan"), float("nan"))

    # ------------------------------------------------------- execute pass 1
    all_results, n_run = run_bench()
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
                                 {**bcfg["topology"], "_n_g": n_g})
        rerun = run_one(tgt, 42, tgt_dir, mask, minfo)
        assert np.allclose(np.asarray(rerun["R"]), np.asarray(orig["R"])), \
            "resumed R must match the original run"
        for rel in rels:
            assert np.allclose(np.asarray(rerun["R_rel"][rel]),
                               np.asarray(orig["R_rel"][rel]),
                               equal_nan=True), \
                f"resumed R_rel[{rel}] must match"
        assert abs(rerun["val_mse"] - orig["val_mse"][0]) < 1e-9, \
            "re-evaluated val MSE must match (weights restored exactly)"
        z_o = orig["zs"][str(headline_ctx)]["top1"][0]
        assert abs(rerun["zs"][str(headline_ctx)]["top1"] - z_o) < 1e-9, \
            "re-evaluated ZS Top-1 must match"
        # (ii) full second pass: every (arm, seed) must be skipped.
        print("\n--- pass 2 (all complete -> must skip everything) ---")
        _, n2 = run_bench()
        assert n2 == 0, f"resumption failed: {n2} re-executions"
        print(f"✓ checkpoint resumption verified: pass 2 re-executed "
              f"{n2} model-seeds")

    # ------------------------------------- budget parity (core fairness claim)
    budget = tem_cfg["engram_slots"] * (n_g + n_x)
    hebb_budget = n_g * n_x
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
          f"(= {tem_cfg['engram_slots']} slots x "
          f"({n_g}+{n_x}))  "
          + "  ".join(f"{a}={v}" for a, v in got.items()) + "  ✓")
    print(f"  vanilla_tem Hebbian M = {hebb_budget} floats "
          f"(= {n_g}x{n_x}, different memory type — reported, outside the "
          f"parity set)  ✓   gru_ewc = 0  ✓")
    print("=" * 96)

    # ------------------------------------------------------- summary tables
    results = all_results

    def fmt(pair):
        return f"{pair[0]:.4f}±{pair[1]:.4f}"

    hc = headline_ctx
    hkey = str(headline_ctx)
    K = len(schedule)

    # --- unified table (the Stage-12a deliverable)
    print("\n" + "=" * 148)
    print(f"  UNIFIED TABLE — REAL ROYAL PEDIGREES (Wikidata, 6 dynasties "
          f"x {n_nodes[0]} individuals), {K}-stage continual "
          f"E0->E{K - 1}, ZS on novel E{zs_dyns[0]}/E{zs_dyns[1]} "
          f"(walk t={cl_cfg['eval_context_length']}, headline t={hc})")
    print("  " + "-" * 144)
    print(f"  {'Model':20s} {'Active Params':>13s} {'Memory Floats':>14s} | "
          f"{'Val MSE':>13s} | {'ZS Transitive Top-1':>19s} | "
          f"{'ZS Top-1|cov':>14s} | {'Continual ACC':>14s} {'BWT':>11s}")
    print("  " + "-" * 144)
    for name, r in results.items():
        z = r["zs"][hkey]
        print(f"  {name:20s} {r['active_params']:13d} "
              f"{r['memory_floats']:14d} | {fmt(r['val_mse']):>13s} | "
              f"{fmt(z['top1']):>19s} | {fmt(z['top1_cov']):>14s} | "
              f"{fmt(r['acc']):>14s} {fmt(r['bwt']):>11s}")
    print("  " + "-" * 144)
    print(f"  {'chance (1/250)':20s} {'-':>13s} {'0':>14s} | {'-':>13s} | "
          f"{chance_zs:19.4f} | {'-':>14s} | {chance_r:14.4f} {'0.000':>11s}")
    print("  Memory Floats = external episodic budget (engram slots x "
          "(n_g+n_x) / replay cap; Hebbian M for vanilla_tem; 0 = stateless).")
    print("  Active Params = total - (n_g^2 - mask entries); gru_ewc / "
          "transformer_replay / hopfield_transformer have no W_a mask.")
    print("  ACC/BWT run on the R probe (mean over seen dynasties; "
          f"chance {chance_r:.4f}). ZS Top-1 pools E4+E5.")
    print("=" * 148)

    tracker.log_table(
        "table/stage12a_unified",
        ["Model", "Active Params", "Memory Floats", "Val MSE",
         f"ZS Transitive Top-1 t{hc}", f"ZS Top-1|cov t{hc}",
         "Continual ACC", "BWT"],
        [[n, r["active_params"], r["memory_floats"],
          round(r["val_mse"][0], 4),
          round(r["zs"][hkey]["top1"][0], 4),
          round(r["zs"][hkey]["top1_cov"][0], 4),
          round(r["acc"][0], 4), round(r["bwt"][0], 4)]
         for n, r in results.items()],
    )

    # --- Table 2: per-relation transitive breakdown
    print("\n" + "=" * 128)
    print(f"  TABLE 2 — per-relation transitive breakdown "
          f"(t={hc}, pooled E4+E5; pure mem / proj = diagnostic readouts)")
    print("  " + "-" * 124)
    print(f"  {'Model':20s} | {'great_grandparent':>18s} "
          f"{'uncle_aunt':>12s} {'cousin':>12s} | {'coverage':>9s} "
          f"{'pure mem':>10s} {'proj':>8s} {'alpha':>8s}")
    print("  " + "-" * 124)
    for name, r in results.items():
        z = r["zs"][hkey]
        cells = " ".join(
            f"{fmt(z['by_rel'][rel]['top1']):>{18 if rel == 'great_grandparent' else 12}s}"
            for rel in rels)
        a = z["alpha"]
        print(f"  {name:20s} | {cells} | {z['coverage'][0]:9.3f} "
              f"{fmt(z['top1_pure']):>10s} {fmt(z['top1_proj']):>8s} "
              f"{(f'{a[0]:.3f}' if not np.isnan(a[0]) else 'nan'):>8s}")
    print("  " + "-" * 124)
    print(f"  {'chance (1/250)':20s} | {chance_zs:18.4f} "
          f"{chance_zs:12.4f} {chance_zs:12.4f} | {'-':>9s} {'-':>10s} "
          f"{'-':>8s} {'-':>8s}")
    print("  per-relation coverage / Top-1|cov are logged to W&B under "
          "zs/<t>/<model>/rel_*.")
    print("=" * 128)

    tracker.log_table(
        "table/stage12a_by_relation",
        ["Model"] + [f"Top-1 {r}" for r in rels] +
        ["coverage", "pure mem Top-1", "proj Top-1"],
        [[n] + [round(r["zs"][hkey]["by_rel"][rel]["top1"][0], 4)
                for rel in rels] +
         [round(r["zs"][hkey]["coverage"][0], 4),
          round(r["zs"][hkey]["top1_pure"][0], 4),
          round(r["zs"][hkey]["top1_proj"][0], 4)]
         for n, r in results.items()],
    )

    # --- Table 3: small-world vs random-sparse contrast
    sw, rs = results["sw_etem"], results["random_sparse_etem"]

    def dline(label, a, b):
        da, db = a[0], b[0]
        delta = da - db if not (np.isnan(da) or np.isnan(db)) else float("nan")
        print(f"  {label:50s} sw={fmt(a)}  rs={fmt(b)}  "
              f"Δ(sw−rs)={delta:+.4f}")
        return [round(da, 4), round(db, 4),
                round(delta, 4) if not np.isnan(delta) else None]

    print("\n" + "=" * 98)
    print("  SMALL-WORLD vs RANDOM-SPARSE CONTRAST — sw_etem vs "
          "random_sparse_etem (both ρ = 0.125, both engram)")
    print("  " + "-" * 94)
    c_rows = []
    for rel in rels:
        label = f"ZS {rel} Top-1 (t={hc})"
        c_rows.append([label, *dline(
            label, sw["zs"][hkey]["by_rel"][rel]["top1"],
            rs["zs"][hkey]["by_rel"][rel]["top1"])])
    for label, a, b in (
            (f"ZS pooled Top-1 (t={hc})",
             sw["zs"][hkey]["top1"], rs["zs"][hkey]["top1"]),
            (f"ZS pooled Top-1|cov (t={hc})",
             sw["zs"][hkey]["top1_cov"], rs["zs"][hkey]["top1_cov"]),
            ("Continual ACC", sw["acc"], rs["acc"]),
            ("BWT", sw["bwt"], rs["bwt"])):
        c_rows.append([label, *dline(label, a, b)])
    print("=" * 98)

    tracker.log_table(
        "table/stage12a_sw_vs_rs",
        ["Metric", "sw_etem", "random_sparse_etem", "delta (sw - rs)"],
        c_rows,
    )

    # -------------------------------------------------------- visualization
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        colors = ARM_COLORS
        arms = [v["name"] for v in variants]

        fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
        x = np.arange(len(arms))
        w = 0.26

        # (a) ZS transitive Top-1 by relation type (grouped bars)
        ax = axes[0, 0]
        for i, rel in enumerate(rels):
            ys = [results[a]["zs"][hkey]["by_rel"][rel]["top1"][0]
                  for a in arms]
            es = [results[a]["zs"][hkey]["by_rel"][rel]["top1"][1]
                  for a in arms]
            ax.bar(x + (i - 1) * w, ys, w, yerr=es, capsize=2,
                   color=REL_COLORS[rel], alpha=0.9, edgecolor="black",
                   lw=0.4, label=rel)
        ax.axhline(chance_zs, color="red", ls="--", lw=1.4,
                   label=f"chance ({chance_zs:.4f})")
        ax.set_xticks(x)
        ax.set_xticklabels(arms, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("ZS transitive Top-1")
        ax.set_title(f"(a) Transitive zero-shot Top-1 by relation type "
                     f"(t={hc}, pooled E4+E5)", fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

        # (b) context-walk scaling curve
        ax = axes[0, 1]
        for a in arms:
            ys = [results[a]["zs"][str(t)]["top1"][0] for t in ctx_lengths]
            es = [results[a]["zs"][str(t)]["top1"][1] for t in ctx_lengths]
            ax.errorbar(ctx_lengths, ys, yerr=es, marker="o",
                        color=colors.get(a, "#333333"), label=a,
                        capsize=2, lw=1.4, ms=5)
        ax.axhline(chance_zs, color="red", ls="--", lw=1.4,
                   label=f"chance ({chance_zs:.4f})")
        ax.set_xlabel("Context walk length t_ctx")
        ax.set_ylabel("ZS transitive Top-1")
        ax.set_title("(b) Context-walk scaling (directed walks + "
                     "jump_reset, pooled E4+E5)", fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

        # (c) continual retention curves E0 -> E3
        ax = axes[1, 0]
        stages = list(range(K))
        for a in arms:
            ys = [float(np.nanmean(results[a]["R"][k, :])) for k in stages]
            ax.plot(stages, ys, marker="o", ms=4.5,
                    color=colors.get(a, "#333333"), label=a, lw=1.5)
        ax.axhline(chance_r, color="red", ls="--", lw=1.4,
                   label=f"chance ({chance_r:.4f})")
        ax.set_xticks(stages)
        ax.set_xticklabels([f"E{k}" for k in stages])
        ax.set_xlabel("continual stage (after training on dynasty)")
        ax.set_ylabel("mean transitive Top-1 over dynasties")
        ax.set_title(f"(c) Continual retention E0→E{K - 1} "
                     f"(walk t={cl_cfg['eval_context_length']})", fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

        # (d) small-world vs random-sparse on key metrics
        ax = axes[1, 1]
        labels = rels + ["ZS pooled", "ACC"]
        bar_colors = {"sw_etem": "#4CAF50", "random_sparse_etem": "#CDDC39"}

        def series(name):
            r = results[name]
            z = r["zs"][hkey]
            return ([z["by_rel"][rel]["top1"] for rel in rels]
                    + [z["top1"], r["acc"]])

        xd = np.arange(len(labels))
        wd = 0.36
        for i, arm in enumerate(("sw_etem", "random_sparse_etem")):
            v = series(arm)
            ax.bar(xd + (i - 0.5) * wd, [q[0] for q in v], wd,
                   yerr=[q[1] for q in v], capsize=2, alpha=0.9,
                   color=bar_colors[arm], edgecolor="black", lw=0.4,
                   label=arm)
        ax.axhline(chance_zs, color="red", ls="--", lw=1.4,
                   label=f"chance ({chance_zs:.4f})")
        ax.set_xticks(xd)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Top-1 / ACC")
        ax.set_title("(d) Small-world vs random-sparse (both ρ = 0.125, "
                     "both engram)", fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=7.5)
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plot_path = Path("experiments/plots/step12a_royal_pedigrees.png")
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=110)
        plt.close()
        print(f"\nPlot saved: {plot_path}")
        tracker.log_artifact(plot_path)
    except ImportError:
        print("\n(matplotlib not available — skipping plot)")

    # --------------------------------------------- final W&B dump + summary
    ZS_SCALARS = ("top1", "top1_pure", "top1_proj", "cos", "coverage",
                  "top1_cov", "top1_uncov", "alpha", "alpha_cov",
                  "alpha_uncov", "conf", "ratio")
    for name, r in results.items():
        for key, z in r["zs"].items():
            log = {f"zs/t{key}/{name}/{f}": z[f][0] for f in ZS_SCALARS}
            log.update({f"zs/t{key}/{name}/{f}_std": z[f][1]
                        for f in ZS_SCALARS})
            for rel in rels:
                for f in ("top1", "coverage", "top1_cov"):
                    log[f"zs/t{key}/{name}/rel_{rel}_{f}"] = \
                        z["by_rel"][rel][f][0]
            tracker.log(log)
        for k in range(K):
            for j in range(K):
                tracker.log({f"continual/{name}/R_{k + 1}_{j + 1}":
                             float(r["R"][k, j])})
        if "gate_gamma" in r:
            tracker.log({f"gate/{name}/gamma": r["gate_gamma"][0],
                         f"gate/{name}/tau": r["gate_tau"][0]})
    tracker.log({"chance/zs": chance_zs, "chance/r_probe": chance_r,
                 "budget/engram_floats": budget,
                 "budget/hebbian_floats": hebb_budget,
                 "timing/total_seconds": time.time() - t_start})
    tracker.finish()

    def last_stage_mean(a) -> float:
        row = np.asarray(a, dtype=float)[-1, :]
        row = row[~np.isnan(row)]
        return float(np.mean(row)) if row.size else float("nan")

    summary = {
        "chance": {"zs": chance_zs, "r_probe": chance_r},
        "headline_context": headline_ctx,
        "budget": {"engram": budget, "hebbian": hebb_budget},
        "models": {
            n: {"active_params": r["active_params"], "rho": r["rho"],
                "memory_floats": r["memory_floats"],
                "val_mse": r["val_mse"][0],
                "zs_top1": r["zs"][hkey]["top1"][0],
                "zs_top1_cov": r["zs"][hkey]["top1_cov"][0],
                "zs_coverage": r["zs"][hkey]["coverage"][0],
                "zs_by_rel_top1": {rel: r["zs"][hkey]["by_rel"][rel]["top1"][0]
                                   for rel in rels},
                "acc": r["acc"][0], "bwt": r["bwt"][0],
                "r_last_stage": last_stage_mean(r["R"])}
            for n, r in results.items()},
    }
    results_root.mkdir(parents=True, exist_ok=True)
    (results_root / "summary.json").write_text(json.dumps(
        to_jsonable(summary), indent=1))
    print(f"Summary written: {results_root / 'summary.json'}")

    elapsed = time.time() - t_start
    print(f"\nElapsed: {elapsed:.1f}s "
          f"({'DEMO' if demo else 'FULL'} run)")
    if demo:
        assert elapsed < 60.0, f"demo took {elapsed:.1f}s, budget 60s"
    print("\n✓ Experiment complete.")


if __name__ == "__main__":
    import sys
    demo = "--demo" in sys.argv
    main(CONFIG_PATH, demo=demo)
