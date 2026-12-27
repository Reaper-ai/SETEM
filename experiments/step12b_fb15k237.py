# experiments/step12b_fb15k237.py
"""Step 12b: real FB15k-237, K=5 continual tasks, relation-conditioned TEM.

Stages 1-11 proved SW-ETEM on synthetic grids, family trees and WN18RR
(11 relations). Stage 12b scales to a LARGER real multi-relational
knowledge graph AND conditions the state update on the observed relation:

Data (src/data/fb15k237_continual.py)
  FB15k-237 (14,541 entities, 237 relations, 272,115 train triples) is
  partitioned by BFS frontier expansion into K=5 DISJOINT connected
  induced subgraphs (~1,000 entities each). Every triple becomes two
  DIRECTED edges (237 relations x {fwd, inv} = 474 directed relations)
  and walks add a `jump_reset` teleport (p_jump). 15% of each task's
  pairs are held out (BOTH directions) while non-bridge (Tarjan), so
  every held-out (u, v) keeps an ALTERNATE train path. Node observations
  are seeded i.i.d. 64-dim vectors from one global pool. Every walk step
  carries its directed relation id (`make_walk_labeled`).

Relation-conditioned recurrence (Stage 12b, src/models/tem_core.py)
  TEMCore(relation_mode=..., n_relations=475) — 475 = 474 directed
  relations + the `jump_reset` teleport operator. On every state update
  the recurrent operator becomes a per-relation W_r:
    "factorized" (config default)  W_r = S ⊙ (U diag(v_r) Vᵀ), rank 64
                                   -> 2·256·64 + 475·64 = 63,168 params
    "full" (ablation arm)          W_r = S ⊙ W_rel[r] dense
                                   -> 475·256² = 30,812,160 params (488x)
  Convention: the relation passed at step t is the INCOMING edge of node
  t (walk entry nodes and jump_reset teleports use id 474, so the model
  learns an explicit "entry/teleport" operator that can gate history).
  Baselines (gru_ewc, transformer_replay, hopfield_transformer) are
  relation-blind by architecture — observations only, as in Stages 10-11.

Queries (guided-path zero-shot link prediction, Stage-9 protocol)
  For every held-out directed edge (u, v): shortest train path
  u -> w1 -> ... -> p -> v, prefix [u, ..., p] (the held-out edge is
  NEVER walked), targets = held-out successors of p, merged by identical
  prefix. The context walk binds the task train graph WITH per-step
  relations, then each query replays its prefix (with per-step relations,
  bind=False) and reads the trained gated formula. Scored by cosine
  argmin over the task's ~1,000 observations.

Benchmark (8 arms x 5 seeds, one sequential run per model x seed)
  7 required arms (sw_etem, engram_tem, random_sparse_etem, vanilla_tem,
  gru_ewc, transformer_replay, hopfield_transformer) + sw_etem_full, the
  factorization ablation (identical to sw_etem except relation_mode
  "full"): isolates the low-rank W_r at fixed everything else.
  Continual E0 -> ... -> E4, no replay: after stage k, probe every task
  j with a frozen-weight walk (t=eval_context_length) and its held-out
  link queries -> R[k][j]; ACC = mean_j R[4][j], BWT = 1/(K-1) sum_j
  (R[4,j] - R[j,j]). Probes snapshot/restore the bound memory.
  Zero-shot LINKS pooled over all 5 tasks after the final stage, t_ctx in
  {100, 200, 400} on the task train graph only.

Budget parity (asserted at run time)
  sw_etem = engram_tem = random_sparse_etem = sw_etem_full =
  hopfield_transformer = transformer_replay = engram_slots·(n_g+n_x) =
  81,920 floats; vanilla_tem Hebbian M = n_g·n_x = 16,384 (different
  memory type, reported); gru_ewc = 0. Relation parameters are learned
  WEIGHTS (like W_a), not episodic memory, reported in a separate
  `rel params` column — plus asserted against the exact formulas.

Checkpointing (long local runs)
  Every arm x seed writes results/<variant>_seed<seed>/ckpt_stage{k}.pt
  after each stage (model + optimizer + memory + ewc + replay + R) and
  results.json on completion; a re-run skips completed (variant, seed)
  pairs and resumes mid-model from the highest checkpoint.

Run `main(config_path, demo=True)` for a <60 s smoke run (mock graph, all
8 arms, 1 seed, W&B disabled) that also verifies checkpoint resumption.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

CONFIG_PATH = "configs/exp12b_fb15k237.yaml"

# ------------------------------------------------------------- arm families
GRU_ARMS = {"gru_ewc"}
TF_ARMS = {"transformer_replay"}
SEQ_ARMS = GRU_ARMS | TF_ARMS              # forward_sequence interface
HOP_ARM = "hopfield_transformer"
EWC_ARM = "gru_ewc"
REPLAY_ARM = "transformer_replay"
FULL_ARM = "sw_etem_full"                  # relation_mode="full" ablation
STATE_ARMS = {"sw_etem", "engram_tem", "random_sparse_etem", "vanilla_tem",
              HOP_ARM, FULL_ARM}
# TEMCore arms that actually carry the relation pathway (all except HOP)
REL_ARMS = {"sw_etem", "engram_tem", "random_sparse_etem", "vanilla_tem",
            FULL_ARM}
# arms whose external memory is held to the SAME float budget
BUDGET_ARMS = {"sw_etem", "engram_tem", "random_sparse_etem", HOP_ARM,
               REPLAY_ARM, FULL_ARM}
ARM_COLORS = {
    "sw_etem": "#4CAF50",
    "engram_tem": "#00BCD4",
    "random_sparse_etem": "#CDDC39",
    "vanilla_tem": "#FFC107",
    "gru_ewc": "#FF5722",
    "transformer_replay": "#9C27B0",
    "hopfield_transformer": "#3F51B5",
    "sw_etem_full": "#00695C",
}


def main(config_path: str = CONFIG_PATH, demo: bool = False) -> None:
    import sys
    sys.path.insert(0, ".")

    import numpy as np
    import torch
    import torch.nn.functional as F

    from src.data.fb15k237_continual import FB15k237Continual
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

    # GPU placement: model tensors follow .to(device); data rows move
    # where they enter the model. CPU numerics are unchanged (bit-
    # identity vs the CPU-era checkpoints holds); GPU runs differ only
    # by float reduction order.
    from src.utils.device import get_device, place
    device = get_device()

    if demo:  # <60 s smoke run: mock graph, tiny budget, 1 seed, no W&B
        exp["seeds"] = [42]
        exp["data"].update(use_mock_graph=True, entities_per_task=120,
                           n_train_trajectories=2, n_val_trajectories=1,
                           traj_length=10, holdout_frac=0.03,
                           max_prefix_len=4)
        exp["topology"]["n_random_controls"] = 2
        exp["training"]["n_epochs"] = 1
        exp["zeroshot"].update(context_lengths=[20], headline_context=20)
        exp["continual"].update(schedule=[0, 1], eval_context_length=20)
        exp["results_dir"] = "results/stage12b_fb15k237_demo"
        wandb_config = {**wandb_config, "mode": "disabled"}
        if Path(exp["results_dir"]).exists():
            shutil.rmtree(exp["results_dir"])     # deterministic demo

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
    hop_cfg, cm_cfg = exp["hopfield"], exp["continual_methods"]
    seeds = exp["seeds"]
    schedule = cl_cfg["schedule"]
    ctx_lengths = zs_cfg["context_lengths"]
    headline_ctx = zs_cfg["headline_context"]
    rel_rank = int(tem_cfg.get("rel_rank", 64))
    rel_mode_default = tem_cfg.get("relation_mode", "factorized")
    results_dir = Path(exp["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    dataset = FB15k237Continual(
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
    # relation vocabulary: 237 x {fwd, inv} = 474 directed + jump_reset
    n_directed = int(dataset.metadata["n_directed_relations"])
    JUMP_ID = n_directed                    # walk entry / teleport operator
    N_MODEL_REL = n_directed + 1

    def incoming_rels(step_rels: list[int]) -> list[int]:
        """in[i] = relation of the edge INTO node i (length preserved).

        `step_rels[i]` is the relation of step i -> i+1 with a -1
        sentinel at the end; the entry node and every jump_reset teleport
        get JUMP_ID (an unobserved incoming edge).
        """
        return [JUMP_ID] + [JUMP_ID if r < 0 else int(r)
                            for r in step_rels[:-1]]

    def prefix_rels(task, prefix: list[int]) -> list[int]:
        """Incoming relations of a guided prefix (train-path edges only)."""
        out = [JUMP_ID]
        for i in range(1, len(prefix)):
            out.append(int(task.rel_of[(prefix[i - 1], prefix[i])]))
        return out

    train_by_task = {
        k: [(tasks[k].obs[tr].to(device), incoming_rels(rl.tolist()))
            for tr, rl in zip(tasks[k].train_trajectories,
                              tasks[k].train_traj_rels)]
        for k in schedule
    }
    # validation walks of every scheduled task — Stage-8 protocol
    val_by_task = {
        k: [(tasks[k].obs[tr].to(device), incoming_rels(rl.tolist()))
            for tr, rl in zip(tasks[k].val_trajectories,
                              tasks[k].val_traj_rels)]
        for k in schedule
    }
    queries = [t.queries for t in tasks]

    # pooled chance = mean over queries of |targets| / n_entities(task)
    chance = float(np.mean(
        [len(q.targets) / n_nodes[k]
         for k in schedule for q in queries[k]]))

    print(f"\nData: FB15k-237 {dataset.metadata['source']} — "
          f"{dataset.metadata['n_entities_total']} entities, "
          f"{dataset.metadata['n_relations']} relations "
          f"({n_directed} directed + jump_reset), {len(schedule)} tasks x "
          f"{n_nodes[0]} entities  [built in "
          f"{dataset.metadata['build_seconds']}s]")
    print(f"  holdout {dataset.metadata['heldout_frac_actual']:.1%} "
          f"-> {dataset.metadata['queries_total']} guided-path queries "
          f"(prefix {dataset.metadata['mean_prefix_len']}, "
          f"targets {dataset.metadata['mean_targets_per_query']}, "
          f"dropped>max: {dataset.metadata['queries_dropped_too_long']})")
    print(f"  relation pathway: relation_mode={rel_mode_default}, "
          f"rel_rank={rel_rank}, n_relations={N_MODEL_REL} "
          f"({n_directed} directed + jump_reset id {JUMP_ID})")
    print(f"Arms = {[v['name'] for v in exp['variants']]}")
    print(f"seeds = {seeds}   R-probe schedule = E{schedule[0]}"
          f"->E{schedule[-1]}, t_ctx = {ctx_lengths} "
          f"(headline {headline_ctx})")
    print(f"Chance Top-1 = {chance:.4f}   rho target = "
          f"{exp['topology']['k'] / n_g:.3f}   "
          f"results -> {results_dir}")

    # ---------------------------------------------------------------- masks
    _mask_cache: dict = {}

    def build_mask(kind: str, seed: int):
        # deterministic per (kind, seed): build ONCE and reuse across
        # pass 1 / resume test / pass 2 (saves ~20 s in the demo)
        key = (kind, int(seed))
        if key in _mask_cache:
            return _mask_cache[key]
        if kind in ("dense", "none"):
            out = (None, {"mask_density": 1.0})
        elif kind == "random":
            m = erdos_renyi_mask(n_g, exp["topology"]["k"], seed=seed)
            out = (m, {"mask_density": float(m.sum() / m.numel())})
        elif kind == "small_world":
            res = SmallWorldTopology(
                n=n_g, k=exp["topology"]["k"], beta=exp["topology"]["beta"],
                seed=seed,
                n_random_controls=exp["topology"]["n_random_controls"],
            ).generate()
            out = (res.mask, {
                "mask_density": float(res.mask.sum() / res.mask.numel()),
                "sigma_sw": res.sigma_sw, "omega": res.omega, "swi": res.swi,
                "avg_degree": res.avg_degree,
            })
        else:
            raise ValueError(f"Unknown topology: {kind}")
        _mask_cache[key] = out
        return out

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
        """Copy of the bound memory, so probes cannot perturb training.

        Neither EngramHopfield nor HebbianMemory is an nn.Module, so their
        state is NOT in state_dict — checkpoints must carry it separately.
        """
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
        return variant["name"] in SEQ_ARMS

    def step_forward(model, name: str, x, bind: bool, r: int | None = None):
        """forward() dispatch: only TEMCore arms take a relation id."""
        if name in REL_ARMS:
            return model.forward(x, bind=bind, rel_id=r)
        return model.forward(x, bind=bind)

    def build_model(variant: dict, mask, seed: int):
        torch.manual_seed(seed)
        name = variant["name"]
        if name in GRU_ARMS:
            return GRUBaseline(n_x=n_x, hidden_dim=bas_cfg["hidden_dim"])
        if name in TF_ARMS:
            # walks reach 401 tokens (+ an <=8 prefix), size PE for it
            return TransformerBaseline(
                n_x=n_x, d_model=bas_cfg["d_model"], nhead=bas_cfg["nhead"],
                num_layers=bas_cfg["num_layers"],
                max_seq_len=bas_cfg.get("max_seq_len", 512),
            )
        if name == HOP_ARM:
            # d_model = n_g -> slot n_p = n_g + n_x -> budget parity.
            # Relation-blind: no rel_id in its interface (Stage 10-11
            # baseline behaviour), so n_relations stays 0.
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
            # Stage 12b: relation-conditioned recurrence (the ablation
            # arm sw_etem_full overrides the config default "factorized")
            relation_mode=variant.get("relation_mode", rel_mode_default),
            n_relations=N_MODEL_REL,
            rel_rank=rel_rank,
        )

    def active_params(model, variant: dict) -> tuple[int, float, int]:
        """(active parameters, rho, relation-pathway parameters).

        Dead W_a entries do not count; the "full" arm's masked-out dense
        W_r entries are dead too (factorized W_r has none — S is applied
        on the fly).
        """
        name = variant["name"]
        rel_p = int(model.relation_param_count()) if name in REL_ARMS else 0
        total = sum(p.numel() for p in model.parameters())
        if not hasattr(model, "S"):        # GRU / Transformer baselines
            return int(total), 1.0, 0
        active_wa = float(model.S.sum().item())
        rho = active_wa / (n_g * n_g)
        dead = n_g * n_g - active_wa
        if getattr(model, "W_rel", None) is not None:
            dead += int(model.W_rel.shape[0]) * (n_g * n_g - active_wa)
        return int(total - dead), rho, rel_p

    # ------------------------------------------------- train / eval helpers
    def _gru_seq_loss(m, s):
        preds, _ = m.forward_sequence(s)
        return F.mse_loss(preds[:-1], s[1:])

    def train_stage(model, name: str, pairs, opt, ewc=None,
                    replay=None, epoch_cb=None) -> float:
        """Train one continual stage (replay mixed in / EWC penalty on).

        TEMCore arms see (observation, incoming-relation) pairs and pass
        rel_id on every step; baselines consume observations only.
        """
        r_cfg = cm_cfg["replay"]
        state_arm = name in STATE_ARMS
        gru = name in GRU_ARMS
        last_loss = 0.0
        for ep in range(tr_cfg["n_epochs"]):
            model.train()
            epoch_loss = 0.0
            ep_preds, ep_tgts = [], []
            for obs, rels in pairs:
                opt.zero_grad()
                if state_arm:
                    if name == HOP_ARM:
                        # teacher-forced one-pass (O(L) instead of O(L^2))
                        preds = model.forward_sequence(obs)
                        loss = (F.mse_loss(preds[:-1], obs[1:])
                                if tem_cfg["full_sequence_loss"]
                                else F.mse_loss(preds[-2], obs[-1]))
                        if epoch_cb is not None:
                            ep_preds.append(preds[:-1].detach())
                            ep_tgts.append(obs[1:].detach())
                    else:
                        model.reset_state()
                        total = torch.zeros(1, device=device)
                        last_t = None
                        for t in range(len(obs) - 1):
                            out = step_forward(model, name, obs[t], True,
                                               int(rels[t]))
                            last_t = F.mse_loss(out.x_pred, obs[t + 1])
                            if epoch_cb is not None:
                                ep_preds.append(out.x_pred.detach())
                                ep_tgts.append(obs[t + 1].detach())
                            total = total + last_t
                        loss = (total / (len(obs) - 1)
                                if tem_cfg["full_sequence_loss"] else last_t)
                else:
                    if gru:
                        preds, _ = model.forward_sequence(obs)
                    else:
                        preds = model.forward(obs).prediction
                    loss = F.mse_loss(preds[:-1], obs[1:])
                    if epoch_cb is not None:
                        ep_preds.append(preds[:-1].detach())
                        ep_tgts.append(obs[1:].detach())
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
            last_loss = epoch_loss / len(pairs)
            if epoch_cb is not None:
                epoch_cb(ep, last_loss, ep_preds, ep_tgts)
        return last_loss

    def evaluate_val(model, variant: dict, max_trajectories=None,
                     return_top1=False):
        """Next-observation MSE/cos / optional Top-1 on val walks."""
        name = variant["name"]
        baseline = is_baseline(variant)
        mse = cos = top1 = n = 0
        model.eval()
        with torch.no_grad():
            for k in schedule:
                use = (val_by_task[k][:max_trajectories]
                       if max_trajectories else val_by_task[k])
                for obs, rels in use:
                    if baseline:
                        if name in GRU_ARMS:
                            preds, _ = model.forward_sequence(obs)
                            preds = preds[:-1]
                        else:
                            preds = model.forward(obs).prediction[:-1]
                        tgts = obs[1:]
                    else:
                        model.reset_memory()
                        if name == HOP_ARM:
                            preds = model.forward_sequence(obs)[:-1]
                            tgts = obs[1:]
                        else:
                            model.reset_state()
                            pp, tt = [], []
                            for t in range(len(obs) - 1):
                                out = step_forward(model, name, obs[t], True,
                                                   int(rels[t]))
                                pp.append(out.x_pred)
                                tt.append(obs[t + 1])
                            preds, tgts = torch.stack(pp), torch.stack(tt)
                    mse += F.mse_loss(preds, tgts).item()
                    cos += F.cosine_similarity(
                        preds, tgts, dim=-1).mean().item()
                    if return_top1:
                        top1 += top1_from_obs(
                            preds, tgts, tasks[k].obs.to(device))
                    n += 1
        if return_top1:
            return mse / n, cos / n, top1 / n
        return mse / n, cos / n

    # ---------------------------------------------------------- query engine
    def run_queries(model, variant: dict, task: int,
                    nodes: list[int], step_rels: list[int]) -> list[dict]:
        """Bind the context walk (with per-step relations), run every
        held-out link query of `task`.

        TEMCore arms receive the incoming relation of every walk step and
        of every prefix step; baselines replay observations only.
        """
        name = variant["name"]
        obs_task = tasks[task].obs.to(device)
        walk_obs = obs_task[nodes]
        in_rels = incoming_rels(step_rels)
        walk_edges = set(zip(nodes[:-1], nodes[1:]))
        baseline = is_baseline(variant)
        rows = []

        with torch.no_grad():
            h_walk = None
            if name in STATE_ARMS:
                model.reset_memory()
                if name == HOP_ARM:
                    model.bind_sequence(walk_obs)     # one encode, causal
                else:
                    for x, r in zip(walk_obs, in_rels):
                        step_forward(model, name, x, True, r)
            elif name in GRU_ARMS:
                # stream the walk ONCE; queries continue from h_walk
                _, h_walk = model.forward_sequence(walk_obs)
                h_walk = h_walk.view(1, 1, -1)

            for q in queries[task]:
                prefix = q.prefix
                depth = len(prefix)
                prefix_obs = obs_task[prefix]

                if name in STATE_ARMS:
                    # --- guided: replay the ground-truth prefix
                    model.reset_state()
                    out = None
                    pre_in = (prefix_rels(tasks[task], prefix)
                              if name in REL_ARMS else None)
                    for i, x in enumerate(prefix_obs):
                        out = step_forward(
                            model, name, x, False,
                            pre_in[i] if pre_in is not None else None)
                    x_read = out.x_pred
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
                    alpha = conf = float("nan")
                    ratio = 1.0
                else:                                   # transformer
                    seq = torch.cat([walk_obs, prefix_obs], dim=0)
                    x_read = model.forward(seq).prediction[-1]
                    alpha = conf = float("nan")
                    ratio = 1.0

                _, hit, cos = score(x_read, q.targets, obs_task)
                rows.append({
                    "depth": depth,
                    "hit": hit, "cos": cos,
                    "covered": any((prefix[-1], t) in walk_edges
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
            nodes, step_rels = dataset.make_walk_labeled(
                k, t_ctx, walk_seed(k, t_ctx, seed))
            rows += run_queries(model, variant, k, nodes, step_rels)
        return summarise(rows)

    def evaluate_r(model, variant: dict, task: int, seed: int) -> dict:
        """Continual probe: held-out link accuracy on task `task`."""
        t_ctx = cl_cfg["eval_context_length"]
        nodes, step_rels = dataset.make_walk_labeled(
            task, t_ctx, walk_seed(task, t_ctx, seed))
        return summarise(run_queries(model, variant, task, nodes, step_rels))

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

    def load_run(d: Path) -> dict | None:
        try:
            run = json.loads((d / "results.json").read_text())
            run["zs"] = {int(t): v for t, v in run["zs"].items()}
            return run
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            return None

    def run_one(variant: dict, seed: int, d: Path, mask, minfo) -> dict:
        """Train (or resume) one arm x seed, then evaluate; save results.

        ckpt_stage{k}.pt is written after every stage k (model + optimizer
        + memory + ewc + replay + R so far), results.json marks the run
        complete.
        """
        name = variant["name"]
        d.mkdir(parents=True, exist_ok=True)
        model = build_model(variant, mask, seed)
        place(model, device)             # params + memory state -> device
        opt = torch.optim.Adam(model.parameters(), lr=tr_cfg["lr"])

        ewc = (EWCRegularizer(lam=float(cm_cfg["ewc"]["lambda"]))
               if name == EWC_ARM else None)
        replay = None
        if name == REPLAY_ARM:
            # the exact float budget of the engram memory it replaces
            budget = tem_cfg["engram_slots"] * (n_g + n_x)
            floats_per_seq = int(train_by_task[schedule[0]][0][0].numel())
            replay = ReservoirReplayBuffer(max_floats=budget,
                                           floats_per_seq=floats_per_seq,
                                           seed=seed)

        K = len(schedule)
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

        t_train = t_probe = 0.0
        curve = TrainingCurveLogger(
            tracker, name, seed,
            epochs_per_stage=int(tr_cfg['n_epochs']),
            start_stage=start_stage)
        for k in range(start_stage, K):
            pairs = train_by_task[schedule[k]]
            t_ph = time.time()
            def epoch_cb(ep, loss, ep_preds, ep_tgts, _k=k):
                bank = tasks[schedule[_k]].obs.to(device)
                tp = (top1_from_obs(torch.cat(ep_preds),
                                    torch.cat(ep_tgts), bank)
                      if ep_preds else None)
                snap = snapshot_memory(model)
                v = evaluate_val(model, variant, max_trajectories=2,
                                 return_top1=True)
                restore_memory(model, snap)
                curve.record_val(_k, epoch=ep, val_mse=v[0], val_cos=v[1],
                                 val_top1=v[2])
                curve.record_epoch(_k, ep, train_loss=loss,
                                   train_top1=tp)
            stage_losses.append(train_stage(model, name, pairs, opt,
                                            ewc=ewc, replay=replay,
                                            epoch_cb=epoch_cb))
            t_train += time.time() - t_ph
            t_ph = time.time()
            # --- continual bookkeeping AFTER the stage
            if ewc is not None:
                obs_seqs = [o for o, _ in pairs]
                fisher = empirical_diagonal_fisher(model, obs_seqs,
                                                   _gru_seq_loss)
                ewc.consolidate(model, fisher)
            if replay is not None:
                replay.add([o for o, _ in pairs])
            # --- R probes (snapshot/restore bound memory)
            model.eval()
            mem_before = snapshot_memory(model)
            for j, env_j in enumerate(schedule):
                R[k, j] = evaluate_r(model, variant, env_j, seed)["top1"]
            restore_memory(model, mem_before)
            curve.record_stage(k, r_row=list(R[k]),
                               acc=float(np.mean(R[k])),
                               bwt=(float(R[k, k - 1] - R[k - 1, k - 1])
                                    if k > 0 else None))
            t_probe += time.time() - t_ph
            if hasattr(model, "reset_state"):
                model.reset_state()
            torch.save({"next_stage": k + 1, "variant": name, "seed": seed,
                        "model": model.state_dict(), "opt": opt.state_dict(),
                        "memory": snapshot_memory(model), "R": R,
                        "stage_losses": stage_losses,
                        "ewc": ewc.state_dict() if ewc is not None else None,
                        "replay": (replay.state_dict()
                                   if replay is not None else None)},
                       d / f"ckpt_stage{k + 1}.pt")

        # --- validation (online binding, reset per trajectory)
        t_ph = time.time()
        val_mse, val_cos = evaluate_val(model, variant)
        t_val = time.time() - t_ph
        # --- zero-shot link eval over the held-out edges (pooled)
        t_ph = time.time()
        zs = {t: evaluate_zs(model, variant, t, seed) for t in ctx_lengths}
        t_zs = time.time() - t_ph

        params = sum(p.numel() for p in model.parameters())
        act, rho, rel_p = active_params(model, variant)
        if replay is not None:
            mem_floats = int(replay.max_floats)
        elif hasattr(model, "memory"):
            mem = model.memory
            mem_floats = int(mem.E.numel() if hasattr(mem, "E")
                             else mem.M.numel())
        else:
            mem_floats = 0
        run = {"params": params, "active_params": act, "rho": rho,
               "rel_params": rel_p, "mask_info": minfo,
               "memory_floats": mem_floats, "R": R, "zs": zs,
               "stage_losses": stage_losses,
               "val_mse": val_mse, "val_cos": val_cos,
               "acc": float(np.mean(R[-1, :])),
               "bwt": float(np.mean(
                   [R[-1, j] - R[j, j] for j in range(K - 1)]))}
        if not is_baseline(variant):
            run["gate_gamma"] = float(model.gate_gamma.item())
            run["gate_tau"] = float(model.gate_tau.item())

        z_h = zs[headline_ctx]
        curve.record_stage(K - 1, acc=run["acc"], bwt=run["bwt"],
                           zs_top1=z_h["top1"], zs_cov=z_h["coverage"],
                           extra={"val_mse": val_mse,
                                  "val_cos": val_cos})
        curve.attach(run)
        (d / "results.json").write_text(
            json.dumps(to_jsonable(run), indent=1))

        z_head = zs[headline_ctx]
        print(f"  {name:20s} seed={seed} "
              f"loss={stage_losses[-1]:.3f} "
              f"valMSE={val_mse:.3f} valCos={val_cos:.3f} "
              f"ZS(t={headline_ctx}) top1={z_head['top1']:.4f} "
              f"|cov={z_head['top1_cov']:.4f} "
              f"cov={z_head['coverage']:.3f} "
              f"ACC={run['acc']:.4f} BWT={run['bwt']:+.4f} "
              f"rel={rel_p} mem={mem_floats} "
              f"[tr={t_train:.1f}s probe={t_probe:.1f}s "
              f"val={t_val:.1f}s zs={t_zs:.1f}s]")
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

    # ------------------------------------------------------------ run all
    variants = exp["variants"]

    def agg(vals):
        vals = [v for v in vals if not np.isnan(v)]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (
            float("nan"), float("nan"))

    ZS_SCALARS = ["top1", "cos", "coverage", "top1_cov", "top1_uncov",
                  "alpha", "conf", "ratio"]

    def run_all() -> tuple[dict, int]:
        """Run every incomplete (variant, seed); return (results, n_run)."""
        results: dict[str, dict] = {}
        n_run = 0
        for variant in variants:
            name = variant["name"]
            if is_baseline(variant) or variant.get("topology") in (None,
                                                                   "none"):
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
                t0 = time.time()
                seed_runs.append(run_one(variant, seed, d, mask, minfo))
                n_run += 1
                print(f"    ({time.time() - t0:.1f}s)")

            # ------------------------------------------------ aggregate
            results[name] = {
                "variant": variant,
                "params": seed_runs[0]["params"],
                "active_params": seed_runs[0]["active_params"],
                "rho": seed_runs[0]["rho"],
                "rel_params": seed_runs[0]["rel_params"],
                "memory_floats": seed_runs[0]["memory_floats"],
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
            if "gate_gamma" in seed_runs[0]:
                results[name]["gate_gamma"] = agg(
                    [r["gate_gamma"] for r in seed_runs])
                results[name]["gate_tau"] = agg(
                    [r["gate_tau"] for r in seed_runs])

            z = results[name]["zs"][headline_ctx]
            tracker.log({
                f"model/{name}/params": results[name]["params"],
                f"model/{name}/active_params":
                    results[name]["active_params"],
                f"model/{name}/rel_params": results[name]["rel_params"],
                f"model/{name}/memory_floats":
                    results[name]["memory_floats"],
                f"model/{name}/rho": results[name]["rho"],
                f"model/{name}/val_mse": results[name]["val_mse"][0],
                f"model/{name}/val_cos": results[name]["val_cos"][0],
                f"model/{name}/acc": results[name]["acc"][0],
                f"model/{name}/bwt": results[name]["bwt"][0],
                f"model/{name}/zs_top1": z["top1"][0],
                f"model/{name}/zs_top1_cov": z["top1_cov"][0],
                f"model/{name}/zs_coverage": z["coverage"][0],
            })
        return results, n_run

    # ------------------------------------------------------- execute passes
    print("\n--- pass 1 ---")
    results, n_run = run_all()
    n_expected = len(variants) * len(seeds)
    print(f"pass 1 executed {n_run}/{n_expected} model-seeds")

    if demo:
        # --- checkpoint-resumption verification -------------------------
        # (i) stage-level resume: delete one results.json (ckpts remain),
        #     rerun -> must reload model/optimizer/memory and re-evaluate.
        tgt = next(v for v in variants if v["name"] == "sw_etem")
        tgt_dir = results_dir / "sw_etem_seed42"
        orig = results["sw_etem"]
        (tgt_dir / "results.json").unlink()
        print("\n--- resume test: deleted sw_etem_seed42/results.json, "
              "rerunning (must RESUME from ckpt_stage2, no retraining) ---")
        mask, minfo = build_mask(tgt["topology"], seeds[0])
        rerun = run_one(tgt, 42, tgt_dir, mask, minfo)
        assert np.allclose(np.asarray(rerun["R"]),
                           np.asarray(orig["R"])), \
            "resumed R must match the original run"
        assert abs(rerun["val_mse"] - orig["val_mse"][0]) < 1e-9, \
            "re-evaluated val MSE must match (weights restored exactly)"
        # (ii) full second pass: every (variant, seed) must be skipped.
        print("\n--- pass 2 (all complete -> must skip everything) ---")
        _, n_run2 = run_all()
        assert n_run2 == 0, f"resumption failed: {n_run2} re-executions"
        print(f"✓ checkpoint resumption verified: pass 2 re-executed "
              f"{n_run2} model-seeds")

    # ------------------------------------- budget parity (core fairness claim)
    budget = tem_cfg["engram_slots"] * (n_g + n_x)
    hebb_budget = n_g * n_x
    print("\n" + "=" * 96)
    print("  MEMORY BUDGET PARITY — every engram-budget arm holds "
          "identical episodic float budgets")
    print("  " + "-" * 92)
    got = {a: results[a]["memory_floats"] for a in sorted(BUDGET_ARMS)}
    assert all(v == budget for v in got.values()), \
        f"budget mismatch {got} != {budget}"
    assert results["gru_ewc"]["memory_floats"] == 0, \
        "gru_ewc must have no memory"
    assert results["vanilla_tem"]["memory_floats"] == hebb_budget, \
        "vanilla_tem Hebbian M must be n_g x n_x"
    print(f"  budget = {budget:6d} floats "
          f"(= {tem_cfg['engram_slots']} slots x "
          f"({n_g}+{n_x}))  "
          + "  ".join(f"{a}={v}" for a, v in got.items()) + "  ✓")
    print(f"  vanilla_tem Hebbian M = {hebb_budget} floats "
          f"(= {n_g}x{n_x}, different memory type — reported, outside the "
          f"parity set)  ✓   gru_ewc = 0  ✓")
    print("=" * 96)

    # ------------------------- relation-pathway parameter parity (Stage 12b)
    fact_rel = 2 * n_g * rel_rank + N_MODEL_REL * rel_rank
    full_rel = N_MODEL_REL * n_g * n_g
    print("\n" + "=" * 96)
    print("  RELATION-PATHWAY PARAMETERS — learned weights (like W_a), "
          "NOT episodic memory")
    print("  " + "-" * 92)
    for arm in sorted(REL_ARMS):
        want = full_rel if arm == FULL_ARM else fact_rel
        got_p = results[arm]["rel_params"]
        assert got_p == want, f"{arm}: rel params {got_p} != {want}"
        print(f"  {arm:20s} relation_mode="
              f"{results[arm]['variant'].get('relation_mode', rel_mode_default):11s}"
              f" rel_params={got_p:>10d}  "
              f"(expect {'full-rank' if arm == FULL_ARM else f'rank-{rel_rank}'}"
              f" = {want})  ✓")
    for arm in ("gru_ewc", "transformer_replay", HOP_ARM):
        assert results[arm]["rel_params"] == 0, f"{arm} must be relation-blind"
        print(f"  {arm:20s} relation-blind (baseline)      "
              f"rel_params={results[arm]['rel_params']}  ✓")
    print(f"  factorization compression = {full_rel / fact_rel:.1f}x "
          f"({full_rel:,} -> {fact_rel:,} relation parameters)")
    print("=" * 96)

    # ------------------------------------------------------- summary tables
    def fmt(pair):
        if isinstance(pair, tuple):
            return f"{pair[0]:.4f}±{pair[1]:.4f}"
        return f"{float(pair):.4f}"

    K = len(schedule)
    hc = headline_ctx

    # --- Table 1: unified table (the Stage-12b deliverable)
    print("\n" + "=" * 134)
    print(f"  UNIFIED TABLE — FB15k-237 ({n_nodes[0]} entities/task, "
          f"K={K} disjoint tasks, holdout "
          f"{dataset.metadata['heldout_frac_actual']:.1%}, "
          f"{n_directed} directed relations + jump_reset), "
          f"{K}-stage continual (walk t={cl_cfg['eval_context_length']}), "
          f"ZS held-out links (t={hc}, pooled 5 tasks)")
    print("  " + "-" * 130)
    print(f"  {'Model':20s} {'Active Params':>13s} {'Rel Params':>11s} "
          f"{'Mem Floats':>10s} | {'Val MSE':>13s} | "
          f"{'ZS Link Top-1|cov':>21s} | {'Continual ACC':>14s} "
          f"{'BWT':>13s}")
    print("  " + "-" * 130)
    for name, r in results.items():
        z = r["zs"][hc]
        zs_cell = f"{fmt(z['top1'])}|{z['coverage'][0]:.3f}"
        print(f"  {name:20s} {r['active_params']:13d} {r['rel_params']:11d} "
              f"{r['memory_floats']:10d} | "
              f"{fmt(r['val_mse']):>13s} | {zs_cell:>21s} | "
              f"{fmt(r['acc']):>14s} {fmt(r['bwt']):>13s}")
    print("  " + "-" * 130)
    print(f"  {'chance':20s} {'-':>13s} {'-':>11s} {'-':>10s} | "
          f"{'-':>13s} | {f'{chance:.4f} (mean|tgts|/n)':>21s} | "
          f"{chance:14.4f} {'0.000':>13s}")
    print("  Active Params = total − (n_g² − mask entries) − masked-out "
          "dense W_r entries; ρ = kept W_a entries / n_g².")
    print("  Rel Params = relation pathway (rank-64 factorized "
          f"{fact_rel:,} / full-rank {full_rel:,}); learned weights, not "
          "episodic memory.")
    print("  Mem Floats = external episodic budget (engram slots × "
          "(n_g+n_x) / replay cap; Hebbian M for vanilla_tem; 0 = stateless).")
    print("  ZS Link Top-1|cov pools the held-out-edge queries of all 5 "
          "tasks (never walked); ACC/BWT come from R[k][j].")
    print("=" * 134)

    tracker.log_table(
        "table/unified",
        ["Model", "Active Params", "Rel Params", "Memory Floats",
         "Val MSE", f"ZS Link Top-1|cov t{hc}", "Continual ACC", "BWT"],
        [[n, r["active_params"], r["rel_params"], r["memory_floats"],
          round(r["val_mse"][0], 4),
          f"{round(r['zs'][hc]['top1'][0], 4)}"
          f"|{round(r['zs'][hc]['top1_cov'][0], 4)}",
          round(r["acc"][0], 4), round(r["bwt"][0], 4)]
         for n, r in results.items()],
    )

    # --- Table 2: small-world vs random-sparse contrast (pattern effect)
    sw, rs = results["sw_etem"], results["random_sparse_etem"]

    def dline(label, a, b):
        da, db = a[0], b[0]
        delta = da - db if not (np.isnan(da) or np.isnan(db)) else float("nan")
        print(f"  {label:52s} sw={fmt(a)}  rs={fmt(b)}  "
              f"Δ(sw−rs)={delta:+.4f}")
        return [round(da, 4), round(db, 4),
                round(delta, 4) if not np.isnan(delta) else None]

    print("\n" + "=" * 104)
    print("  SMALL-WORLD vs RANDOM-SPARSE CONTRAST — sw_etem vs "
          "random_sparse_etem (both ρ = 0.125, both engram)")
    print("  " + "-" * 100)
    c_rows = []
    for label, a, b in (
            (f"ZS Link Top-1 (t={hc})", sw["zs"][hc]["top1"],
             rs["zs"][hc]["top1"]),
            (f"ZS Link Top-1|cov (t={hc})", sw["zs"][hc]["top1_cov"],
             rs["zs"][hc]["top1_cov"]),
            (f"ZS Link coverage (t={hc})", sw["zs"][hc]["coverage"],
             rs["zs"][hc]["coverage"]),
            ("Val MSE", sw["val_mse"], rs["val_mse"]),
            ("Continual ACC", sw["acc"], rs["acc"]),
            ("BWT", sw["bwt"], rs["bwt"]),
    ):
        c_rows.append([label, *dline(label, a, b)])
    print("=" * 104)

    # --- Table 3: relation factorization contrast (the Stage-12b ablation)
    ff = results[FULL_ARM]

    def fline(label, a, b):
        da = a[0] if isinstance(a, tuple) else float(a)
        db = b[0] if isinstance(b, tuple) else float(b)
        delta = da - db if not (np.isnan(da) or np.isnan(db)) else float("nan")
        print(f"  {label:44s} factorized={fmt(a)}  full={fmt(b)}  "
              f"Δ(full−fact)={delta:+.4f}")
        return [round(da, 4), round(db, 4),
                round(delta, 4) if not np.isnan(delta) else None]

    print("\n" + "=" * 112)
    print("  RELATION-FACTORIZATION CONTRAST — sw_etem (rank-64 W_r) vs "
          "sw_etem_full (dense W_r), everything else identical")
    print("  " + "-" * 108)
    f_rows = []
    for label, a, b in (
            ("relation parameters (learned)", sw["rel_params"],
             ff["rel_params"]),
            ("active params", sw["active_params"], ff["active_params"]),
            (f"ZS Link Top-1 (t={hc})", sw["zs"][hc]["top1"],
             ff["zs"][hc]["top1"]),
            (f"ZS Link Top-1|cov (t={hc})", sw["zs"][hc]["top1_cov"],
             ff["zs"][hc]["top1_cov"]),
            ("Val MSE", sw["val_mse"], ff["val_mse"]),
            ("Continual ACC", sw["acc"], ff["acc"]),
            ("BWT", sw["bwt"], ff["bwt"]),
    ):
        f_rows.append([label, *fline(label, a, b)])
    print("  " + "-" * 108)
    print(f"  The full-rank arm holds {full_rel / fact_rel:.1f}× the "
          f"relation parameters ({full_rel:,} vs {fact_rel:,}); equal or "
          "better accuracy from the factorized form = the "
          "parameter-efficiency claim.")
    print("=" * 112)
    tracker.log_table(
        "table/factorization",
        ["Metric", "sw_etem (rank-64)", "sw_etem_full (full-rank)",
         "Delta (full - factorized)"],
        f_rows,
    )

    # -------------------------------------------------------- visualization
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = list(results.keys())
        colors = {n: ARM_COLORS.get(n, "#333333") for n in names}

        fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

        # (a) zero-shot link Top-1|cov per arm
        ax = axes[0, 0]
        x = np.arange(len(names))
        ys = [results[n]["zs"][hc]["top1_cov"][0] for n in names]
        es = [results[n]["zs"][hc]["top1_cov"][1] for n in names]
        ax.bar(x, ys, yerr=es, capsize=3, alpha=0.9,
               color=[colors[n] for n in names])
        ax.axhline(chance, color="red", ls="--", lw=1.5,
                   label=f"chance ({chance:.4f})")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("ZS link Top-1|cov")
        ax.set_title(f"(a) Zero-shot held-out-link Top-1|cov "
                     f"(t={hc}, pooled 5 tasks)", fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

        # (b) context-walk scaling curve
        ax = axes[0, 1]
        for n in names:
            ys = [results[n]["zs"][t]["top1_cov"][0] for t in ctx_lengths]
            es = [results[n]["zs"][t]["top1_cov"][1] for t in ctx_lengths]
            ax.errorbar(ctx_lengths, ys, yerr=es, marker="o",
                        color=colors[n], label=n, capsize=2, lw=1.4, ms=5)
        ax.axhline(chance, color="red", ls="--", lw=1.5,
                   label=f"chance ({chance:.4f})")
        ax.set_xlabel("Context walk length t_ctx")
        ax.set_ylabel("ZS link Top-1|cov")
        ax.set_title("(b) Context-walk scaling (held-out links, "
                     "pooled 5 tasks)", fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

        # (c) continual retention curves E0 -> E4
        ax = axes[1, 0]
        stages = list(range(K))
        for n in names:
            ys = [float(np.mean(results[n]["R"][k, :])) for k in stages]
            ax.plot(stages, ys, marker="o", ms=4.5, color=colors[n],
                    label=n, lw=1.5)
        ax.axhline(chance, color="red", ls="--", lw=1.5,
                   label=f"chance ({chance:.4f})")
        ax.set_xticks(stages)
        ax.set_xticklabels([f"E{k}" for k in stages])
        ax.set_xlabel("continual stage (after training on task)")
        ax.set_ylabel("mean link Top-1 over tasks")
        ax.set_title(f"(c) Continual retention E0→E{K - 1} "
                     f"(walk t={cl_cfg['eval_context_length']})",
                     fontsize=10)
        ax.set_ylim(0, None)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

        # (d) relation factorization: parameter efficiency
        ax = axes[1, 1]
        rel_arms = [n for n in names if n in REL_ARMS]
        xp = np.arange(len(rel_arms))
        rps = [results[n]["rel_params"] for n in rel_arms]
        ax.bar(xp, rps, color=[colors[n] for n in rel_arms],
               alpha=0.85, label="relation params (log)")
        ax.set_yscale("log")
        ax.set_ylabel("relation parameters (log scale)")
        ax.set_xticks(xp)
        ax.set_xticklabels(rel_arms, rotation=20, ha="right", fontsize=8)
        for i, n in enumerate(rel_arms):
            ax.text(i, rps[i] * 1.25, f"{rps[i]:,}", ha="center",
                    fontsize=7)
        ax2 = ax.twinx()
        accs = [results[n]["zs"][hc]["top1_cov"][0] for n in rel_arms]
        ax2.plot(xp, accs, marker="D", color="black", lw=1.6, ms=6,
                 label=f"ZS Top-1|cov (t={hc})")
        ax2.set_ylabel("ZS link Top-1|cov")
        ax2.set_ylim(0, None)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
        ax.set_title(f"(d) Relation factorization: full-rank "
                     f"({full_rel:,} params) vs rank-64 "
                     f"({fact_rel:,})", fontsize=10)
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plot_path = Path("experiments/plots/step12b_fb15k237.png")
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
        for k in range(K):
            for j in range(K):
                tracker.log({
                    f"continual/{name}/R_{k + 1}_{j + 1}":
                        float(r["R"][k, j]),
                })
        if "gate_gamma" in r:
            tracker.log({f"gate/{name}/gamma": r["gate_gamma"][0],
                         f"gate/{name}/tau": r["gate_tau"][0]})
    tracker.log({"chance/top1": chance,
                 "topology/target_rho": exp["topology"]["k"] / n_g,
                 "relation/n_model_relations": N_MODEL_REL,
                 "relation/factorized_params": fact_rel,
                 "relation/full_params": full_rel,
                 "data/metadata": json.dumps(to_jsonable(dataset.metadata)),
                 "timing/total_seconds": time.time() - t_start})
    tracker.finish()

    summary = {n: {"active_params": r["active_params"],
                   "rel_params": r["rel_params"],
                   "memory_floats": r["memory_floats"],
                   "rho": r["rho"],
                   "val_mse": r["val_mse"][0], "val_cos": r["val_cos"][0],
                   "zs_top1": r["zs"][hc]["top1"][0],
                   "zs_top1_cov": r["zs"][hc]["top1_cov"][0],
                   "zs_coverage": r["zs"][hc]["coverage"][0],
                   "acc": r["acc"][0], "bwt": r["bwt"][0]}
               for n, r in results.items()}
    (results_dir / "summary.json").write_text(json.dumps(
        {"chance": chance, "headline_ctx": hc,
         "n_model_relations": N_MODEL_REL,
         "factorized_rel_params": fact_rel,
         "full_rel_params": full_rel,
         "metadata": to_jsonable(dataset.metadata),
         "models": to_jsonable(summary)}, indent=1))
    print(f"Summary written: {results_dir / 'summary.json'}")

    elapsed = time.time() - t_start
    print(f"\nElapsed: {elapsed:.1f}s "
          f"({'DEMO' if demo else 'FULL'} run)")
    print("\n✓ Experiment complete.")


if __name__ == "__main__":
    main(CONFIG_PATH)
