# src/utils/interpretability.py
"""Mechanistic-interpretability utilities for SW-ETEM checkpoints (Stage 15).

Four checkpoint-agnostic analyses — every function takes a *trained* model
plus plain data containers (no config, no experiment state), so the same
code serves any Stage 8/10/11/13/14 checkpoint:

1. ``compute_spatial_rate_maps``     entorhinal-unit g_t place fields:
                                     per-cell mean activation, Skaggs
                                     spatial information, state-active
                                     fraction, and rotation-based
                                     gridness (autocorrelation hexagon
                                     score) on open and multi-room grids.
2. ``compute_engram_orthogonality``  per-task EngramHopfield slot
                                     activation histograms + pairwise
                                     cosine matrix of slot keys grouped
                                     by each task's most-used slots,
                                     within- vs cross-task cosine, and
                                     Jaccard slot overlap across
                                     sequential tasks E0..E_{K-1}.
3. ``compute_gate_calibration``      (confidence c_t, gate alpha_t,
                                     covered, correct) tuples ->
                                     covered-vs-uncovered AUROC, ECE of
                                     alpha as a correctness probability,
                                     per-bin accuracy, alpha-accuracy
                                     correlation.
4. ``compute_rollout_drift``         per-hop cosine of guided-prefix and
                                     model-chained readouts against the
                                     ground-truth entity vector at hop
                                     depth h = 1..H (chained runs the
                                     Stage-14 ``cleanup()`` attractor,
                                     identity at ``attractor_steps=0``).

All functions run under ``torch.no_grad()``, leave the model in eval
mode, and never mutate checkpoint weights.  Memory mutation happens only
in the *replay* path of (2) (no per-stage snapshots supplied) — callers
that care snapshot/restore ``model.memory`` themselves, exactly like the
stage runners do around R-probes.

Smoke test (< 30 s, CPU):
    uv run python src/utils/interpretability.py
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================ small helpers
def _get(obj: Any, key: str) -> Any:
    """Attribute access that also accepts plain dicts (env adapters)."""
    if isinstance(obj, dict):
        return obj[key]
    return getattr(obj, key)


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _auroc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Rank-based AUROC with average ranks for ties (no sklearn).

    Returns NaN when only one class is present.
    """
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
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0      # average tie rank
        i = j + 1
    pos_sum = ranks[y].sum()
    return float((pos_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _ece(conf: Sequence[float], correct: Sequence[bool],
         n_bins: int = 10) -> float:
    """Expected calibration error of `conf` as P(correct)."""
    c = np.clip(np.asarray(conf, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(correct, dtype=np.float64)
    if len(c) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        m = (c >= edges[b]) & (c < edges[b + 1] if b < n_bins - 1
                               else c <= edges[b + 1])
        if m.sum() == 0:
            continue
        ece += (m.mean()) * abs(float(y[m].mean() - c[m].mean()))
    return float(ece)


def _pearson(a: Sequence[float], b: Sequence[float]) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if len(x) < 2 or x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


# ==================================================== 1. spatial rate maps
def _rotate(img: torch.Tensor, deg: float) -> torch.Tensor:
    """Rotate a 2-D map by `deg` degrees (bilinear, grid_sample)."""
    h, w = img.shape[-2:]
    theta = math.radians(deg)
    c, s = math.cos(theta), math.sin(theta)
    # rotate SAMPLES by -deg so the image content rotates by +deg
    affine = torch.tensor([[c, -s, 0.0], [s, c, 0.0]],
                          dtype=img.dtype, device=img.device)
    grid = F.affine_grid(affine[None], (1, 1, h, w), align_corners=True)
    return F.grid_sample(img[None, None], grid, align_corners=True,
                         padding_mode="border")[0, 0]


def _autocorr2d(rate: torch.Tensor) -> torch.Tensor:
    """Normalized 2-D autocorrelation (FFT, zero-lag = 1)."""
    x = rate - rate.mean()
    h, w = x.shape
    fh, fw = 2 * h, 2 * w
    fx = torch.fft.rfft2(x, s=(fh, fw))
    ac = torch.fft.irfft2(fx * fx.conj(), s=(fh, fw))
    ac = torch.fft.fftshift(ac)
    ac = ac[h // 2:h // 2 + h, w // 2:w // 2 + w]
    return ac / ac[h // 2, w // 2].clamp_min(1e-12)


def _gridness(rate: torch.Tensor) -> float:
    """Rotation-based gridness score of one rate map.

    Autocorrelation -> central disc (radius 0.4 * min(H, W)) -> Pearson
    correlation with the map rotated by 30/60/90/120/150/180 degrees ->
    mean(r_60, r_120, r_180) - mean(r_30, r_90, r_150).  Higher = more
    hexagonal (grid-cell-like); 0 = no rotational structure.
    """
    rate = rate.detach().cpu()          # FFT + numpy stats on CPU
    h, w = rate.shape
    r_out = int(0.4 * min(h, w))
    inner = max(1, r_out // 6)
    if r_out - inner < 2:
        return float("nan")           # map too small for a ring
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    rr = torch.sqrt((yy - h // 2) ** 2 + (xx - w // 2) ** 2)
    annulus = (rr <= r_out) & (rr >= inner)
    if int(annulus.sum()) < 16:
        return float("nan")

    ac = _autocorr2d(rate)
    base = ac[annulus]
    if base.std() < 1e-12:
        return float("nan")

    def corr_at(deg: float) -> float:
        rot = _rotate(ac, deg)[annulus]
        if rot.std() < 1e-12:
            return float("nan")
        return float(np.corrcoef(base.numpy(), rot.numpy())[0, 1])

    pos = [corr_at(d) for d in (60.0, 120.0, 180.0)]
    neg = [corr_at(d) for d in (30.0, 90.0, 150.0)]
    pos = [v for v in pos if not math.isnan(v)]
    neg = [v for v in neg if not math.isnan(v)]
    if not pos or not neg:
        return float("nan")
    return float(np.mean(pos) - np.mean(neg))


def _skaggs_info(rate_1d: torch.Tensor, occ: torch.Tensor) -> float:
    """Occupancy-weighted spatial information (Skaggs et al. 1993).

    I = sum_c p_c (lambda_c / lambda_bar) log2(lambda_c / lambda_bar)
    over visited cells — the standard bits/spike proxy for rate maps.
    Signed unit activations are rectified first (the formula requires
    non-negative rates).
    """
    total = float(occ.sum())
    if total <= 0:
        return float("nan")
    p = occ / total
    lam = rate_1d.clamp_min(0.0)
    lam_bar = float((p * lam).sum())
    if lam_bar <= 1e-12:
        return 0.0
    ratio = lam / lam_bar
    mask = ratio > 1e-8
    return float((p[mask] * ratio[mask] * torch.log2(ratio[mask])).sum())


def compute_spatial_rate_maps(
    model: torch.nn.Module,
    env: Any,
    n_walks: int = 60,
    walk_len: int = 100,
    seed: int = 42,
    active_frac_thresh: float = 0.1,
    spatial_info_thresh: float = 0.1,
) -> dict[str, Any]:
    """Accumulate per-cell mean g_t activation over seeded exploration walks.

    Args:
        model: trained TEMCore (or anything whose ``forward`` returns a
            ``TEMOutput`` with ``g_t``); must expose ``reset_state``.
        env: object (or dict) with
            ``obs``       (N, n_x) observation vectors,
            ``positions`` (N, 2)   (row, col) lattice coordinate per node,
            ``adjacency`` (N, N)   walk graph (binary).
        n_walks / walk_len: exploration schedule (fresh walks, not the
            training trajectories — rate maps measure *exploration*
            tuning).
        seed: walk RNG seed (fixed -> identical walks for every model, so
            arms are compared on the same occupancy).
        active_frac_thresh: a state unit counts as active at step t when
            |g_t[i]| >= thresh * max_j |g_t[j]| (state sparsity proxy).
        spatial_info_thresh: bits/spike threshold for a unit to count as
            spatially informative ("active g_t" column of the table).

    Returns dict:
        rate_maps    (n_g, H, W) mean activation per cell (NaN = unvisited)
        occupancy    (H, W) visit counts
        spatial_info (n_g,) Skaggs bits/spike proxy
        gridness     (n_g,) rotation score (NaN on degenerate maps)
        peak_ratio   (n_g,) max cell rate / mean cell rate
        active_frac       mean over steps of the active-state fraction
        spatial_frac      fraction of units with spatial_info >= thresh
        mean_spatial_info mean over informative units (all units if none)
        gridness_top10    mean gridness of the 10 most informative units
        top_units         indices of the 4 most informative units (figure)
    """
    dev = _model_device(model)
    obs = _get(env, "obs").to(dev)
    pos = _get(env, "positions")
    adj = _get(env, "adjacency")
    n_nodes = obs.shape[0]
    g_size = int(pos[:, 0].max()) + 1
    w_size = int(pos[:, 1].max()) + 1

    model.eval()
    rng = np.random.RandomState(seed)
    occ = torch.zeros(g_size, w_size, device=obs.device)
    # lazily size the accumulator from the first forward pass
    state_sum: torch.Tensor | None = None
    active_fracs: list[float] = []

    with torch.no_grad():
        for _ in range(n_walks):
            u = int(rng.randint(0, n_nodes))
            walk = [u]
            for _ in range(walk_len - 1):
                nb = torch.where(adj[walk[-1]] > 0)[0].tolist()
                if not nb:
                    u = int(rng.randint(0, n_nodes))
                else:
                    u = nb[int(rng.randint(0, len(nb)))]
                walk.append(u)
            # reset FIRST: it re-homes g_t onto the model's device after
            # an external .to(cuda) (g_t is a plain attribute, not a buffer)
            model.reset_state()
            if state_sum is None:
                n_g = int(model.forward(obs[walk[0]],
                                        bind=False).g_t.shape[0])
                dev = obs.device
                state_sum = torch.zeros(n_g, g_size, w_size, device=dev)
                model.reset_state()
            for u in walk:
                g = model.forward(obs[u], bind=False).g_t.detach().float()
                r, c = int(pos[u, 0]), int(pos[u, 1])
                state_sum[:, r, c] += g
                occ[r, c] += 1.0
                active_fracs.append(
                    float((g.abs() >= active_frac_thresh
                           * g.abs().max()).float().mean()))

    assert state_sum is not None, "n_walks must be >= 1"
    with torch.no_grad():
        rate = state_sum / occ.clamp_min(1.0)[None]
        visited = occ > 0
        # unvisited cells -> NaN in the map, mean-of-visited in the stats
        rate_map = rate.clone()
        rate_map[:, ~visited] = float("nan")
        filled = rate.clone()
        filled[:, ~visited] = rate[:, visited].mean(dim=1, keepdim=True)

        info = torch.zeros(state_sum.shape[0])
        grid = torch.full((state_sum.shape[0],), float("nan"))
        peak = torch.zeros(state_sum.shape[0])
        for i in range(state_sum.shape[0]):
            rm = filled[i]
            info[i] = _skaggs_info(rm[visited], occ[visited])
            peak[i] = float(rm[visited].max()
                            / rm[visited].mean().clamp_min(1e-12))
            grid[i] = _gridness(rm)

    spatial_frac = float((info >= spatial_info_thresh).float().mean())
    informative = info >= spatial_info_thresh
    mean_info = float(info[informative].mean()) if bool(informative.any()) \
        else float(info.mean())
    order = torch.argsort(info, descending=True)
    top10 = order[:10]
    grid_top10 = float(torch.nanmean(grid[top10])) \
        if not torch.isnan(grid[top10]).all() else float("nan")

    return {
        "rate_maps": rate_map.cpu(),
        "occupancy": occ.cpu(),
        "spatial_info": info.cpu(),
        "gridness": grid.cpu(),
        "peak_ratio": peak.cpu(),
        "active_frac": float(np.mean(active_fracs)) if active_fracs
        else float("nan"),
        "spatial_frac": spatial_frac,
        "mean_spatial_info": mean_info,
        "gridness_top10": grid_top10,
        "top_units": [int(i) for i in order[:4].tolist()],
        "n_walks": int(n_walks),
        "walk_len": int(walk_len),
        "visited_cells": int(visited.sum()),
    }


# ================================================ 2. engram orthogonality
def compute_engram_orthogonality(
    model: torch.nn.Module,
    tasks: list[dict[str, Any]],
    walk_len: int = 100,
    snapshots: list[dict[str, Any]] | None = None,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Slot-activation histograms + key-cosine structure across tasks.

    Args:
        model: trained TEMCore with an ``EngramHopfield`` ``.memory``.
            Used directly in *replay* mode; ignored (except for shape /
            device) when ``snapshots`` is supplied.
        tasks: one dict per continual task E0..E_{K-1} with
            ``seqs``: list of (T, n_x) observation sequences to bind
            (replay mode; ignored in snapshot mode).
        walk_len: max sequence length bound per walk (replay mode).
        snapshots: OPTIONAL exact per-stage memory states —
            ``snapshots[k]`` = the checkpointed memory AFTER task k
            (``{E, active, counts, ...}`` as saved by the stage runners).
            When given, per-task deltas are read straight from the
            checkpoints (exact training-time state, no re-binding) and
            ``model``'s memory is never touched.  ``snapshots=None``
            falls back to sequential binding replay on ``model`` (the
            caller's memory is mutated — snapshot it first).
        seed: walk RNG seed for replay mode.

    Returns dict (or ``None`` when the model has no slot memory):
        hist        (K, n_slots) slot-count delta per task
        owned       (K, n_slots) bool — each task's most-used slots
                    (top quartile of its delta, capped at the slots it
                    actually touched; see below)
        cos_matrix  (K, K) mean cosine between tasks' slot-key sets
                    (diagonal = within-task, self-pairs excluded)
        overlap     (K, K) Jaccard of the slot sets (diagonal = 1)
        utilization (n_slots,) final slot_counts
        within_task_cos   mean over tasks of within-task slot cosine
        cross_task_cos    mean over task pairs of cross-task slot cosine
        offdiag_overlap   mean Jaccard over task pairs
        n_active    slots active at the end
        mode        "snapshot" | "replay"

    Note on set membership: "first activated in task k" saturates after
    E0/E1 (the slot bank fills within two tasks and later tasks REUSE
    hot slots), leaving later matrix rows empty.  The most-used set per
    task keeps every task comparable and the reuse itself visible in the
    Jaccard matrix.
    """
    mem = getattr(model, "memory", None)
    if mem is None or not hasattr(mem, "E"):
        return None                       # Hebbian / no external memory
    n_slots = int(mem.E.shape[0])
    n_tasks = len(tasks)
    dev = mem.E.device

    def _state_counts(snap: dict) -> tuple[torch.Tensor, torch.Tensor]:
        counts = snap["counts"].to(dev).float()
        active = snap["active"].to(dev).bool()
        return counts, active

    if snapshots is not None:
        assert len(snapshots) == n_tasks, \
            f"need {n_tasks} stage snapshots, got {len(snapshots)}"
        mode = "snapshot"
        counts_after, active_after = [], []
        for snap in snapshots:
            c, a = _state_counts(snap)
            counts_after.append(c)
            active_after.append(a)
        final_e = snapshots[-1]["E"].to(dev)
    else:
        mode = "replay"
        counts_after, active_after = [], []
        model.eval()
        with torch.no_grad():
            for task in tasks:
                for seq in task["seqs"]:
                    seq = seq.to(dev)[:walk_len]
                    model.reset_state()
                    for x in seq:
                        model.forward(x, bind=True)
                # memory is CARRIED across tasks (no reset) so the deltas
                # measure what each task added on top of its predecessors
                counts_after.append(mem.slot_counts.detach().clone())
                active_after.append(mem.active_mask.detach().clone())
        final_e = mem.E.detach().clone()

    # per-task slot-usage deltas
    hist = torch.zeros(n_tasks, n_slots, device=dev)
    base_c = torch.zeros(n_slots, device=dev)
    for k in range(n_tasks):
        hist[k] = (counts_after[k] - base_c).clamp_min(0.0)
        base_c = counts_after[k]

    # task slot SETS: each task's most-increased slots — top quartile of
    # its delta, capped at the slots it actually touched (see docstring)
    q = max(2, n_slots // 4)
    owned = torch.zeros(n_tasks, n_slots, dtype=torch.bool, device=dev)
    for k in range(n_tasks):
        touched = torch.where(hist[k] > 0)[0]
        if len(touched) == 0:
            continue
        take = min(q, len(touched))
        top = touched[torch.topk(hist[k][touched], take).indices]
        owned[k, top] = True

    # pairwise cosine between task slot-key sets (final E, symmetric)
    E = F.normalize(final_e, p=2, dim=-1)
    cos_matrix = torch.full((n_tasks, n_tasks), float("nan"))
    overlap = torch.full((n_tasks, n_tasks), float("nan"))
    for k in range(n_tasks):
        for m in range(n_tasks):
            ak, am = owned[k], owned[m]
            if not bool(ak.any()) or not bool(am.any()):
                continue
            union = int((ak | am).sum())
            overlap[k, m] = (float((ak & am).sum()) / union
                             if union else float("nan"))
            if k == m:
                # within-task: mean pairwise cos, self-pairs excluded
                idx = torch.where(ak)[0]
                n2 = len(idx)
                if n2 > 1:
                    C = E[idx] @ E[idx].T
                    cos_matrix[k, k] = float(torch.triu(C, 1).sum()) \
                        / (n2 * (n2 - 1) / 2)
            else:
                cos_matrix[k, m] = float((E[ak] @ E[am].T).mean())

    within = [float(cos_matrix[k, k]) for k in range(n_tasks)
              if not math.isnan(float(cos_matrix[k, k]))]
    pairs = [(k, m) for k in range(n_tasks) for m in range(k + 1, n_tasks)]
    cross = [float(cos_matrix[k, m]) for k, m in pairs
             if not math.isnan(float(cos_matrix[k, m]))]
    offdiag = [float(overlap[k, m]) for k, m in pairs
               if not math.isnan(float(overlap[k, m]))]

    return {
        "hist": hist.cpu(),
        "owned": owned.cpu(),
        "cos_matrix": cos_matrix.cpu(),
        "overlap": overlap.cpu(),
        "utilization": counts_after[-1].cpu(),
        "within_task_cos": float(np.mean(within)) if within
        else float("nan"),
        "cross_task_cos": float(np.mean(cross)) if cross else float("nan"),
        "offdiag_overlap": float(np.mean(offdiag)) if offdiag
        else float("nan"),
        "n_active": int(active_after[-1].sum()),
        "n_slots": n_slots,
        "mode": mode,
    }


# ==================================================== 3. gate calibration
def compute_gate_calibration(model: torch.nn.Module,
                             queries: list[dict[str, Any]]) -> dict[str, Any]:
    """Collect (alpha, confidence, covered, correct) and score the gate.

    Each query dict:
        prefix_obs  (P, n_x) ground-truth prefix to replay (bind=False)
        obs_env     (N, n_x) candidate entity/observation table
        targets     list[int] correct node ids
        covered     bool — final-hop edge was present in the context walk
        walk_obs    optional (T, n_x) context walk; when present the
                    memory is reset and this walk is bound first (queries
                    sharing a walk should omit it after the first call by
                    pre-binding themselves and passing None)
        in_rels     optional incoming relation ids for walk binding

    Returns dict:
        rows        per-query {alpha, conf, covered, correct, hit}
        auroc_cov   AUROC(conf) for covered vs uncovered
                    (alpha = sigmoid(gamma*(conf - tau)) is monotone in
                     conf when gamma > 0, so AUROC(alpha) is identical)
        auroc_hit   AUROC(alpha) for correct vs incorrect reads
        ece         expected calibration error of alpha vs correctness
        mean_alpha_cov / mean_alpha_uncov / mean_conf_cov / mean_conf_uncov
        alpha_acc_corr  Pearson(alpha, correct)
        bins        [(lo, hi, mean_alpha, accuracy, n), ...]
        hit_rate    overall Top-1 accuracy

    Memory contract: a query that carries ``walk_obs`` resets the memory
    and binds that walk first; queries WITHOUT ``walk_obs`` reuse the
    current memory state — so a caller may pre-bind one shared context
    walk itself and pass ``walk_obs=None`` on every query.  To analyse an
    empty memory, call ``model.reset_memory()`` before this function.
    """
    dev = _model_device(model)
    model.eval()
    rows: list[dict[str, Any]] = []

    def _step(x: torch.Tensor, rid: int | None, bind: bool):
        # HopfieldTransformer.forward(x, bind) has no rel_id parameter —
        # only pass it when the query actually carries relation ids.
        if rid is None:
            return model.forward(x, bind=bind)
        return model.forward(x, bind=bind, rel_id=rid)

    with torch.no_grad():
        for q in queries:
            walk = q.get("walk_obs")
            if walk is not None:
                model.reset_memory()
                in_rels = q.get("in_rels")
                for i, x in enumerate(walk.to(dev)):
                    rid = int(in_rels[i]) if in_rels is not None else None
                    _step(x, rid, bind=True)

            model.reset_state()
            out = None
            pre_rels = q.get("prefix_rels")
            for i, x in enumerate(q["prefix_obs"].to(dev)):
                rid = int(pre_rels[i]) if pre_rels is not None else None
                out = _step(x, rid, bind=False)
            meta = out.metadata
            a = meta.get("gate_alpha")
            alpha = float(a.item()) if a is not None else float("nan")
            conf = float(meta["confidence"].item())

            obs_env = q["obs_env"].to(dev)
            sims = F.cosine_similarity(out.x_pred[None], obs_env, dim=-1)
            hit = bool(int(sims.argmax()) in q["targets"])
            rows.append({"alpha": alpha, "conf": conf,
                         "covered": bool(q["covered"]), "correct": hit})

    alphas = [r["alpha"] for r in rows]
    confs = [r["conf"] for r in rows]
    cov = [r["covered"] for r in rows]
    cor = [r["correct"] for r in rows]
    has_gate = not all(math.isnan(a) for a in alphas)

    bins = []
    if has_gate:
        edges = np.linspace(0.0, 1.0, 11)
        for b in range(10):
            m = [i for i, a in enumerate(alphas)
                 if edges[b] <= a <= edges[b + 1]
                 or (b == 9 and a == 1.0)]
            if not m:
                continue
            bins.append((float(edges[b]), float(edges[b + 1]),
                         float(np.mean([alphas[i] for i in m])),
                         float(np.mean([cor[i] for i in m])), len(m)))

    def _mean(key: str, sel: list[bool]) -> float:
        vals = [rows[i][key] for i in range(len(rows)) if sel[i]]
        vals = [v for v in vals if not math.isnan(v)]
        return float(np.mean(vals)) if vals else float("nan")

    sel_cov = cov
    sel_unc = [not c for c in cov]
    return {
        "rows": rows,
        "auroc_cov": _auroc(confs, cov) if has_gate else float("nan"),
        "auroc_hit": _auroc(alphas, cor) if has_gate else float("nan"),
        "ece": _ece(alphas, cor) if has_gate else float("nan"),
        "mean_alpha_cov": _mean("alpha", sel_cov),
        "mean_alpha_uncov": _mean("alpha", sel_unc),
        "mean_conf_cov": _mean("conf", sel_cov),
        "mean_conf_uncov": _mean("conf", sel_unc),
        "alpha_acc_corr": _pearson(alphas, cor) if has_gate
        else float("nan"),
        "bins": bins,
        "hit_rate": float(np.mean(cor)) if cor else float("nan"),
        "coverage": float(np.mean(cov)) if cov else float("nan"),
        "n": len(rows),
    }


# ===================================================== 4. rollout drift
def compute_rollout_drift(model: torch.nn.Module,
                          queries: list[dict[str, Any]],
                          max_hops: int = 4) -> dict[str, Any]:
    """Per-hop cosine of guided and model-chained readouts vs ground truth.

    Each query dict:
        path        [p0, p1, ..., p_H] ground-truth entity ids (H >= 1);
                    the readout after replaying path[:h] is compared to
                    the entity at path[h]
        obs_env     (N, n_x) entity observation table
        walk_obs    optional context walk bound first (same contract as
                    compute_gate_calibration)
        in_rels     optional incoming relation ids of the walk
        prefix_rels optional callable(path[:h]) -> incoming relation ids
                    (relation-aware models; entry id first)
        entry_rel / edge_rel  optional int / callable(a, b) for the
                    model-chained picks (non-edges behave as teleports)

    Chained rollout: start from p0, read out, run ``model.cleanup()``
    (identity at ``attractor_steps=0``), argmax to a node, append, and
    repeat — the Stage-14 protocol.  Both modes compare the readout to
    the TRUE entity at depth h, so the curves measure compounding drift.

    Returns dict:
        guided  list of (mean_cos, sem_cos, n) for h = 1..max_hops
        chained list of (mean_cos, sem_cos, n) for h = 1..max_hops
        guided_raw / chained_raw  per-hop lists of per-query cosines
    """
    dev = _model_device(model)
    model.eval()
    guided_raw: list[list[float]] = [[] for _ in range(max_hops)]
    chained_raw: list[list[float]] = [[] for _ in range(max_hops)]
    has_cleanup = hasattr(model, "cleanup")

    def _replay(nodes: list[int], rels_fn: Callable | None) -> torch.Tensor:
        model.reset_state()
        out = None
        rels = rels_fn(nodes) if rels_fn is not None else None
        for i, nd in enumerate(nodes):
            rid = int(rels[i]) if rels is not None else None
            x = obs_env[nd]
            out = (model.forward(x, bind=False) if rid is None
                   else model.forward(x, bind=False, rel_id=rid))
        return out.x_pred

    with torch.no_grad():
        for q in queries:
            walk = q.get("walk_obs")
            if walk is not None:
                model.reset_memory()
                in_rels = q.get("in_rels")
                for i, x in enumerate(walk.to(dev)):
                    rid = int(in_rels[i]) if in_rels is not None else None
                    if rid is None:
                        model.forward(x, bind=True)
                    else:
                        model.forward(x, bind=True, rel_id=rid)

            obs_env = q["obs_env"].to(dev)
            path = list(q["path"])
            H = min(len(path) - 1, max_hops)
            if H < 1:
                continue
            pre_fn = q.get("prefix_rels")
            entry_rel = q.get("entry_rel")
            edge_fn = q.get("edge_rel")

            # --- guided: ground-truth prefix replay per depth
            for h in range(1, H + 1):
                x_read = _replay(path[:h], pre_fn)
                cos = float(F.cosine_similarity(
                    x_read[None], obs_env[path[h]:path[h] + 1]).item())
                guided_raw[h - 1].append(cos)

            # --- chained: model picks its own intermediates
            chain = [path[0]]
            rels_fn: Callable | None = None
            if entry_rel is not None:
                # [entry] + edge relations of the model's own picks
                # (edge_fn falls back to the entry/jump id for non-edges)
                def rels_fn(nodes, _e=int(entry_rel), _f=edge_fn):
                    out = [_e]
                    for i in range(1, len(nodes)):
                        out.append(int(_f(nodes[i - 1], nodes[i]))
                                   if _f is not None else _e)
                    return out
            for h in range(1, H + 1):
                x_read = _replay(chain, rels_fn)
                x_hat = model.cleanup(x_read) if has_cleanup else x_read
                cos = float(F.cosine_similarity(
                    x_hat[None], obs_env[path[h]:path[h] + 1]).item())
                chained_raw[h - 1].append(cos)
                pick = int(F.cosine_similarity(
                    x_hat[None], obs_env, dim=-1).argmax())
                chain.append(pick)

    def _summarise(raw: list[list[float]]) -> list[tuple[float, float, int]]:
        out = []
        for hop in raw:
            if not hop:
                out.append((float("nan"), float("nan"), 0))
                continue
            v = np.asarray(hop, dtype=np.float64)
            sem = float(v.std() / math.sqrt(len(v))) if len(v) > 1 else 0.0
            out.append((float(v.mean()), sem, len(v)))
        return out

    return {
        "guided": _summarise(guided_raw),
        "chained": _summarise(chained_raw),
        "guided_raw": guided_raw,
        "chained_raw": chained_raw,
    }


# ============================================================ smoke demo
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    from src.models.tem_core import TEMCore            # noqa: E402

    t0 = time.time()
    torch.manual_seed(0)
    print("=" * 70)
    print("interpretability.py smoke test (synthetic, CPU, <30s)")
    print("=" * 70)

    # ---- tiny synthetic grid env --------------------------------------
    G, N_X, N_G = 6, 8, 16
    n = G * G
    adj = torch.zeros(n, n)
    for r in range(G):
        for c in range(G):
            u = r * G + c
            for rr, cc in ((r, c + 1), (r + 1, c)):
                if rr < G and cc < G:
                    v = rr * G + cc
                    adj[u, v] = adj[v, u] = 1.0
    gen = torch.Generator().manual_seed(7)
    env = {
        "obs": torch.randn(n, N_X, generator=gen),
        "positions": torch.tensor([[r, c] for r in range(G)
                                   for c in range(G)], dtype=torch.long),
        "adjacency": adj,
    }

    model = TEMCore(n_g=N_G, n_x=N_X, memory_type="engram",
                    engram_slots=16, engram_k_wta=4, engram_top_k=4,
                    engram_beta=10.0, seed=0)

    # ---- (1) rate maps -------------------------------------------------
    rm = compute_spatial_rate_maps(model, env, n_walks=8, walk_len=40,
                                   seed=1)
    assert rm["rate_maps"].shape == (N_G, G, G)
    assert rm["spatial_info"].shape == (N_G,)
    assert 0.0 <= rm["active_frac"] <= 1.0
    assert rm["visited_cells"] > 0
    print(f"[1] rate maps      OK  active_frac={rm['active_frac']:.3f} "
          f"mean_info={rm['mean_spatial_info']:.3f} "
          f"gridness_top10={rm['gridness_top10']:+.3f}")

    # ---- (2) engram orthogonality (replay mode) ------------------------
    tasks = []
    rng = np.random.RandomState(3)
    for k in range(3):
        seqs = []
        for _ in range(4):
            start = int(rng.randint(0, n))
            walk = [start]
            for _ in range(30):
                nb = torch.where(adj[walk[-1]] > 0)[0].tolist()
                walk.append(nb[int(rng.randint(0, len(nb)))])
            seqs.append(env["obs"][walk])
        tasks.append({"seqs": seqs})
    ortho = compute_engram_orthogonality(model, tasks, walk_len=40)
    assert ortho is not None and ortho["hist"].shape == (3, 16)
    assert ortho["cos_matrix"].shape == (3, 3)
    print(f"[2] engram ortho   OK  mode={ortho['mode']} "
          f"within={ortho['within_task_cos']:+.3f} "
          f"cross={ortho['cross_task_cos']:+.3f} "
          f"overlap={ortho['offdiag_overlap']:.3f} "
          f"active={ortho['n_active']}/{ortho['n_slots']}")

    # ---- (3) gate calibration ------------------------------------------
    qs = []
    for i in range(40):
        u, v = int(rng.randint(0, n)), int(rng.randint(0, n))
        qs.append({"prefix_obs": env["obs"][u:u + 1],
                   "obs_env": env["obs"],
                   "targets": [v],
                   "covered": bool(i % 2),
                   "walk_obs": env["obs"][list(
                       rng.randint(0, n, 20))]})
    cal = compute_gate_calibration(model, qs)
    assert cal["n"] == 40
    assert 0.0 <= cal["auroc_cov"] <= 1.0 or math.isnan(cal["auroc_cov"])
    print(f"[3] gate calib     OK  AUROC(cov)={cal['auroc_cov']:.3f} "
          f"ECE={cal['ece']:.3f} a|cov={cal['mean_alpha_cov']:.3f} "
          f"a|unc={cal['mean_alpha_uncov']:.3f} hit={cal['hit_rate']:.3f}")

    # ---- (4) rollout drift ---------------------------------------------
    dq = []
    for i in range(20):
        p = [int(rng.randint(0, n))]
        for _ in range(3):
            nb = torch.where(adj[p[-1]] > 0)[0].tolist()
            p.append(nb[int(rng.randint(0, len(nb)))])
        dq.append({"path": p, "obs_env": env["obs"]})
    dr = compute_rollout_drift(model, dq, max_hops=4)
    assert len(dr["guided"]) == 4 and len(dr["chained"]) == 4
    g1 = dr["guided"][0][0]
    assert not math.isnan(g1)
    print(f"[4] rollout drift  OK  guided hop1={dr['guided'][0][0]:+.3f} "
          f"hop3={dr['guided'][2][0]:+.3f} "
          f"chained hop1={dr['chained'][0][0]:+.3f}")

    print(f"PASS — all 4 analyses in {time.time() - t0:.1f}s")
