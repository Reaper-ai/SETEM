#!/usr/bin/env python3
"""Paper figures for paper.tex (fresh, publication-styled renders).

Generates:
  paper/figures/fig_headline.png      (a) zero-shot retrieval across
                                       benchmarks (log scale);
                                       (b) task-E0 retention across
                                       continual stages (WN18RR, 5 seeds)
  paper/figures/fig_fit_retrieve.png  2x2 Val-MSE vs zero-shot retrieval
                                       across the four synthetic/KG
                                       benchmarks (fit != retrieval)

Data sources:
  Stage 8/9  — paper Tables A.1/A.2 (no summary.json on disk)
  Stage 10   — results/stage10_wn18rr/{summary.json, <arm>_seed*/results.json}
  Stage 11   — results/stage11_complex_grid/summary.json
  Stage 13/15 — results/stage13_continual_baselines/wn18rr/sw_etem_seed42/
                ckpt_stage1..5.pt (slot geometry + results/stage15_interpretability/summary.json)
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linewidth": 0.55,
    "legend.frameon": False,
    "figure.dpi": 200,
    "savefig.dpi": 230,
    "savefig.bbox": "tight",
})

C_ETEM = "#1d4ed8"
C_ETEM2 = "#38a3c4"
C_HEB = "#dc2626"
C_HEB2 = "#f59e0b"
C_BASE = "#64748b"
C_CHANCE = "#6b7280"


# ----------------------------------------------------------------------
# 1. Headline: zero-shot margins + task-E0 retention
# ----------------------------------------------------------------------
def fig_headline() -> None:
    agg = json.load(open(ROOT / "results" / "aggregated_tables.json"))

    def arm(block, benchmark, arm_name):
        a = agg[block]["arms"][arm_name]
        m = a["metrics"]
        return {
            "raw": m["raw_top1"]["mean"],
            "raw_sd": m["raw_top1"]["sd"],
            "cov": m["coverage"]["mean"],
            "covacc": m["covered_top1"]["mean"],
            "n": a["n_queries"],
            "n_cov": a["n_covered_mean"],
            "seeds": a["n_seeds"],
        }

    rows = [
        ("Grid 10$\\times$10 (revealed)", 0.010,
         arm("stage13_grid_revealed", "grid", "sw_etem")),
        ("Family trees", 0.028,
         arm("stage14_trees", "trees", "sw_etem_base")),
        ("WN18RR (relation-blind)", 0.0012,
         arm("stage10_wn18rr", "wn18rr", "sw_etem")),
        ("Royal pedigrees", 0.0040,
         arm("stage12a_royal_pedigrees", "pedigrees", "sw_etem")),
        ("FB15k-237", 0.0013,
         arm("stage12b_fb15k237", "fb15k", "sw_etem")),
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(15.0, 4.3),
        gridspec_kw={"width_ratios": [1.05, 1.05, 0.95]})
    ys = np.arange(len(rows))[::-1]

    # ---- (a) raw zero-shot Top-1 on log scale ----
    for y, (label, ch, r) in zip(ys, rows):
        ax1.plot([ch, r["raw"]], [y, y], color=C_ETEM, lw=1.4,
                 alpha=0.28, zorder=1)
        ax1.scatter([ch], [y], marker="D", s=40, facecolor="white",
                    edgecolor=C_CHANCE, lw=1.3, zorder=3)
        ax1.errorbar([r["raw"]], [y], xerr=[1.96 * r["raw_sd"] / np.sqrt(r["seeds"])],
                     fmt="o", ms=7, color=C_ETEM, mec="white", mew=0.7,
                     elinewidth=1.0, capsize=2.2, zorder=5)
        ax1.text(r["raw"] * 1.30, y,
                 f"{r['raw']:.3f} ({r['raw']/ch:.0f}$\\times$)",
                 va="center", ha="left", fontsize=7.5, color=C_ETEM)
    ax1.set_xscale("log")
    ax1.set_xlim(0.00075, 0.85)
    ax1.set_ylim(-0.7, len(rows) - 0.25)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.4)
    ax1.set_xticks([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    ax1.set_xticklabels(["0.001", "0.003", "0.01", "0.03", "0.1", "0.3", "1.0"])
    ax1.set_xlabel("Raw context-conditioned Top-1 (all queries, log scale)")
    ax1.set_title("(a) Raw Top-1 vs chance", loc="left")
    ax1.grid(axis="y", visible=False)
    ax1.scatter([], [], marker="D", s=40, facecolor="white",
                edgecolor=C_CHANCE, lw=1.3, label="chance")
    ax1.scatter([], [], marker="o", s=58, color=C_ETEM, label="SE-TEM (mean, 95% CI)")
    ax1.legend(loc="lower right", handletextpad=0.5, borderaxespad=0.2,
               fontsize=7.4)

    # ---- (b) coverage and conditioned accuracy ----
    h = 0.34
    for y, (label, ch, r) in zip(ys, rows):
        ax2.barh(y + h / 2, r["cov"], height=h, color=C_ETEM2,
                 alpha=0.55, edgecolor="white", lw=0.4, zorder=3)
        ax2.barh(y - h / 2, r["covacc"], height=h, color=C_ETEM,
                 alpha=0.90, edgecolor="white", lw=0.4, zorder=3)
        ax2.text(max(r["cov"], r["covacc"]) + 0.025, y,
                 f"cov {r['cov']*100:.1f}%  |  Top-1|cov {r['covacc']:.3f}",
                 va="center", ha="left", fontsize=7.0, color="#334155")
    ax2.set_yticks(ys)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=8.4)
    ax2.set_xlim(0, 1.18)
    ax2.set_ylim(-0.7, len(rows) - 0.25)
    ax2.set_xlabel("Fraction of queries")
    ax2.set_title("(b) Coverage vs Top-1 $|$ covered", loc="left")
    ax2.grid(axis="y", visible=False)
    ax2.barh([], [], color=C_ETEM2, alpha=0.55, label="coverage")
    ax2.barh([], [], color=C_ETEM, alpha=0.90, label="Top-1 $|$ covered")
    ax2.legend(loc="lower right", fontsize=7.4, handlelength=1.1)

    # ---- (c) task-E0 retention across continual stages (WN18RR) ----
    arms = [
        ("SE-TEM (sparse + episodic)", "sw_etem", C_ETEM, "-", "o"),
        ("Dense TEM + episodic", "engram_tem", C_ETEM2, "-", "s"),
        ("Sparse TEM + Hebbian", "sw_tem", C_HEB2, "--", "^"),
        ("Dense TEM + Hebbian", "vanilla_tem", C_HEB, "--", "v"),
        ("Transformer", "transformer", C_BASE, ":", "x"),
    ]
    stages = np.arange(5)
    for label, arm_name, color, ls, mk in arms:
        files = sorted(glob.glob(
            str(ROOT / "results" / "stage10_wn18rr" / f"{arm_name}_seed*" / "results.json")))
        curves = []
        for f in files:
            R = np.asarray(json.load(open(f))["R"], dtype=float)
            curves.append([R[k - 1, 0] for k in range(1, 6)])
        C = np.asarray(curves)
        mean, sd = C.mean(0), C.std(0)
        ax3.plot(stages, mean, color=color, ls=ls, lw=1.8, marker=mk,
                 ms=4.8, mec="white", mew=0.5, label=label, zorder=3)
        ax3.fill_between(stages, mean - sd, mean + sd, color=color,
                         alpha=0.11, lw=0, zorder=1)
        if arm_name in ("sw_etem", "engram_tem"):
            ax3.annotate(f"{mean[-1]:.3f}",
                         xy=(4.0, mean[-1]), xytext=(4.10, mean[-1]),
                         fontsize=7.2, color=color, va="center",
                         fontweight="bold")
    ax3.set_xticks(stages)
    ax3.set_xticklabels(["E0", "E1", "E2", "E3", "E4"], fontsize=8.5)
    ax3.set_xlim(-0.25, 4.72)
    ax3.set_ylim(0, 0.105)
    ax3.set_xlabel("Continual stage (tasks seen so far)")
    ax3.set_ylabel("Top-1 on task E0")
    ax3.set_title("(c) Retention of task E0 (WN18RR)", loc="left")
    ax3.legend(loc="upper right", fontsize=7.0, handlelength=1.6)

    fig.tight_layout(w_pad=2.6)
    fig.savefig(FIG / "fig_headline.png")
    plt.close(fig)
    print(f"saved {FIG / 'fig_headline.png'}")


# ----------------------------------------------------------------------
# 2. Fit vs retrieval: Val MSE vs zero-shot, four benchmarks
# ----------------------------------------------------------------------
def _rankdata(a):
    order = np.asarray(a).argsort()
    ranks = np.empty(len(a))
    ranks[order] = np.arange(1, len(a) + 1)
    return ranks


def _spearman(x, y):
    return float(np.corrcoef(_rankdata(x), _rankdata(y))[0, 1])


def fig_fit_retrieve() -> None:
    # Five-seed means from results/aggregated_tables.json: validation fit
    # versus covered-query Top-1 (all metrics regenerated from raw logs).
    agg = json.load(open(ROOT / "results" / "aggregated_tables.json"))

    def family_of(name):
        if name.startswith("sw_etem"):
            return "sw"
        if "etem" in name:
            return "etem"
        if "tem" in name:
            return "heb"
        return "base"

    def load(key):
        out = []
        for name, a in agg[key]["arms"].items():
            m = a["metrics"]
            vm, ct = (m.get("val_mse") or {}).get("mean"), \
                     (m.get("covered_top1") or {}).get("mean")
            if vm is not None and ct is not None:
                out.append((name, family_of(name), vm, ct))
        return out

    grid = load("stage13_grid_revealed")
    trees = load("stage14_trees")
    wn = load("stage10_wn18rr")
    cg = load("stage11_complex_grid_doorway")

    specs = [
        ("(a) Grid 10$\\times$10 (revealed)", grid, 0.010, "linear", "Top-1 $|$ cov"),
        ("(b) Family trees", trees, 0.028, "linear", "Top-1 $|$ cov"),
        ("(c) WN18RR (relation-blind)", wn, 0.0012, "linear", "Top-1 $|$ cov"),
        ("(d) Four-room doorway grid (revealed)", cg, 0.0083, "linear", "Top-1 $|$ cov"),
    ]
    colors = {"sw": C_ETEM, "etem": C_ETEM2, "heb": "#f08a5d", "base": C_BASE}
    markers = {"sw": "o", "etem": "s", "heb": "^", "base": "D"}
    sizes = {"sw": 85, "etem": 42, "heb": 42, "base": 38}
    zorder = {"sw": 6, "etem": 4, "heb": 4, "base": 5}

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.9))
    for ax, (title, data, chance, xscale, ylab) in zip(axes.flat, specs):
        for name, fam, x, y in data:
            ax.scatter(x, y, s=sizes[fam], marker=markers[fam],
                       color=colors[fam], edgecolor="white", lw=0.7,
                       zorder=zorder[fam],
                       label={
                           "sw": "SE-TEM", "etem": "engram TEM",
                           "heb": "Hebbian TEM", "base": "sequence baseline",
                       }[fam] if name in ("sw_etem", "engram_tem", "sw_tem", "transformer") else None)
        # chance line
        ax.axhline(chance, color=C_CHANCE, ls=":", lw=1.0, zorder=1)
        ax.text(0.99, chance, "chance", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=7.2, color=C_CHANCE)
        # annotate SE-TEM and best-fit arm
        sw = next((d for d in data if d[0] in ("sw_etem", "sw_etem_base")),
                  max(data, key=lambda d: d[3]))
        bestfit = min(data, key=lambda d: d[2])
        ax.annotate("SE-TEM", xy=(sw[2], sw[3]),
                    xytext=(0, 11 if sw[3] < 0.8 * max(d[3] for d in data) else -15),
                    textcoords="offset points", ha="center",
                    fontsize=7.8, color=C_ETEM, fontweight="bold")
        if bestfit[1] != "sw":
            best_label = {"engram_tem": "dense + episodic",
                          "transformer": "Transformer",
                          "hopfield_transformer": "Hopfield Transformer",
                          "transformer_replay": "Transformer + replay",
                          "sw_etem_base": "SE-TEM (rel-aware)"}.get(
                              bestfit[0], bestfit[0].replace("_", " "))
            ax.annotate(f"best fit: {best_label}",
                        xy=(bestfit[2], bestfit[3]),
                        xytext=(0, -14 if bestfit[3] > 0.04 else 12),
                        textcoords="offset points",
                        ha="center", fontsize=7.3, color="#475569")
        if xscale == "log":
            ax.set_xscale("log")
        xs = [d[2] for d in data]
        lo, hi = min(xs), max(xs)
        if xscale == "log":
            ax.set_xlim(lo * 0.55, hi * 1.8)
        else:
            pad = (hi - lo) * 0.18
            ax.set_xlim(lo - pad, hi + pad)
        ym = max(d[3] for d in data)
        ax.set_ylim(-0.03 * ym, ym * 1.22)
        uniq = sorted({(round(d[2], 6), round(d[3], 6)) for d in data})
        if len(uniq) >= 4:
            stat = f"Spearman $\\rho$ = {_spearman([u[0] for u in uniq], [u[1] for u in uniq]):+.2f}"
        else:
            stat = f"{len(uniq)} distinct arm means"
        ax.text(0.98, 0.96, stat,
                transform=ax.transAxes, ha="right", va="top",
                fontsize=7.8, color="#475569",
                bbox=dict(boxstyle="round,pad=0.25", fc="white",
                          ec="none", alpha=0.85))
        ax.set_title(title, loc="left")
        ax.set_xlabel("Val MSE (lower = better fit"
                      + (", log scale)" if xscale == "log" else ")"))
        ax.set_ylabel(ylab)

    # shared legend
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=C_ETEM, ms=7.5, label="SE-TEM (sparse + episodic)"),
        plt.Line2D([], [], marker="s", ls="", color=C_ETEM2, ms=6, label="Dense / random-sparse + episodic"),
        plt.Line2D([], [], marker="^", ls="", color="#f08a5d", ms=6, label="TEM + Hebbian"),
        plt.Line2D([], [], marker="D", ls="", color=C_BASE, ms=5.5, label="sequence / Transformer baseline"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.015), handletextpad=0.4,
               columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=2.2, w_pad=2.0)
    fig.savefig(FIG / "fig_fit_retrieve.png")
    plt.close(fig)
    print(f"saved {FIG / 'fig_fit_retrieve.png'}")


# ----------------------------------------------------------------------
# 3. Mechanistic interpretability (Stage 15)
# ----------------------------------------------------------------------
def _engram_slot_geometry() -> np.ndarray:
    """Recompute the Stage-15 WN18RR task x task slot-key cosine matrix.

    Mirrors ``compute_engram_orthogonality`` (snapshot mode) exactly:
    per-task slot sets are each task's top-quartile count delta, capped
    at the slots it touched; entries are mean cosine between normalized
    final slot keys. Uses CUDA when available to match the checkpoint
    provenance reported in the paper (tie-breaking in ``topk``).
    """
    import torch
    import torch.nn.functional as F

    ckpt_dir = (ROOT / "results" / "stage13_continual_baselines"
                / "wn18rr" / "sw_etem_seed42")
    snaps = []
    for k in range(1, 6):
        ck = torch.load(ckpt_dir / f"ckpt_stage{k}.pt",
                        map_location="cpu", weights_only=False)
        snaps.append(ck["memory"])

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_tasks = len(snaps)
    n_slots = int(snaps[-1]["E"].shape[0])
    counts_after = [s["counts"].to(dev).float() for s in snaps]

    hist = torch.zeros(n_tasks, n_slots, device=dev)
    base_c = torch.zeros(n_slots, device=dev)
    for k in range(n_tasks):
        hist[k] = (counts_after[k] - base_c).clamp_min(0.0)
        base_c = counts_after[k]

    q = max(2, n_slots // 4)
    owned = torch.zeros(n_tasks, n_slots, dtype=torch.bool, device=dev)
    for k in range(n_tasks):
        touched = torch.where(hist[k] > 0)[0]
        if len(touched) == 0:
            continue
        take = min(q, len(touched))
        top = touched[torch.topk(hist[k][touched], take).indices]
        owned[k, top] = True

    E = F.normalize(snaps[-1]["E"].to(dev), p=2, dim=-1)
    cos = torch.full((n_tasks, n_tasks), float("nan"), device=dev)
    for k in range(n_tasks):
        for m in range(n_tasks):
            ak, am = owned[k], owned[m]
            if not bool(ak.any()) or not bool(am.any()):
                continue
            if k == m:
                idx = torch.where(ak)[0]
                n2 = len(idx)
                if n2 > 1:
                    C = E[idx] @ E[idx].T
                    cos[k, k] = (float(torch.triu(C, 1).sum())
                                 / (n2 * (n2 - 1) / 2))
            else:
                cos[k, m] = float((E[ak] @ E[am].T).mean())
    return cos.cpu().numpy()


def fig_interpretability() -> None:
    s15 = json.load(open(ROOT / "results" / "stage15_interpretability" / "summary.json"))
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.3))

    # ---- (a) confidence-gate calibration AUROC ----
    ax = axes[0, 0]
    gate = s15["gate_calibration"]
    rows = []
    for g in gate:
        bench = "Grid" if g["bench"].startswith("grid") else "WN18RR"
        arm = g["arm"]
        is_heb = "sw_tem" in arm or "vanilla" in arm
        pretty = {"sw_etem": "SE-TEM (sparse + episodic)",
                  "engram_tem": "Dense TEM + episodic",
                  "random_sparse_etem": "Random-sparse + episodic",
                  "sw_tem": "Sparse TEM + Hebbian",
                  "vanilla_tem": "Dense TEM + Hebbian",
                  "hopfield_transformer": "Hopfield Transformer"}.get(
                      arm, arm.replace("_", " "))
        rows.append((f"{bench} · {pretty}", g["auroc_cov"], is_heb))
    rows = rows[::-1]
    ys = np.arange(len(rows))
    for y, (lab, val, is_heb) in zip(ys, rows):
        col = C_HEB if is_heb else (C_ETEM if val >= 0.7 else C_ETEM2)
        ax.barh(y, val, height=0.62, color=col, alpha=0.88,
                edgecolor="white", lw=0.5, zorder=3)
        ax.text(val + 0.012, y, f"{val:.2f}", va="center", ha="left",
                fontsize=7.8, color=col, fontweight="bold")
    ax.axvline(0.5, color=C_CHANCE, ls="--", lw=1.0, zorder=2)
    ax.text(0.5, len(rows) - 0.22, " chance", color=C_CHANCE,
            fontsize=7.6, va="bottom")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.6)
    ax.set_ylim(-0.55, len(rows))
    ax.set_xlim(0, 1.04)
    ax.set_xlabel("AUROC of gate $\\alpha_t$ (covered vs uncovered)")
    ax.set_title("(a) Confidence-gate calibration", loc="left")
    ax.grid(axis="y", visible=False)

    # ---- (b) engram slot-key orthogonality heatmap ----
    ax = axes[0, 1]
    cos = _engram_slot_geometry()
    im = ax.imshow(cos, cmap="RdBu_r", vmin=-0.02, vmax=0.02,
                   aspect="auto", interpolation="nearest")
    n_tasks = cos.shape[0]
    ax.set_xticks(range(n_tasks), [f"E{i}" for i in range(n_tasks)])
    ax.set_yticks(range(n_tasks), [f"E{i}" for i in range(n_tasks)])
    for i in range(n_tasks):
        for j in range(n_tasks):
            val = float(cos[i, j])
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=7.8,
                    color="white" if abs(val) > 0.016 else "#111827")
    ax.set_xlabel("Task")
    ax.set_ylabel("Task")
    ax.set_title("(b) Engram slot-key cosine (WN18RR, E0$\\to$E4)",
                 loc="left")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("slot-key cosine", fontsize=8)
    cb.set_ticks([-0.02, 0.0, 0.02])
    cb.ax.tick_params(labelsize=7)

    # ---- (c) multi-hop rollout drift ----
    ax = axes[1, 0]
    drift = s15["rollout_drift"]
    hops = np.array([1, 2, 3, 4])
    styles = [
        ("guided prefix", "guided", "#16a34a", "-", "o"),
        ("chained, attractor 0", "chained", C_ETEM, "-", "s"),
        ("chained, attractor 2", "chained", C_HEB2, "--", "^"),
        ("chained, attractor 3", "chained", "#7c3aed", "--", "D"),
    ]
    base = next(d for d in drift if d["arm"] == "sw_etem_base")
    # guided is identical across arms; use base arm's guided series
    series = [("guided prefix", base["guided"], "#16a34a", "-", "o")]
    for d in drift:
        lab = f"chained, attractor {d['attractor_steps']}"
        col = {0: C_ETEM, 2: C_HEB2, 3: "#7c3aed"}[d["attractor_steps"]]
        ls = "-" if d["attractor_steps"] == 0 else "--"
        mk = {0: "s", 2: "^", 3: "D"}[d["attractor_steps"]]
        series.append((lab, d["chained"], col, ls, mk))
    for lab, data, col, ls, mk in series:
        vals = np.array([x[0] for x in data])
        sds = np.array([x[1] for x in data])
        ax.errorbar(hops, vals, yerr=sds, color=col, ls=ls, lw=1.7,
                    marker=mk, ms=5.0, mec="white", mew=0.5, capsize=2.2,
                    elinewidth=0.9, label=lab, zorder=3)
    ax.set_xticks(hops)
    ax.set_xticklabels(["1", "2", "3", "$\\geq$4"])
    ax.set_xlabel("Hop depth")
    ax.set_ylabel("cos(readout, true entity)")
    ax.set_title("(c) Multi-hop rollout drift (WN18RR)", loc="left")
    ax.set_ylim(0, 0.105)
    ax.legend(loc="upper right", handlelength=1.8)

    # ---- (d) spatial code: bits/spike with gridness annotated ----
    ax = axes[1, 1]
    rm = s15["rate_maps"]
    labels = []
    infos, gridness, colors = [], [], []
    for r in rm:
        bench = "Grid" if "grid10x10" in r["bench"] else "Multi-room"
        short = {"sw_etem": "SE-TEM", "engram_tem": "engram",
                 "random_sparse_etem": "rand-sp."}[r["arm"]]
        labels.append(f"{bench} · {short}")
        infos.append(r["mean_spatial_info"])
        gridness.append(r["gridness_top10"])
        colors.append(C_ETEM if r["arm"] == "sw_etem" else
                      (C_ETEM2 if r["arm"] == "engram_tem" else C_BASE))
    ys = np.arange(len(labels))[::-1]
    ax.barh(ys, infos, height=0.6, color=colors, alpha=0.88,
            edgecolor="white", lw=0.5, zorder=3)
    for y, info, gr in zip(ys, infos, gridness):
        ax.text(info - 0.03, y, f"{info:.2f} b/spike   gridness {gr:+.2f}",
                va="center", ha="right", fontsize=7.5, color="white",
                fontweight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.set_xlim(0, 1.62)
    ax.set_xlabel("Spatial information (bits/spike)")
    ax.set_title("(d) Place-like fields, no grid periodicity", loc="left")
    ax.grid(axis="y", visible=False)

    fig.tight_layout(h_pad=2.4, w_pad=2.2)
    fig.savefig(FIG / "fig_interpretability.png")
    plt.close(fig)
    print(f"saved {FIG / 'fig_interpretability.png'}")


# ----------------------------------------------------------------------
# 4. Calibration: reliability, accuracy vs confidence, risk-coverage
# ----------------------------------------------------------------------
def fig_calibration() -> None:
    s17 = json.load(open(ROOT / "results" / "stage17_calibration_multihop"
                         / "summary.json"))
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))

    ax = axes[0]
    arms = [
        ("stage14_wn18rr", "sw_etem_base", "SE-TEM (relation-aware)", C_ETEM, "o"),
        ("stage13_wn18rr", "sw_etem", "SE-TEM (relation-blind)", C_ETEM2, "s"),
        ("stage13_wn18rr", "hopfield_transformer", "Hopfield Transformer", C_BASE, "^"),
    ]
    for bench, arm, label, col, mk in arms:
        if bench not in s17 or arm not in s17[bench]:
            continue
        pc = s17[bench][arm]["pooled_calibration"]
        bins = [b for b in pc["reliability_bins"] if b["n"] > 0]
        xs = [b["mean_alpha"] for b in bins]
        ys = [b["accuracy"] for b in bins]
        ax.plot(xs, ys, marker=mk, ms=4.2, lw=1.4, color=col, label=label)
    ax.plot([0, 1], [0, 1], ls="--", lw=0.9, color=C_CHANCE, label="perfect")
    pc = s17["stage14_wn18rr"]["sw_etem_base"]["pooled_calibration"]
    ax.text(0.03, 0.97,
            f"SE-TEM: ECE={pc['ece_alpha']:.2f}\n"
            f"Brier={pc['brier_alpha']:.2f}",
            transform=ax.transAxes, va="top", fontsize=7.4,
            color="#334155")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.45)
    ax.set_xlabel("Predicted confidence ($\\alpha_t$)")
    ax.set_ylabel("Empirical hit rate")
    ax.set_title("(a) Reliability diagram", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.83), fontsize=7.0,
              handlelength=1.4)

    ax = axes[1]
    qs = pc["alpha_quartiles"]
    x = np.arange(len(qs))
    w = 0.38
    means = [q["mean_alpha"] for q in qs]
    accs = [q["accuracy"] for q in qs]
    ax.bar(x - w / 2, means, width=w, color=C_ETEM2, alpha=0.85,
           label="mean $\\alpha_t$")
    ax.bar(x + w / 2, accs, width=w, color=C_ETEM, alpha=0.9,
           label="hit rate")
    for i, (m, a) in enumerate(zip(means, accs)):
        ax.text(i - w / 2, m + 0.015, f"{m:.2f}", ha="center",
                fontsize=7.0, color="#0e7490")
        ax.text(i + w / 2, a + 0.015, f"{a:.3f}", ha="center",
                fontsize=7.0, color=C_ETEM)
    ax.set_xticks(x)
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Confidence / accuracy")
    ax.set_xlabel("Confidence quartile")
    ax.set_title("(b) Accuracy vs confidence (SE-TEM)", loc="left")
    ax.legend(loc="upper left", fontsize=7.2)

    ax = axes[2]
    for bench, arm, label, col, mk in [
        ("stage14_wn18rr", "sw_etem_base", "SE-TEM (rel-aware)", C_ETEM, "o"),
        ("stage13_wn18rr", "engram_tem", "engram TEM", C_ETEM2, "s"),
        ("stage13_wn18rr", "hopfield_transformer", "Hopfield Transformer", C_BASE, "^"),
    ]:
        if bench not in s17 or arm not in s17[bench]:
            continue
        rc = s17[bench][arm]["pooled_calibration"]["risk_coverage"]
        xs = [r["coverage"] for r in rc]
        ys = [r["risk"] for r in rc]
        ax.plot(xs, ys, lw=1.4, color=col, label=label)
        ax.scatter(xs[::3], ys[::3], s=13, color=col, marker=mk, zorder=3)
    base_risk = 1 - pc["hit_rate"]
    ax.axhline(base_risk, ls=":", lw=1.0, color=C_CHANCE)
    ax.text(1.0, base_risk, " overall risk", ha="right", va="bottom",
            fontsize=7.2, color=C_CHANCE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("Fraction of queries answered (coverage)")
    ax.set_ylabel("Risk = 1 - accuracy")
    ax.set_title("(c) Risk-coverage curve", loc="left")
    ax.legend(loc="lower left", fontsize=7.0)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG / "fig_calibration.png")
    plt.close(fig)
    print(f"saved {FIG / 'fig_calibration.png'}")


# ----------------------------------------------------------------------
# 5. Path-length evaluation: guided-prefix vs autonomous chaining
# ----------------------------------------------------------------------
def fig_path_length() -> None:
    s17 = json.load(open(ROOT / "results" / "stage17_calibration_multihop"
                         / "summary.json"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.9))
    specs = [
        ("stage14_wn18rr", "sw_etem_base", "SE-TEM (rel-aware)", C_ETEM, "-", "o"),
        ("stage13_wn18rr", "sw_etem", "SE-TEM (rel-blind)", C_ETEM2, "--", "s"),
        ("stage10_wn18rr", "sw_etem", "SE-TEM (5-seed protocol)", "#16a34a", ":", "^"),
        ("stage13_wn18rr", "hopfield_transformer", "Hopfield Transformer", C_BASE, "--", "D"),
    ]
    depths = ["2", "3", "4", "5+"]
    xs = np.arange(len(depths))
    for bench, arm, label, col, ls, mk in specs:
        if bench not in s17 or arm not in s17[bench]:
            continue
        bd = s17[bench][arm].get("pooled_by_depth", {})
        if not bd:
            continue
        vals = [bd.get(d, {}).get("guided_top1_cov") for d in depths]
        if all(v is None for v in vals):
            continue
        ax1.plot(xs, vals, ls=ls, marker=mk, ms=4.3, lw=1.5, color=col,
                 label=label)
    ax1.axhline(1/1000, color=C_CHANCE, ls=":", lw=0.9)
    ax1.text(0.02, 1/1000, " WN18RR chance ~0.001", color=C_CHANCE,
             fontsize=7.0, va="bottom")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(depths)
    ax1.set_xlabel("Query prefix depth bucket")
    ax1.set_ylabel("Guided Top-1 | covered")
    ax1.set_ylim(0, 0.75)
    ax1.set_title("(a) Guided-prefix retrieval", loc="left")
    ax1.legend(fontsize=7.0, loc="lower left")

    for bench, arm, label, col, mk in [
        ("stage14_wn18rr", "sw_etem_base", "SE-TEM (rel-aware)", C_ETEM, "o"),
        ("stage14_wn18rr", "sw_etem_attractor3", "SE-TEM + attractor 3", "#7c3aed", "D"),
        ("stage14_wn18rr", "sw_etem_gk_sparse", "SE-TEM + k-WTA state", C_HEB2, "^"),
        ("stage14_wn18rr", "sw_etem_factorized", "Factorized relations", C_ETEM2, "s"),
    ]:
        if bench not in s17 or arm not in s17[bench]:
            continue
        bd = s17[bench][arm].get("pooled_by_depth", {})
        vals = [bd.get(d, {}).get("chained_top1") for d in depths]
        if all(v is None for v in vals):
            continue
        ax2.plot(xs, vals, marker=mk, ms=4.3, lw=1.5, color=col, label=label)
    ax2.axhline(1/1000, color=C_CHANCE, ls=":", lw=0.9)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(depths)
    ax2.set_xlabel("Query prefix depth bucket")
    ax2.set_ylabel("Autonomous chained Top-1")
    ax2.set_ylim(0, 0.05)
    ax2.set_title("(b) Autonomous chaining", loc="left")
    ax2.legend(fontsize=7.0, loc="upper right")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG / "fig_path_length.png")
    plt.close(fig)
    print(f"saved {FIG / 'fig_path_length.png'}")


if __name__ == "__main__":
    fig_headline()
    fig_fit_retrieve()
    fig_interpretability()
    fig_calibration()
    fig_path_length()

