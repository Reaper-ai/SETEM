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
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 4.5), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # ---- (a) zero-shot across benchmarks (horizontal, log x) ----
    # (label, chance, sw_etem, best_baseline, ratio_label)
    benches = [
        ("Grid 10$\\times$10", 0.010, 0.4920, 0.0130, "49$\\times$"),
        ("Family trees", 0.028, 0.2520, 0.1110, "9$\\times$"),
        ("WN18RR", 0.0012, 0.0597, 0.0391, "50$\\times$"),
        ("Royal pedigrees", 0.0040, 0.0533, 0.0467, "13$\\times$"),
        ("FB15k-237", 0.0013, 0.0320, 0.1219, "24$\\times$"),
    ]
    ys = np.arange(len(benches))[::-1]
    for y, (label, ch, sw, base, ratio) in zip(ys, benches):
        ax1.plot([ch, sw], [y, y], color=C_ETEM, lw=1.4, alpha=0.28, zorder=1)
        ax1.scatter([ch], [y], marker="D", s=42, facecolor="white",
                    edgecolor=C_CHANCE, lw=1.4, zorder=3)
        ax1.scatter([base], [y], marker="s", s=44, color="#e08a00",
                    zorder=4)
        ax1.scatter([sw], [y], marker="o", s=74, color=C_ETEM,
                    edgecolor="white", lw=0.8, zorder=5)
        ax1.text(sw * 1.32, y, ratio, va="center", ha="left",
                 fontsize=8.2, color=C_ETEM, fontweight="bold")
    # annotate the one benchmark where replay wins
    ax1.annotate("replay\nbest", xy=(0.1219, 0),
                 xytext=(0.16, 0.45), fontsize=7.6, color="#b45309",
                 ha="center", va="bottom",
                 arrowprops=dict(arrowstyle="->", lw=0.9, color="#b45309"))
    ax1.set_xscale("log")
    ax1.set_xlim(0.00075, 2.2)
    ax1.set_ylim(-0.7, len(benches) - 0.25)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([b[0] for b in benches], fontsize=9)
    ax1.set_xticks([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    ax1.set_xticklabels(["0.001", "0.003", "0.01", "0.03", "0.1", "0.3", "1.0"])
    ax1.set_xlabel("Zero-shot Top-1 (log scale)")
    ax1.set_title("(a) Zero-shot relational retrieval", loc="left")
    ax1.grid(axis="y", visible=False)
    # legend proxies
    ax1.scatter([], [], marker="D", s=42, facecolor="white",
                edgecolor=C_CHANCE, lw=1.4, label="chance")
    ax1.scatter([], [], marker="s", s=44, color="#e08a00",
                label="best baseline")
    ax1.scatter([], [], marker="o", s=64, color=C_ETEM, label="SW-ETEM")
    ax1.legend(loc="lower right", handletextpad=0.5, borderaxespad=0.3)

    # ---- (b) task-E0 retention across continual stages (WN18RR) ----
    arms = [
        ("SW-ETEM", "sw_etem", C_ETEM, "-", "o"),
        ("Engram TEM", "engram_tem", C_ETEM2, "-", "s"),
        ("SW-TEM (Hebbian)", "sw_tem", C_HEB2, "--", "^"),
        ("Vanilla TEM (Hebbian)", "vanilla_tem", C_HEB, "--", "v"),
        ("Transformer", "transformer", C_BASE, ":", "x"),
    ]
    stages = np.arange(5)
    for label, arm, color, ls, mk in arms:
        files = sorted(glob.glob(
            str(ROOT / "results" / "stage10_wn18rr" / f"{arm}_seed*" / "results.json")))
        curves = []
        for f in files:
            R = np.asarray(json.load(open(f))["R"], dtype=float)
            curves.append([R[k - 1, 0] for k in range(1, 6)])
        C = np.asarray(curves)
        mean, sd = C.mean(0), C.std(0)
        ax2.plot(stages, mean, color=color, ls=ls, lw=1.9, marker=mk,
                 ms=5.2, mec="white", mew=0.6, label=label, zorder=3)
        ax2.fill_between(stages, mean - sd, mean + sd, color=color,
                         alpha=0.11, lw=0, zorder=1)
        if arm in ("sw_etem", "engram_tem"):
            ax2.annotate(f"{mean[-1]:.3f}",
                         xy=(4.0, mean[-1]), xytext=(4.10, mean[-1]),
                         fontsize=7.6, color=color, va="center",
                         fontweight="bold")
    ax2.set_xticks(stages)
    ax2.set_xticklabels(["E0", "E1", "E2", "E3", "E4"], fontsize=9)
    ax2.set_xlim(-0.25, 4.72)
    ax2.set_ylim(0, 0.105)
    ax2.set_xlabel("Continual training stage (tasks seen so far)")
    ax2.set_ylabel("Top-1 on task E0")
    ax2.set_title("(b) Retention of the first task E0 (WN18RR, 5 seeds)",
                  loc="left")
    ax2.legend(loc="upper right", ncol=1, handlelength=1.8)

    fig.tight_layout(w_pad=2.4)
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
    # data: list of (name, family, val_mse, zs, zs_label)
    # family: etem (SW-ETEM/engram), heb (Hebbian TEM), base (sequence)
    grid = [
        ("sw_etem", "sw", 0.974, 0.492),
        ("engram_tem", "etem", 1.039, 0.518),
        ("random_sparse_tem", "heb", 1.014, 0.000),
        ("sw_tem", "heb", 1.008, 0.013),
        ("vanilla_tem", "heb", 1.053, 0.013),
        ("gru", "base", 1.324, 0.013),
        ("transformer", "base", 0.916, 0.013),
    ]
    trees = [
        ("sw_etem", "sw", 1.053, 0.252),
        ("engram_tem", "etem", 1.091, 0.220),
        ("random_sparse_etem", "etem", 1.051, 0.229),
        ("sw_tem", "heb", 1.079, 0.206),
        ("vanilla_tem", "heb", 1.132, 0.144),
        ("gru", "base", 1.464, 0.111),
        ("transformer", "base", 0.129, 0.109),
    ]
    w18 = json.load(open(ROOT / "results" / "stage10_wn18rr" / "summary.json"))["models"]
    wn = []
    for name, m in w18.items():
        fam = "sw" if name == "sw_etem" else (
            "etem" if "etem" in name else
            "heb" if name.endswith("tem") else "base")
        wn.append((name, fam, m["val_mse"], m["zs_top1"]))
    c11 = json.load(open(ROOT / "results" / "stage11_complex_grid" / "summary.json"))["models"]
    cg = []
    for name, m in c11.items():
        fam = "sw" if name == "sw_etem" else (
            "etem" if "etem" in name else
            "heb" if name == "vanilla_tem" else "base")
        cg.append((name, fam, m["val_mse"], m["zs_doorway_top1_cov"]))

    specs = [
        ("(a) Grid 10$\\times$10", grid, 0.010, "linear", "ZS Top-1|cov"),
        ("(b) Family trees", trees, 0.028, "log", "ZS Top-1"),
        ("(c) WN18RR", wn, 0.0012, "linear", "ZS Top-1"),
        ("(d) Complex 4-room grid", cg, 0.0083, "log", "Doorway ZS Top-1|cov"),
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
                           "sw": "SW-ETEM", "etem": "engram TEM",
                           "heb": "Hebbian TEM", "base": "sequence baseline",
                       }[fam] if name in ("sw_etem", "engram_tem", "sw_tem", "transformer") else None)
        # chance line
        ax.axhline(chance, color=C_CHANCE, ls=":", lw=1.0, zorder=1)
        ax.text(0.99, chance, "chance", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=7.2, color=C_CHANCE)
        # annotate SW-ETEM and best-fit arm
        sw = next(d for d in data if d[0] == "sw_etem")
        bestfit = min(data, key=lambda d: d[2])
        ax.annotate("SW-ETEM", xy=(sw[2], sw[3]),
                    xytext=(0, 11 if sw[3] < 0.8 * max(d[3] for d in data) else -15),
                    textcoords="offset points", ha="center",
                    fontsize=7.8, color=C_ETEM, fontweight="bold")
        if bestfit[0] != "sw_etem":
            ax.annotate(f"best fit: {bestfit[0]}", xy=(bestfit[2], bestfit[3]),
                        xytext=(0, 12), textcoords="offset points",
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
        rs = _spearman([d[2] for d in data], [d[3] for d in data])
        ax.text(0.98, 0.96, f"Spearman $\\rho$ = {rs:+.2f}",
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
        plt.Line2D([], [], marker="o", ls="", color=C_ETEM, ms=7.5, label="SW-ETEM"),
        plt.Line2D([], [], marker="s", ls="", color=C_ETEM2, ms=6, label="engram TEM"),
        plt.Line2D([], [], marker="^", ls="", color="#f08a5d", ms=6, label="Hebbian TEM"),
        plt.Line2D([], [], marker="D", ls="", color=C_BASE, ms=5.5, label="sequence baseline"),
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
        rows.append((f"{bench} · {arm}", g["auroc_cov"], is_heb))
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
        short = {"sw_etem": "SW-ETEM", "engram_tem": "engram",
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


if __name__ == "__main__":
    fig_headline()
    fig_fit_retrieve()
    fig_interpretability()

