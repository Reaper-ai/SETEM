#!/usr/bin/env python3
"""Vector figures for the revised SE-TEM manuscript.

Produces LaTeX-compatible PDF figures (plus PNG previews for inspection):
  fig1_original_tem.pdf               conventional TEM architecture
  fig2_engram_motivation.pdf          biological motivation + proposed mechanism
  fig3_grid_environments.pdf          four real grid-world conditions
  fig4_family_trees.pdf               real family-tree & royal-pedigree queries
  fig5_memory_capacity.pdf            bounded episodic memory capacity & policy

Grid worlds, family trees and royal pedigrees are instantiated from the
project's actual data generators (seed 42) so that all layouts, walks,
edges, node identities and queries shown are faithful to the experiments.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.titlesize": 9.4,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 160,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

# Shared academic palette
C_OBS = "#2b6cb0"       # observed / available transitions
C_WALK = "#0f766e"      # context walk and stored transitions
C_QUERY = "#c2410c"     # held-out queried edge
C_TARGET = "#d97706"    # target / predicted answer
C_MEM = "#6d28d9"       # episodic memory
C_HEB = "#64748b"       # conventional Hebbian memory
C_DARK = "#1e293b"
C_MUTED = "#64748b"
C_BG = "#f8fafc"
C_BOX = "#eef2f7"
C_WALL = "#334155"


def box(ax, x, y, w, h, text, fc=C_BOX, ec=C_MUTED, fs=8.0, lw=0.9,
        bold=False, rounding=0.02, color=None):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0.005,rounding_size={rounding}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=color or C_DARK,
            fontweight="bold" if bold else "normal", zorder=4,
            linespacing=1.25)
    return p


def arrow(ax, x1, y1, x2, y2, color=C_DARK, lw=1.1, ls="-",
          style="-|>", ms=9, rad=0.0, zorder=3):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=ms, linewidth=lw,
                                 linestyle=ls, color=color,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=1, shrinkB=1, zorder=zorder))


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print(f"saved {FIG / f'{name}.pdf'} (+ png preview)")


# ---------------------------------------------------------------------------
# Figure 1: Conventional TEM architecture
# ---------------------------------------------------------------------------
def fig1_original_tem():
    fig, ax = plt.subplots(figsize=(11.4, 5.6))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    ax.text(0.15, 5.38, "Conventional Tolman–Eichenbaum Machine (TEM)",
            fontsize=11.5, fontweight="bold", color=C_DARK)
    ax.text(0.15, 5.14,
            "Hippocampal-inspired relational state + transient Hebbian successor memory "
            "(Whittington et al., 2020)",
            fontsize=8.2, color=C_MUTED)

    # Top band: biological correspondence
    box(ax, 0.2, 4.05, 3.1, 0.82,
        "Medial entorhinal cortex\ngrid-like representations",
        fc="#e6f4f1", ec=C_WALK, fs=8.5, bold=True)
    box(ax, 3.95, 4.05, 3.25, 0.82,
        "Hippocampal formation\nplace-like / relational code",
        fc="#e8eef9", ec=C_OBS, fs=8.5, bold=True)
    box(ax, 7.85, 4.05, 3.3, 0.82,
        "Successor-style prediction\nof future state occupancy",
        fc="#f3eefb", ec=C_MEM, fs=8.5, bold=True)
    arrow(ax, 3.32, 4.46, 3.92, 4.46, color=C_MUTED)
    arrow(ax, 7.22, 4.46, 7.82, 4.46, color=C_MUTED)
    ax.text(0.2, 3.87, "Biological motivation (correspondence, not identity)",
            fontsize=7.4, color=C_MUTED, style="italic")

    # Bottom band: computational architecture
    box(ax, 0.2, 1.62, 1.35, 1.45,
        "Observation\n$x_t$\n(one-hot /\nfeature vector)",
        fc=C_BG, ec=C_MUTED, fs=8.0)
    box(ax, 1.95, 1.62, 1.45, 1.45,
        "Relation-conditioned\nrecurrent update\n$W_{r_t}$",
        fc="#e8eef9", ec=C_OBS, fs=6.4, bold=True)
    box(ax, 3.85, 1.62, 1.85, 1.45,
        "Recurrent relational\nstate $g_t$\n(path-integrated\nwalk representation)",
        fc="#e6f4f1", ec=C_WALK, fs=8.0, bold=True)
    box(ax, 6.15, 1.62, 2.4, 1.45,
        "Hebbian associative\nmemory $M$\n$M \\leftarrow M + g_{t-1} x_t^\\top$\n(transient, per episode)",
        fc="#f1f5f9", ec=C_HEB, fs=7.9, bold=True)
    box(ax, 9.0, 1.62, 2.15, 1.45,
        "Successor readout\n$\\hat{x}_{t+1} = M^\\top g_t$\nsoftmax / cosine argmax\nover observations",
        fc="#f3eefb", ec=C_MEM, fs=7.9, bold=True)

    arrow(ax, 1.57, 2.34, 1.92, 2.34)
    arrow(ax, 3.42, 2.34, 3.82, 2.34)
    arrow(ax, 5.72, 2.34, 6.12, 2.34)
    arrow(ax, 8.57, 2.34, 8.97, 2.34)
    # recurrent loop on g_t
    arrow(ax, 4.45, 3.09, 4.45, 3.52, color=C_WALK, lw=1.0)
    arrow(ax, 4.45, 3.52, 2.68, 3.52, color=C_WALK, lw=1.0)
    arrow(ax, 2.68, 3.52, 2.68, 3.09, color=C_WALK, lw=1.0)
    ax.text(3.55, 3.62, "$g_{t-1}$ feedback", ha="center", fontsize=7.2,
            color=C_WALK)

    # relation conditioning input
    box(ax, 2.02, 0.86, 1.32, 0.56, "edge relation $r_t$",
        fc=C_BG, ec=C_MUTED, fs=7.4)
    arrow(ax, 2.68, 1.44, 2.68, 1.59, color=C_OBS, lw=1.0)

    # bottom annotation
    ax.text(0.2, 0.48,
            "Key property: $g_t$ integrates the walk; the Hebbian matrix binds visited state–observation pairs "
            "and is rebuilt (reset) between episodes.",
            fontsize=7.5, color=C_DARK)
    ax.text(0.2, 0.18,
            "The proposed SE-TEM retains the state–memory split but replaces dense recurrence and transient "
            "Hebbian storage with a sparse recurrent operator and a bounded episodic prototype bank.",
            fontsize=7.5, color=C_MUTED, style="italic")

    save(fig, "fig1_original_tem")


# ---------------------------------------------------------------------------
# Figure 2: Engram-inspired motivation and proposed mechanism
# ---------------------------------------------------------------------------
def fig2_engram_motivation():
    fig, ax = plt.subplots(figsize=(11.4, 6.4))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    ax.text(0.15, 6.18, "Engram-inspired motivation and the proposed computational mechanism",
            fontsize=11.5, fontweight="bold", color=C_DARK)
    ax.text(0.15, 5.95,
            "Part A provides biological design motivation only; Part B is the implemented model, "
            "not a physical engram or a claim of biological equivalence.",
            fontsize=8.0, color=C_MUTED, style="italic")

    # ---- Part A
    box(ax, 0.2, 4.28, 11.0, 1.48, "", fc="#fbf7f2", ec="#d6c3ad", lw=1.0)
    ax.text(0.36, 5.50, "A  Biological motivation (conceptual, not a validation target)",
            fontsize=9.2, fontweight="bold", color="#9a5b16")

    # neuron ensemble drawing
    cx, cy = 1.45, 5.02
    rng = np.random.RandomState(7)
    pts = rng.uniform(-0.40, 0.40, size=(9, 2)) + [cx, cy]
    for i in range(len(pts)):
        ax.add_patch(Circle(pts[i], 0.075, facecolor=C_TARGET if i in (1, 4, 7)
                            else "#e2e8f0",
                            edgecolor=C_TARGET if i in (1, 4, 7) else C_MUTED,
                            lw=0.8, zorder=4))
        for j in range(i + 1, len(pts)):
            if np.linalg.norm(pts[i] - pts[j]) < 0.48:
                ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]],
                        color="#cbd5e1", lw=0.6, zorder=2)
    ax.text(cx, 4.36, "experience-dependent\nensemble activation",
            ha="center", fontsize=7.0, color=C_DARK)

    arrow(ax, 2.35, 4.98, 3.15, 4.98, color="#9a5b16")
    box(ax, 3.22, 4.52, 2.45, 0.82,
        "memory-associated\nrepresentation\n(consolidated trace)",
        fc="#fff7ed", ec=C_TARGET, fs=7.8, bold=True)
    arrow(ax, 5.70, 4.98, 6.5, 4.98, color="#9a5b16")
    box(ax, 6.58, 4.52, 2.1, 0.82, "partial cue /\nrecall context",
        fc="#fff7ed", ec=C_TARGET, fs=7.8)
    arrow(ax, 8.70, 4.98, 9.45, 4.98, color="#9a5b16")

    cx2, cy2 = 10.15, 5.02
    pts2 = rng.uniform(-0.42, 0.42, size=(9, 2)) + [cx2, cy2]
    for i in range(len(pts2)):
        ax.add_patch(Circle(pts2[i], 0.075,
                            facecolor=C_TARGET if i in (1, 4, 7) else "#e2e8f0",
                            edgecolor=C_TARGET if i in (1, 4, 7) else C_MUTED,
                            lw=0.8, zorder=4))
    ax.text(cx2, 4.36, "reactivation during recall",
            ha="center", fontsize=7.0, color=C_DARK)

    # ---- Part B
    box(ax, 0.2, 0.55, 11.0, 3.52, "", fc="#f6f8fc", ec="#b9c7dc", lw=1.0)
    ax.text(0.36, 3.82, "B  Proposed computational implementation (SE-TEM)",
            fontsize=9.2, fontweight="bold", color=C_OBS)

    # Row 1: experience -> state -> encoding
    box(ax, 0.38, 2.72, 1.75, 0.85, "context walk\n$(x_t, r_t)$",
        fc=C_BG, ec=C_MUTED, fs=8.0, bold=True)
    box(ax, 2.55, 2.72, 2.15, 0.85, "sparse relational state\n$g_t = \\mathrm{norm}((W_{r_t}\\odot S)g_{t-1} + W_{in}x_t)$",
        fc="#e8eef9", ec=C_OBS, fs=7.2, bold=True)
    box(ax, 5.12, 2.72, 2.35, 0.85, "conjunctive encoding\n$p_t = [\\mathrm{norm}(g_{t-1});\\,\\mathrm{norm}(x_t)]$",
        fc="#f3eefb", ec=C_MEM, fs=7.4, bold=True)
    box(ax, 7.90, 2.72, 3.1, 0.85, "bounded episodic prototype bank $E$\n$n_s$ slots; competitive / FIFO allocation",
        fc="#ede9fe", ec=C_MEM, fs=7.8, bold=True)
    arrow(ax, 2.15, 3.14, 2.52, 3.14)
    arrow(ax, 4.72, 3.14, 5.09, 3.14)
    arrow(ax, 7.49, 3.14, 7.87, 3.14)
    ax.text(5.20, 2.52, "memory write (detached; fixed float budget)",
            fontsize=6.8, color=C_MEM,
            bbox=dict(facecolor="#f6f8fc", edgecolor="none", pad=0.4))

    # Row 2: retrieval and readout
    box(ax, 0.38, 1.02, 2.1, 1.05, "query cue: guided prefix\nreplayed through $g_t$\n(no memory writes)",
        fc=C_BG, ec=C_MUTED, fs=7.6, bold=True)
    box(ax, 2.95, 1.02, 2.55, 1.05,
        "cue-dependent retrieval\ntop-$k$ Modern Hopfield attention\n$c_t = \\max_i \\mathrm{softmax}(\\beta E q)_i$",
        fc="#ede9fe", ec=C_MEM, fs=7.4, bold=True)
    box(ax, 5.95, 1.02, 2.55, 1.05,
        "scale-matched confidence gate\n$\\hat{x}_{t+1} = (1-\\alpha_t)W_{out}g_t + \\alpha_t \\bar{m}_t$\n$\\alpha_t = \\sigma(\\gamma(c_t-\\tau))$",
        fc="#e6f4f1", ec=C_WALK, fs=7.3, bold=True)
    box(ax, 8.95, 1.02, 2.05, 1.05, "predicted\nobservation\n$\\hat{x}_{t+1}$",
        fc="#fff7ed", ec=C_TARGET, fs=8.2, bold=True)
    arrow(ax, 2.50, 1.54, 2.92, 1.54)
    arrow(ax, 5.52, 1.54, 5.92, 1.54)
    arrow(ax, 8.52, 1.54, 8.92, 1.54)
    # memory -> retrieval vertical connection
    arrow(ax, 9.45, 2.70, 4.75, 2.11, color=C_MEM, lw=1.0, rad=0.05)

    # Contrast strip
    box(ax, 0.38, 0.62, 5.35, 0.32,
        "Conventional TEM: transient dense Hebbian $M$ (no slot bank or gate)",
        fc="#f1f5f9", ec=C_HEB, fs=6.6)
    box(ax, 5.95, 0.62, 5.05, 0.32,
        "Proposed SE-TEM: bounded slot bank $E$ + gated scale-matched readout",
        fc="#ede9fe", ec=C_MEM, fs=6.6)

    save(fig, "fig2_engram_motivation")


# ---------------------------------------------------------------------------
# Figure 3: Four real grid-world evaluation environments
# ---------------------------------------------------------------------------
def _draw_grid(ax, cells, edges, walls, walk, query_edge, title, subtitle,
               cov_text, gaps=None, obstacles=None):
    """Draw an actual grid layout with walk, transitions and query edge."""
    g = cells
    ax.set_xlim(-0.6, g - 0.4)
    ax.set_ylim(-0.6, g - 0.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=9.3, fontweight="bold",
                 color=C_DARK, pad=18)
    ax.text(-0.5, -0.45, subtitle, fontsize=7.0, color=C_MUTED)

    for r in range(g):
        for c in range(g):
            u = r * g + c
            if u in walls:
                fc = C_WALL if (obstacles is None or u not in obstacles) else "#475569"
                ax.add_patch(Rectangle((c - 0.5, g - 1 - r - 0.5), 1, 1,
                                       facecolor=fc, edgecolor="white",
                                       linewidth=0.35, zorder=1))
            else:
                ax.add_patch(Rectangle((c - 0.5, g - 1 - r - 0.5), 0.96, 0.96,
                                       facecolor="#f1f5f9", edgecolor="#cbd5e1",
                                       linewidth=0.35, zorder=1))
    if gaps:
        for gap in gaps:
            r, c = divmod(int(gap), g)
            ax.add_patch(Rectangle((c - 0.48, g - 1 - r - 0.48), 0.96, 0.96,
                                   facecolor="#ede9fe", edgecolor=C_MEM,
                                   linewidth=1.3, zorder=2))
    # sparse representation of available train transitions (sample of edges)
    for (u, v) in edges[::max(1, len(edges) // 110)]:
        ru, cu = divmod(int(u), g)
        rv, cv = divmod(int(v), g)
        ax.plot([cu, cv], [g - 1 - ru, g - 1 - rv],
                color=C_OBS, lw=0.45, alpha=0.38, zorder=2)
    # context walk segment
    if len(walk) > 1:
        xs = [divmod(int(s), g)[1] for s in walk]
        ys = [g - 1 - divmod(int(s), g)[0] for s in walk]
        ax.plot(xs, ys, color=C_WALK, lw=1.7, alpha=0.92, zorder=4)
        ax.scatter([xs[0]], [ys[0]], s=18, color=C_WALK, zorder=5)
        ax.scatter([xs[-1]], [ys[-1]], s=18, facecolor="white",
                   edgecolor=C_WALK, lw=1.2, zorder=5)
    # queried held-out edge
    if query_edge is not None:
        u, v = query_edge
        ru, cu = divmod(int(u), g)
        rv, cv = divmod(int(v), g)
        arrow(ax, cu, g - 1 - ru, cv, g - 1 - rv, color=C_QUERY,
              lw=2.0, ls="--", ms=11, zorder=7)
        ax.scatter([cu], [g - 1 - ru], s=30, facecolor="white",
                   edgecolor=C_QUERY, lw=1.5, zorder=6)
        ax.scatter([cv], [g - 1 - rv], s=45, marker="*", color=C_TARGET,
                   edgecolor="white", lw=0.5, zorder=8)
    ax.text(1.0, 1.02, cov_text, transform=ax.transAxes,
            fontsize=6.8, color=C_QUERY, ha="right", va="bottom",
            fontweight="bold")


def fig3_grid_environments():
    from results.src.data.tiny_grid_world import TinyGridWorld
    from results.src.data.complex_grid_world import ComplexGridWorld

    d10 = TinyGridWorld(grid_size=10, n_envs=8, obs_dim=32, heldout_frac=0.2,
                        seed=42, traj_length=30, n_train_trajectories=24,
                        n_val_trajectories=8).generate()

    def walk10(cond):
        adj = d10.adjacency_train if cond == "strict" else d10.adjacency
        rng = np.random.RandomState(10000 * 6 + 100 * 100 + 42)
        s = int(rng.randint(0, 100))
        w = [s]
        for _ in range(99):
            nb = torch_where(adj[w[-1]])
            w.append(nb[int(rng.randint(0, len(nb)))])
        return w

    def torch_where(row):
        return [int(i) for i, val in enumerate(row.tolist()) if val > 0]

    w10_strict, w10_revealed = walk10("strict"), walk10("revealed")
    w10_edges = set(zip(w10_revealed[:-1], w10_revealed[1:]))
    heldout10 = [tuple(map(int, e)) for e in d10.heldout_edges.tolist()]
    cov10 = [(u, v) for u, v in heldout10 for u, v in ((u, v), (v, u))
             if (u, v) in w10_edges]
    q10 = cov10[0]  # a genuinely traversed held-out edge in the revealed walk

    cw = ComplexGridWorld(grid_size=12, n_envs=8, obs_dim=48, object_dim=16,
                          n_objects=6, n_obstacles=8, seed=42, traj_length=30,
                          n_train_trajectories=24, n_val_trajectories=8,
                          action_probs={"move": 0.75, "observe": 0.12,
                                        "interact": 0.13})
    dc = cw.generate()
    wall = 6
    base_walls = {r * 12 + c for r in range(12) for c in range(12)
                  if r == wall or c == wall} - set(int(x) for x in dc.gap_cells.tolist())
    obs6 = set(dc.metadata["obstacles_per_env"][6])
    ws = cw.walk(6, 100, 10000 * 6 + 100 * 100 + 42, strict=True)["states"]
    wr = cw.walk(6, 100, 10000 * 6 + 100 * 100 + 42, strict=False)["states"]
    wre = set(zip(wr[:-1], wr[1:]))
    cov_c = [tuple(map(int, e)) for e in dc.doorway_edges.tolist()
             if tuple(map(int, e)) in wre]
    qc = cov_c[0]  # a genuinely traversed doorway crossing

    # Window around the crossing for visibility (strict shown on same cells)
    idx = next(i for i in range(len(wr) - 1)
               if (wr[i], wr[i + 1]) == qc)
    a, b = max(0, idx - 7), min(len(wr), idx + 7)
    wr_seg, ws_seg = wr[a:b], ws[a:b]
    # render all 12x12 with highlighted walk segment
    def adj_edges(mat):
        return [(int(u), int(v))
                for u, row in enumerate(mat.tolist())
                for v, val in enumerate(row) if val > 0]

    edges_full = adj_edges(dc.adjacency[6])
    edges_strict = adj_edges(dc.adjacency_strict[6])

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 10.2))
    _draw_grid(axes[0, 0], 10,
               [(u, v) for u, row in enumerate(d10.adjacency_train.tolist())
                for v, val in enumerate(row) if val > 0],
               walls=set(), walk=w10_strict[:100], query_edge=None,
               title="(a) $10{\\times}10$ grid — strict walk",
               subtitle="held-out edges closed; no final-hop edge walked",
               cov_text="coverage 0.000 | raw Top-1 0.004")
    _draw_grid(axes[0, 1], 10,
               [(u, v) for u, row in enumerate(d10.adjacency_train.tolist())
                for v, val in enumerate(row) if val > 0],
               walls=set(), walk=w10_revealed[:100], query_edge=q10,
               title="(b) $10{\\times}10$ grid — revealed walk",
               subtitle="held-out edge crossed in context (recency lookup)",
               cov_text="coverage 0.194 | Top-1|cov 0.412")
    _draw_grid(axes[1, 0], 12, edges_strict,
               walls=base_walls | obs6, walk=ws_seg,
               query_edge=None, gaps=dc.gap_cells.tolist(), obstacles=obs6,
               title="(c) Four-room doorway grid — strict walk",
               subtitle="doorway gaps closed; training confined to rooms",
               cov_text="coverage 0.000 | raw Top-1 0.000")
    _draw_grid(axes[1, 1], 12, edges_full,
               walls=base_walls | obs6, walk=wr_seg,
               query_edge=qc, gaps=dc.gap_cells.tolist(), obstacles=obs6,
               title="(d) Four-room doorway grid — revealed walk",
               subtitle="doorway gap crossed in context (recency lookup)",
               cov_text="coverage 0.144 | Top-1|cov 0.292")

    # Shared legend strip
    handles = [
        plt.Line2D([], [], color=C_OBS, lw=1.3, alpha=0.6,
                   label="available training transition"),
        plt.Line2D([], [], color=C_WALK, lw=2.0, label="context walk / stored pair"),
        plt.Line2D([], [], color=C_QUERY, lw=1.8, ls="--",
                   label="held-out queried transition"),
        plt.Line2D([], [], marker="*", color=C_TARGET, ls="", ms=9,
                   label="target prediction"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#ede9fe", edgecolor=C_MEM,
                      label="doorway gap (held out)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.005), frameon=False,
               handlelength=1.7, columnspacing=1.2)
    fig.suptitle("Four grid-world conditions (actual environment 6 layouts and seed-42 context walks)",
                 fontsize=10.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0.032, 1, 0.975), h_pad=1.6, w_pad=1.6)
    save(fig, "fig3_grid_environments")


# ---------------------------------------------------------------------------
# Figure 4: Actual family-tree and royal-pedigree queries
# ---------------------------------------------------------------------------
def fig4_family_trees():
    from results.src.data.family_tree import FamilyTree
    from results.src.data.royal_pedigrees import RoyalPedigrees

    ft = FamilyTree(n_families=8, depth=4, obs_dim=32, n_founder_couples=2,
                    kids_per_couple=3, seed=42, traj_length=30,
                    n_train_trajectories=24, n_val_trajectories=8).generate()
    ro = ft.rel_of[6]
    q_gp = next(q for q in ft.queries[6]
                if q.rel == "grandparent" and q.prefix == [10, 6])
    q_ua = next(q for q in ft.queries[6]
                if q.rel == "uncle_aunt" and q.prefix == [11, 6])

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.0))
    ax = axes[0]
    ax.set_title("(a) Hierarchical family trees — real family 6",
                 loc="left", fontsize=9.5, fontweight="bold")
    # positions for family-tree subgraph
    pos = {0: (0.6, 3.6), 1: (1.8, 3.6), 4: (3.0, 3.6), 5: (4.2, 3.6),
           6: (1.2, 2.3), 10: (0.6, 0.9), 11: (3.0, 0.9)}
    # observed edges: parent/child and sibling
    obs_edges = [((10, 6), "parent/child"), ((6, 0), "parent/child"),
                 ((6, 1), "parent/child"), ((11, 6), "parent/child"),
                 ((6, 4), "sibling"), ((6, 5), "sibling")]
    for (u, v), rel in obs_edges:
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        arrow(ax, x1, y1, x2, y2, color=C_OBS, lw=1.5, ls="-", ms=9,
              rad=0.04 if (u, v) == (6, 4) else 0.0)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.12, rel, ha="center", fontsize=6.5, color=C_OBS,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.35,
                          alpha=0.85))
    # guided prefixes (overlay offset)
    for (u, v) in [(10, 6), (11, 6)]:
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        arrow(ax, x1 - 0.07, y1 + 0.04, x2 - 0.07, y2 + 0.04,
              color=C_WALK, lw=1.0, style="-|>", ms=8)
    # held-out shortcuts
    for (u, v), lab in [((10, 0), "grandparent"), ((10, 1), "grandparent"),
                        ((11, 4), "uncle/aunt"), ((11, 5), "uncle/aunt")]:
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        arrow(ax, x1, y1, x2, y2, color=C_QUERY, lw=1.5, ls="--", ms=9,
              rad=0.18 if u == 10 else -0.18)
    for n, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), 0.22, facecolor="white",
                            edgecolor=C_DARK, lw=1.1, zorder=6))
        ax.text(x, y, f"n{n}", ha="center", va="center", fontsize=7.1,
                color=C_DARK, zorder=7)
    for t in q_gp.targets + [t for t in q_ua.targets if t not in q_gp.targets]:
        x, y = pos[t]
        ax.add_patch(Circle((x, y), 0.29, facecolor="none",
                            edgecolor=C_TARGET, lw=2.0, zorder=5))
    ax.text(0.05, -0.22,
            "Grandparent query: prefix [n10, n6]  →  targets {n0, n1};  "
            "uncle/aunt: [n11, n6]  →  {n4, n5}\n"
            "Final hop (n6→n0/n1, n6→n4/n5) is walkable; shortcut is held out.  "
            "5-seed coverage 0.633 | Top-1|cov 0.208",
            fontsize=6.9, color=C_DARK, va="top",
            bbox=dict(boxstyle="round,pad=0.30", fc=C_BG, ec="#cbd5e1"))
    ax.set_xlim(-0.1, 4.85)
    ax.set_ylim(-1.0, 4.3)
    ax.axis("off")

    # ---- Panel b: Royal pedigrees (Habsburg, real Wikidata QIDs)
    rp = RoyalPedigrees(n_dynasties=6, seed=42).generate()
    z = np.load(ROOT / "data" / "royal_pedigrees_cache.npz", allow_pickle=True)
    lab = [str(s) for s in z["labels_0"]]
    q = next(q for q in rp.queries[0] if q.rel == "great_grandparent"
             and q.prefix == [0, 1, 4])
    ax = axes[1]
    ax.set_title("(b) Royal pedigrees — Habsburg dynasty, real Wikidata entities",
                 loc="left", fontsize=9.5, fontweight="bold")
    pos2 = {9: (0.55, 3.5), 13: (2.75, 3.5), 4: (1.65, 2.35),
            1: (1.0, 1.15), 0: (0.25, 0.2)}
    for u, v in [(0, 1), (1, 4), (4, 9), (4, 13)]:
        x1, y1 = pos2[u]
        x2, y2 = pos2[v]
        arrow(ax, x1, y1, x2, y2, color=C_OBS, lw=1.5,
              rad=0.05 if (u, v) == (4, 13) else 0.0)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx + 0.12, my, "child→parent", fontsize=6.5,
                color=C_OBS, ha="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.35,
                          alpha=0.85))
    # guided prefix overlay on first two edges
    for u, v in [(0, 1), (1, 4)]:
        x1, y1 = pos2[u]
        x2, y2 = pos2[v]
        arrow(ax, x1 - 0.05, y1 + 0.05, x2 - 0.05, y2 + 0.05,
              color=C_WALK, lw=1.1, ms=8)
    for u, v in [(0, 9), (0, 13)]:
        x1, y1 = pos2[u]
        x2, y2 = pos2[v]
        arrow(ax, x1, y1, x2, y2, color=C_QUERY, lw=1.6, ls="--", ms=10,
              rad=0.22 if v == 9 else -0.18)
    for n, (x, y) in pos2.items():
        ax.add_patch(Circle((x, y), 0.24, facecolor="white",
                            edgecolor=C_DARK, lw=1.1, zorder=6))
        ax.text(x, y, lab[n], ha="center", va="center", fontsize=6.1,
                color=C_DARK, zorder=7)
    for t in q.targets:
        x, y = pos2[t]
        ax.add_patch(Circle((x, y), 0.31, facecolor="none",
                            edgecolor=C_TARGET, lw=2.0, zorder=5))
    ax.text(3.05, 2.35,
            "Great-grandparent query:\n"
            "prefix [Q51056, Q156659, Q164504]\n"
            "targets {Q312325, Q158229}\n\n"
            "Final hop (Q164504→target) is\n"
            "walkable; great-grandparent\n"
            "shortcut is held out.\n\n"
            "5-seed coverage 0.076 |\n"
            "Top-1|cov 0.603",
            fontsize=7.2, color=C_DARK, va="center",
            bbox=dict(boxstyle="round,pad=0.35", fc=C_BG, ec="#cbd5e1"))
    ax.text(0.1, -0.35,
            "Guided prefixes are overlaid in teal on both panels.",
            fontsize=6.6, color=C_MUTED)
    ax.set_xlim(-0.2, 5.5)
    ax.set_ylim(-0.5, 4.25)
    ax.axis("off")

    handles = [
        plt.Line2D([], [], color=C_OBS, lw=1.6, label="observed walkable relation"),
        plt.Line2D([], [], color=C_WALK, lw=1.2, label="guided query prefix"),
        plt.Line2D([], [], color=C_QUERY, lw=1.6, ls="--",
                   label="held-out queried shortcut"),
        plt.Line2D([], [], marker="o", ms=9, markerfacecolor="none",
                   markeredgecolor=C_TARGET, markeredgewidth=2, ls="",
                   label="expected prediction (target)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.01), frameon=False)
    fig.suptitle("Relational retrieval: observed context relations, held-out shortcuts and predicted answers",
                 fontsize=10.2, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95), w_pad=2.0)
    save(fig, "fig4_family_trees")


# ---------------------------------------------------------------------------
# Figure 5: Bounded episodic memory capacity and management
# ---------------------------------------------------------------------------
def fig5_memory_capacity():
    fig, ax = plt.subplots(figsize=(11.4, 6.4))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    ax.text(0.15, 6.16, "Bounded episodic memory: slots, occupancy and replacement",
            fontsize=11.2, fontweight="bold", color=C_DARK)
    ax.text(0.15, 5.92,
            "Implementation-derived schematic (no fabricated occupancy time series): "
            "fixed slot bank, competitive/FIFO replacement, and top-$k$ cue-dependent retrieval.",
            fontsize=7.7, color=C_MUTED, style="italic")

    # ---- Slot bank visualisation
    n_slots = 24
    occ = list(range(15))
    box(ax, 0.25, 3.55, 10.9, 2.18, "", fc="#faf8ff", ec="#c4b5fd", lw=1.0)
    ax.text(0.42, 5.46, "Episodic prototype bank $E \\in \\mathbb{R}^{n_s \\times (n_g + n_x)}$",
            fontsize=9.0, fontweight="bold", color=C_MEM)
    ax.text(0.42, 5.18,
            "Each slot stores a conjunctive trace $p_t = [\\mathrm{norm}(g_{t-1});\\,\\mathrm{norm}(x_t)]$; "
            "darker slots were updated on the current experience.",
            fontsize=7.3, color=C_DARK)

    x0, y0, sw, sh, gap = 0.42, 4.18, 0.40, 0.56, 0.045
    for i in range(n_slots):
        x = x0 + i * (sw + gap)
        if i in occ:
            fc = "#ddd6fe" if i not in (6, 14) else "#a78bfa"
            ec = C_MEM
        else:
            fc, ec = "white", "#cbd5e1"
        ax.add_patch(Rectangle((x, y0), sw, sh, facecolor=fc,
                               edgecolor=ec, linewidth=0.9, zorder=3))
        ax.text(x + sw / 2, y0 + sh / 2, str(i), ha="center", va="center",
                fontsize=6.4, color=C_DARK if i in occ else C_MUTED, zorder=4)
    ax.annotate("most similar active slot updated\n(cosine > 0.5, lr 0.1)",
                xy=(x0 + 6.2 * (sw + gap), y0 + sh),
                xytext=(x0 + 1.6 * (sw + gap), 5.09),
                fontsize=6.4, color=C_MEM, va="top",
                arrowprops=dict(arrowstyle="->", color=C_MEM, lw=0.9))
    ax.annotate("else recruit inactive slot, or\nleast-relevant active slot",
                xy=(x0 + 14.2 * (sw + gap), y0 + sh),
                xytext=(x0 + 12.8 * (sw + gap), 5.09),
                fontsize=6.4, color=C_MEM, va="top",
                arrowprops=dict(arrowstyle="->", color=C_MEM, lw=0.9))
    ax.text(x0, 3.78,
            f"occupied: {len(occ)} / {n_slots} (schematic)      "
            f"unoccupied: {n_slots - len(occ)} / {n_slots}      "
            "fixed float budget, asserted identical across memory-equipped arms",
            fontsize=7.2, color=C_DARK)

    # ---- Lower row: three independent panels
    box(ax, 0.25, 0.35, 3.65, 2.90, "", fc=C_BG, ec="#cbd5e1")
    ax.text(0.42, 2.96, "Fixed capacities in the experiments",
            fontsize=8.6, fontweight="bold", color=C_DARK)
    ax.text(0.42, 2.64,
            "Knowledge graphs\n"
            "(WN18RR, FB15k-237)\n"
            "  $n_s = 256$,  $n_g = 256$,  $n_x = 64$\n"
            "  $256 \\times 320 = 81{,}920$ floats\n\n"
            "Grids and family trees\n"
            "  $n_s = 128$,  $n_g = 128$,  $n_x \\in \\{32, 48\\}$\n"
            "  $128 \\times (128 + n_x) = 20{,}480$ floats",
            fontsize=7.3, color=C_DARK, linespacing=1.25, va="top")

    box(ax, 4.10, 0.35, 3.55, 2.90, "", fc=C_BG, ec="#cbd5e1")
    ax.text(4.27, 2.96, "Capacity management and retrieval",
            fontsize=8.6, fontweight="bold", color=C_DARK)
    ax.text(4.27, 2.64,
            "Competitive allocation\n"
            "  update most similar active slot\n"
            "  ($\\cos > 0.5$), else recruit an\n"
            "  inactive or least-relevant slot\n\n"
            "FIFO control\n"
            "  cyclic overwrite ($i = t$ modulo $n_s$)\n\n"
            "Cue-dependent retrieval\n"
            "  top-$k$ Hopfield attention\n"
            "  ($k = 16$, $\\beta = 10$) + confidence gate",
            fontsize=7.2, color=C_DARK, linespacing=1.22, va="top")

    box(ax, 7.85, 0.35, 3.30, 2.90, "", fc=C_BG, ec="#cbd5e1")
    ax.text(8.02, 2.96, "Occupancy is bounded by construction",
            fontsize=8.5, fontweight="bold", color=C_DARK)
    ax.text(8.02, 2.64,
            "Schematic evolution of occupied slots\n"
            "as sequential experience accumulates:",
            fontsize=7.2, color=C_DARK, va="top")
    ax.plot([8.20, 8.85, 9.60, 10.85], [1.02, 1.52, 1.92, 1.92],
            color=C_MEM, lw=2.2, zorder=3)
    ax.plot([8.20, 10.95], [1.92, 1.92], color=C_QUERY, lw=1.0, ls="--")
    ax.text(10.92, 1.99, "capacity $n_s$", ha="right", fontsize=6.9,
            color=C_QUERY)
    ax.text(8.20, 0.92, "empty", fontsize=6.8, color=C_MUTED)
    ax.text(10.92, 0.92, "sequential experience $t$", ha="right",
            fontsize=6.8, color=C_MUTED)
    ax.text(8.02, 0.42, "Fill → bounded replacement. No measured\n"
            "occupancy time series is claimed.",
            fontsize=6.8, color=C_MUTED, linespacing=1.2, va="bottom")

    save(fig, "fig5_memory_capacity")


if __name__ == "__main__":
    import torch  # noqa: F401 (available in the project venv)
    fig1_original_tem()
    fig2_engram_motivation()
    fig3_grid_environments()
    fig4_family_trees()
    fig5_memory_capacity()
