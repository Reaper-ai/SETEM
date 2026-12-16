# src/data/complex_grid_world.py
"""Complex multi-room grid world: walls, doorways, obstacles, objects.

Stage 11 upgrade over ``tiny_grid_world`` (Stages 1/7/8): instead of a
uniform Euclidean lattice the agent lives in a **4-room apartment** with
impassable walls, single-cell doorways (spatial bottlenecks), environment
specific internal obstacles, and 6 pickable object types — testing dynamic
``(location, object)`` binding and routing through doorway shortcuts.

Math
----
Layout (``grid_size = g``, wall at ``w = g // 2``)::

    wall row  = {w*g + c : c = 0..g-1}
    wall col  = {r*g + w : r = 0..g-1}        (union = 2g-1 cells)
    doorway gaps: 2 per wall segment, e.g. g=12 ->
        row wall gaps (w,1) (w,3) (w,8) (w,10)
        col wall gaps (1,w) (3,w) (8,w) (10,w)     = 8 gap cells
    gap cells are wall cells made PASSABLE  -> the only cross-room passages
    rooms: TL / TR / BL / BR = {r<w,c<w} {r<w,c>w} {r>w,c<w} {r>w,c>w}
           (g=12: 36 / 30 / 30 / 25 cells before obstacles)

    obstacles:  n_obstacles random NON-wall cells blocked PER ENVIRONMENT
                (never a doorway gap or its side cells; rejected unless the
                full graph stays connected AND every room stays internally
                connected under the strict graph)

Observations (obs_dim = cell_dim + object_dim, e.g. 48 = 32 + 16)::

    phi_k(c) = [ base_cell[pi_k(c)] ;  O(type(c,k))  or  o_empty ]

    * cell part:  per-env permutation pi_k of a shared random cell table
                  (sensory identity is reshuffled per environment, as in
                  every previous stage)
    * object part: ONE shared (n_objects, object_dim) unit-normalized type
                  table + one shared empty vector — object *types* are
                  universal across environments, *placements* are not.

Actions (rollout policy for every trajectory and evaluation walk)::

    A = {north, south, east, west, interact, observe}
    P(move)      -> step to a 4-neighbour if PASSABLE, else stay (blocked)
    P(observe)   -> stay in place, re-read the surroundings (stutter)
    P(interact)  -> if an object sits at the current cell: PICKUP
                    (the object disappears — the (location, object)
                    binding is DYNAMIC within a trajectory), else no-op

Two adjacency modes per environment::

    full    gaps open  (revealed evaluation walks may cross doorways)
    strict  gaps closed (training / val / strict walks stay inside one
                         room: doorway crossings are UNVISITED at train
                         time — held out for zero-shot evaluation)

Zero-shot query sets (built by ``doorway_queries`` / ``object_queries``):

* doorway queries — both directions of every directed doorway edge
  ``(side -> gap)`` and ``(gap -> side)``: predicting a held-out
  doorway-crossing shortcut; coverage = the walk used that edge.
* object queries — prefix = shortest path (routed through the doorway
  gaps, "around the wall") ending just before an object cell; target =
  the object cell; answer = the object TYPE sitting there at query time
  (scored against the 6 shared type vectors, chance 1/6); coverage =
  the context walk visited the target cell.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

ACTIONS = ("north", "south", "east", "west", "interact", "observe")
DELTAS = {"north": (-1, 0), "south": (1, 0), "east": (0, 1), "west": (0, -1)}


# --------------------------------------------------------------- graph utils
def neighbor_map(cells: set[int], grid_size: int) -> dict[int, list[int]]:
    """4-neighbour adjacency restricted to ``cells`` (bounds checked)."""
    g = grid_size
    out: dict[int, list[int]] = {}
    for u in cells:
        r, c = divmod(u, g)
        nb = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < g and 0 <= cc < g and rr * g + cc in cells:
                nb.append(rr * g + cc)
        out[u] = nb
    return out


def connected_components(nbrs: dict[int, list[int]]) -> list[list[int]]:
    """Undirected components over ``nbrs`` (keys = all nodes)."""
    seen: set[int] = set()
    comps: list[list[int]] = []
    for s in sorted(nbrs):
        if s in seen:
            continue
        stack, comp = [s], []
        seen.add(s)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in nbrs[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comps.append(comp)
    return comps


def shortest_path(
    nbrs: dict[int, list[int]], src: int, dst: int
) -> list[int] | None:
    """BFS shortest path ``[src, ..., dst]`` over ``nbrs`` (None if unreachable)."""
    if src == dst:
        return [src]
    prev: dict[int, int] = {src: src}
    queue = [src]
    while queue:
        nxt: list[int] = []
        for u in queue:
            for v in nbrs[u]:
                if v in prev:
                    continue
                prev[v] = u
                if v == dst:
                    path = [dst]
                    while path[-1] != src:
                        path.append(prev[path[-1]])
                    return path[::-1]
                nxt.append(v)
        queue = nxt
    return None


# ------------------------------------------------------------------- dataset
def score_obs(
    cell_vectors: torch.Tensor,
    object_table: torch.Tensor,
    empty_vec: torch.Tensor,
    env: int,
    obj_map: torch.Tensor | np.ndarray,
) -> torch.Tensor:
    """(N, obs_dim) = [per-env cell vector ; object vector under ``obj_map``]."""
    if isinstance(obj_map, np.ndarray):
        obj_map = torch.from_numpy(obj_map).long()
    idx = obj_map.clamp(min=0)
    parts = torch.where(
        (obj_map >= 0).unsqueeze(-1),
        object_table[idx],
        empty_vec.expand(cell_vectors.shape[1], -1),
    )
    return torch.cat([cell_vectors[env], parts], dim=-1)


@dataclass
class ComplexGridDataset:
    """Container for the generated multi-room dataset."""

    adjacency: torch.Tensor          # (K, N, N) FULL (gaps open)
    adjacency_strict: torch.Tensor   # (K, N, N) gaps closed (training mode)
    valid_mask: torch.Tensor         # (K, N) bool, full-mode passable cells
    strict_valid: list[list[int]]    # [k] -> sorted strict-passable cells
    gap_cells: torch.Tensor          # (G,) doorway gap cells (wall, passable)
    doorway_edges: torch.Tensor      # (M, 2) directed (u -> v) crossing edges
    object_table: torch.Tensor       # (n_objects, object_dim) shared types
    empty_vec: torch.Tensor          # (object_dim,) shared "no object" vector
    cell_vectors: torch.Tensor       # (K, N, cell_dim) per-env permuted cells
    observations: torch.Tensor       # (K, N, obs_dim) static base-placement obs
    object_map: torch.Tensor         # (K, N) int64, -1 empty, 0..type
    train_trajectories: list[list[torch.Tensor]]   # [k][i] = (T,) states
    val_trajectories: list[list[torch.Tensor]]     # [k][i] = (T,) states
    train_observations: list[list[torch.Tensor]]   # [k][i] = (T, obs_dim)
    val_observations: list[list[torch.Tensor]]     # [k][i] = (T, obs_dim)
    action_stats: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------ query sets
    def room_of(self, cell: int) -> int | None:
        """0=TL, 1=TR, 2=BL, 3=BR; None for wall/gap cells."""
        g = self.metadata["grid_size"]
        w = g // 2
        r, c = divmod(cell, g)
        if r == w or c == w:
            return None
        return (0 if r < w else 2) + (0 if c < w else 1)

    def doorway_queries(self, env: int) -> list[dict]:
        """Both directions of every directed doorway edge (static geometry).

        For each gap g with side cells a, b: queries (a->g), (g->a),
        (b->g), (g->b) — i.e. entering and exiting the bottleneck.
        8 gaps x 4 = 32 directed queries per environment.
        """
        qs: list[dict] = []
        for i, g in enumerate(self.gap_cells.tolist()):
            sides = self.metadata["sides_of_gap"][i]
            for a in sides:
                qs.append({"u": a, "v": g, "kind": "doorway"})
                qs.append({"u": g, "v": a, "kind": "doorway"})
        return qs

    def object_queries(
        self,
        env: int,
        walk: dict,
        n_paths: int,
        seed: int,
        min_path_len: int = 4,
        max_path_len: int = 40,
    ) -> list[dict]:
        """Object-location queries: navigate AROUND the wall to an object.

        For every object present at ``walk["final_map"]`` (pickups during
        the walk already applied), sample start cells in a DIFFERENT room
        and BFS a path over the FULL graph (through the doorway gaps);
        the query prefix is ``path[:-1]`` and the target is ``path[-1]``.
        Paths shorter than ``min_path_len`` / longer than ``max_path_len``
        (in prefix cells) are rejected so every query is genuinely
        multi-step cross-room navigation.
        """
        final_map = walk["final_map"]
        nbrs = self.metadata["nbrs_full"][env]
        strict_valid = self.strict_valid[env]
        objs = sorted(
            int(c) for c in range(len(final_map)) if int(final_map[c]) >= 0
        )
        rng = np.random.RandomState(seed)
        queries: list[dict] = []
        for t in objs:
            room_t = self.room_of(t)
            starts = [
                c for c in strict_valid
                if self.room_of(c) is not None and self.room_of(c) != room_t
            ]
            starts = [int(s) for s in rng.permutation(starts)]
            got = 0
            for s in starts:
                if got >= n_paths:
                    break
                p = shortest_path(nbrs, s, t)
                if p is None:
                    continue
                plen = len(p) - 1          # prefix length
                if not (min_path_len <= plen <= max_path_len):
                    continue
                queries.append({
                    "path": p, "start": s, "target": t,
                    "type": int(final_map[t]), "kind": "object",
                })
                got += 1
        return queries

    def scoring_obs(self, env: int, obj_map: torch.Tensor | np.ndarray) -> torch.Tensor:
        """(N, obs_dim) observations under a GIVEN object placement.

        Cell parts are fixed per environment; object parts follow
        ``obj_map`` (the walk's final placement, so pickups are reflected
        in both the query prefix and the candidate reference set).
        """
        return score_obs(self.cell_vectors, self.object_table, self.empty_vec,
                         env, obj_map)


class ComplexGridWorld:
    """Multi-environment 4-room grid world with doorways and objects."""

    def __init__(
        self,
        grid_size: int = 12,
        n_envs: int = 8,
        obs_dim: int = 48,
        object_dim: int = 16,
        n_objects: int = 6,
        n_obstacles: int = 8,
        seed: int = 42,
        traj_length: int = 30,
        n_train_trajectories: int = 24,
        n_val_trajectories: int = 8,
        action_probs: dict | None = None,
    ) -> None:
        if obs_dim <= object_dim:
            raise ValueError("obs_dim must exceed object_dim")
        if grid_size < 8:
            raise ValueError("grid_size >= 8 required for 4 rooms + gaps")
        self.grid_size = grid_size
        self.n_states = grid_size * grid_size
        self.n_envs = n_envs
        self.obs_dim = obs_dim
        self.cell_dim = obs_dim - object_dim
        self.object_dim = object_dim
        self.n_objects = n_objects
        self.n_obstacles = n_obstacles
        self.seed = seed
        self.traj_length = traj_length
        self.n_train_trajectories = n_train_trajectories
        self.n_val_trajectories = n_val_trajectories

        ap = action_probs or {"move": 0.75, "observe": 0.12, "interact": 0.13}
        self.p_move = float(ap["move"])
        self.p_observe = float(ap["observe"])
        if abs(self.p_move + self.p_observe + float(ap["interact"]) - 1.0) > 1e-6:
            raise ValueError("action_probs must sum to 1")
        self.p_interact = float(ap["interact"])

        # ---------------------------------------------------------- geometry
        g, w = grid_size, grid_size // 2
        self.wall_row, self.wall_col = w, w
        wall = {w * g + c for c in range(g)} | {r * g + w for r in range(g)}
        self.wall_cells = wall                    # includes gap cells

        def seg_gaps(s: int, e: int) -> list[int]:
            span = e - s
            if span < 2:
                return [s + span // 2] if span >= 1 else []
            d1 = max(1, span // 3)
            d2 = span - d1
            if d2 <= d1:
                d2 = d1 + 1
            return sorted({s + d1, s + d2})

        gaps: set[int] = set()
        for c in seg_gaps(0, w - 1):              # row wall, left segment
            gaps.add(w * g + c)
        for c in seg_gaps(w + 1, g - 1):          # row wall, right segment
            gaps.add(w * g + c)
        for r in seg_gaps(0, w - 1):              # col wall, top segment
            gaps.add(r * g + w)
        for r in seg_gaps(w + 1, g - 1):          # col wall, bottom segment
            gaps.add(r * g + w)
        self.gap_cells: set[int] = gaps

        # side cells (the non-wall cells that touch a gap)
        sides: dict[int, list[int]] = {}
        for gp in sorted(gaps):
            r, c = divmod(gp, g)
            if r == w:
                s = [r - 1, r + 1]
                sides[gp] = [rr * g + c for rr in s]
            else:
                s = [c - 1, c + 1]
                sides[gp] = [r * g + cc for cc in s]
        self.sides_of_gap = sides
        self.side_cells: set[int] = {
            v for lst in sides.values() for v in lst
        } - self.gap_cells

    # --------------------------------------------------------------- helpers
    def scoring_obs(self, env: int, obj_map: torch.Tensor | np.ndarray) -> torch.Tensor:
        """(N, obs_dim) reference observations under a given object placement."""
        return score_obs(self.cell_vectors, self.object_table, self.empty_vec,
                         env, obj_map)

    def room_of(self, cell: int) -> int | None:
        """0=TL, 1=TR, 2=BL, 3=BR; None for wall/gap cells."""
        r, c = divmod(cell, self.grid_size)
        if r == self.wall_row or c == self.wall_col:
            return None
        return (0 if r < self.wall_row else 2) + (0 if c < self.wall_col else 1)

    def _rollout(
        self,
        rng: np.random.RandomState,
        nbrs: dict[int, list[int]],
        start: int,
        obj_map0: np.ndarray,
        length: int,
        env: int,
    ) -> tuple[list[int], torch.Tensor, np.ndarray, dict[str, int]]:
        """Random action rollout on one environment's graph."""
        g = self.grid_size
        cell = start
        obj_map = obj_map0.copy()
        states = [cell]
        obs = [self._render(env, cell, obj_map)]      # per-step rendering so
        stats = {"move": 0, "blocked": 0, "observe": 0,  # pickups are visible
                 "pickup": 0, "noop": 0}
        dirs = ("north", "south", "east", "west")
        for _ in range(length - 1):
            r = rng.rand()
            if r < self.p_move:
                dr, dc = DELTAS[dirs[int(rng.randint(4))]]
                rr, cc = cell // g + dr, cell % g + dc
                v = rr * g + cc
                if 0 <= rr < g and 0 <= cc < g and v in nbrs[cell]:
                    cell = v
                    stats["move"] += 1
                else:
                    stats["blocked"] += 1          # hit a wall / obstacle
            elif r < self.p_move + self.p_observe:
                stats["observe"] += 1              # stay, re-read
            else:
                if obj_map[cell] >= 0:             # interact -> PICKUP
                    obj_map[cell] = -1
                    stats["pickup"] += 1
                else:
                    stats["noop"] += 1
            states.append(cell)
            obs.append(self._render(env, cell, obj_map))
        return states, torch.stack(obs), obj_map, stats

    def _render(self, env: int, cell: int, obj_map: np.ndarray) -> torch.Tensor:
        """[cell part ; object part] for one state under ``obj_map``."""
        cell_vec = self.cell_base[torch.tensor(self.perm[env][cell])]
        o = int(obj_map[cell])
        obj_vec = self.object_table[o] if o >= 0 else self.empty_vec
        return torch.cat([cell_vec, obj_vec])

    def _gen_env(self, env: int) -> dict:
        """Obstacles (connectivity-checked) + object placement for one env."""
        rng = np.random.RandomState(self.seed * 1000 + env + 1)
        g = self.grid_size
        all_cells = set(range(self.n_states))
        passable = all_cells - self.wall_cells          # non-wall cells
        cand = sorted(passable - self.side_cells)       # obstacles never at
        obstacles: set[int] = set()                     # doorway sides
        nbrs_full: dict[int, list[int]] = {}
        nbrs_strict: dict[int, list[int]] = {}
        strict_ok: set[int] = set()
        for _ in range(60):
            obstacles = set(
                int(x) for x in rng.choice(
                    cand, self.n_obstacles, replace=False
                )
            )
            strict_ok = passable - obstacles
            full_ok = strict_ok | self.gap_cells
            nbrs_full = neighbor_map(full_ok, g)
            nbrs_strict = neighbor_map(strict_ok, g)
            if len(connected_components(nbrs_full)) != 1:
                continue
            if len(connected_components(nbrs_strict)) != 4:
                continue                              # a room got fragmented
            break
        else:
            raise RuntimeError(
                f"could not place {self.n_obstacles} obstacles in env {env}"
            )
        # one object per type on distinct strict-valid cells (never a gap)
        cells = [
            int(x) for x in rng.choice(
                sorted(strict_ok), self.n_objects, replace=False
            )
        ]
        obj_map = np.full(self.n_states, -1, dtype=np.int64)
        for typ, cell in enumerate(cells):
            obj_map[cell] = typ
        perm = rng.permutation(self.n_states)
        return {
            "nbrs_full": nbrs_full, "nbrs_strict": nbrs_strict,
            "strict_ok": strict_ok, "full_ok": full_ok,
            "obstacles": obstacles, "obj_map": obj_map, "perm": perm,
        }

    def walk(
        self, env: int, length: int, seed: int, strict: bool = False
    ) -> dict:
        """Evaluation/context walk under a given adjacency mode.

        Returns obs (L, obs_dim), states (L,), the FINAL object map
        (pickups applied), and action statistics.
        """
        rng = np.random.RandomState(seed)
        nbrs = self._envs[env]["nbrs_strict" if strict else "nbrs_full"]
        valid = sorted(nbrs)                # always start inside a room
        room_valid = [c for c in self._strict_valid[env] if c in nbrs] or valid
        start = int(room_valid[rng.randint(len(room_valid))])
        states, obs, final_map, stats = self._rollout(
            rng, nbrs, start, self._envs[env]["obj_map"], length, env
        )
        return {
            "obs": obs, "states": states, "final_map": final_map,
            "stats": stats, "strict": strict,
            "gap_entries": sum(1 for c in states if c in self.gap_cells),
        }

    def generate(self) -> ComplexGridDataset:
        """Generate the full dataset (all envs, trajectories, queries)."""
        gen = torch.Generator().manual_seed(self.seed)
        self.object_table = torch.nn.functional.normalize(
            torch.randn(self.n_objects, self.object_dim, generator=gen),
            p=2, dim=-1,
        )
        self.empty_vec = torch.nn.functional.normalize(
            torch.randn(self.object_dim, generator=gen), p=2, dim=0
        )
        cell_base = torch.randn(
            self.n_states, self.cell_dim, generator=gen
        )

        self._envs = [self._gen_env(k) for k in range(self.n_envs)]
        self.perm = [e["perm"] for e in self._envs]
        self.cell_base = cell_base                     # (N, cell_dim)
        cell_vectors = torch.stack([
            cell_base[torch.from_numpy(e["perm"]).long()] for e in self._envs
        ])                                              # (K, N, cell_dim)
        self.cell_vectors = cell_vectors

        # trajectories: strict adjacency (doorway crossings held out)
        train_tr, val_tr, train_o, val_o = [], [], [], []
        total: dict[str, int] = {
            "move": 0, "blocked": 0, "observe": 0, "pickup": 0, "noop": 0,
        }
        for k in range(self.n_envs):
            rng = np.random.RandomState(self.seed * 2000 + k + 7)
            env = self._envs[k]
            nbrs = env["nbrs_strict"]
            strict_valid = sorted(env["strict_ok"])
            tr_s, va_s, tr_o, va_o = [], [], [], []
            for i in range(self.n_train_trajectories + self.n_val_trajectories):
                start = int(strict_valid[rng.randint(len(strict_valid))])
                states, obs, final_map, stats = self._rollout(
                    rng, nbrs, start, env["obj_map"], self.traj_length, k
                )
                for key in total:
                    total[key] += stats[key]
                st = torch.tensor(states, dtype=torch.long)
                if i < self.n_train_trajectories:
                    tr_s.append(st); tr_o.append(obs)
                else:
                    va_s.append(st); va_o.append(obs)
            train_tr.append(tr_s); val_tr.append(va_s)
            train_o.append(tr_o); val_o.append(va_o)

        # static tables
        object_map = torch.from_numpy(
            np.stack([e["obj_map"] for e in self._envs])
        )                                              # (K, N)
        valid_mask = torch.zeros(
            self.n_envs, self.n_states, dtype=torch.bool
        )
        strict_valid_t: list[list[int]] = []
        adj_full = torch.zeros(
            self.n_envs, self.n_states, self.n_states
        )
        adj_strict = torch.zeros_like(adj_full)
        for k, e in enumerate(self._envs):
            valid_mask[k, sorted(e["full_ok"])] = True
            strict_valid_t.append(sorted(e["strict_ok"]))
            for u, nb in e["nbrs_full"].items():
                for v in nb:
                    adj_full[k, u, v] = 1.0
            for u, nb in e["nbrs_strict"].items():
                for v in nb:
                    adj_strict[k, u, v] = 1.0
        observations = torch.stack([
            self.scoring_obs(k, object_map[k]) for k in range(self.n_envs)
        ])

        doorway_edges = torch.tensor(
            [q for g in sorted(self.gap_cells)
             for a in self.sides_of_gap[g]
             for q in ((a, g), (g, a))],
            dtype=torch.long,
        )
        self._strict_valid = strict_valid_t

        room_cells = sum(
            1 for c in range(self.n_states) if self.room_of(c) is not None
        )
        self.metadata = {
            "grid_size": self.grid_size,
            "n_states": self.n_states,
            "n_envs": self.n_envs,
            "obs_dim": self.obs_dim,
            "cell_dim": self.cell_dim,
            "object_dim": self.object_dim,
            "n_objects": self.n_objects,
            "n_obstacles_per_env": self.n_obstacles,
            "n_gaps": len(self.gap_cells),
            "gap_cells": sorted(self.gap_cells),
            "sides_of_gap": {i: self.sides_of_gap[g]
                             for i, g in enumerate(sorted(self.gap_cells))},
            "nbrs_full": [e["nbrs_full"] for e in self._envs],
            "obstacles_per_env": [
                sorted(e["obstacles"]) for e in self._envs
            ],
            "objects_per_env": [
                [int(c) for c in np.where(e["obj_map"] >= 0)[0]]
                for e in self._envs
            ],
            "room_nonwall_cells": room_cells,
            "action_stats": total,
            "seed": self.seed,
        }

        return ComplexGridDataset(
            adjacency=adj_full,
            adjacency_strict=adj_strict,
            valid_mask=valid_mask,
            strict_valid=strict_valid_t,
            gap_cells=torch.tensor(sorted(self.gap_cells), dtype=torch.long),
            doorway_edges=doorway_edges,
            object_table=self.object_table,
            empty_vec=self.empty_vec,
            cell_vectors=cell_vectors,
            observations=observations,
            object_map=object_map,
            train_trajectories=train_tr,
            val_trajectories=val_tr,
            train_observations=train_o,
            val_observations=val_o,
            action_stats=total,
            metadata=self.metadata,
        )


if __name__ == "__main__":
    import time

    t0 = time.time()
    print("=" * 64)
    print("Complex Grid World (Stage 11) — Standalone Demo")
    print("=" * 64)

    cfg = dict(grid_size=12, n_envs=8, obs_dim=48, object_dim=16,
               n_objects=6, n_obstacles=8, seed=42, traj_length=30,
               n_train_trajectories=24, n_val_trajectories=8)
    gen = ComplexGridWorld(**cfg)
    ds = gen.generate()
    md = ds.metadata
    g = cfg["grid_size"]

    print(f"\nLayout: {g}x{g} = {md['n_states']} cells | wall row/col "
          f"{gen.wall_row} | {md['n_gaps']} doorway gaps: {md['gap_cells']}")
    print(f"Rooms (non-wall cells): {md['room_nonwall_cells']} total; "
          f"obstacles/env: {md['n_obstacles_per_env']}")
    for k in range(md["n_envs"]):
        n_valid = int(ds.valid_mask[k].sum())
        n_strict = len(ds.strict_valid[k])
        n_obj = sum(1 for o in ds.object_map[k].tolist() if o >= 0)
        print(f"  E{k}: {n_valid} passable (full) / {n_strict} strict | "
              f"obstacles {md['obstacles_per_env'][k]} | objects at "
              f"{md['objects_per_env'][k]}")
    print(f"\nObservation {cfg['obs_dim']} = cell {md['cell_dim']} + "
          f"object {md['object_dim']}; action mix: {md['action_stats']}")

    print("\nTensor shapes:")
    for name in ("adjacency", "adjacency_strict", "valid_mask",
                 "object_map", "cell_vectors", "observations",
                 "object_table", "doorway_edges"):
        print(f"  {name:20s} {tuple(getattr(ds, name).shape)}")
    print(f"  train trajs           {len(ds.train_trajectories)} envs x "
          f"{len(ds.train_trajectories[0])} x "
          f"{tuple(ds.train_observations[0][0].shape)}")
    print(f"  val trajs             {len(ds.val_trajectories)} envs x "
          f"{len(ds.val_trajectories[0])}")

    # ------------------------------------------------------ structure checks
    full_ok = ds.valid_mask
    gap = set(ds.gap_cells.tolist())
    wall_wo_gap = gen.wall_cells - gap
    for k in range(md["n_envs"]):
        for u in wall_wo_gap:                       # walls are impassable
            assert ds.adjacency[k, u].sum() == 0, f"wall cell {u} open (E{k})"
        for u in gap:                               # gaps open only in full
            assert ds.adjacency[k, u].sum() >= 1, f"gap {u} blocked (E{k})"
            assert ds.adjacency_strict[k, u].sum() == 0
    print("\n✓ walls impassable in every env; doorway gaps open in full, "
          "closed in strict")

    def comps(adj_k: torch.Tensor, nodes: list[int]) -> list[list[int]]:
        node_set = set(nodes)
        nbrs = {u: [v for v in torch.where(adj_k[u] > 0)[0].tolist()
                    if v in node_set] for u in nodes}
        return connected_components(nbrs)

    for k in range(md["n_envs"]):
        nf = comps(ds.adjacency[k], torch.where(full_ok[k])[0].tolist())
        assert len(nf) == 1, f"E{k} full graph has {len(nf)} components"
        ns = comps(ds.adjacency_strict[k], ds.strict_valid[k])
        assert len(ns) == 4, f"E{k} strict graph has {len(ns)} components"
    print("✓ full graph connected in every env; strict graph = exactly "
          "4 components (one per room)")

    # obstacles are environment-specific (E6/E7 have novel layouts)
    layouts = {tuple(md["obstacles_per_env"][k]) for k in range(md["n_envs"])}
    assert len(layouts) == md["n_envs"], "obstacle layouts not env-specific"
    print("✓ obstacle layouts differ across all 8 environments (E6/E7 novel)")

    # objects: 6 distinct types, distinct valid cells, per-env placements
    for k in range(md["n_envs"]):
        cells = md["objects_per_env"][k]
        assert len(cells) == cfg["n_objects"] and len(set(cells)) == len(cells)
        for c in cells:
            assert c in set(ds.strict_valid[k]), "object off the walkable grid"
            assert ds.object_map[k, c] >= 0
    assert len({tuple(md["objects_per_env"][k]) for k in range(md["n_envs"])}) \
        == md["n_envs"], "object placements not env-specific"
    for c in ds.gap_cells.tolist():
        for k in range(md["n_envs"]):
            assert ds.object_map[k, c] < 0, "object placed in a doorway"
    print("✓ 6 object types at distinct walkable cells, placements "
          "randomized per env, never inside a doorway")

    # observations = [cell | object], object part follows the placement
    x = ds.observations[0, md["objects_per_env"][0][0]]
    cell_part, obj_part = x[:md["cell_dim"]], x[md["cell_dim"]:]
    assert torch.allclose(
        obj_part, ds.object_table[int(ds.object_map[
            0, md["objects_per_env"][0][0]])]
    ), "object part != type vector"
    e = md["objects_per_env"][0][0]
    assert torch.allclose(ds.observations[0, e, md["cell_dim"]:],
                          ds.object_table[int(ds.object_map[0, e])]), \
        "scoring_obs disagrees with object table"
    print("✓ observations = [cell(32) | object(16)]; object part matches "
          "the shared type table")

    # trajectories legal (strict) + dynamic pickup events in the stream
    pickups_seen = 0
    for k in range(md["n_envs"]):
        valid_k = set(ds.strict_valid[k])
        for i, st in enumerate(ds.train_trajectories[k]):
            assert set(st.tolist()) <= valid_k, "trajectory left the grid"
            ob = ds.train_observations[k][i]
            for t in range(1, len(st)):
                if st[t] == st[t - 1] and \
                        (ob[t] - ob[t - 1]).abs().sum() > 1e-6:
                    pickups_seen += 1                    # same cell, object
                    assert (ob[t][md["cell_dim"]:] - ds.empty_vec
                            ).abs().sum() < 1e-4, "pickup must leave empty"
    assert pickups_seen > 0 and md["action_stats"]["pickup"] > 0
    assert md["action_stats"]["observe"] > 0 and md["action_stats"]["blocked"] > 0
    print(f"✓ trajectories stay passable; {pickups_seen} in-stream pickups "
          f"found (dynamic binding), {md['action_stats']['observe']} observe "
          f"+ {md['action_stats']['blocked']} blocked-move stutters")

    # walks: revealed crosses doorways, strict never does
    crossings = 0
    for s in (11, 12, 13, 14, 15):
        crossings += gen.walk(0, 200, s, strict=False)["gap_entries"]
        assert gen.walk(0, 200, s, strict=True)["gap_entries"] == 0
    assert crossings > 0, "no revealed walk ever crossed a doorway"
    print(f"✓ revealed walks cross doorways ({crossings} gap entries / 5 "
          "walks); strict walks never do")

    # query sets
    dq = ds.doorway_queries(0)
    assert len(dq) == 4 * md["n_gaps"], f"{len(dq)} doorway queries"
    assert len(ds.doorway_edges) == len(dq)
    for q in dq:
        assert (q["u"] in gap) != (q["v"] in gap), \
            "doorway query must cross the gap boundary"
        assert ds.adjacency[0, q["u"], q["v"]] == 1.0, "not an edge"
    assert sum(1 for q in dq if q["v"] in gap) == 2 * md["n_gaps"]
    print(f"✓ doorway queries: {len(dq)} directed crossing edges "
          f"({4 * md['n_gaps']} per env)")

    w = gen.walk(0, 200, 4242, strict=False)
    oq = ds.object_queries(0, w, n_paths=3, seed=7,
                            min_path_len=4, max_path_len=40)
    visited = set(w["states"])
    assert len(oq) >= 3, f"only {len(oq)} object queries built"
    for q in oq:
        p = q["path"]
        assert q["target"] == p[-1] and p[0] == q["start"]
        assert 4 <= len(p) - 1 <= 40, f"prefix length {len(p) - 1}"
        assert gen.room_of(p[0]) != gen.room_of(q["target"]), \
            "object query must cross rooms"
        assert int(w["final_map"][q["target"]]) >= 0, "target object missing"
        for a, b in zip(p[:-1], p[1:]):
            assert ds.adjacency[0, a, b] == 1.0, "path not walkable"
    n_cov = sum(1 for q in oq if q["target"] in visited)
    print(f"✓ object queries: {len(oq)} multi-step cross-room paths "
          f"(prefix {min(len(q['path']) for q in oq) - 1}.."
          f"{max(len(q['path']) for q in oq) - 1} hops through doorways), "
          f"{n_cov}/{len(oq)} covered by the walk")

    ex = max(oq, key=lambda q: len(q["path"]))
    print(f"\n  example object query: {' -> '.join(str(c) for c in ex['path'])}"
          f"  answer = type {ex['type']} at cell {ex['target']}"
          f" (room {gen.room_of(ex['target'])})")
    print(f"\nDemo complete in {time.time() - t0:.1f}s.")


