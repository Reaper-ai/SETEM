# src/data/fb15k237_continual.py
"""Stage 12b: FB15k-237 partitioned into K sequential continual tasks.

Stages 1-11 validated SW-ETEM on synthetic grids, family trees and
WN18RR. Stage 12b moves to a LARGER real multi-relational knowledge
graph (FB15k-237: 14,541 entities, 237 relations, 272,115 train
triples) split into K=5 disjoint connected subgraphs of ~1,000 entities
each, trained sequentially (E0 -> E4, no replay).

Pipeline (identical for the real graph and the mock fallback):

  1. Load triples (HuggingFace `datasets`, with mirror fallbacks) and
     cache them to an .npz so later runs — e.g. offline Kaggle sessions —
     never touch the network.
  2. Expand every triple (h, r, t) into the two DIRECTED edges
     (h -r-> t) and (t -r^-1-> h): 237 relations x {fwd, inv} = 474
     directed relations. Walks additionally use a `jump_reset` teleport
     operator (probability `p_jump`, id 474 — a teleport, never an edge)
     so walks stay ergodic on the subgraph. Every walk step carries its
     directed relation id (`make_walk_labeled`), so a trajectory is a
     sequence of (node, relation) observations, not just nodes.
  3. BFS frontier expansion from a seed entity claims ~`entities_per_task`
     UNCLAIMED entities per task -> K disjoint, connected induced
     subgraphs (each claimed entity has its BFS parent inside the task,
     so the induced subgraph is connected; with inverses every edge is
     bidirectional).
  4. Hold out `holdout_frac` (15%) of each task's triples — BOTH
      directions of the pair — greedily in a seeded shuffled order,
     removing a pair only while it is NOT a bridge of the current
     training graph (Tarjan after every successful removal). Removing
     only current non-bridges keeps the training graph connected, so
     every held-out directed edge (u, v) retains an ALTERNATE path
     u -> ... -> v in the training graph: the target stays reachable via
     observed transitions, which is what makes the query answerable.
  5. Guided-path link queries (Stage-9 protocol, adapted): for every
     held-out directed edge (u, v) take the shortest TRAIN path
     u -> w1 -> ... -> p -> v and state the query as its prefix
     [u, w1, ..., p] with target set {v ...}. The model receives the
     ground-truth path and must predict the FINAL hop — the held-out
     edge (u, v) itself is never walked, and v only appears as a walked
     successor of p. Queries sharing an identical prefix are merged into
     one set-valued query (the model emits ONE next-observation per input
     sequence), so no two queries ever have the same input and different
     targets.
  6. Seeded i.i.d. sensory vectors (obs_dim=64) per entity from one
     global pool, so vectors are distinct and independent of task order.
  7. Trajectories are generated in a SECOND pass with independent RNG
     streams, so structures / queries / observations are identical
     regardless of the trajectory budget (a demo run and a full run see
     the same data). Each trajectory stores node ids AND per-step
     directed relation ids (`train_traj_rels` / `val_traj_rels`), with
     -1 marking `jump_reset` teleports.

`use_mock_graph=True` swaps step 1 for a preferential-attachment graph
with the same 237-relation triple schema, so the exact pipeline runs in
seconds without downloading FB15k-237 (used by `__main__` and by the
experiment's demo mode).

Run `python -m src.data.fb15k237_continual` for a <30 s mock smoke test.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

# FB15k-237: 237 relations x {forward, inverse} = 474 directed relations;
# jump_reset is the walk teleport operator id 474 (never an edge).
N_RELATIONS = 237


# ----------------------------------------------------------------- queries
@dataclass
class LinkQuery:
    """Guided-path zero-shot link query (local entity ids)."""

    prefix: list[int]          # ground-truth train path [u, ..., p]
    targets: list[int]         # held-out successors of prefix[-1]


@dataclass
class FBTask:
    """One continual task: a connected induced subgraph of FB15k-237."""

    node_ids: list[str]                    # global entity ids (local = idx)
    edges: torch.Tensor                    # (E, 2) local DIRECTED train edges
    edge_rels: torch.Tensor                # (E,) relation id 0..473
    heldout: torch.Tensor                  # (H, 2) local directed held-out
    queries: list[LinkQuery]
    obs: torch.Tensor                      # (n, obs_dim)
    out_edges: list[list[int]]             # local successors (walk graph)
    train_trajectories: list[torch.Tensor]
    val_trajectories: list[torch.Tensor]
    rel_of: dict[tuple[int, int], int]     # train edge (u, v) -> rel id 0..473
    train_traj_rels: list[torch.Tensor]    # per-step rel id, -1 = jump_reset
    val_traj_rels: list[torch.Tensor]      # same for validation trajectories

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)


@dataclass
class FB15k237Dataset:
    """K sequential tasks + shared walk machinery."""

    tasks: list[FBTask]
    p_jump: float
    metadata: dict = field(default_factory=dict)

    def make_walk_labeled(
        self, task: int, length: int, seed: int
    ) -> tuple[list[int], list[int]]:
        """Seeded jump_reset walk with per-step directed relation ids.

        Identical node sequence to `make_walk` at (task, length, seed);
        `rels[i]` is the directed relation of step `nodes[i] -> nodes[i+1]`
        for i < length-1, `-1` for a `jump_reset` teleport step, and the
        final `rels[-1] = -1` sentinel (no step after the last node).
        """
        t = self.tasks[task]
        rng = np.random.RandomState(seed)
        n = t.n_nodes
        s = int(rng.randint(n))
        nodes = [s]
        rels: list[int] = []
        for _ in range(length - 1):
            if rng.rand() < self.p_jump:              # jump_reset
                s = int(rng.randint(n))
                rels.append(-1)
            else:
                nb = t.out_edges[s]
                s2 = nb[int(rng.randint(len(nb)))]
                rels.append(t.rel_of[(s, s2)])
                s = s2
            nodes.append(s)
        rels.append(-1)                               # sentinel
        return nodes, rels

    def make_walk(self, task: int, length: int, seed: int) -> list[int]:
        """Seeded jump_reset random walk on a task's train graph.

        Identical walk for every model at a given (task, length, seed).
        """
        nodes, _ = self.make_walk_labeled(task, length, seed)
        return nodes


# ------------------------------------------------------------ graph pieces
def _undirected_adj(n: int, pairs: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """node -> [(neighbor, pair_idx)] with sorted, deduplicated neighbors."""
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for idx, (a, b) in enumerate(pairs):
        adj[a].append((b, idx))
        adj[b].append((a, idx))
    for lst in adj:
        lst.sort()
    return adj


def _bridges_pair_ids(n: int, adj: list[list[tuple[int, int]]]) -> set[int]:
    """Bridge pair indices via iterative Tarjan (low[u] > disc[parent])."""
    disc = [-1] * n
    low = [0] * n
    bridges: set[int] = set()
    timer = 0
    for root in range(n):
        if disc[root] != -1 or not adj[root]:
            continue
        disc[root] = low[root] = timer
        timer += 1
        # frame = (node, pair_id_used_to_reach_node, next_neighbour_idx)
        stack: list[tuple[int, int, int]] = [(root, -1, 0)]
        while stack:
            u, pe, i = stack[-1]
            if i < len(adj[u]):
                stack[-1] = (u, pe, i + 1)
                v, eid = adj[u][i]
                if eid == pe:                       # skip the parent edge
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, eid, 0))
                else:
                    low[u] = min(low[u], disc[v])   # back edge
            else:
                stack.pop()
                if stack and pe != -1:
                    p = stack[-1][0]
                    low[p] = min(low[p], low[u])
                    if low[u] > disc[p]:
                        bridges.add(pe)
    return bridges


# ---------------------------------------------------------------- loader
def _load_triples(
    cache_path: str | Path,
    hf_dataset_id: str,
    hf_fallback_ids: list[str],
    split: str = "train",
) -> tuple[list[str], list[str], list[str], str]:
    """Load FB15k-237 triples (h, r, t) as strings; cache to .npz.

    Returns (heads, relations, tails, source_id). The cache makes offline
    runs (Kaggle) possible after one online download. Tries
    `hf_dataset_id` first, then each fallback mirror — the canonical
    `KGraph/FB15k-237` may be unavailable.
    """
    cache = Path(cache_path)
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return (list(z["heads"]), list(z["relations"]), list(z["tails"]),
                str(z["source"]))

    from datasets import load_dataset  # deferred: offline runs never import

    last_err: Exception | None = None
    for hid in [hf_dataset_id, *hf_fallback_ids]:
        try:
            ds = load_dataset(hid, split=split)
            break
        except Exception as e:                      # noqa: BLE001
            last_err = e
            print(f"  [fb15k237] dataset '{hid}' unavailable ({e!r})")
    else:
        raise RuntimeError(
            f"Could not load FB15k-237 from any of "
            f"{[hf_dataset_id, *hf_fallback_ids]!r} and no cache at {cache}"
        ) from last_err

    cols = set(ds.column_names)
    heads, rels, tails = [], [], []
    if {"head", "relation", "tail"} <= cols:
        for row in ds:
            heads.append(str(row["head"]))
            rels.append(str(row["relation"]))
            tails.append(str(row["tail"]))
    elif "text" in cols:                            # TSV-in-a-column mirrors
        for row in ds:
            parts = str(row["text"]).split("\t")
            if len(parts) != 3:
                continue
            heads.append(parts[0])
            rels.append(parts[1])
            tails.append(parts[2])
    else:
        raise ValueError(f"Unrecognised FB15k-237 schema: {sorted(cols)}")

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache,
        heads=np.array(heads),
        relations=np.array(rels),
        tails=np.array(tails),
        source=np.array(hid),
        split=np.array(split),
    )
    print(f"  [fb15k237] cached {len(heads)} triples from '{hid}' -> {cache}")
    return heads, rels, tails, hid


def _mock_triples(
    n_nodes: int, seed: int, n_relations: int = N_RELATIONS, m: int = 2
) -> tuple[list[str], list[str], list[str]]:
    """Preferential-attachment graph with FB15k-237's triple schema.

    Power-law degrees, connected by construction, rich in cycles (extra
    random shortcuts) so the 15% bridge-constrained holdout has plenty of
    eligible pairs — the same partition / holdout / query code runs on it.
    Relation ids stay < 474 by construction: r in [0, 237), inverse
    r + 237.
    """
    rng = np.random.RandomState(seed)
    deg = np.zeros(n_nodes, dtype=float)
    edges: list[tuple[int, int]] = []
    for i in range(1, n_nodes):
        probs = deg[:i].copy()
        if probs.sum() <= 0:
            probs = np.ones(i)
        probs /= probs.sum()
        k = min(m, i)
        for t in rng.choice(i, size=k, replace=False, p=probs):
            edges.append((int(t), i))
            deg[int(t)] += 1
            deg[i] += 1
    for _ in range(n_nodes // 2):                   # cycle-enriching shortcuts
        a, b = int(rng.randint(n_nodes)), int(rng.randint(n_nodes))
        if a != b:
            edges.append((min(a, b), max(a, b)))

    seen: set[tuple[int, int]] = set()
    heads, rels, tails = [], [], []
    for a, b in edges:
        if a == b:
            continue
        key = (a, b) if a < b else (b, a)
        if key in seen:
            continue
        seen.add(key)
        if rng.rand() < 0.5:
            a, b = b, a
        heads.append(str(a))
        rels.append(f"rel_{int(rng.randint(n_relations))}")
        tails.append(str(b))
    return heads, rels, tails


# ------------------------------------------------------------ the pipeline
class FB15k237Continual:
    """Builds K disjoint connected FB15k-237 tasks with held-out link queries."""

    def __init__(
        self,
        n_tasks: int = 5,
        entities_per_task: int = 1000,
        obs_dim: int = 64,
        holdout_frac: float = 0.15,
        p_jump: float = 0.15,
        seed: int = 42,
        traj_length: int = 30,
        n_train_trajectories: int = 16,
        n_val_trajectories: int = 6,
        use_mock_graph: bool = False,
        hf_dataset_id: str = "KGraph/FB15k-237",
        hf_fallback_ids: list[str] | None = None,
        cache_path: str = "data/fb15k237_cache.npz",
        max_prefix_len: int = 8,
    ) -> None:
        self.n_tasks = n_tasks
        self.entities_per_task = entities_per_task
        self.obs_dim = obs_dim
        self.holdout_frac = holdout_frac
        self.p_jump = p_jump
        self.seed = seed
        self.traj_length = traj_length
        self.n_train_trajectories = n_train_trajectories
        self.n_val_trajectories = n_val_trajectories
        self.use_mock_graph = use_mock_graph
        self.hf_dataset_id = hf_dataset_id
        self.hf_fallback_ids = hf_fallback_ids or []
        self.cache_path = cache_path
        self.max_prefix_len = max_prefix_len
        self.rng = np.random.RandomState(seed)

    # ---------------------------------------------------------- structure
    def _partition(
        self, adj_u: list[list[int]], nodes: list[int]
    ) -> list[list[int]]:
        """BFS frontier expansion -> K disjoint connected subgraphs."""
        unclaimed = set(nodes)
        tasks: list[list[int]] = []
        for _ in range(self.n_tasks):
            # seed = unclaimed node with the most unclaimed neighbours
            # (deterministic; sorted node order breaks ties)
            seed_node, best = None, -1
            for u in sorted(unclaimed):
                c = sum(1 for v in adj_u[u] if v in unclaimed)
                if c > best:
                    seed_node, best = u, c
            if seed_node is None or best <= 0:
                raise RuntimeError("frontier exhausted before all tasks built")

            claimed: list[int] = [seed_node]
            unclaimed.discard(seed_node)
            frontier = [seed_node]
            while frontier and len(claimed) < self.entities_per_task:
                nxt: list[int] = []
                for u in frontier:
                    for v in sorted(adj_u[u]):
                        if v in unclaimed:
                            claimed.append(v)
                            unclaimed.discard(v)
                            nxt.append(v)
                            if len(claimed) >= self.entities_per_task:
                                break
                    if len(claimed) >= self.entities_per_task:
                        break
                frontier = nxt
            if len(claimed) < 2:
                raise RuntimeError("degenerate task (<2 entities)")
            tasks.append(claimed)
        return tasks

    @staticmethod
    def _shortest_paths(
        src: int, targets: set[int], out_edges: list[list[int]]
    ) -> dict[int, list[int]]:
        """Shortest train paths src -> t for every reachable t in targets."""
        targets = set(targets)
        targets.discard(src)                        # no self-targets
        prev: dict[int, int] = {src: src}
        queue = [src]
        qi = 0
        while qi < len(queue) and targets - prev.keys():
            u = queue[qi]
            qi += 1
            for w in out_edges[u]:
                if w not in prev:
                    prev[w] = u
                    queue.append(w)
        paths: dict[int, list[int]] = {}
        for t in targets & prev.keys():
            path = [t]
            while path[-1] != src:
                path.append(prev[path[-1]])
            paths[t] = path[::-1]
        return paths

    def _build_task(
        self,
        triples: list[tuple[int, int, int]],      # (h, r, t) global, r 0..R-1
        n_rel: int,
        claimed: list[int],
        obs_pool: np.ndarray,
    ) -> tuple[FBTask, int, int, int]:
        """Induced subgraph -> holdout -> guided-path queries -> obs.

        Returns (task, n_queries_dropped_too_long, n_pairs, n_held_pairs).
        """
        local = {g: i for i, g in enumerate(claimed)}
        n = len(claimed)

        # ---- induced DIRECTED edges (both directions of every triple)
        edges: list[tuple[int, int]] = []
        rels: list[int] = []
        pairs: list[tuple[int, int]] = []
        pair_seen: set[tuple[int, int]] = set()
        for h, r, t in triples:
            if h in local and t in local:
                a, b = local[h], local[t]
                edges.append((a, b))
                rels.append(r)                      # forward
                edges.append((b, a))
                rels.append(r + n_rel)              # inverse
                key = (a, b) if a < b else (b, a)
                if key not in pair_seen:
                    pair_seen.add(key)
                    pairs.append(key)
        if not pairs:
            raise RuntimeError("task has no induced edges")

        # ---- hold out `holdout_frac` of pairs, only while NON-bridge so
        # the training graph stays connected and every held-out directed
        # edge keeps an alternate train path (recompute after each removal)
        order = list(range(len(pairs)))
        self.rng.shuffle(order)
        adj_p = _undirected_adj(n, pairs)
        bridges = _bridges_pair_ids(n, adj_p)
        n_hold = int(round(self.holdout_frac * len(pairs)))
        alive = [True] * len(pairs)
        held: list[int] = []
        for idx in order:
            if len(held) >= n_hold:
                break
            if idx in bridges:
                continue                            # removing would split
            alive[idx] = False
            held.append(idx)
            orig_ids = [i for i in range(len(pairs)) if alive[i]]
            adj_p = _undirected_adj(n, [pairs[i] for i in orig_ids])
            bridges = {orig_ids[i]
                       for i in _bridges_pair_ids(n, adj_p)}
        held_pairs = {pairs[i] for i in held}
        held_dir = [(x, y) for (a, b) in pairs if (a, b) in held_pairs
                    for (x, y) in ((a, b), (b, a))]

        # ---- train graph (held-out pairs removed); `rel_of` labels every
        # kept directed edge so walks can report their relation per step
        out_edges: list[list[int]] = [[] for _ in range(n)]
        train_set: set[tuple[int, int]] = set()
        rel_of: dict[tuple[int, int], int] = {}
        for (a, b), r in zip(edges, rels):
            if (min(a, b), max(a, b)) in held_pairs:
                continue
            out_edges[a].append(b)
            train_set.add((a, b))
            rel_of[(a, b)] = r
        for lst in out_edges:
            lst.sort()

        # ---- guided-path queries (shortest train path, grouped by prefix)
        held_by_head: dict[int, set[int]] = {}
        for u, v in held_dir:
            held_by_head.setdefault(u, set()).add(v)
        grouped: dict[tuple[int, ...], set[int]] = {}
        n_long = 0
        for u in sorted(held_by_head):
            paths = self._shortest_paths(u, held_by_head[u], out_edges)
            for v in sorted(held_by_head[u]):
                path = paths.get(v)
                if path is None or len(path) < 2:
                    raise RuntimeError(f"held-out ({u},{v}) has no alt path")
                if len(path) - 1 > self.max_prefix_len:
                    n_long += 1
                    continue
                key = tuple(path[:-1])
                grouped.setdefault(key, set()).add(v)

        queries = [
            LinkQuery(prefix=list(key), targets=sorted(tg))
            for key, tg in sorted(grouped.items())
        ]

        # ---- invariants (every query is answerable & well-posed)
        seen_prefix: dict[tuple[int, ...], tuple[int, ...]] = {}
        for q in queries:
            for a, b in zip(q.prefix, q.prefix[1:]):
                assert (a, b) in train_set, f"prefix hop ({a},{b}) not train"
            for t in q.targets:
                assert (q.prefix[-1], t) in train_set, "final hop must be train"
            key = tuple(q.prefix)
            assert key not in seen_prefix, "prefix collision"
            seen_prefix[key] = tuple(q.targets)

        # ---- observations: one global i.i.d. pool, indexed by entity
        obs = torch.from_numpy(obs_pool[claimed]).float()

        # ---- directed edge tensors for reporting
        edge_t = torch.tensor(edges, dtype=torch.long)
        rel_t = torch.tensor(rels, dtype=torch.long)
        keep = torch.tensor(
            [(min(a, b), max(a, b)) not in held_pairs for a, b in edges],
            dtype=torch.bool,
        )
        edge_t, rel_t = edge_t[keep], rel_t[keep]
        held_t = (torch.tensor(held_dir, dtype=torch.long)
                  if held_dir else torch.zeros(0, 2, dtype=torch.long))

        return FBTask(
            node_ids=[],                            # filled by caller
            edges=edge_t,
            edge_rels=rel_t,
            heldout=held_t,
            queries=queries,
            obs=obs,
            out_edges=out_edges,
            train_trajectories=[],
            val_trajectories=[],
            rel_of=rel_of,
            train_traj_rels=[],
            val_traj_rels=[],
        ), n_long, len(pairs), len(held_pairs)

    # ------------------------------------------------------------- generate
    def generate(self) -> FB15k237Dataset:
        t0 = time.time()

        # ---- 1. triples (mock or cached FB15k-237)
        if self.use_mock_graph:
            n_mock = max(int(self.n_tasks * self.entities_per_task * 1.3),
                         self.n_tasks * self.entities_per_task + 10)
            heads, rels, tails = _mock_triples(n_mock, seed=self.seed)
            source = "mock"
        else:
            heads, rels, tails, source = _load_triples(
                self.cache_path, self.hf_dataset_id, self.hf_fallback_ids)

        # ---- global id maps (sorted -> deterministic across processes)
        entities = sorted(set(heads) | set(tails))
        relations = sorted(set(rels))
        global_idx = {e: i for i, e in enumerate(entities)}
        rel_idx = {r: i for i, r in enumerate(relations)}
        n_rel = len(relations)
        triples = [(global_idx[h], rel_idx[r], global_idx[t])
                   for h, r, t in zip(heads, rels, tails)
                   if h != t]                        # drop self-loops

        # undirected adjacency (for BFS partitioning)
        adj_u: list[set[int]] = [set() for _ in entities]
        for h, _, t in triples:
            adj_u[h].add(t)
            adj_u[t].add(h)
        adj_ul = [sorted(s) for s in adj_u]
        nodes = sorted({i for i, s in enumerate(adj_ul) if s})

        # ---- 2. BFS partition into K disjoint connected tasks
        claimed_tasks = self._partition(adj_ul, nodes)

        # ---- 3. seeded i.i.d. sensory pool (one vector per entity)
        pool_rng = np.random.RandomState(self.seed + 7)
        obs_pool = pool_rng.randn(len(entities), self.obs_dim).astype(np.float32)

        # ---- 4. per-task structure (holdout + queries), then obs
        idx_to_entity = {i: e for e, i in global_idx.items()}
        tasks: list[FBTask] = []
        n_pairs_tot = n_held_tot = n_queries_tot = n_long_tot = 0
        for claimed in claimed_tasks:
            task, n_long, n_pairs, n_held = self._build_task(
                triples, n_rel, claimed, obs_pool)
            task.node_ids = [idx_to_entity[g] for g in claimed]
            tasks.append(task)
            n_pairs_tot += n_pairs
            n_held_tot += n_held
            n_queries_tot += len(task.queries)
            n_long_tot += n_long

        # ---- 5. trajectories in a SECOND pass (budget-independent):
        # nodes AND per-step relation ids, -1 = jump_reset teleport
        for k, task in enumerate(tasks):
            for i in range(self.n_train_trajectories):
                walk, rels_t = self._walk_task(
                    task, self.traj_length,
                    np.random.RandomState(self.seed + 100003 * k + i))
                task.train_trajectories.append(walk)
                task.train_traj_rels.append(rels_t)
            for i in range(self.n_val_trajectories):
                walk, rels_t = self._walk_task(
                    task, self.traj_length,
                    np.random.RandomState(self.seed + 100003 * k + 5000 + i))
                task.val_trajectories.append(walk)
                task.val_traj_rels.append(rels_t)
        metadata = {
            "source": source,
            "use_mock_graph": self.use_mock_graph,
            "n_entities_total": len(entities),
            "n_relations": n_rel,
            "n_directed_relations": 2 * n_rel,
            "jump_reset": 2 * n_rel,
            "n_tasks": self.n_tasks,
            "entities_per_task": [t.n_nodes for t in tasks],
            "train_edges_per_task": [int(t.edges.shape[0]) for t in tasks],
            "heldout_edges_per_task": [int(t.heldout.shape[0]) for t in tasks],
            "heldout_frac_actual": round(
                n_held_tot * 2 / max(sum(int(t.edges.shape[0]) for t in tasks)
                                      + n_held_tot * 2, 1), 4),
            "heldout_pairs_total": n_pairs_tot,
            "queries_per_task": [len(t.queries) for t in tasks],
            "queries_total": n_queries_tot,
            "queries_dropped_too_long": n_long_tot,
            "mean_prefix_len": round(float(np.mean(
                [len(q.prefix) for t in tasks for q in t.queries])), 2),
            "mean_targets_per_query": round(float(np.mean(
                [len(q.targets) for t in tasks for q in t.queries])), 2),
            "obs_dim": self.obs_dim,
            "p_jump": self.p_jump,
            "seed": self.seed,
            "build_seconds": round(time.time() - t0, 1),
        }
        return FB15k237Dataset(tasks=tasks, p_jump=self.p_jump,
                               metadata=metadata)

    def _walk_task(
        self, task: FBTask, length: int, rng: np.random.RandomState
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One trajectory as (node_ids, per-step rel_ids) LongTensors."""
        n = task.n_nodes
        s = int(rng.randint(n))
        walk = [s]
        rels: list[int] = []
        for _ in range(length - 1):
            if rng.rand() < self.p_jump:            # jump_reset teleport
                s = int(rng.randint(n))
                rels.append(-1)
            else:
                nb = task.out_edges[s]
                s2 = nb[int(rng.randint(len(nb)))]
                rels.append(task.rel_of[(s, s2)])
                s = s2
            walk.append(s)
        rels.append(-1)                             # sentinel
        return (torch.tensor(walk, dtype=torch.long),
                torch.tensor(rels, dtype=torch.long))


# ------------------------------------------------------------------- demo
def _connected(task: FBTask) -> bool:
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v in task.out_edges[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return len(seen) == task.n_nodes


def main() -> None:
    print("=" * 70)
    print("FB15k-237 Continual — Standalone Demo (Stage 12b, MOCK graph)")
    print("=" * 70)
    t0 = time.time()

    builder = FB15k237Continual(
        n_tasks=5, entities_per_task=150, obs_dim=64,
        holdout_frac=0.15, p_jump=0.15, seed=42,
        traj_length=30, n_train_trajectories=4, n_val_trajectories=2,
        use_mock_graph=True,
    )
    ds = builder.generate()
    md = ds.metadata

    print("\nMetadata:")
    for k in ("source", "n_entities_total", "n_relations",
              "n_directed_relations", "jump_reset", "entities_per_task",
              "train_edges_per_task", "heldout_edges_per_task",
              "heldout_frac_actual", "queries_per_task", "queries_total",
              "queries_dropped_too_long", "mean_prefix_len",
              "mean_targets_per_query", "obs_dim",
              "p_jump", "build_seconds"):
        print(f"  {k}: {md[k]}")

    # ---- structural invariants
    assert md["n_tasks"] == 5
    assert md["n_relations"] == 237, f"want 237 relations, got {md['n_relations']}"
    assert md["n_directed_relations"] == 474 and md["jump_reset"] == 474, (
        "want 237 relations x {fwd,inv} = 474 directed + jump_reset")
    all_ids: set[str] = set()
    for k, task in enumerate(ds.tasks):
        assert 0.90 * 150 <= task.n_nodes <= 150, f"task {k} size"
        # disjointness (global entity ids never repeat across tasks)
        assert not (all_ids & set(task.node_ids)), f"task {k} overlaps"
        all_ids |= set(task.node_ids)
        # connectivity (undirected via out-edges + implicit inverses)
        assert _connected(task), f"task {k} not connected"
        # held-out edges are absent from the train graph
        train = {(int(a), int(b)) for a, b in task.edges.tolist()}
        for a, b in task.heldout.tolist():
            assert (int(a), int(b)) not in train
        # rel_of labels exactly the train directed edges, ids in [0, 474)
        assert set(task.rel_of) == train, f"task {k} rel_of != train edges"
        assert all(0 <= r < 474 for r in task.rel_of.values()), (
            f"task {k} rel id out of range")
        assert all(int(e) == task.rel_of[(int(a), int(b))]
                   for (a, b), e in zip(task.edges.tolist(),
                                        task.edge_rels.tolist())), (
            f"task {k} edge_rels disagree with rel_of")
        # queries: prefix walkable, final hop = train, targets held-out
        assert len(task.queries) > 0, f"task {k} has no queries"
        for q in task.queries:
            assert len(q.prefix) >= 2
            for a, b in zip(q.prefix, q.prefix[1:]):
                assert (a, b) in train
            for t in q.targets:
                assert (q.prefix[-1], t) in train
                assert t != q.prefix[0]             # no self-loop target
        # distinct observations within the task
        obs = task.obs.numpy()
        assert len({tuple(v) for v in obs.tolist()}) == len(obs)
        # walks stay in range, and labeled walks reproduce the node walk
        walk = ds.make_walk(k, 50, seed=123)
        assert len(walk) == 50 and all(0 <= w < task.n_nodes for w in walk)
        nodes2, rels2 = ds.make_walk_labeled(k, 50, seed=123)
        assert nodes2 == walk, f"task {k} labeled walk diverged"
        assert len(rels2) == len(nodes2)
        # trajectories exist and match the budget
        assert len(task.train_trajectories) == 4
        assert len(task.val_trajectories) == 2
        assert len(task.train_traj_rels) == len(task.train_trajectories)
        assert len(task.val_traj_rels) == len(task.val_trajectories)
        for walk_t, rels_t in zip(task.train_trajectories,
                                  task.train_traj_rels):
            assert len(rels_t) == len(walk_t)
            w = walk_t.tolist()
            r = rels_t.tolist()
            for i in range(len(w) - 1):
                if r[i] >= 0:                       # a real (non-jump) step
                    assert (w[i], w[i + 1]) in train, (
                        f"task {k} traj rel labels a non-train step")
                    assert task.rel_of[(w[i], w[i + 1])] == r[i], (
                        f"task {k} traj rel mismatch")
                else:
                    assert r[i] == -1               # only -1 marks a jump
        print(f"\nTask {k}: nodes={task.n_nodes}, "
              f"train_edges={int(task.edges.shape[0])}, "
              f"heldout={int(task.heldout.shape[0])}, "
              f"queries={len(task.queries)}")
        print(f"  sample query: prefix={task.queries[0].prefix} "
              f"-> targets={task.queries[0].targets}")

    # long labeled walk: every non-jump step is a correctly-labeled train
    # edge, and at least one jump_reset teleport fires at p_jump=0.15
    k0 = 0
    t0_ = ds.tasks[k0]
    nodes_l, rels_l = ds.make_walk_labeled(k0, 300, seed=777)
    assert len(nodes_l) == len(rels_l) == 300
    n_jumps = 0
    for i in range(len(nodes_l) - 1):
        if rels_l[i] >= 0:
            assert (nodes_l[i], nodes_l[i + 1]) in set(t0_.rel_of)
            assert t0_.rel_of[(nodes_l[i], nodes_l[i + 1])] == rels_l[i]
        else:
            n_jumps += 1
    assert rels_l[-1] == -1
    assert n_jumps > 0, "expected at least one jump_reset in a 300-step walk"

    # holdout should land close to the 15% target
    assert 0.10 <= md["heldout_frac_actual"] <= 0.16, md["heldout_frac_actual"]

    # holdout must keep every held-out pair with an alternate train path:
    # verified inside _build_task (final-hop + shortcut assertions above).
    print(f"\n✓ 474 directed relations + jump_reset, 5 disjoint connected "
          f"tasks, holdout {md['heldout_frac_actual']:.1%}, "
          f"{md['queries_total']} collision-free guided-path queries, "
          f"labeled walks consistent.")
    print(f"Demo complete in {time.time() - t0:.1f}s "
          f"(budget {md['build_seconds']}s build).")


if __name__ == "__main__":
    main()
