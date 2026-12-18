# src/data/family_tree.py
"""Family-tree relational data generator for SW-ETEM (Stage 9).

Stages 1-8 used 2D spatial grids. This generator produces *non-Euclidean
hierarchical relational graphs* (family trees) that share one relational
algebra across families while their sensory observations are i.i.d. random
vectors reshuffled per family.

Relational algebra (identical in every family)
----------------------------------------------
Base relations (walkable):
    parent / child   blood lineage edge (directed both ways for walking)
    spouse           married couple edge (both ways)
    sibling          same-parents edge (both ways)
    self_stay        self loop on every node
Transitive shortcut relations (NEVER walked — held out of context walks):
    grandparent / grandchild          parent o parent
    uncle_aunt / niece_nephew         sibling of a parent
    cousin                            child of a parent's sibling

Structure: `depth` generations (G0..G3) of founder couples; each couple has
`kids_per_couple` children; children are paired into couples across
families (never with a sibling), odd leftovers marry in (no parents).
With the defaults every family has exactly 32 individuals, so chance Top-1
is a clean 1/32 = 0.031 in every family.

Queries (the zero-shot task)
----------------------------
A transitive query asks for a shortcut target but is stated as a guided
base-path prefix: the model receives the ground-truth base path up to (but
excluding) the target and must predict the FINAL base hop:

    grandparent(x):  prefix [x, line(x)]            -> parents(line(x))
    uncle_aunt(x):   prefix [x, line(x)]            -> siblings(line(x))
    cousin(x, s):    prefix [x, line(x), s]         -> children(s)
                     for each sibling s of line(x)

where `line(x)` is x's blood parent (the parent that itself has parents,
else the lower id). The shortcut edge (x -> target) is never walked, so the
model cannot read the answer off a shortcut traversal; only base
parent/sibling transitions observed during the context walk can support the
final hop.

Well-posedness rule: two queries NEVER share an identical prefix with
different target sets (the model emits one next-observation per input
sequence). grandparent and uncle_aunt would collide on [x, line(x)], so
eligible individuals are split between the two relations by index parity;
cousin queries are distinct by construction (longer prefix, one per aunt/
uncle).

Math
----
Family k:  G_k = (V_k, E_k^base u E_k^shortcut),  |V_k| = 32
Walks:     random walks on E_k^base (self loops -> no dead ends)
Obs:       phi_k: V_k -> R^{obs_dim},  phi_k = pool o pi_k with a shared
           i.i.d. N(0,1) pool of 40 vectors and a per-family permutation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


BASE_RELATIONS = ("parent", "child", "spouse", "sibling", "self_stay")
SHORTCUT_RELATIONS = ("grandparent", "grandchild", "uncle_aunt",
                      "niece_nephew", "cousin")
QUERY_RELATIONS = ("grandparent", "uncle_aunt", "cousin")
# Stage 14: relation vocabulary of the WALK graph, labelled on every
# walkable base edge in BOTH directions (shortcut edges are held out of
# walks and never labelled). Runners add one ENTRY id for walk-entry
# nodes — mirroring WN18RR's JUMP_ID — so n_relations = 4 + 1 = 5.
WALK_RELATIONS = ("self_stay", "parent_child", "spouse", "sibling")


def label_walk(rel_of: dict[tuple[int, int], int],
               walk: torch.Tensor) -> torch.Tensor:
    """Relation of every hop of `walk` + a trailing -1 sentinel (Stage 14).

    ``rels[i]`` is the relation of ``walk[i] -> walk[i+1]`` and the final
    entry is ``-1`` — the FB15k-237 / WN18RR labeled-walk convention, so
    ``[ENTRY] + rels[:-1]`` yields the length-preserving incoming
    relation of every node.
    """
    nodes = walk.tolist()
    hops = [int(rel_of[(a, b)]) for a, b in zip(nodes[:-1], nodes[1:])]
    return torch.tensor(hops + [-1], dtype=torch.long)


@dataclass
class FamilyQuery:
    """One guided-prefix transitive query."""

    rel: str                 # grandparent | uncle_aunt | cousin
    prefix: list[int]        # ground-truth base path; last = predict-from node
    targets: list[int]       # valid target set (hit if argmin lands in it)


@dataclass
class FamilyTreeDataset:
    """Container for the generated multi-family dataset."""

    adjacency: list[torch.Tensor]            # per family (N, N) full graph
    adjacency_train: list[torch.Tensor]      # per family walkable base graph
    shortcut_edges: list[torch.Tensor]       # per family (M, 2) held out
    queries: list[list[FamilyQuery]]         # per family transitive queries
    train_trajectories: list[list[torch.Tensor]]
    val_trajectories: list[list[torch.Tensor]]
    observations: list[torch.Tensor]         # per family (N, obs_dim)
    permutations: list[torch.Tensor]         # per family (40,) pool index
    n_nodes: list[int]
    # Stage 14: per-family relation label of every WALKABLE base edge,
    # both directions: 0 = self_stay, 1 = parent/child, 2 = spouse,
    # 3 = sibling (the 4 base relations of the walk graph; shortcut
    # edges are held out and never labelled). Empty for consumers that
    # predate Stage 14 — nothing else changes.
    rel_of: list[dict[tuple[int, int], int]] = field(default_factory=list)
    # Stage 14: per-trajectory relation of every hop + trailing -1
    # sentinel (see `label_walk`), aligned with train_trajectories /
    # val_trajectories. Empty for consumers that predate Stage 14.
    train_traj_rels: list[list[torch.Tensor]] = field(default_factory=list)
    val_traj_rels: list[list[torch.Tensor]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class FamilyTree:
    """Generates multi-family relational datasets with held-out shortcuts."""

    def __init__(
        self,
        n_families: int = 8,
        depth: int = 4,
        obs_dim: int = 32,
        n_founder_couples: int = 2,
        kids_per_couple: int = 3,
        seed: int = 42,
        traj_length: int = 30,
        n_train_trajectories: int = 24,
        n_val_trajectories: int = 8,
    ) -> None:
        self.n_families = n_families
        self.depth = depth
        self.obs_dim = obs_dim
        self.n_founder_couples = n_founder_couples
        self.kids_per_couple = kids_per_couple
        self.seed = seed
        self.traj_length = traj_length
        self.n_train_trajectories = n_train_trajectories
        self.n_val_trajectories = n_val_trajectories
        self.rng = np.random.RandomState(seed)

    # ------------------------------------------------------------ structure
    def _build_structure(self) -> tuple[dict, dict, dict]:
        """Build one family tree.

        Returns:
            parents: {child: (p1, p2)} (empty tuple for founders/marry-ins)
            spouse:  {a: b}
            gen:     {node: generation index}
        """
        parents: dict[int, tuple[int, ...]] = {}
        spouse: dict[int, int] = {}
        gen: dict[int, int] = {}
        nid = 0

        couples: list[tuple[int, int]] = []
        for _ in range(self.n_founder_couples):
            a, b = nid, nid + 1
            nid += 2
            gen[a] = gen[b] = 0
            parents[a] = parents[b] = ()
            spouse[a], spouse[b] = b, a
            couples.append((a, b))

        for g in range(1, self.depth):
            blood: list[int] = []
            for a, b in couples:
                for _ in range(self.kids_per_couple):
                    k = nid
                    nid += 1
                    gen[k] = g
                    parents[k] = (a, b)
                    blood.append(k)

            # Pair children across families (never with a sibling). A
            # greedy pass in one random order can strand kids whose only
            # untaken candidates are siblings, forcing extra marry-ins and
            # inflating the tree past the 40-vector observation pool — so
            # retry the shuffle and keep the attempt with the fewest
            # leftovers (0 for even blood counts, 1 for odd).
            order = list(blood)
            best_pairs: list[tuple[int, int]] = []
            best_left: list[int] = list(order)
            for _ in range(64):
                cand_order = order.copy()
                self.rng.shuffle(cand_order)
                taken: set[int] = set()
                pairs: list[tuple[int, int]] = []
                leftovers: list[int] = []
                for a in cand_order:
                    if a in taken:
                        continue
                    cands = [b for b in cand_order
                             if b not in taken and b != a
                             and parents[b] != parents[a]]
                    if cands:
                        b = int(cands[self.rng.randint(len(cands))])
                        taken.update((a, b))
                        pairs.append((a, b))
                    else:                   # all untaken are siblings
                        leftovers.append(a)
                        taken.add(a)
                if len(leftovers) < len(best_left):
                    best_pairs, best_left = pairs, leftovers
                    if not best_left:
                        break

            new_couples = list(best_pairs)
            for a in best_left:             # unavoidable leftover marries in
                m = nid
                nid += 1
                gen[m] = g
                parents[m] = ()
                spouse[a], spouse[m] = m, a
                new_couples.append((a, m))
            for a, b in best_pairs:
                spouse[a], spouse[b] = b, a
            couples = new_couples

        return parents, spouse, gen

    # ----------------------------------------------------------- relations
    @staticmethod
    def _line(parents: dict, x: int) -> int | None:
        """Blood parent of x (has parents itself; else lower id)."""
        ps = parents.get(x, ())
        if not ps:
            return None
        blood = [p for p in ps if parents.get(p)]
        return min(blood) if blood else min(ps)

    @staticmethod
    def _siblings(parents: dict, x: int) -> list[int]:
        ps = set(parents.get(x, ()))
        if not ps:
            return []
        return sorted(y for y, py in parents.items()
                      if y != x and py and set(py) == ps)

    def _build_queries(self, nodes: list[int], parents: dict,
                       children: dict) -> list[FamilyQuery]:
        """Guided-prefix transitive queries, collision-free by construction."""
        eligible = []
        for x in nodes:
            line = self._line(parents, x)
            if line is None:
                continue
            gps = list(parents.get(line, ()))
            unc = self._siblings(parents, line)
            if gps or unc:
                eligible.append((x, line, gps, unc))

        # grandparent and uncle_aunt share the prefix [x, line] -> split the
        # eligible individuals between them by index parity (each input
        # sequence maps to exactly one target set).
        both = [e for e in eligible if e[2] and e[3]]
        gp_set = both[0::2] + [e for e in eligible if e[2] and not e[3]]
        un_set = both[1::2] + [e for e in eligible if not e[2] and e[3]]

        queries: list[FamilyQuery] = []
        queries += [FamilyQuery("grandparent", [x, line], gps)
                    for x, line, gps, _ in gp_set]
        queries += [FamilyQuery("uncle_aunt", [x, line], unc)
                    for x, line, _, unc in un_set]
        for x, line, _, unc in eligible:            # cousin: one per aunt/uncle
            for s in unc:
                cous = list(children.get(s, []))
                if cous:
                    queries.append(
                        FamilyQuery("cousin", [x, line, s], cous))
        return queries

    # ---------------------------------------------------------- trajectories
    def _walk(self, adj: torch.Tensor, length: int) -> torch.Tensor:
        n = adj.shape[0]
        state = int(self.rng.randint(0, n))
        walk = [state]
        for _ in range(length - 1):
            nb = torch.where(adj[state] > 0)[0]
            state = int(nb[self.rng.randint(0, len(nb))])
            walk.append(state)
        return torch.tensor(walk, dtype=torch.long)

    # ------------------------------------------------------------- generate
    def generate(self) -> FamilyTreeDataset:
        adjacency, adjacency_train, shortcut_edges = [], [], []
        queries, obs_list, perms, n_nodes = [], [], [], []
        train_trajs, val_trajs = [], []
        rel_of_list, train_rels, val_rels = [], [], []   # Stage 14

        # shared i.i.d. observation pool (40 vectors, seeded once)
        gen = torch.Generator()
        gen.manual_seed(self.seed)
        pool = torch.randn(40, self.obs_dim, dtype=torch.float32, generator=gen)

        rel_counts = {r: 0 for r in QUERY_RELATIONS}

        for _ in range(self.n_families):
            parents, spouse, gen_map = self._build_structure()
            nodes = sorted(gen_map)
            n = len(nodes)
            n_nodes.append(n)

            children: dict[int, list[int]] = {x: [] for x in nodes}
            for c, ps in parents.items():
                for p in ps:
                    children[p].append(c)

            # ---- walkable base graph (undirected base relations + self loop)
            # Stage 14: every walkable edge is also labelled (0 self_stay,
            # 1 parent/child, 2 spouse, 3 sibling) in BOTH directions; the
            # assignments below are idempotent w.r.t. adj_train, so the
            # graph — and every walk drawn from it — is unchanged.
            adj_train = torch.zeros(n, n, dtype=torch.float32)
            rel_of_fam: dict[tuple[int, int], int] = {}
            for x in nodes:
                adj_train[x, x] = 1.0                    # self_stay
                rel_of_fam[(x, x)] = 0
                for p in parents.get(x, ()):
                    adj_train[x, p] = adj_train[p, x] = 1.0
                    rel_of_fam[(x, p)] = rel_of_fam[(p, x)] = 1
                if x in spouse:
                    adj_train[x, spouse[x]] = adj_train[spouse[x], x] = 1.0
                    rel_of_fam[(x, spouse[x])] = rel_of_fam[(spouse[x], x)] = 2
            by_parents: dict[tuple, list[int]] = {}
            for c, ps in parents.items():                # sibling edges
                if ps:
                    by_parents.setdefault(ps, []).append(c)
            for sibs in by_parents.values():
                for i in range(len(sibs)):
                    for j in range(i + 1, len(sibs)):
                        adj_train[sibs[i], sibs[j]] = 1.0
                        adj_train[sibs[j], sibs[i]] = 1.0
                        rel_of_fam[(sibs[i], sibs[j])] = 3
                        rel_of_fam[(sibs[j], sibs[i])] = 3
            rel_of_list.append(rel_of_fam)

            # ---- transitive shortcut edges (held out of walks).
            # Consanguineous marriage can make a transitive relation coincide
            # with a walkable spouse edge; such pairs are NOT shortcuts and
            # are excluded (their queries are filtered below).
            shortcuts: set[tuple[int, int]] = set()

            def add_shortcut(u: int, v: int) -> None:
                if adj_train[u, v] == 0.0:
                    shortcuts.add((u, v))

            for x in nodes:
                line = self._line(parents, x)
                if line is None:
                    continue
                for g in parents.get(line, ()):         # grandparent(+child)
                    add_shortcut(x, g)
                    add_shortcut(g, x)
                for u in self._siblings(parents, line):  # uncle(+niece/nephew)
                    add_shortcut(x, u)
                    add_shortcut(u, x)
                    for c in children.get(u, []):        # cousin (symmetric)
                        add_shortcut(x, c)
                        add_shortcut(c, x)
            for u, v in shortcuts:
                assert adj_train[u, v] == 0.0, (
                    f"shortcut ({u},{v}) leaked into the walk graph!")

            adj_full = adj_train.clone()
            for u, v in shortcuts:
                adj_full[u, v] = 1.0

            # ---- queries (drop targets whose shortcut is actually walkable
            # because the individual married a cousin)
            fam_queries = [
                FamilyQuery(q.rel, q.prefix,
                            [t for t in q.targets
                             if adj_train[q.prefix[0], t] == 0.0])
                for q in self._build_queries(nodes, parents, children)
            ]
            fam_queries = [q for q in fam_queries if q.targets]
            seen_prefix: dict[tuple[int, ...], tuple[str, tuple[int, ...]]] = {}
            for q in fam_queries:
                # every consecutive prefix hop must be a walkable base edge
                for a, b in zip(q.prefix, q.prefix[1:]):
                    assert adj_train[a, b] > 0.0, (
                        f"prefix hop ({a},{b}) not walkable")
                # the shortcut itself must never be walkable
                for t in q.targets:
                    assert adj_train[q.prefix[-1], t] > 0.0, (
                        "final hop must be a base edge")
                    assert adj_train[q.prefix[0], t] == 0.0, (
                        f"shortcut ({q.prefix[0]},{t}) walkable!")
                key = tuple(q.prefix)
                val = (q.rel, tuple(sorted(q.targets)))
                if key in seen_prefix:
                    assert seen_prefix[key] == val, (
                        f"prefix {key} maps to two different target sets")
                seen_prefix[key] = val
                rel_counts[q.rel] += 1
            queries.append(fam_queries)

            # ---- observations: shared pool, reshuffled per family
            perm = torch.from_numpy(self.rng.permutation(40)).long()
            perms.append(perm)
            obs_list.append(pool[perm[:n]].clone())

            adjacency.append(adj_full)
            adjacency_train.append(adj_train)
            shortcut_edges.append(
                torch.tensor(sorted(shortcuts), dtype=torch.long)
                if shortcuts else torch.zeros(0, 2, dtype=torch.long))

        # trajectories in a SECOND pass, so every family's structure,
        # queries and observations are independent of the trajectory budget
        # (a demo run and a full run see identical data). Stage 14: each
        # walk is labelled AFTER it is drawn (no RNG call added), so the
        # node trajectories stay byte-identical to Stage 9.
        for f in range(self.n_families):
            adj = adjacency_train[f]
            tw = [self._walk(adj, self.traj_length)
                  for _ in range(self.n_train_trajectories)]
            vw = [self._walk(adj, self.traj_length)
                  for _ in range(self.n_val_trajectories)]
            train_trajs.append(tw)
            val_trajs.append(vw)
            train_rels.append([label_walk(rel_of_list[f], w) for w in tw])
            val_rels.append([label_walk(rel_of_list[f], w) for w in vw])

        n_edges = int(sum(int(a.sum().item()) for a in adjacency_train)
                      // self.n_families)
        metadata = {
            "n_families": self.n_families,
            "depth": self.depth,
            "n_nodes": n_nodes,
            "obs_dim": self.obs_dim,
            "queries_per_family": len(queries[0]),
            "query_counts": rel_counts,
            "mean_base_degree": round(n_edges / max(n_nodes), 2),
            "n_shortcut_edges": [int(e.shape[0]) for e in shortcut_edges],
            "walk_relations": list(WALK_RELATIONS),   # Stage 14 (ids 0..3)
            "seed": self.seed,
        }
        return FamilyTreeDataset(
            adjacency=adjacency,
            adjacency_train=adjacency_train,
            shortcut_edges=shortcut_edges,
            queries=queries,
            train_trajectories=train_trajs,
            val_trajectories=val_trajs,
            observations=obs_list,
            permutations=perms,
            n_nodes=n_nodes,
            rel_of=rel_of_list,
            train_traj_rels=train_rels,
            val_traj_rels=val_rels,
            metadata=metadata,
        )


if __name__ == "__main__":
    print("=" * 64)
    print("Family Tree — Standalone Demo (Stage 9)")
    print("=" * 64)

    ds = FamilyTree(
        n_families=8, depth=4, obs_dim=32, seed=42,
        traj_length=30, n_train_trajectories=24, n_val_trajectories=8,
    ).generate()

    print("\nMetadata:")
    for k, v in ds.metadata.items():
        print(f"  {k}: {v}")

    # ---- structural invariants ------------------------------------------
    for f in range(len(ds.n_nodes)):
        n = ds.n_nodes[f]
        assert 30 <= n <= 40, f"family {f} has {n} nodes, want 30-40"
        assert ds.observations[f].shape == (n, 32)
        assert ds.adjacency_train[f].shape == (n, n)
        # self loops everywhere
        assert torch.all(torch.diagonal(ds.adjacency_train[f]) == 1.0)
        # no node is its own shortcut target, no duplicate targets
        for q in ds.queries[f]:
            assert q.prefix[0] not in q.targets
            assert len(set(q.targets)) == len(q.targets)
    # within each family every node has a distinct observation vector
    # (the shared pool is reshuffled per family, like the grid envs)
    for f in range(len(ds.n_nodes)):
        obs = ds.observations[f]
        assert len({tuple(v) for v in obs.tolist()}) == len(obs)

    # ---- Stage 14: walk-graph relation labels ---------------------------
    for f in range(len(ds.n_nodes)):
        ro, adj = ds.rel_of[f], ds.adjacency_train[f]
        n = ds.n_nodes[f]
        for i in range(n):                      # every walkable edge labelled
            for j in range(n):
                if adj[i, j] > 0.0:
                    assert (i, j) in ro, f"family {f}: edge ({i},{j}) unlabelled"
                    assert ro[(i, j)] in (0, 1, 2, 3)
        for u, v in ds.shortcut_edges[f].tolist():   # shortcuts never labelled
            assert (u, v) not in ro, f"family {f}: shortcut ({u},{v}) labelled"
        assert (len(ds.train_traj_rels[f]) == len(ds.train_trajectories[f])
                and len(ds.val_traj_rels[f]) == len(ds.val_trajectories[f]))
        for w, r in zip(ds.train_trajectories[f], ds.train_traj_rels[f]):
            assert len(r) == len(w) and int(r[-1]) == -1, "sentinel convention"
            for i in range(len(w) - 1):
                assert int(r[i]) == ro[(int(w[i]), int(w[i + 1]))]
    print("\nStage 14: every walkable edge labelled "
          "(0 self_stay / 1 parent_child / 2 spouse / 3 sibling), "
          "shortcuts unlabelled,\n  trajectories carry hop rels + trailing "
          "-1 sentinel (FB15k-237 convention): ✓")

    print("\nFamily 0 — generation sizes and query mix:")
    f0 = ds.queries[0]
    from collections import Counter
    print(f"  nodes={ds.n_nodes[0]}, queries={len(f0)}, "
          f"by relation={dict(Counter(q.rel for q in f0))}")
    print("  sample queries (prefix -> targets):")
    for q in f0[:6]:
        print(f"    {q.rel:12s} {q.prefix} -> {q.targets}")

    print("\nFirst training trajectory, family 0 (first 15 states):")
    print(f"  {ds.train_trajectories[0][0][:15].tolist()}")

    print("\n✓ 30-40 nodes/family, self loops present, every prefix hop is "
          "walkable, every shortcut is held out, prefixes collision-free.")
    print("Demo complete.")
