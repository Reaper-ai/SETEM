# src/data/royal_pedigrees.py
"""European royal pedigree graphs for SW-ETEM (Stage 12a).

Stage 9 proved relational generalization on synthetic family trees (32
nodes/family). Stage 12a scales the SAME kinship algebra to real European
royal dynasties: 6 dynastic subgraphs of 120-250 individuals loaded from
Wikidata (Habsburg, Windsor/Hanover, Capetian, Tudor/Stuart, Romanov,
Hohenzollern), cached to data/royal_pedigrees_cache.npz after the first
fetch. When offline (`use_mock_graph: true`) a deterministic multi-dynasty
generator produces realistic pedigrees of the same shape (< 10 s demos).

Relational algebra (identical in every dynasty)
----------------------------------------------
Walkable (DIRECTED) relations - traversed by context walks:
    parent / child        blood lineage edge, both directions walkable
    spouse                married-couple edge (both directions)
    sibling               same-two-parents edge (both directions)
    half_sibling          exactly-one-shared-parent edge (both directions)
    grandparent / grandchild   2-generation lineage shortcut (both ways)
    niece_nephew          aunt/uncle -> niece/nephew ONLY. Its inverse
                          (uncle_aunt) is a held-out query relation, so the
                          walk graph is directed: x -> uncle is NOT walked.
    jump_reset            teleport with probability p_jump (never an edge)

Held out of context walks (the three zero-shot query relations):
    great_grandparent     x -> parent -> grandparent -> great-grandparent
    uncle_aunt            x -> line(x) -> sibling(line(x))
    cousin                x -> line(x) -> sibling -> child

Queries are guided prefixes (Stage-9 invariants): every prefix hop and the
final hop are walkable, the shortcut (prefix[0] -> target) is NEVER
walkable, and identical prefixes imply identical target sets. Royal cousin
marriages make some shortcuts coincide with walkable spouse edges; those
targets are dropped (exactly as in Stage 9).

Math
----
Dynasty k: G_k = (V_k, E_k^walk u E_k^heldout),  |V_k| in [120, 250]
Walks:     random walks on E_k^walk + jump_reset teleport
Obs:       phi_k: V_k -> R^{obs_dim}, phi_k = pool o pi_k with a shared
           i.i.d. N(0,1) pool and a per-dynasty permutation
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

# --------------------------------------------------------------------- algebra

WALK_RELATIONS = ("parent", "child", "spouse", "sibling", "half_sibling",
                  "grandparent", "grandchild", "niece_nephew")
QUERY_RELATIONS = ("great_grandparent", "uncle_aunt", "cousin")
JUMP_RESET = "jump_reset"

# Wikidata roots in E0..E5 task order (first 4 continual, last 2 zero-shot)
DYNASTY_ROOTS = (
    ("Habsburg", "Q51056"),          # Franz Joseph I
    ("WindsorHanover", "Q9439"),     # Queen Victoria
    ("Capetian", "Q7742"),           # Louis XIV
    ("TudorStuart", "Q79972"),       # James VI & I
    ("Romanov", "Q40787"),           # Nicholas II
    ("Hohenzollern", "Q2677"),       # Wilhelm II
)

_WD_SPARQL = "https://query.wikidata.org/sparql"
_UA = "SW-ETEM-research/1.0 (academic)"


# -------------------------------------------------------------- kinship helpers

def _line(parents: dict[int, tuple[int, ...]], x: int) -> int | None:
    """Blood parent of x (a parent that itself has parents; else lower id)."""
    ps = parents.get(x, ())
    if not ps:
        return None
    blood = [p for p in ps if parents.get(p)]
    return min(blood) if blood else min(ps)


def _siblings(parents: dict[int, tuple[int, ...]], x: int) -> list[int]:
    """Full siblings of x (identical non-empty parent set)."""
    ps = parents.get(x, ())
    if not ps:
        return []
    return sorted(y for y, py in parents.items()
                  if y != x and py and py == ps)


def _half_siblings(parents: dict[int, tuple[int, ...]], x: int) -> list[int]:
    """Half siblings of x (exactly one shared parent, parent sets differ)."""
    ps = parents.get(x, ())
    if not ps:
        return []
    out = []
    for y, py in parents.items():
        if y == x or not py or py == ps:
            continue
        if len(set(ps) & set(py)) == 1:
            out.append(y)
    return sorted(out)


def _all_siblings(parents: dict[int, tuple[int, ...]], x: int) -> list[int]:
    """Full + half siblings of x (uncles/aunts come from both)."""
    return sorted(set(_siblings(parents, x)) | set(_half_siblings(parents, x)))


def _children_map(parents: dict[int, tuple[int, ...]]) -> dict[int, list[int]]:
    children: dict[int, list[int]] = {}
    for c, ps in parents.items():
        for p in ps:
            children.setdefault(p, []).append(c)
    return {p: sorted(cs) for p, cs in children.items()}


# ----------------------------------------------------------- graph construction

def build_walk_adjacency(n: int, parents: dict[int, tuple[int, ...]],
                         spouse_pairs: set[tuple[int, int]]) -> torch.Tensor:
    """Directed (n, n) walkable adjacency over WALK_RELATIONS."""
    adj = torch.zeros(n, n, dtype=torch.float32)
    children = _children_map(parents)

    for c, ps in parents.items():                 # parent / child (both ways)
        for p in ps:
            adj[c, p] = 1.0
            adj[p, c] = 1.0
    for a, b in spouse_pairs:                     # spouse (both ways)
        adj[a, b] = adj[b, a] = 1.0

    by_parents: dict[tuple[int, ...], list[int]] = {}
    for c, ps in parents.items():
        if ps:
            by_parents.setdefault(ps, []).append(c)
    for sibs in by_parents.values():              # sibling (both ways)
        for i in range(len(sibs)):
            for j in range(i + 1, len(sibs)):
                adj[sibs[i], sibs[j]] = adj[sibs[j], sibs[i]] = 1.0

    by_parent: dict[int, list[int]] = {}
    for c, ps in parents.items():
        for p in ps:
            by_parent.setdefault(p, []).append(c)
    for kids in by_parent.values():               # half_sibling (both ways)
        for i in range(len(kids)):
            for j in range(i + 1, len(kids)):
                u, v = kids[i], kids[j]
                if parents[u] != parents[v]:
                    adj[u, v] = adj[v, u] = 1.0

    for c, ps in parents.items():                 # grandparent / grandchild
        for p in ps:
            for g in parents.get(p, ()):
                adj[c, g] = 1.0
                adj[g, c] = 1.0

    for u in range(n):                            # niece_nephew: u -> c only
        for s in _all_siblings(parents, u):
            for c in children.get(s, ()):
                adj[u, c] = 1.0
    return adj


def build_shortcut_edges(n: int, parents: dict[int, tuple[int, ...]],
                         spouse_pairs: set[tuple[int, int]],
                         adj_train: torch.Tensor) -> torch.Tensor:
    """(M, 2) held-out directed edges: great_grandparent, uncle_aunt, cousin.

    Consanguineous marriage (common in royal pedigrees) can make a
    transitive pair coincide with a walkable spouse/sibling edge; such
    pairs are NOT shortcuts and are excluded here (Stage-9 rule) — their
    queries are filtered separately in build_queries.
    """
    del spouse_pairs
    children = _children_map(parents)
    edges: set[tuple[int, int]] = set()

    def add(u: int, v: int) -> None:
        if adj_train[u, v] == 0.0:
            edges.add((u, v))

    for x in range(n):
        for p in parents.get(x, ()):
            for gp in parents.get(p, ()):         # great_grandparent
                for ggp in parents.get(gp, ()):
                    add(x, ggp)
            for u in _all_siblings(parents, p):   # uncle_aunt + cousin
                add(x, u)
                for c in children.get(u, ()):
                    add(x, c)
    if not edges:
        return torch.zeros(0, 2, dtype=torch.long)
    return torch.tensor(sorted(edges), dtype=torch.long)


# ------------------------------------------------------------------- queries

@dataclass
class PedigreeQuery:
    """One guided-prefix transitive query (Stage-9 shape)."""

    rel: str                 # great_grandparent | uncle_aunt | cousin
    prefix: list[int]        # walkable base path; last = predict-from node
    targets: list[int]       # valid target set (hit if argmin lands in it)


def build_queries(n: int, parents: dict[int, tuple[int, ...]],
                  adj_train: torch.Tensor) -> tuple[list[PedigreeQuery], dict]:
    """Guided-prefix queries for the three held-out relations.

    Prefixes (all hops walkable by construction):
        great_grandparent(x): [x, line, gp]      -> parents(gp)
        uncle_aunt(x):        [x, line]          -> siblings(line)
        cousin(x, s):         [x, line, s]       -> children(s), per s

    Invariants enforced here (asserted again in the demo):
      * every consecutive prefix hop is a walkable edge
      * every final hop (prefix[-1] -> target) is a walkable edge
      * the shortcut (prefix[0] -> target) is NEVER walkable
      * identical prefix => identical target set (collision-free)
    """
    children = _children_map(parents)
    queries: list[PedigreeQuery] = []
    dropped_shortcut = 0
    dropped_empty = 0
    collisions = 0
    seen: dict[tuple[int, ...], tuple[str, tuple[int, ...]]] = {}

    def emit(rel: str, prefix: list[int], targets: list[int]) -> None:
        nonlocal dropped_shortcut, dropped_empty, collisions
        # royal consanguinity: a "shortcut" target may be a walkable spouse
        # edge (x married a cousin) -> drop just those targets (Stage 9)
        raw = sorted(set(targets))
        clean = [t for t in raw
                 if t != prefix[0]
                 and adj_train[prefix[0], t] == 0.0
                 and adj_train[prefix[-1], t] > 0.0]
        dropped_shortcut += len(raw) - len(
            [t for t in raw if adj_train[prefix[0], t] == 0.0])
        if not clean:
            dropped_empty += 1
            return
        clean = sorted(clean)
        for a, b in zip(prefix, prefix[1:]):
            assert adj_train[a, b] > 0.0, f"prefix hop ({a},{b}) not walkable"
        key = tuple(prefix)
        val = (rel, tuple(clean))
        if key in seen:
            if seen[key] != val:
                collisions += 1
            return
        seen[key] = val
        queries.append(PedigreeQuery(rel, prefix, clean))

    for x in range(n):
        line = _line(parents, x)
        if line is None:
            continue
        for gp in sorted(parents.get(line, ())):    # great_grandparent
            ggp = list(parents.get(gp, ()))
            if ggp:
                emit("great_grandparent", [x, line, gp], ggp)
        unc = _all_siblings(parents, line)
        if unc:                                     # uncle_aunt
            emit("uncle_aunt", [x, line], unc)
        for s in unc:                               # cousin: one per aunt/uncle
            cous = list(children.get(s, ()))
            if cous:
                emit("cousin", [x, line, s], cous)

    stats = {"dropped_shortcut_targets": dropped_shortcut,
             "dropped_empty": dropped_empty,
             "prefix_collisions": collisions}
    return queries, stats


# ------------------------------------------------------------ mock generator

def _mock_structure(name: str, rng: np.random.RandomState,
                    depth: int = 6, n_founder_couples: int = 3,
                    kids_per_couple: int = 3,
                    p_remarry: float = 0.18) -> dict[str, Any]:
    """Deterministic realistic pedigree for one dynasty (mock fallback).

    Scaled-up Stage-9 builder: founder couples -> generations of children
    paired across families (never siblings; occasional cousin couples),
    odd leftovers marry in, plus a remarriage pass that gives ~18% of
    couples a second spouse -> half-siblings. Yields 120-250 individuals.
    """
    parents: dict[int, tuple[int, ...]] = {}
    spouse: dict[int, int] = {}
    gen: dict[int, int] = {}
    nid = 0

    couples: list[tuple[int, int]] = []
    for _ in range(n_founder_couples):
        a, b = nid, nid + 1
        nid += 2
        gen[a] = gen[b] = 0
        parents[a] = parents[b] = ()
        spouse[a], spouse[b] = b, a
        couples.append((a, b))

    def kids_of(c: tuple[int, int]) -> list[int]:
        nonlocal nid
        a, b = c
        out = []
        for _ in range(kids_per_couple):
            k = nid
            nid += 1
            gen[k] = gen[a] + 1
            parents[k] = (a, b)
            out.append(k)
        return out

    for g in range(1, depth):
        blood: list[int] = []
        for c in couples:
            blood.extend(kids_of(c))

        # Pair children across families (never with a sibling); prefer a
        # cousin couple with probability 0.25 for royal consanguinity.
        order = list(blood)
        best_pairs: list[tuple[int, int]] = []
        best_left: list[int] = list(order)
        for _ in range(64):
            cand_order = order.copy()
            rng.shuffle(cand_order)
            taken: set[int] = set()
            pairs: list[tuple[int, int]] = []
            leftovers: list[int] = []
            for a in cand_order:
                if a in taken:
                    continue
                cands = [b for b in cand_order
                         if b not in taken and b != a
                         and parents[b] != parents[a]]
                if not cands:
                    leftovers.append(a)
                    taken.add(a)
                    continue
                # true cousins: share a grandparent via different parents
                cousins = [b for b in cands
                           if set(parents[a]) != set(parents[b])
                           and any(gp in {g2 for p2 in parents[b]
                                          for g2 in parents.get(p2, ())}
                                   for p1 in parents[a]
                                   for gp in parents.get(p1, ()))]
                pool = cousins if (cousins and rng.rand() < 0.25) else cands
                b = int(pool[rng.randint(len(pool))])
                taken.update((a, b))
                pairs.append((a, b))
            if len(leftovers) < len(best_left):
                best_pairs, best_left = pairs, leftovers
                if not best_left:
                    break

        new_couples = list(best_pairs)
        for a in best_left:                     # unavoidable leftover marries in
            m = nid
            nid += 1
            gen[m] = g
            parents[m] = ()
            spouse[a], spouse[m] = m, a
            new_couples.append((a, m))
        for a, b in best_pairs:
            spouse[a], spouse[b] = b, a
        couples = new_couples

    # Remarriage pass -> half-siblings: give a share of couples a second
    # spouse (a fresh marry-in of the same generation) with 2 extra kids.
    all_couples = [(spouse[a], a) if a not in spouse else (a, spouse[a])
                   for a in sorted(spouse)]
    all_couples = sorted({(min(a, b), max(a, b)) for a, b in all_couples})
    for a, b in all_couples:
        if rng.rand() >= p_remarry:
            continue
        if a in spouse and spouse[a] != b:
            continue
        m = nid
        nid += 1
        gen[m] = gen[a]
        parents[m] = ()
        spouse[a], spouse[m] = m, a
        for _ in range(2):
            k = nid
            nid += 1
            gen[k] = gen[a] + 1
            parents[k] = (a, m)

    labels = [f"{name}-{i}" for i in range(nid)]
    spouse_pairs = {(min(a, b), max(a, b)) for a, b in spouse.items()}
    return {"name": name, "labels": labels, "parents": parents,
            "spouse_pairs": spouse_pairs, "n_nodes": nid}


# ------------------------------------------------------------ real data (HF/Wikidata)

def _sparql(query: str, tries: int = 4) -> list[dict]:
    """POST a SPARQL query with retries (round-wise, small payloads)."""
    data = urllib.parse.urlencode({"query": query, "format": "json"}).encode()
    last: Exception | None = None
    for i in range(tries):
        try:
            req = urllib.request.Request(
                _WD_SPARQL, data=data,
                headers={"User-Agent": _UA,
                         "Content-Type": "application/x-www-form-urlencoded"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)["results"]["bindings"]
        except Exception as e:                     # noqa: BLE001 - retry any
            last = e
            time.sleep(3 + 3 * i)
    raise RuntimeError(f"SPARQL failed after {tries} tries: {last!r}")


def _wd_ids(rows: list[dict], key: str) -> list[str]:
    return [r[key]["value"].split("/")[-1] for r in rows]


def _fetch_structure(name: str, root: str, max_nodes: int = 250,
                     max_anc: int = 6, max_dsc: int = 3) -> dict[str, Any]:
    """Fetch one dynasty pedigree from Wikidata (round-wise BFS, capped).

    Priority for the node budget: root -> ancestors (shallow first) ->
    collateral lines (children of near ancestors: aunts/uncles/cousins) ->
    descendants -> spouses filling the remainder. Parent and spouse edges
    are then fetched induced on the kept set.
    """
    # 1) ancestors
    anc: dict[str, int] = {root: 0}
    frontier = [root]
    for d in range(1, max_anc + 1):
        nxt: list[str] = []
        for i in range(0, len(frontier), 150):
            chunk = " ".join(f"wd:{q}" for q in frontier[i:i + 150])
            rows = _sparql(f"SELECT ?c ?p WHERE {{ VALUES ?c {{ {chunk} }} "
                           f"?c (wdt:P22|wdt:P25) ?p . }}")
            for c, p in zip(_wd_ids(rows, "c"), _wd_ids(rows, "p")):
                if p not in anc and p != root:
                    anc[p] = d
                    nxt.append(p)
        frontier = nxt
        if not frontier:
            break

    # 2) collateral: children of ancestors at depth 1..4 (aunts/uncles)
    anc_near = [q for q, d in anc.items() if 1 <= d <= 4]
    collateral: set[str] = set()
    for i in range(0, len(anc_near), 150):
        chunk = " ".join(f"wd:{q}" for q in anc_near[i:i + 150])
        rows = _sparql(f"SELECT ?p ?c WHERE {{ VALUES ?p {{ {chunk} }} "
                       f"?c (wdt:P22|wdt:P25) ?p . }}")
        collateral.update(c for c in _wd_ids(rows, "c") if c not in anc)

    # 3) descendants of the root
    dsc: dict[str, int] = {}
    frontier = [root]
    for d in range(1, max_dsc + 1):
        nxt = []
        for i in range(0, len(frontier), 150):
            chunk = " ".join(f"wd:{q}" for q in frontier[i:i + 150])
            rows = _sparql(f"SELECT ?c ?p WHERE {{ VALUES ?c {{ {chunk} }} "
                           f"?c (^wdt:P22|^wdt:P25) ?p . }}")
            for c, p in zip(_wd_ids(rows, "c"), _wd_ids(rows, "p")):
                if p not in dsc and p != root:
                    dsc[p] = d
                    nxt.append(p)
        frontier = nxt
        if not frontier:
            break

    # 4) priority assembly with the node budget
    ordered = ([root] + sorted(anc, key=lambda q: anc[q])
               + sorted(collateral) + sorted(dsc, key=lambda q: dsc[q]))
    seen: set[str] = set()
    people: list[str] = []
    for q in ordered:
        if q not in seen and len(people) < max_nodes:
            seen.add(q)
            people.append(q)

    # 5) spouses fill the remaining budget
    for i in range(0, len(people), 150):
        if len(people) >= max_nodes:
            break
        chunk = " ".join(f"wd:{q}" for q in people[i:i + 150])
        rows = _sparql(f"SELECT ?p ?s WHERE {{ VALUES ?p {{ {chunk} }} "
                       f"?p wdt:P26 ?s . }}")
        for s in sorted(set(_wd_ids(rows, "s"))):
            if len(people) >= max_nodes:
                break
            if s not in seen:
                seen.add(s)
                people.append(s)

    # 6) induced parent + spouse edges on the kept set
    idx = {q: i for i, q in enumerate(people)}
    parent_edges: set[tuple[int, int]] = set()
    for i in range(0, len(people), 150):
        chunk = " ".join(f"wd:{q}" for q in people[i:i + 150])
        rows = _sparql(f"SELECT ?c ?p WHERE {{ VALUES ?c {{ {chunk} }} "
                       f"?c (wdt:P22|wdt:P25) ?p . }}")
        for c, p in zip(_wd_ids(rows, "c"), _wd_ids(rows, "p")):
            if c in idx and p in idx and idx[c] != idx[p]:
                parent_edges.add((idx[c], idx[p]))
    spouse_edges: set[tuple[int, int]] = set()
    for i in range(0, len(people), 150):
        chunk = " ".join(f"wd:{q}" for q in people[i:i + 150])
        rows = _sparql(f"SELECT ?p ?s WHERE {{ VALUES ?p {{ {chunk} }} "
                       f"?p wdt:P26 ?s . }}")
        for a, b in zip(_wd_ids(rows, "p"), _wd_ids(rows, "s")):
            if a in idx and b in idx and idx[a] != idx[b]:
                u, v = idx[a], idx[b]
                spouse_edges.add((min(u, v), max(u, v)))

    # 7) assemble the structure dict (same shape as the mock's)
    parents: dict[int, tuple[int, ...]] = {}
    for c, p in sorted(parent_edges):
        parents.setdefault(c, []).append(p)
    parents = {c: tuple(sorted(ps)) for c, ps in parents.items()}
    return {"name": name, "labels": people, "parents": parents,
            "spouse_pairs": spouse_edges, "n_nodes": len(people)}


def save_cache(structures: list[dict], path: str | Path) -> None:
    """Persist fetched structures to a single .npz (offline reuse)."""
    arrays: dict[str, np.ndarray] = {
        "names": np.array([s["name"] for s in structures])}
    for k, s in enumerate(structures):
        pe = np.array(sorted((c, p) for c, ps in s["parents"].items()
                             for p in ps), dtype=np.int64).reshape(-1, 2)
        se = np.array(sorted(s["spouse_pairs"]), dtype=np.int64).reshape(-1, 2)
        arrays[f"parents_{k}"] = pe
        arrays[f"spouse_{k}"] = se
        arrays[f"labels_{k}"] = np.array(s["labels"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def load_cache(path: str | Path) -> list[dict]:
    """Load structures saved by save_cache (same dict shape as fetch/mock)."""
    z = np.load(path, allow_pickle=False)
    names = [str(x) for x in z["names"]]
    structures = []
    for k, name in enumerate(names):
        labels = [str(x) for x in z[f"labels_{k}"]]
        parents: dict[int, tuple[int, ...]] = {}
        for c, p in z[f"parents_{k}"].tolist():
            parents.setdefault(c, []).append(p)
        parents = {c: tuple(sorted(ps)) for c, ps in parents.items()}
        spouse = {tuple(e) for e in z[f"spouse_{k}"].tolist()}
        structures.append({"name": name, "labels": labels,
                           "parents": parents, "spouse_pairs": spouse,
                           "n_nodes": len(labels)})
    return structures


# ----------------------------------------------------------------- container

@dataclass
class RoyalPedigreeDataset:
    """Container for the generated 6-dynasty dataset."""

    adjacency: list[torch.Tensor]            # per dynasty (N, N) full graph
    adjacency_train: list[torch.Tensor]      # per dynasty walkable digraph
    shortcut_edges: list[torch.Tensor]       # per dynasty (M, 2) held out
    queries: list[list[PedigreeQuery]]       # per dynasty guided-prefix qs
    train_trajectories: list[list[torch.Tensor]]
    val_trajectories: list[list[torch.Tensor]]
    observations: list[torch.Tensor]         # per dynasty (N, obs_dim)
    permutations: list[torch.Tensor]         # per dynasty pool index
    n_nodes: list[int]
    dynasty_names: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


class RoyalPedigrees:
    """Generates 6 dynastic pedigree graphs with held-out transitive qs."""

    def __init__(
        self,
        n_dynasties: int = 6,
        use_mock_graph: bool = False,
        obs_dim: int = 64,
        seed: int = 42,
        traj_length: int = 30,
        n_train_trajectories: int = 24,
        n_val_trajectories: int = 8,
        p_jump: float = 0.15,
        max_nodes: int = 250,
        cache_path: str = "data/royal_pedigrees_cache.npz",
    ) -> None:
        if n_dynasties > len(DYNASTY_ROOTS):
            raise ValueError(f"at most {len(DYNASTY_ROOTS)} dynasties")
        self.n_dynasties = n_dynasties
        self.use_mock_graph = use_mock_graph
        self.obs_dim = obs_dim
        self.seed = seed
        self.traj_length = traj_length
        self.n_train_trajectories = n_train_trajectories
        self.n_val_trajectories = n_val_trajectories
        self.p_jump = p_jump
        self.max_nodes = max_nodes
        self.cache_path = cache_path

    # ------------------------------------------------------------- structures
    def _structures(self) -> list[dict]:
        """Mock pedigrees, or Wikidata fetch with npz cache reuse."""
        roots = DYNASTY_ROOTS[:self.n_dynasties]
        if self.use_mock_graph:
            out = []
            for i, (name, _) in enumerate(roots):
                rng = np.random.RandomState(self.seed + 1000 * i)
                out.append(_mock_structure(name, rng))
            return out
        cache = Path(self.cache_path)
        if cache.exists():
            print(f"  [royal] loading cache {cache}")
            return load_cache(cache)[:self.n_dynasties]
        print(f"  [royal] fetching {len(roots)} dynasties from Wikidata "
              f"(first run only)...")
        t0 = time.time()
        structures = []
        for name, qid in roots:
            s = _fetch_structure(name, qid, max_nodes=self.max_nodes)
            print(f"    {name}: {s['n_nodes']} individuals "
                  f"({time.time() - t0:.0f}s)")
            structures.append(s)
        save_cache(structures, cache)
        print(f"  [royal] cached -> {cache}")
        return structures

    # -------------------------------------------------------------- trajectories
    def _walk(self, adj: torch.Tensor, length: int,
              rng: np.random.RandomState) -> torch.Tensor:
        """Random walk on the directed walk graph + jump_reset teleport."""
        n = adj.shape[0]
        neighbors = [torch.where(adj[s] > 0)[0] for s in range(n)]
        state = int(rng.randint(n))
        walk = [state]
        for _ in range(length - 1):
            if rng.rand() < self.p_jump or len(neighbors[state]) == 0:
                state = int(rng.randint(n))        # jump_reset (never an edge)
            else:
                nb = neighbors[state]
                state = int(nb[rng.randint(len(nb))])
            walk.append(state)
        return torch.tensor(walk, dtype=torch.long)

    # ---------------------------------------------------------------- generate
    def generate(self) -> RoyalPedigreeDataset:
        t0 = time.time()
        structures = self._structures()
        n_dyn = len(structures)

        # shared i.i.d. observation pool (sized for the largest dynasty)
        max_n = max(s["n_nodes"] for s in structures)
        gen = torch.Generator()
        gen.manual_seed(self.seed)
        pool = torch.randn(max_n, self.obs_dim, dtype=torch.float32,
                           generator=gen)

        adjacency, adjacency_train, shortcut_edges = [], [], []
        queries, obs_list, perms, n_nodes, names = [], [], [], [], []
        rel_counts = {r: 0 for r in QUERY_RELATIONS}
        drop_stats = {"dropped_shortcut_targets": 0, "dropped_empty": 0,
                      "prefix_collisions": 0}

        for s in structures:
            n = s["n_nodes"]
            parents = s["parents"]
            spouse_pairs = s["spouse_pairs"]
            names.append(s["name"])
            n_nodes.append(n)

            adj_train = build_walk_adjacency(n, parents, spouse_pairs)
            adj_full = adj_train.clone()
            shortcuts = build_shortcut_edges(n, parents, spouse_pairs,
                                             adj_train)
            for u, v in shortcuts.tolist():
                assert adj_train[u, v] == 0.0, (
                    f"shortcut ({u},{v}) leaked into the walk graph!")
                adj_full[u, v] = 1.0

            fam_queries, stats = build_queries(n, parents, adj_train)
            for k in drop_stats:
                drop_stats[k] += stats[k]

            # prefix well-posedness (Stage-9 invariants)
            seen_prefix: dict[tuple[int, ...], tuple[str, tuple[int, ...]]] = {}
            for q in fam_queries:
                for a, b in zip(q.prefix, q.prefix[1:]):
                    assert adj_train[a, b] > 0.0, (
                        f"prefix hop ({a},{b}) not walkable")
                for t in q.targets:
                    assert adj_train[q.prefix[-1], t] > 0.0, (
                        "final hop must be a walkable edge")
                    assert adj_train[q.prefix[0], t] == 0.0, (
                        f"shortcut ({q.prefix[0]},{t}) walkable!")
                key = tuple(q.prefix)
                val = (q.rel, tuple(q.targets))
                if key in seen_prefix:
                    assert seen_prefix[key] == val, (
                        f"prefix {key} maps to two different target sets")
                seen_prefix[key] = val
                rel_counts[q.rel] += 1
            queries.append(fam_queries)

            # observations: shared pool, reshuffled per dynasty
            perm = torch.from_numpy(
                np.random.RandomState(self.seed + 7 + len(names))
                .permutation(max_n)).long()
            perms.append(perm)
            obs_list.append(pool[perm[:n]].clone())

            adjacency.append(adj_full)
            adjacency_train.append(adj_train)
            shortcut_edges.append(shortcuts)

        # trajectories in a SECOND pass: structure/queries/obs are then
        # independent of the trajectory budget (demo == full run data)
        rng = np.random.RandomState(self.seed + 99)
        train_trajs = [[self._walk(adjacency_train[k], self.traj_length, rng)
                        for _ in range(self.n_train_trajectories)]
                       for k in range(n_dyn)]
        val_trajs = [[self._walk(adjacency_train[k], self.traj_length, rng)
                      for _ in range(self.n_val_trajectories)]
                     for k in range(n_dyn)]

        total_q = sum(len(q) for q in queries)
        mean_prefix = float(np.mean(
            [len(q.prefix) for qs in queries for q in qs])) if total_q else 0.0
        metadata = {
            "source": "mock" if self.use_mock_graph else "wikidata",
            "n_dynasties": n_dyn,
            "dynasty_names": names,
            "n_nodes": n_nodes,
            "obs_dim": self.obs_dim,
            "queries_total": total_q,
            "query_counts": rel_counts,
            "mean_prefix_len": round(mean_prefix, 2),
            "mean_base_degree": round(float(np.mean(
                [float(a.sum().item()) / max(nn, 1)
                 for a, nn in zip(adjacency_train, n_nodes)])), 2),
            "n_shortcut_edges": [int(e.shape[0]) for e in shortcut_edges],
            **drop_stats,
            "p_jump": self.p_jump,
            "seed": self.seed,
            "build_seconds": round(time.time() - t0, 1),
        }
        return RoyalPedigreeDataset(
            adjacency=adjacency,
            adjacency_train=adjacency_train,
            shortcut_edges=shortcut_edges,
            queries=queries,
            train_trajectories=train_trajs,
            val_trajectories=val_trajs,
            observations=obs_list,
            permutations=perms,
            n_nodes=n_nodes,
            dynasty_names=names,
            metadata=metadata,
        )


if __name__ == "__main__":
    import time as _time
    from collections import Counter

    print("=" * 64)
    print("Royal Pedigrees — Standalone Demo (Stage 12a, MOCK graph)")
    print("=" * 64)

    t0 = _time.time()
    ds = RoyalPedigrees(
        n_dynasties=6, use_mock_graph=True, obs_dim=64, seed=42,
        traj_length=30, n_train_trajectories=24, n_val_trajectories=8,
    ).generate()
    elapsed = _time.time() - t0

    print("\nMetadata:")
    for k, v in ds.metadata.items():
        print(f"  {k}: {v}")

    # ---- structural invariants ------------------------------------------
    assert ds.metadata["source"] == "mock"
    assert len(ds.n_nodes) == 6, "want 6 dynasties (E0..E5)"
    for k, n in enumerate(ds.n_nodes):
        assert 120 <= n <= 250, f"dynasty {k} has {n} nodes, want 120-250"
        assert ds.observations[k].shape == (n, 64)
        assert ds.adjacency_train[k].shape == (n, n)
        # observations distinct within a dynasty (shared pool, reshuffled)
        obs = ds.observations[k]
        assert len({tuple(v) for v in obs.tolist()}) == len(obs)
        # queries: Stage-9 well-posedness re-checked end to end
        for q in ds.queries[k]:
            adj = ds.adjacency_train[k]
            for a, b in zip(q.prefix, q.prefix[1:]):
                assert adj[a, b] > 0.0, "prefix hop not walkable"
            for t in q.targets:
                assert adj[q.prefix[-1], t] > 0.0, "final hop not walkable"
                assert adj[q.prefix[0], t] == 0.0, "shortcut walkable!"
            assert q.prefix[0] not in q.targets
            assert len(set(q.targets)) == len(q.targets)
        # collision-free: identical prefix => identical target set
        seen: dict = {}
        for q in ds.queries[k]:
            key = tuple(q.prefix)
            val = (q.rel, tuple(q.targets))
            assert key not in seen or seen[key] == val, "prefix collision!"
            seen[key] = val

    assert ds.metadata["query_counts"]["great_grandparent"] > 0
    assert ds.metadata["query_counts"]["uncle_aunt"] > 0
    assert ds.metadata["query_counts"]["cousin"] > 0
    assert ds.metadata["prefix_collisions"] == 0, "collisions leaked through"
    assert ds.metadata["dropped_empty"] == 0, "empty target sets in mock"

    # jump_reset actually fires: a long walk must contain a non-edge step
    w = RoyalPedigrees(use_mock_graph=True, seed=42)._walk(
        ds.adjacency_train[0], 300, np.random.RandomState(0))
    non_edge = sum(1 for a, b in zip(w[:-1].tolist(), w[1:].tolist())
                   if ds.adjacency_train[0][a, b] == 0.0)
    assert non_edge > 0, "no jump_reset observed in 300 steps"

    print(f"\nDynasty sizes: {ds.n_nodes}")
    print("Sample queries (prefix -> targets), dynasty 0:")
    for q in ds.queries[0][:6]:
        print(f"  {q.rel:18s} {q.prefix} -> {q.targets}")
    print(f"\nFirst trajectory, dynasty 0 (first 15 states): "
          f"{ds.train_trajectories[0][0][:15].tolist()}")

    assert elapsed < 10.0, f"demo took {elapsed:.1f}s, budget 10s"
    print(f"\n✓ 6 dynasties (120-250 nodes), every prefix hop walkable, "
          f"every shortcut held out, prefixes collision-free, "
          f"jump_reset active.")
    print(f"Demo complete in {elapsed:.1f}s (budget 10s).")
