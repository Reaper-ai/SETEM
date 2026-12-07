# src/topology/small_world.py
"""Watts-Strogatz Small-World Topology Generator for SW-ETEM.

Generates binary small-world adjacency masks S ∈ {0,1}^{n×n} that replace
dense O(n²) recurrent transition matrices W_a with sparse local clustering
and rapid global routing.

Math
----
Watts-Strogatz construction:
1. Start with ring lattice: n nodes, each connected to k nearest neighbors
2. Rewire each edge with probability β (β=0: regular lattice, β=1: random)

Small-worldness:
$$\\sigma_{SW} = \\frac{C / C_{rand}}{L / L_{rand}} > 1$$

where:
- C = clustering coefficient of the network
- L = average shortest path length
- C_rand, L_rand = same metrics for Erdős-Rényi random graph with same ⟨k⟩

Erdős-Rényi control:
- G(n, p) where p = ⟨k⟩ / (n-1) ensures same average degree
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


@dataclass
class SmallWorldResult:
    """Container for small-world topology generation results."""

    mask: torch.Tensor                    # (n, n) binary adjacency mask
    sigma_sw: float                       # small-worldness metric σ_SW
    omega: float                          # small-worldness metric ω
    clustering_coeff: float               # C of generated network
    clustering_rand: float                # C of random control
    path_length: float                    # L of generated network
    path_length_rand: float               # L of random control
    avg_degree: float                     # average degree ⟨k⟩
    metadata: dict[str, Any] = field(default_factory=dict)


def watts_strogatz_mask(
    n: int,
    k: int,
    beta: float,
    seed: int = 42,
) -> torch.Tensor:
    """Generate a Watts-Strogatz small-world adjacency mask.

    Args:
        n: Number of nodes.
        k: Each node connected to k nearest neighbors (must be even).
        beta: Rewiring probability ∈ [0, 1].
        seed: Random seed.

    Returns:
        (n, n) binary symmetric adjacency tensor.
    """
    if k % 2 != 0:
        raise ValueError(f"k must be even, got {k}")
    if k >= n:
        raise ValueError(f"k ({k}) must be < n ({n})")

    rng = np.random.RandomState(seed)
    adj = np.zeros((n, n), dtype=np.float32)

    # Step 1: Ring lattice — connect each node to k/2 neighbors on each side
    for i in range(n):
        for j in range(1, k // 2 + 1):
            neighbor = (i + j) % n
            adj[i, neighbor] = 1.0
            adj[neighbor, i] = 1.0

    # Step 2: Rewire each edge with probability beta
    for i in range(n):
        for j in range(1, k // 2 + 1):
            if rng.random() < beta:
                # Rewire edge (i, i+j) to a random node
                old_neighbor = (i + j) % n
                # Remove old edge
                adj[i, old_neighbor] = 0.0
                adj[old_neighbor, i] = 0.0

                # Pick new neighbor (not self, not already connected)
                candidates = [
                    x for x in range(n)
                    if x != i and adj[i, x] == 0.0
                ]
                if candidates:
                    new_idx = rng.randint(0, len(candidates))
                    new_neighbor = candidates[new_idx]
                    adj[i, new_neighbor] = 1.0
                    adj[new_neighbor, i] = 1.0

    return torch.from_numpy(adj)


def erdos_renyi_mask(
    n: int,
    avg_degree: float,
    seed: int = 42,
) -> torch.Tensor:
    """Generate an Erdős-Rényi random adjacency mask with target average degree.

    Args:
        n: Number of nodes.
        avg_degree: Target average degree ⟨k⟩.
        seed: Random seed.

    Returns:
        (n, n) binary symmetric adjacency tensor.
    """
    rng = np.random.RandomState(seed)
    p = avg_degree / (n - 1)
    adj = np.zeros((n, n), dtype=np.float32)

    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                adj[i, j] = 1.0
                adj[j, i] = 1.0

    return torch.from_numpy(adj)


def clustering_coefficient(adj: torch.Tensor) -> float:
    """Compute average clustering coefficient of a binary adjacency matrix.

    C_i = 2 * T_i / (k_i * (k_i - 1))
    where T_i = number of triangles through node i, k_i = degree of node i.

    Args:
        adj: (n, n) binary adjacency tensor.

    Returns:
        Average clustering coefficient ∈ [0, 1].
    """
    n = adj.shape[0]
    A = adj.numpy()
    coeffs = []

    for i in range(n):
        neighbors = np.where(A[i] > 0)[0]
        k_i = len(neighbors)
        if k_i < 2:
            continue

        # Count triangles: edges among neighbors
        triangle_count = 0
        for a in range(k_i):
            for b in range(a + 1, k_i):
                if A[neighbors[a], neighbors[b]] > 0:
                    triangle_count += 1

        C_i = 2.0 * triangle_count / (k_i * (k_i - 1))
        coeffs.append(C_i)

    return float(np.mean(coeffs)) if coeffs else 0.0


def average_path_length(adj: torch.Tensor) -> float:
    """Compute average shortest path length using BFS.

    Args:
        adj: (n, n) binary adjacency tensor.

    Returns:
        Average path length (inf if graph is disconnected).
    """
    n = adj.shape[0]
    A = adj.numpy()
    total_dist = 0
    reachable_pairs = 0

    for source in range(n):
        # BFS
        dist = np.full(n, -1, dtype=np.int32)
        dist[source] = 0
        queue = [source]

        while queue:
            node = queue.pop(0)
            for neighbor in np.where(A[node] > 0)[0]:
                if dist[neighbor] == -1:
                    dist[neighbor] = dist[node] + 1
                    queue.append(neighbor)

        # Sum distances to reachable nodes
        for target in range(n):
            if target != source and dist[target] >= 0:
                total_dist += dist[target]
                reachable_pairs += 1

    if reachable_pairs == 0:
        return float("inf")
    return total_dist / reachable_pairs


def compute_sigma_sw(
    adj: torch.Tensor,
    n_random: int = 10,
    seed: int = 42,
) -> tuple[float, float, float, float, float, float]:
    """Compute small-worldness metrics for a given adjacency matrix.

    sigma_SW = (C / C_rand) / (L / L_rand)
    omega = L_rand/L - C/C_rand

    omega ∈ [-1, 1]:
    - ω ≈ 1: regular lattice (high C, high L)
    - ω ≈ 0: small-world (high C, low L)
    - ω ≈ -1: random graph (low C, low L)

    Args:
        adj: (n, n) binary adjacency tensor.
        n_random: Number of random graphs to average over for control.
        seed: Random seed for random controls.

    Returns:
        Tuple of (sigma_sw, omega, C, C_rand, L, L_rand).
    """
    n = adj.shape[0]
    avg_degree = adj.sum(dim=1).mean().item()

    # Metrics of given network
    C = clustering_coefficient(adj)
    L = average_path_length(adj)

    # Metrics of random controls (average over n_random)
    C_rand_list = []
    L_rand_list = []

    for i in range(n_random):
        rand_adj = erdos_renyi_mask(n, avg_degree, seed=seed + i)
        C_rand_list.append(clustering_coefficient(rand_adj))
        L_rand_list.append(average_path_length(rand_adj))

    C_rand = float(np.mean(C_rand_list))
    L_rand = float(np.mean(L_rand_list))

    # sigma_SW
    if C_rand == 0 or L_rand == 0 or L_rand == float("inf"):
        sigma = 0.0
    else:
        sigma = (C / C_rand) / (L / L_rand)

    # omega = L_rand/L - C/C_rand
    if L == 0 or L == float("inf") or C_rand == 0:
        omega = 0.0
    else:
        omega = (L_rand / L) - (C / C_rand)

    return sigma, omega, C, C_rand, L, L_rand


class SmallWorldTopology:
    """Main interface for generating and evaluating small-world topologies."""

    def __init__(
        self,
        n: int = 25,
        k: int = 4,
        beta: float = 0.1,
        seed: int = 42,
        n_random_controls: int = 10,
    ) -> None:
        """
        Args:
            n: Number of nodes (should match n_states from grid world).
            k: Ring lattice degree (even, < n).
            beta: Rewiring probability ∈ [0, 1].
            seed: Random seed.
            n_random_controls: Number of Erdős-Rényi controls for sigma_SW.
        """
        self.n = n
        self.k = k
        self.beta = beta
        self.seed = seed
        self.n_random_controls = n_random_controls

    def generate(self) -> SmallWorldResult:
        """Generate small-world mask and compute metrics.

        Returns:
            SmallWorldResult with mask and all metrics.
        """
        # Generate Watts-Strogatz mask
        mask = watts_strogatz_mask(
            self.n, self.k, self.beta, seed=self.seed
        )

        # Compute sigma_SW and omega
        sigma, omega, C, C_rand, L, L_rand = compute_sigma_sw(
            mask, n_random=self.n_random_controls, seed=self.seed
        )

        avg_degree = mask.sum(dim=1).mean().item()

        metadata = {
            "n": self.n,
            "k": self.k,
            "beta": self.beta,
            "seed": self.seed,
            "n_random_controls": self.n_random_controls,
            "is_small_world": sigma > 1.0,
            "omega_regime": (
                "regular" if omega < -0.5 else
                "small-world" if abs(omega) < 0.5 else
                "random"
            ),
        }

        return SmallWorldResult(
            mask=mask,
            sigma_sw=sigma,
            omega=omega,
            clustering_coeff=C,
            clustering_rand=C_rand,
            path_length=L,
            path_length_rand=L_rand,
            avg_degree=avg_degree,
            metadata=metadata,
        )


if __name__ == "__main__":
    # Standalone demo
    print("=" * 60)
    print("Small-World Topology — Standalone Demo")
    print("=" * 60)

    # Test different beta values
    for beta in [0.0, 0.1, 0.5, 1.0]:
        print(f"\n--- beta = {beta} ---")
        topo = SmallWorldTopology(
            n=25, k=4, beta=beta, seed=42, n_random_controls=5
        )
        result = topo.generate()

        print(f"  σ_SW:           {result.sigma_sw:.3f}")
        print(f"  ω:              {result.omega:.3f}")
        print(f"  C:              {result.clustering_coeff:.3f}")
        print(f"  C_rand:         {result.clustering_rand:.3f}")
        print(f"  L:              {result.path_length:.3f}")
        print(f"  L_rand:         {result.path_length_rand:.3f}")
        print(f"  Avg degree:     {result.avg_degree:.2f}")
        print(f"  Small-world?:   {result.metadata['is_small_world']}")
        print(f"  ω regime:       {result.metadata['omega_regime']}")

    # Test with different k
    print("\n" + "=" * 60)
    print("Effect of k (ring lattice degree), beta=0.1")
    print("=" * 60)

    for k in [2, 4, 6, 8]:
        topo = SmallWorldTopology(
            n=25, k=k, beta=0.1, seed=42, n_random_controls=5
        )
        result = topo.generate()
        print(f"  k={k}: σ_SW={result.sigma_sw:.3f}, "
              f"C={result.clustering_coeff:.3f}, "
              f"L={result.path_length:.3f}, "
              f"⟨k⟩={result.avg_degree:.2f}")

    print("\nDemo complete.")
