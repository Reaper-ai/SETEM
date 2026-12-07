# src/data/tiny_grid_world.py
"""Tiny Grid World Data Generator for SW-ETEM.

Generates synthetic multi-environment grid-world datasets with:
- Shared graph topology (same adjacency across environments)
- Reshuffled sensory observations per environment
- Held-out edges for zero-shot generalization testing

Math
----
Grid graph: $V = \{0, 1, \\ldots, N-1\\}$, $N = \\text{grid\\_size}^2$
Edges: $E = \\{(u,v) : |r_u - r_v| + |c_u - c_v| = 1\\}$ (4-neighbor)
Observations: $\\phi_k: V \\rightarrow \\mathbb{R}^{d_{\\text{obs}}}$, reshuffled via $\\pi_k$
Held-out: $E_{\\text{heldout}} \\subset E$ with fraction $\\rho$
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


@dataclass
class GridDataset:
    """Container for the generated grid-world dataset."""

    adjacency: torch.Tensor                    # (N, N) binary full adjacency
    adjacency_train: torch.Tensor              # (N, N) adjacency minus held-out edges
    heldout_edges: torch.Tensor                # (M, 2) held-out edge pairs
    train_trajectories: list[torch.Tensor]     # list of (T,) state index tensors
    val_trajectories: list[torch.Tensor]       # list of (T,) state index tensors
    observations: torch.Tensor                 # (K, N, obs_dim) per-env observations
    env_permutations: list[torch.Tensor]       # list of (N,) permutation tensors
    metadata: dict[str, Any] = field(default_factory=dict)


class TinyGridWorld:
    """Generates multi-environment grid-world datasets with held-out edges."""

    def __init__(
        self,
        grid_size: int = 5,
        n_envs: int = 3,
        obs_dim: int = 16,
        heldout_frac: float = 0.2,
        seed: int = 42,
        traj_length: int = 20,
        n_train_trajectories: int = 100,
        n_val_trajectories: int = 20,
    ) -> None:
        self.grid_size = grid_size
        self.n_states = grid_size * grid_size
        self.n_envs = n_envs
        self.obs_dim = obs_dim
        self.heldout_frac = heldout_frac
        self.seed = seed
        self.traj_length = traj_length
        self.n_train_trajectories = n_train_trajectories
        self.n_val_trajectories = n_val_trajectories

        self.rng = np.random.RandomState(seed)

    def _build_adjacency(self) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """Build 4-neighbor grid adjacency matrix.

        Returns:
            adjacency: (N, N) binary tensor.
            edges: List of (u, v) edge pairs.
        """
        N = self.n_states
        g = self.grid_size
        adj = torch.zeros(N, N, dtype=torch.float32)
        edges: list[tuple[int, int]] = []

        for r in range(g):
            for c in range(g):
                u = r * g + c
                # Right neighbor
                if c + 1 < g:
                    v = r * g + (c + 1)
                    adj[u, v] = 1.0
                    adj[v, u] = 1.0
                    edges.append((u, v))
                # Down neighbor
                if r + 1 < g:
                    v = (r + 1) * g + c
                    adj[u, v] = 1.0
                    adj[v, u] = 1.0
                    edges.append((u, v))

        return adj, edges

    def _holdout_edges(
        self, edges: list[tuple[int, int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Randomly hold out a fraction of edges.

        Returns:
            heldout: (M, 2) tensor of held-out edge pairs.
            edge_mask: (E,) boolean tensor, True = kept in training.
        """
        n_edges = len(edges)
        n_holdout = int(round(n_edges * self.heldout_frac))
        perm = self.rng.permutation(n_edges)
        holdout_idx = perm[:n_holdout]
        keep_idx = perm[n_holdout:]

        heldout = torch.tensor(
            [edges[i] for i in holdout_idx], dtype=torch.long
        )
        edge_mask = torch.zeros(n_edges, dtype=torch.bool)
        edge_mask[keep_idx] = True

        return heldout, edge_mask

    def _generate_trajectories(
        self, adj_train: torch.Tensor, n_trajs: int
    ) -> list[torch.Tensor]:
        """Generate random-walk trajectories on the training adjacency.

        Args:
            adj_train: (N, N) training adjacency (held-out edges removed).
            n_trajs: Number of trajectories to generate.

        Returns:
            List of (T,) long tensors of state indices.
        """
        N = self.n_states
        trajectories = []

        for _ in range(n_trajs):
            # Random start state
            state = self.rng.randint(0, N)
            traj = [state]

            for _ in range(self.traj_length - 1):
                neighbors = torch.where(adj_train[state] > 0)[0]
                if len(neighbors) == 0:
                    # Dead end — jump to random state
                    state = self.rng.randint(0, N)
                else:
                    idx = self.rng.randint(0, len(neighbors))
                    state = neighbors[idx].item()
                traj.append(state)

            trajectories.append(torch.tensor(traj, dtype=torch.long))

        return trajectories

    def _generate_observations(self) -> tuple[
        torch.Tensor, list[torch.Tensor]
    ]:
        """Generate base observations and per-env shuffled versions.

        Returns:
            observations: (K, N, obs_dim) tensor.
            permutations: List of (N,) permutation tensors.
        """
        # Base observations: random but fixed per state.
        # Seeded locally so the whole dataset is reproducible from `seed`.
        gen = torch.Generator()
        gen.manual_seed(self.seed)
        base_obs = torch.randn(
            self.n_states, self.obs_dim, dtype=torch.float32, generator=gen
        )

        observations = torch.zeros(
            self.n_envs, self.n_states, self.obs_dim, dtype=torch.float32
        )
        permutations = []

        for k in range(self.n_envs):
            perm = torch.from_numpy(
                self.rng.permutation(self.n_states)
            ).long()
            permutations.append(perm)
            # Shuffle: observation of state s in env k = base_obs[perm[s]]
            observations[k] = base_obs[perm]

        return observations, permutations

    def generate(self) -> GridDataset:
        """Generate the full dataset.

        Returns:
            GridDataset with all tensors and metadata.
        """
        # Build full adjacency
        full_adj, edges = self._build_adjacency()

        # Hold out edges
        heldout, edge_mask = self._holdout_edges(edges)

        # Build training adjacency (remove held-out edges)
        adj_train = full_adj.clone()
        for u, v in heldout:
            adj_train[u, v] = 0.0
            adj_train[v, u] = 0.0

        # Generate trajectories
        train_trajs = self._generate_trajectories(
            adj_train, self.n_train_trajectories
        )
        val_trajs = self._generate_trajectories(
            adj_train, self.n_val_trajectories
        )

        # Generate observations
        observations, permutations = self._generate_observations()

        metadata = {
            "grid_size": self.grid_size,
            "n_states": self.n_states,
            "n_envs": self.n_envs,
            "obs_dim": self.obs_dim,
            "heldout_frac": self.heldout_frac,
            "n_total_edges": len(edges),
            "n_heldout_edges": len(heldout),
            "n_train_edges": int(edge_mask.sum().item()),
            "seed": self.seed,
        }

        return GridDataset(
            adjacency=full_adj,
            adjacency_train=adj_train,
            heldout_edges=heldout,
            train_trajectories=train_trajs,
            val_trajectories=val_trajs,
            observations=observations,
            env_permutations=permutations,
            metadata=metadata,
        )


if __name__ == "__main__":
    # Standalone demo
    print("=" * 60)
    print("Tiny Grid World — Standalone Demo")
    print("=" * 60)

    generator = TinyGridWorld(
        grid_size=5,
        n_envs=3,
        obs_dim=16,
        heldout_frac=0.2,
        seed=42,
    )

    dataset = generator.generate()

    print(f"\nMetadata:")
    for k, v in dataset.metadata.items():
        print(f"  {k}: {v}")

    print(f"\nTensor shapes:")
    print(f"  adjacency:          {dataset.adjacency.shape}")
    print(f"  adjacency_train:    {dataset.adjacency_train.shape}")
    print(f"  heldout_edges:      {dataset.heldout_edges.shape}")
    print(f"  observations:       {dataset.observations.shape}")
    print(f"  train_trajectories: {len(dataset.train_trajectories)} x "
          f"{dataset.train_trajectories[0].shape}")
    print(f"  val_trajectories:   {len(dataset.val_trajectories)} x "
          f"{dataset.val_trajectories[0].shape}")

    print(f"\nFirst training trajectory (state indices):")
    print(f"  {dataset.train_trajectories[0].tolist()}")

    print(f"\nHeld-out edges (first 5):")
    print(f"  {dataset.heldout_edges[:5].tolist()}")

    # Verify held-out edges are removed from training adjacency
    for u, v in dataset.heldout_edges[:5]:
        assert dataset.adjacency_train[u, v] == 0.0, (
            f"Held-out edge ({u},{v}) still in training adjacency!"
        )
    print("\n✓ Held-out edges verified absent from training adjacency.")

    print("\nDemo complete.")
