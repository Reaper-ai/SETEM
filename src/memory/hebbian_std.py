# src/memory/hebbian_std.py
"""Standard TEM Fast Hebbian Memory (M_t) for SW-ETEM.

Implements the transient Hebbian associative memory matrix from the original
Tolman-Eichenbaum Machine (Whittington et al., 2020).

Math
----
The Hebbian memory matrix accumulates outer-product bindings:

$$M_t = \\gamma M_{t-1} + \\eta \\cdot \\mathbf{g}_t \\otimes \\mathbf{x}_t$$

where:
- $\\mathbf{g}_t \\in \\mathbb{R}^{n_g}$: abstract relational state (grid-like)
- $\\mathbf{x}_t \\in \\mathbb{R}^{n_x}$: sensory observation (place-like)
- $\\gamma \\in [0, 1)$: decay factor (forgetting)
- $\\eta$: learning rate

Retrieval (pattern completion):
$$\\hat{\\mathbf{x}}_t = \\text{norm}(M_t^\\top \\mathbf{g}_t)$$

Retrieval confidence (Stage 7.5 gating signal) — the normalized
query-key match strength:
$$c = \\|M_t^\\top \\hat{\\mathbf{g}}_t\\| / \\|M_t\\|_F \\in [0, 1]$$

which, for unit keys/values, is the binding-weighted RMS match between
the query and the keys stored in M (0 = empty memory or no key aligns).

This is a transient memory — it overwrites as new experiences arrive,
which is why the Engram Hopfield (Stage 3b) is needed for continual learning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F


@dataclass
class HebbianState:
    """Container for Hebbian memory state."""

    M: torch.Tensor                    # (n_g, n_x) memory matrix
    step: int = 0                      # current timestep
    metadata: dict[str, Any] = field(default_factory=dict)


class HebbianMemory:
    """Standard TEM fast Hebbian associative memory.

    Stores bindings g_t ⊗ x_t with exponential decay.
    """

    def __init__(
        self,
        n_g: int,
        n_x: int,
        gamma: float = 0.9,
        eta: float = 1.0,
        normalize: bool = True,
    ) -> None:
        """
        Args:
            n_g: Dimensionality of abstract state g_t (grid cells).
            n_x: Dimensionality of sensory observation x_t (place cells).
            gamma: Decay factor ∈ [0, 1). Higher = more retention.
            eta: Learning rate for Hebbian update.
            normalize: Whether to L2-normalize inputs before binding.
        """
        self.n_g = n_g
        self.n_x = n_x
        self.gamma = gamma
        self.eta = eta
        self.normalize = normalize

        # Initialize memory matrix to zeros
        self.M = torch.zeros(n_g, n_x, dtype=torch.float32)
        self.step = 0

    def to(self, device) -> "HebbianMemory":
        """Move the memory matrix to `device` (GPU runs; no-op on CPU)."""
        self.M = self.M.to(device)
        return self

    def _prep(self, v: torch.Tensor) -> torch.Tensor:
        """Optionally L2-normalize a vector."""
        if self.normalize:
            norm = torch.norm(v, dim=-1, keepdim=True).clamp(min=1e-8)
            return v / norm
        return v

    def bind(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Perform a single Hebbian binding update.

        M_t = gamma * M_{t-1} + eta * outer(g, x)

        Args:
            g: Abstract state, shape (n_g,) or (batch, n_g).
            x: Sensory observation, shape (n_x,) or (batch, n_x).

        Returns:
            Updated memory matrix M_t, shape (n_g, n_x).
        """
        g = self._prep(g)
        x = self._prep(x)

        if g.dim() == 1 and x.dim() == 1:
            # Single sample
            outer = torch.outer(g, x)
        elif g.dim() == 2 and x.dim() == 2:
            # Batch: sum outer products
            outer = g.T @ x / g.shape[0]
        else:
            raise ValueError(
                f"Shape mismatch: g={g.shape}, x={x.shape}"
            )

        self.M = self.gamma * self.M + self.eta * outer
        self.step += 1

        return self.M

    def retrieve(
        self, g: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retrieve sensory observation from abstract state.

        x_hat = norm(M^T @ g)

        Args:
            g: Abstract state, shape (n_g,) or (batch, n_g).

        Returns:
            (x_hat, confidence):
                x_hat: Retrieved observation, L2-normalized, shape
                    (n_x,) or (batch, n_x).
                confidence: normalized query-key match strength
                    ‖M^T ĝ‖ / ‖M‖_F ∈ [0, 1] (Cauchy–Schwarz, since ĝ
                    is unit-norm). Because M = Σ_i w_i g_i ⊗ x_i with
                    unit keys/values, this equals the binding-weighted
                    RMS match between the query and the stored keys —
                    0 for an empty memory or a query orthogonal to every
                    bound key, growing as the query aligns with the
                    bound keys. (Typical ceiling ≈ 1/√(Σw_i²)·max w_i;
                    the gate threshold τ is learnable, so the absolute
                    scale is absorbed per model.)
        """
        g = self._prep(g)

        if g.dim() == 1:
            x_raw = self.M.T @ g
        else:
            x_raw = g @ self.M

        # L2 normalize output
        x_hat = F.normalize(x_raw, p=2, dim=-1)

        # Confidence: readout energy relative to the memory's total energy
        mem_norm = torch.norm(self.M)
        if mem_norm < 1e-8:
            confidence = torch.zeros(
                (), dtype=x_hat.dtype, device=x_hat.device
            ) if g.dim() == 1 else torch.zeros(
                g.shape[0], dtype=x_hat.dtype, device=x_hat.device
            )
        else:
            confidence = (torch.norm(x_raw, dim=-1) / mem_norm).clamp(0.0, 1.0)

        return x_hat, confidence

    def retrieve_g(self, x: torch.Tensor) -> torch.Tensor:
        """Retrieve abstract state from sensory observation (inverse binding).

        g_hat = norm(M @ x)

        Args:
            x: Sensory observation, shape (n_x,) or (batch, n_x).

        Returns:
            Retrieved abstract state, shape (n_g,) or (batch, n_g).
        """
        x = self._prep(x)

        if x.dim() == 1:
            g_hat = self.M @ x
        else:
            g_hat = x @ self.M.T

        g_hat = F.normalize(g_hat, p=2, dim=-1)

        return g_hat

    def reset(self) -> None:
        """Clear the memory matrix."""
        self.M.zero_()
        self.step = 0

    def get_state(self) -> HebbianState:
        """Get current memory state snapshot."""
        return HebbianState(
            M=self.M.clone(),
            step=self.step,
            metadata={
                "n_g": self.n_g,
                "n_x": self.n_x,
                "gamma": self.gamma,
                "eta": self.eta,
                "memory_norm": torch.norm(self.M).item(),
            },
        )


if __name__ == "__main__":
    # Standalone demo
    print("=" * 60)
    print("Standard TEM Hebbian Memory — Standalone Demo")
    print("=" * 60)

    torch.manual_seed(42)

    n_g = 16  # grid-like dimensionality
    n_x = 16  # place-like dimensionality

    mem = HebbianMemory(n_g=n_g, n_x=n_x, gamma=0.9, eta=1.0)

    # === Test 1: Single binding and retrieval ===
    print("\n--- Test 1: Single binding + retrieval ---")

    g1 = torch.randn(n_g)
    x1 = torch.randn(n_x)

    mem.bind(g1, x1)
    x1_hat, conf1 = mem.retrieve(g1)

    sim = F.cosine_similarity(x1.unsqueeze(0), x1_hat.unsqueeze(0)).item()
    print(f"  Memory norm after 1 binding: {torch.norm(mem.M).item():.3f}")
    print(f"  cos(x1, x1_hat): {sim:.3f}")
    print(f"  confidence: {conf1.item():.3f}")
    print(f"  ✓ Retrieved" if sim > 0.5 else "  ✗ Poor retrieval")

    # === Test 2: Multiple bindings ===
    print("\n--- Test 2: Multiple bindings (overwrite test) ---")

    mem.reset()

    n_pairs = 5
    gs = [torch.randn(n_g) for _ in range(n_pairs)]
    xs = [torch.randn(n_x) for _ in range(n_pairs)]

    for i in range(n_pairs):
        mem.bind(gs[i], xs[i])

    print(f"  Bound {n_pairs} (g, x) pairs")
    print(f"  Memory norm: {torch.norm(mem.M).item():.3f}")

    # Check retrieval for each pair
    for i in range(n_pairs):
        x_hat, conf = mem.retrieve(gs[i])
        sim = F.cosine_similarity(xs[i].unsqueeze(0), x_hat.unsqueeze(0)).item()
        print(f"    Pair {i}: cos = {sim:.3f}, confidence = {conf.item():.3f}")

    # === Test 3: Decay effect ===
    print("\n--- Test 3: Decay effect (gamma) ---")

    for gamma in [0.0, 0.5, 0.9, 0.99]:
        mem = HebbianMemory(n_g=n_g, n_x=n_x, gamma=gamma, eta=1.0)

        # Bind 10 pairs
        for _ in range(10):
            mem.bind(torch.randn(n_g), torch.randn(n_x))

        # Check retention of first pair
        g0 = gs[0]
        x0 = xs[0]
        # Re-bind first pair to test
        mem.reset()
        mem.bind(g0, x0)
        for _ in range(9):
            mem.bind(torch.randn(n_g), torch.randn(n_x))

        x_hat, conf = mem.retrieve(g0)
        sim = F.cosine_similarity(x0.unsqueeze(0), x_hat.unsqueeze(0)).item()
        print(f"  γ={gamma:.2f}: retention cos = {sim:.3f}, "
              f"‖M‖ = {torch.norm(mem.M).item():.3f}, "
              f"confidence = {conf.item():.3f}")

    # === Test 4: Batch binding ===
    print("\n--- Test 4: Batch binding ---")

    mem = HebbianMemory(n_g=n_g, n_x=n_x, gamma=0.9)

    batch_g = torch.randn(8, n_g)
    batch_x = torch.randn(8, n_x)

    mem.bind(batch_g, batch_x)
    print(f"  Batch shape: g={batch_g.shape}, x={batch_x.shape}")
    print(f"  Memory shape: {mem.M.shape}")
    print(f"  Memory norm: {torch.norm(mem.M).item():.3f}")

    # === Test 5: Inverse binding ===
    print("\n--- Test 5: Inverse binding (x → g) ---")

    mem.reset()
    g_test = torch.randn(n_g)
    x_test = torch.randn(n_x)
    mem.bind(g_test, x_test)

    g_hat = mem.retrieve_g(x_test)
    sim_g = F.cosine_similarity(g_test.unsqueeze(0), g_hat.unsqueeze(0)).item()
    print(f"  cos(g, g_hat): {sim_g:.3f}")

    # === Test 6: Confidence (query-key match strength) ===
    print("\n--- Test 6: Retrieval confidence (match vs mismatch) ---")

    mem_c = HebbianMemory(n_g=n_g, n_x=n_x, gamma=0.9)
    for i in range(5):
        mem_c.bind(gs[i], xs[i])

    _, c_match = mem_c.retrieve(gs[0])
    _, c_noise = mem_c.retrieve(torch.randn(n_g))
    print(f"  Match query:  confidence = {c_match.item():.3f}")
    print(f"  Random query: confidence = {c_noise.item():.3f}")
    print("  ✓ discriminates" if c_match > c_noise
          else "  ✗ does not discriminate")

    mem_empty = HebbianMemory(n_g=n_g, n_x=n_x)
    _, c_empty = mem_empty.retrieve(gs[0])
    print(f"  Empty memory: confidence = {c_empty.item():.3f} "
          f"{'✓' if c_empty.item() == 0.0 else '✗'}")

    print("\nDemo complete.")
