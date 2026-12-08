# src/models/tem_core.py
"""Minimal Vanilla Tolman-Eichenbaum Machine (TEM) for SW-ETEM.

Implements the core TEM architecture with pluggable topology and memory:
- Abstract relational state g_t (grid-like cells)
- Sensory observation x_t (place-like cells)
- Conjunctive outer-product binding
- Pluggable memory: standard Hebbian (Stage 3a) or Engram Hopfield (Stage 3b)
- Pluggable topology: dense or small-world (Stage 2)

Math
----
State update:
$$\\mathbf{g}_t = \\text{norm}(W_{rec} \\mathbf{g}_{t-1} + W_{in} \\mathbf{x}_t)$$

where $W_{rec} = W_a \\odot S$ (small-world masked recurrent weights).

Memory binding (two modes, see `bind_mode`):
- "current" (legacy):  $M_t = \\gamma M_{t-1} + \\eta \\cdot \\mathbf{g}_t \\otimes \\mathbf{x}_t$
- "successor":          $M_t = \\gamma M_{t-1} + \\eta \\cdot \\mathbf{g}_{t-1} \\otimes \\mathbf{x}_t$
  (state-before-transition → observation-after-transition, i.e. a learned
  successor map. Retrieval with $\\mathbf{g}_t$ then estimates
  $\\mathbb{E}[\\mathbf{x}_{t+1} \\mid \\mathbf{g}_t]$ — the Bayes-optimal
  next-observation predictor. Legacy "current" binding instead retrieves
  $\\mathbf{x}_t$, which has cosine ≈ 0 with the target $\\mathbf{x}_{t+1}$
  and can only hurt next-step prediction.)

Prediction:
$$\\hat{\\mathbf{x}}_{t+1} = W_{out}\\mathbf{g}_t + \\lambda \\cdot
\\text{retrieve}(\\mathbf{g}_t)$$
optionally L2-normalized (`normalize_pred`, legacy behaviour).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Literal

# Ensure project root is in path for standalone execution
if "." not in sys.path:
    sys.path.insert(0, ".")

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.memory.hebbian_std import HebbianMemory
from src.memory.engram_hopfield import EngramHopfield


@dataclass
class TEMOutput:
    """Container for TEM forward pass outputs."""

    g_t: torch.Tensor                    # (batch, n_g) abstract state
    x_pred: torch.Tensor                 # (batch, n_x) predicted observation
    memory_state: Any = None             # Memory module state
    metadata: dict[str, Any] = field(default_factory=dict)


class TEMCore(nn.Module):
    """Minimal TEM with pluggable memory and topology."""

    def __init__(
        self,
        n_g: int = 32,
        n_x: int = 16,
        memory_type: Literal["hebbian", "engram"] = "hebbian",
        topology_mask: torch.Tensor | None = None,
        gamma: float = 0.9,
        eta: float = 1.0,
        engram_slots: int = 32,
        engram_k_wta: int = 4,
        engram_beta: float = 10.0,
        bind_mode: Literal["current", "successor"] = "current",
        memory_hint_weight: float = 0.5,
        normalize_pred: bool = True,
        seed: int = 42,
    ) -> None:
        """
        Args:
            n_g: Dimensionality of abstract state (grid cells).
            n_x: Dimensionality of sensory observation (place cells).
            memory_type: "hebbian" (Stage 3a) or "engram" (Stage 3b).
            topology_mask: Optional (n_g, n_g) binary mask for sparse recurrent.
            gamma: Hebbian decay factor.
            eta: Hebbian learning rate.
            engram_slots: Number of engram slots (if memory_type="engram").
            engram_k_wta: k-WTA winners for engram allocation.
            engram_beta: Inverse temperature for engram retrieval.
            bind_mode: "current" binds (g_t, x_t) [legacy]; "successor"
                binds (g_{t-1}, x_t) so retrieval predicts x_{t+1}.
            memory_hint_weight: λ, weight of memory retrieval in prediction.
            normalize_pred: L2-normalize the final prediction (legacy).
            seed: Random seed.
        """
        super().__init__()

        self.n_g = n_g
        self.n_x = n_x
        self.memory_type = memory_type
        self.bind_mode = bind_mode
        self.memory_hint_weight = memory_hint_weight
        self.normalize_pred = normalize_pred

        # Recurrent weights W_a
        self.W_a = nn.Parameter(torch.randn(n_g, n_g) * 0.1)

        # Input weights W_in: x -> g
        self.W_in = nn.Parameter(torch.randn(n_g, n_x) * 0.1)

        # Output weights W_out: g -> x
        self.W_out = nn.Parameter(torch.randn(n_x, n_g) * 0.1)

        # Topology mask (fixed, not learned)
        if topology_mask is not None:
            self.register_buffer("S", topology_mask)
        else:
            self.S = torch.ones(n_g, n_g, dtype=torch.float32)

        # Initialize memory module
        if memory_type == "hebbian":
            self.memory = HebbianMemory(
                n_g=n_g, n_x=n_x, gamma=gamma, eta=eta
            )
        elif memory_type == "engram":
            if bind_mode == "successor":
                # Hetero-associative slot: [key(g); value(x)]
                self.engram_n_p = n_g + n_x
            else:
                # Legacy: slots store observations only
                self.engram_n_p = n_x
            self.memory = EngramHopfield(
                n_slots=engram_slots,
                n_p=self.engram_n_p,
                k_wta=engram_k_wta,
                beta=engram_beta,
                seed=seed,
            )
        else:
            raise ValueError(f"Unknown memory type: {memory_type}")

        # State
        self.g_t = torch.zeros(n_g, dtype=torch.float32)
        self._prev_g: torch.Tensor | None = None

    def reset_state(self) -> None:
        """Reset the recurrent state g_t (and the pending successor key)."""
        self.g_t = torch.zeros(self.n_g, dtype=torch.float32)
        self._prev_g = None

    def reset_memory(self) -> None:
        """Clear memory and state (call between independent runs)."""
        self.memory.reset()
        self.reset_state()

    def update_state(self, x_t: torch.Tensor) -> torch.Tensor:
        """Update abstract state from observation.

        g_t = norm(W_a ⊙ S @ g_{t-1} + W_in @ x_t)

        Args:
            x_t: Observation, shape (n_x,) or (batch, n_x).

        Returns:
            Updated abstract state g_t.
        """
        if x_t.dim() == 1:
            # Single sample
            recurrent = (self.W_a * self.S) @ self.g_t
            input_drive = self.W_in @ x_t
            g_new = F.normalize(recurrent + input_drive, p=2, dim=-1)
            self.g_t = g_new
        else:
            # Batch
            batch_size = x_t.shape[0]
            g_prev = self.g_t.unsqueeze(0).expand(batch_size, -1)
            recurrent = g_prev @ (self.W_a * self.S).T
            input_drive = x_t @ self.W_in.T
            g_new = F.normalize(recurrent + input_drive, p=2, dim=-1)
            self.g_t = g_new.mean(dim=0)

        return self.g_t

    def _bind_pair(self, key: torch.Tensor, value: torch.Tensor) -> None:
        """Bind a (key, value) pair into memory without gradient flow.

        Args:
            key:   (n_g,) abstract state — the retrieval key.
            value: (n_x,) observation bound to that key.
        """
        key = key.detach()
        value = value.detach()

        if self.memory_type == "hebbian":
            # M is (n_g, n_x): key -> value
            if key.dim() == 2:
                key = key.mean(dim=0)
                value = value.mean(dim=0)
            self.memory.bind(key, value)
        elif self.memory_type == "engram":
            if self.bind_mode == "successor":
                # Slot pattern = [normalized key ; normalized value]
                if key.dim() == 2:
                    key = key.mean(dim=0)
                    value = value.mean(dim=0)
                pattern = torch.cat(
                    [F.normalize(key, p=2, dim=-1),
                     F.normalize(value, p=2, dim=-1)]
                )
            else:
                # Legacy: slot pattern = observation only
                if value.dim() == 2:
                    value = value.mean(dim=0)
                pattern = value
            self.memory.allocate(pattern)

    def bind_memory(self, g_t: torch.Tensor, x_t: torch.Tensor) -> None:
        """Bind current state-observation pair into memory.

        Args:
            g_t: Abstract state, shape (n_g,) or (batch, n_g).
            x_t: Observation, shape (n_x,) or (batch, n_x).
        """
        if self.bind_mode == "successor":
            # Bind (previous state -> current observation): g_{t-1} → x_t
            if self._prev_g is not None:
                self._bind_pair(self._prev_g, x_t)
        else:
            # Legacy: bind (current state -> current observation)
            self._bind_pair(g_t, x_t)

    def predict_observation(
        self, g_t: torch.Tensor | None = None, x_t: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Predict next observation from current abstract state.

        For Hebbian: x_hat = norm(W_out @ g_t) + memory retrieval
        For Engram: retrieve from memory using x_t as cue

        Args:
            g_t: Optional override for abstract state.
            x_t: Current observation (needed for engram retrieval).

        Returns:
            Predicted observation, shape (n_x,) or (batch, n_x).
        """
        if g_t is None:
            g_t = self.g_t

        # Learned projection (differentiable)
        if g_t.dim() == 1:
            x_proj = self.W_out @ g_t
        else:
            x_proj = g_t @ self.W_out.T

        # Memory retrieval (not differentiable through memory)
        x_mem = self.retrieve_from_memory(g_t, x_t=x_t)

        # Combine: learned projection + memory hint
        x_pred = x_proj + self.memory_hint_weight * x_mem
        if self.normalize_pred:
            x_pred = F.normalize(x_pred, p=2, dim=-1)

        return x_pred

    def retrieve_from_memory(
        self, g_t: torch.Tensor | None = None, x_t: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Raw memory-only retrieval for an abstract state (no W_out term).

        Returns the bound memory's estimate of the observation associated
        with ``g_t`` — the channel used by the Stage-7 zero-shot retrieval
        query (``x_mem`` alone, i.e. lambda = 1 and no learned projection).

        Args:
            g_t: Abstract state cue; defaults to the current state.
            x_t: Current observation (only used by legacy engram binding).

        Returns:
            Retrieved observation, shape (n_x,) or (batch, n_x);
            zeros if memory has nothing relevant to return.
        """
        if g_t is None:
            g_t = self.g_t

        with torch.no_grad():
            if self.memory_type == "hebbian":
                return self.memory.retrieve(g_t.detach())

            if self.memory_type == "engram":
                if self.bind_mode == "successor":
                    # Hetero-associative cue: [key ; zeros] → take value part
                    key = F.normalize(g_t.detach(), p=2, dim=-1)
                    cue = torch.cat(
                        [key, torch.zeros(self.n_x, dtype=key.dtype)]
                    )
                    return self.memory.retrieve(cue)[self.n_g:]
                if x_t is not None:
                    # Legacy: retrieve with the observation as cue
                    cue = x_t.detach()
                    if cue.dim() == 2:
                        cue = cue.mean(dim=0)
                    return self.memory.retrieve(cue)
                return torch.zeros(self.n_x, dtype=g_t.dtype)

            return torch.zeros(self.n_x, dtype=g_t.dtype)

    def forward(
        self, x_t: torch.Tensor, bind: bool = True
    ) -> TEMOutput:
        """Full TEM forward pass.

        1. Update state: g_t = f(g_{t-1}, x_t)
        2. Bind memory: M_t = update(M_{t-1}, g_t, x_t)
        3. Predict: x_{t+1} = g(M_t, g_t)

        Args:
            x_t: Current observation, shape (n_x,) or (batch, n_x).
            bind: Whether to bind into memory.

        Returns:
            TEMOutput with state, prediction, and metadata.
        """
        # Update state
        g_t = self.update_state(x_t)

        # Bind into memory (successor mode needs the previous state)
        if bind:
            self.bind_memory(g_t, x_t)

        # Remember detached state for the next successor binding
        self._prev_g = g_t.detach().clone()

        # Predict next observation
        x_pred = self.predict_observation(g_t, x_t=x_t)

        # Compute prediction error if we have target
        metadata = {
            "memory_type": self.memory_type,
            "bind_mode": self.bind_mode,
            "state_norm": torch.norm(g_t).item(),
            "has_topology_mask": self.S is not None and self.S.sum() < self.S.numel(),
        }

        return TEMOutput(
            g_t=g_t,
            x_pred=x_pred,
            metadata=metadata,
        )

    def compute_loss(
        self, x_t: torch.Tensor, x_target: torch.Tensor
    ) -> torch.Tensor:
        """Compute prediction loss.

        Args:
            x_t: Current observation (for state update).
            x_target: Target observation to predict.

        Returns:
            MSE loss between prediction and target.
        """
        output = self.forward(x_t, bind=True)
        loss = F.mse_loss(output.x_pred, x_target)
        return loss


if __name__ == "__main__":
    # Standalone demo
    print("=" * 60)
    print("TEM Core — Standalone Demo")
    print("=" * 60)

    torch.manual_seed(42)

    n_g = 32
    n_x = 16

    # === Test 1: Basic forward pass ===
    print("\n--- Test 1: Basic forward pass (Hebbian) ---")

    tem = TEMCore(n_g=n_g, n_x=n_x, memory_type="hebbian")

    x1 = torch.randn(n_x)
    out1 = tem.forward(x1)

    print(f"  Input shape:      {x1.shape}")
    print(f"  State g_t shape:  {out1.g_t.shape}")
    print(f"  Prediction shape: {out1.x_pred.shape}")
    print(f"  State norm:       {out1.metadata['state_norm']:.3f}")
    print(f"  Memory type:      {out1.metadata['memory_type']}")

    # === Test 2: Sequential forward passes ===
    print("\n--- Test 2: Sequential forward passes (10 steps) ---")

    tem.reset_state()
    losses = []

    for t in range(10):
        x_t = torch.randn(n_x)
        x_target = torch.randn(n_x)  # Next observation (synthetic)

        out = tem.forward(x_t)
        loss = F.mse_loss(out.x_pred, x_target)
        losses.append(loss.item())

        if t < 3:
            print(f"  Step {t}: loss={loss.item():.4f}, "
                  f"|g|={out.metadata['state_norm']:.3f}")

    print(f"  Average loss: {sum(losses)/len(losses):.4f}")

    # === Test 3: With small-world topology ===
    print("\n--- Test 3: With small-world topology mask ---")

    # Create a simple small-world mask (diagonal + neighbors)
    S = torch.eye(n_g)
    for i in range(n_g):
        for j in range(1, 3):
            S[i, (i + j) % n_g] = 1.0
            S[(i + j) % n_g, i] = 1.0

    tem_sw = TEMCore(
        n_g=n_g, n_x=n_x, memory_type="hebbian", topology_mask=S
    )

    x1 = torch.randn(n_x)
    out_sw = tem_sw.forward(x1)

    print(f"  Topology mask sum: {S.sum().item():.0f} / {S.numel()}")
    print(f"  Masked ratio:      {1 - S.sum().item()/S.numel():.3f}")
    print(f"  State norm:        {out_sw.metadata['state_norm']:.3f}")
    print(f"  Has mask:          {out_sw.metadata['has_topology_mask']}")

    # === Test 4: Engram memory variant ===
    print("\n--- Test 4: Engram memory variant ---")

    tem_engram = TEMCore(
        n_g=n_g, n_x=n_x, memory_type="engram",
        engram_slots=16, engram_k_wta=4
    )

    # Process sequence
    for t in range(5):
        x_t = torch.randn(n_x)
        out = tem_engram.forward(x_t)

    state = tem_engram.memory.get_state()
    print(f"  Active engram slots: {state.metadata['n_active']}")
    print(f"  Active fraction:     {state.metadata['active_fraction']:.3f}")

    # === Test 5: Prediction quality ===
    print("\n--- Test 5: Prediction quality (learn same pattern) ---")

    tem_pred = TEMCore(n_g=n_g, n_x=n_x, memory_type="hebbian")

    # Learn a fixed pattern
    x_fixed = torch.randn(n_x)

    for _ in range(20):
        tem_pred.forward(x_fixed)

    # Now predict from state
    out_pred = tem_pred.forward(x_fixed, bind=False)
    sim = F.cosine_similarity(
        x_fixed.unsqueeze(0), out_pred.x_pred.unsqueeze(0)
    ).item()

    print(f"  After 20 bindings:")
    print(f"  cos(x, x_pred): {sim:.3f}")

    # === Test 6: Loss computation ===
    print("\n--- Test 6: Loss computation ---")

    tem_loss = TEMCore(n_g=n_g, n_x=n_x, memory_type="hebbian")

    x_t = torch.randn(n_x)
    x_target = torch.randn(n_x)

    loss = tem_loss.compute_loss(x_t, x_target)
    print(f"  Loss: {loss.item():.4f}")

    # Gradient check
    loss.backward()
    grad_norm = tem_loss.W_in.grad.norm().item()
    print(f"  W_in grad norm: {grad_norm:.6f}")

    print("\nDemo complete.")
