# src/models/baselines.py
"""GRU and Transformer baselines for SW-ETEM comparison.

Provides standard sequence models to compare against TEM:
- GRU: Gated Recurrent Unit (compact, effective for sequences)
- Transformer: Self-attention based (parallel, long-range dependencies)

Stage 13 adds the continual-learning / memory-equipped upgrades that
remove the "unfair baseline" critique (Stages 8-10 trained the raw
baselines sequentially with no replay or regularisation):
- EWCRegularizer + empirical_diagonal_fisher: Elastic Weight
  Consolidation (diagonal Fisher quadratic penalty after each task).
- ReservoirReplayBuffer: budget-capped experience replay whose float
  budget is held EXACTLY equal to SW-ETEM's engram slot budget.
- HopfieldTransformer: causal Transformer backbone + the same
  EngramHopfield + gated/scale_match readout as TEMCore, isolating the
  value of TEM's recurrent path-integrated state g_t.

Math
----
GRU update:
$$\\mathbf{z}_t = \\sigma(W_z [\\mathbf{h}_{t-1}, \\mathbf{x}_t])$$
$$\\mathbf{r}_t = \\sigma(W_r [\\mathbf{h}_{t-1}, \\mathbf{x}_t])$$
$$\\tilde{\\mathbf{h}}_t = \\tanh(W_h [\\mathbf{r}_t \\odot \\mathbf{h}_{t-1}, \\mathbf{x}_t])$$
$$\\mathbf{h}_t = (1 - \\mathbf{z}_t) \\odot \\mathbf{h}_{t-1} + \\mathbf{z}_t \\odot \\tilde{\\mathbf{h}}_t$$

Transformer attention:
$$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right) V$$

EWC penalty (after task k, during every later task):
$$\\mathcal{L} = \\mathcal{L}_{task} + \\frac{\\lambda}{2} \\sum_k \\sum_i F_{k,i}\\,(\\theta_i - \\theta^*_{k,i})^2$$
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

if "." not in sys.path:
    sys.path.insert(0, ".")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.memory.engram_hopfield import EngramHopfield
from src.models.tem_core import TEMOutput


@dataclass
class BaselineOutput:
    """Container for baseline model outputs."""

    prediction: torch.Tensor              # (batch, n_x) predicted next obs
    hidden: torch.Tensor | None = None    # (batch, hidden_dim) final hidden
    metadata: dict[str, Any] = field(default_factory=dict)


class GRUBaseline(nn.Module):
    """GRU-based baseline for next-observation prediction."""

    def __init__(
        self,
        n_x: int,
        hidden_dim: int = 64,
        n_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        """
        Args:
            n_x: Input/output dimensionality.
            hidden_dim: GRU hidden dimensionality.
            n_layers: Number of GRU layers.
            dropout: Dropout probability.
        """
        super().__init__()

        self.n_x = n_x
        self.hidden_dim = hidden_dim

        # Input projection
        self.input_proj = nn.Linear(n_x, hidden_dim)

        # GRU
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, n_x)

        # State
        self.hidden: torch.Tensor | None = None

    def reset_state(self, batch_size: int = 1) -> None:
        """Reset the hidden state."""
        self.hidden = torch.zeros(
            1, batch_size, self.hidden_dim, dtype=torch.float32,
            device=next(self.parameters()).device,
        )

    def forward(
        self, x_t: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> BaselineOutput:
        """Forward pass for single timestep.

        Args:
            x_t: Input, shape (n_x,) or (batch, n_x).
            hidden: Optional hidden state override.

        Returns:
            BaselineOutput with prediction and hidden state.
        """
        if x_t.dim() == 1:
            x_t = x_t.unsqueeze(0)  # (1, n_x)

        batch_size = x_t.shape[0]

        # Initialize hidden if needed
        if hidden is None:
            if self.hidden is None or self.hidden.shape[1] != batch_size:
                self.reset_state(batch_size)
            hidden = self.hidden

        # Project input
        x_proj = self.input_proj(x_t).unsqueeze(1)  # (batch, 1, hidden)

        # GRU step
        out, hidden_new = self.gru(x_proj, hidden)
        self.hidden = hidden_new

        # Project to output
        prediction = self.output_proj(out.squeeze(1))  # (batch, n_x)

        return BaselineOutput(
            prediction=prediction,
            hidden=hidden_new,
            metadata={"model": "gru", "hidden_dim": self.hidden_dim},
        )

    def forward_sequence(
        self, seq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for full sequence.

        Args:
            seq: Sequence, shape (seq_len, n_x) or (batch, seq_len, n_x).

        Returns:
            predictions: (seq_len, n_x) or (batch, seq_len, n_x).
            hidden: Final hidden state.
        """
        if seq.dim() == 2:
            seq = seq.unsqueeze(0)  # (1, seq_len, n_x)

        batch_size, seq_len, _ = seq.shape

        # Reset state
        self.reset_state(batch_size)

        # Project all inputs at once
        x_proj = self.input_proj(seq)  # (batch, seq_len, hidden)

        # GRU over sequence
        out, hidden = self.gru(x_proj, self.hidden)
        self.hidden = hidden

        # Project to outputs
        predictions = self.output_proj(out)  # (batch, seq_len, n_x)

        if batch_size == 1:
            predictions = predictions.squeeze(0)
            hidden = hidden.squeeze(1)

        return predictions, hidden


class TransformerBaseline(nn.Module):
    """Transformer-based baseline for next-observation prediction."""

    def __init__(
        self,
        n_x: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        max_seq_len: int = 100,
    ) -> None:
        """
        Args:
            n_x: Input/output dimensionality.
            d_model: Transformer model dimensionality.
            nhead: Number of attention heads.
            num_layers: Number of transformer layers.
            dim_feedforward: Feedforward dimensionality.
            dropout: Dropout probability.
            max_seq_len: Maximum sequence length (for positional encoding).
        """
        super().__init__()

        self.n_x = n_x
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Input projection
        self.input_proj = nn.Linear(n_x, d_model)

        # Positional encoding
        self.pos_encoding = nn.Parameter(
            torch.randn(1, max_seq_len, d_model) * 0.1
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        # Output projection
        self.output_proj = nn.Linear(d_model, n_x)

    def forward(
        self, seq: torch.Tensor, mask: torch.Tensor | None = None
    ) -> BaselineOutput:
        """Forward pass for sequence.

        Args:
            seq: Input sequence, shape (batch, seq_len, n_x) or (seq_len, n_x).
            mask: Optional attention mask.

        Returns:
            BaselineOutput with predictions for each timestep.
        """
        if seq.dim() == 2:
            seq = seq.unsqueeze(0)  # (1, seq_len, n_x)

        batch_size, seq_len, _ = seq.shape

        # Project input
        x_proj = self.input_proj(seq)  # (batch, seq_len, d_model)

        # Add positional encoding
        if seq_len <= self.max_seq_len:
            x_proj = x_proj + self.pos_encoding[:, :seq_len, :]

        # Transformer
        out = self.transformer(x_proj, src_key_padding_mask=mask)

        # Project to output (predict next at each position)
        predictions = self.output_proj(out)  # (batch, seq_len, n_x)

        if batch_size == 1:
            predictions = predictions.squeeze(0)

        return BaselineOutput(
            prediction=predictions,
            hidden=None,
            metadata={
                "model": "transformer",
                "d_model": self.d_model,
                "seq_len": seq_len,
            },
        )


class BaselineEnsemble(nn.Module):
    """Container for running multiple baselines."""

    def __init__(
        self,
        n_x: int,
        hidden_dim: int = 64,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
    ) -> None:
        """
        Args:
            n_x: Input/output dimensionality.
            hidden_dim: GRU hidden dimensionality.
            d_model: Transformer model dimensionality.
            nhead: Number of attention heads.
            num_layers: Number of transformer layers.
        """
        super().__init__()

        self.gru = GRUBaseline(n_x=n_x, hidden_dim=hidden_dim)
        self.transformer = TransformerBaseline(
            n_x=n_x,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
        )

    def get_model(self, name: str) -> nn.Module:
        """Get model by name.

        Args:
            name: "gru" or "transformer".

        Returns:
            Model instance.
        """
        if name == "gru":
            return self.gru
        elif name == "transformer":
            return self.transformer
        else:
            raise ValueError(f"Unknown model: {name}")


# --------------------------------------------------- Stage 13: EWC + replay
class EWCRegularizer:
    """Elastic Weight Consolidation (Kirkpatrick et al., 2017).

    Diagonal-Fisher variant: after each sequential task ``k`` the empirical
    Fisher ``F_k`` and the parameters at consolidation ``θ*_k`` are frozen;
    every later task trains with the quadratic penalty

        L(θ) = L_task(θ) + (λ/2) · Σ_k Σ_i F_{k,i} (θ_i − θ*_{k,i})²

    which penalises drift along directions the model was statistically
    sensitive to on earlier tasks — the standard regularisation-based
    continual baseline against which replay-free methods (and SW-ETEM's
    episodic memory) are compared.
    """

    def __init__(self, lam: float = 100.0) -> None:
        """
        Args:
            lam: λ — penalty strength. 0 disables the regulariser.
        """
        self.lam = float(lam)
        self.terms: list[tuple[dict[str, torch.Tensor],
                               dict[str, torch.Tensor]]] = []

    @property
    def n_terms(self) -> int:
        """Number of consolidated tasks so far."""
        return len(self.terms)

    def consolidate(
        self, model: nn.Module, fisher: dict[str, torch.Tensor]
    ) -> None:
        """Freeze (F_k, θ*_k) after task k (cloned + detached)."""
        star = {n: p.detach().clone() for n, p in model.named_parameters()}
        self.terms.append(
            ({n: v.detach().clone() for n, v in fisher.items()}, star)
        )

    def penalty(self, model: nn.Module) -> torch.Tensor | float:
        """(λ/2) Σ_k Σ_i F_{k,i} (θ_i − θ*_{k,i})².

        Returns 0.0 before the first consolidation (stage E0 has no past
        tasks to protect).
        """
        if not self.terms:
            return 0.0
        params = dict(model.named_parameters())
        total: torch.Tensor | float = 0.0
        for fisher, star in self.terms:
            for name, p in params.items():
                f = fisher.get(name)
                if f is None:
                    continue
                total = total + (f * (p - star[name]).pow(2)).sum()
        return 0.5 * self.lam * total

    def state_dict(self) -> dict[str, Any]:
        """Serializable state (torch.save-able) for checkpoint resume."""
        return {
            "lam": self.lam,
            "terms": [{"fisher": f, "star": s} for f, s in self.terms],
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.lam = float(sd["lam"])
        self.terms = [(dict(t["fisher"]), dict(t["star"]))
                      for t in sd["terms"]]

    def to(self, device) -> "EWCRegularizer":
        """Move frozen (F, θ*) terms to `device` (after a CPU ckpt load)."""
        self.terms = [
            ({n: v.to(device) for n, v in f.items()},
             {n: v.to(device) for n, v in s.items()})
            for f, s in self.terms
        ]
        return self


def empirical_diagonal_fisher(
    model: nn.Module,
    batches: Iterable[Any],
    loss_fn: Callable[[nn.Module, Any], torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Empirical diagonal Fisher F_i = E[(∂ℓ/∂θ_i)²] over ``batches``.

    The model is switched to ``eval()`` first so dropout does not inject
    noise into the gradient estimates, gradients are cleared between
    batches, and the result is the MEAN squared gradient (the standard
    empirical-Fisher estimator used by EWC implementations).

    Args:
        model: Model to estimate (left in its original train/eval mode).
        batches: Iterable of batches (task trajectories).
        loss_fn: ``loss_fn(model, batch) -> scalar training loss``.

    Returns:
        Dict parameter-name -> Fisher diagonal (same shape/dtype as the
        parameter).
    """
    was_training = model.training
    # Forward in TRAIN mode: cuDNN bakes the training flag into the RNN
    # autograd node at forward time, and its backward pass rejects
    # eval-mode forwards on GPU ("cudnn RNN backward can only be called
    # in training mode"). The EWC arm (gru_ewc) has no dropout, so the
    # Fisher is numerically identical to the eval-mode computation.
    model.train()
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    n = 0
    for batch in batches:
        model.zero_grad(set_to_none=True)
        loss = loss_fn(model, batch)
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                fisher[name] += p.grad.pow(2)
        n += 1
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()
    else:
        model.eval()
    return {k: v / max(n, 1) for k, v in fisher.items()}


class ReservoirReplayBuffer:
    """Budget-capped reservoir buffer over whole trajectories.

    The cap is expressed in FLOATS — the same unit as an engram memory's
    slot budget — so the replay baseline can be held to EXACTLY the same
    external-memory budget as SW-ETEM's engram:

        capacity = max_floats // floats_per_seq

    Reservoir sampling (Algorithm R) keeps a uniform random subset of
    every task seen so far, so early tasks survive later ones without
    per-task weighting, and ``floats`` never exceeds ``max_floats``.
    """

    def __init__(
        self,
        max_floats: int,
        floats_per_seq: int,
        seed: int = 42,
    ) -> None:
        """
        Args:
            max_floats: Hard budget in floats (>= one trajectory).
            floats_per_seq: numel of every trajectory (fixed by the
                dataset: traj_length × obs_dim).
            seed: RNG seed for reservoir sampling.
        """
        if floats_per_seq <= 0:
            raise ValueError("floats_per_seq must be positive")
        if max_floats < floats_per_seq:
            raise ValueError(
                f"max_floats={max_floats} cannot hold one trajectory "
                f"of {floats_per_seq} floats"
            )
        self.max_floats = int(max_floats)
        self.floats_per_seq = int(floats_per_seq)
        self.capacity = self.max_floats // self.floats_per_seq
        self.buf: list[torch.Tensor] = []
        self.n_seen = 0
        self.rng = np.random.RandomState(seed)

    def add(self, seqs: Iterable[torch.Tensor]) -> None:
        """Reservoir-insert every trajectory of a finished task."""
        for s in seqs:
            if s.numel() != self.floats_per_seq:
                raise ValueError(
                    f"trajectory has {s.numel()} floats, buffer expects "
                    f"{self.floats_per_seq}"
                )
            self.n_seen += 1
            if len(self.buf) < self.capacity:
                self.buf.append(s.detach().clone())
            else:
                j = int(self.rng.randint(0, self.n_seen))
                if j < self.capacity:
                    self.buf[j] = s.detach().clone()

    def sample(self, k: int) -> list[torch.Tensor]:
        """Draw k trajectories uniformly (with replacement)."""
        if not self.buf:
            return []
        idx = self.rng.randint(0, len(self.buf), size=k)
        return [self.buf[i] for i in idx]

    @property
    def floats(self) -> int:
        """Floats currently stored (always ≤ max_floats)."""
        return len(self.buf) * self.floats_per_seq

    def __len__(self) -> int:
        return len(self.buf)

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_floats": self.max_floats,
            "floats_per_seq": self.floats_per_seq,
            "capacity": self.capacity,
            "buf": [s.clone() for s in self.buf],
            "n_seen": self.n_seen,
            "rng_state": self.rng.get_state(),
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.max_floats = int(sd["max_floats"])
        self.floats_per_seq = int(sd["floats_per_seq"])
        self.capacity = int(sd["capacity"])
        self.buf = [s.clone() for s in sd["buf"]]
        self.n_seen = int(sd["n_seen"])
        self.rng.set_state(sd["rng_state"])

    def to(self, device) -> "ReservoirReplayBuffer":
        """Move stored trajectories to `device` (after a CPU ckpt load)."""
        self.buf = [s.to(device) for s in self.buf]
        return self


# ------------------------------------------------- Stage 13: Hopfield xformer
class HopfieldTransformer(nn.Module):
    """Causal Transformer backbone + EngramHopfield + TEM's gated readout.

    Stage 13's memory-equipped baseline: everything EXCEPT the state comes
    from a standard causal Transformer, and everything about memory and
    readout is copied verbatim from :class:`TEMCore`, so the comparison
    against ``sw_etem`` isolates the value of TEM's recurrent
    path-integrated grid state ``g_t``:

      * state    ``h_t = CausalTransformer(x_1..x_t)``   (vs. TEM's
                 ``g_t = norm((W_a ⊙ S) g_{t-1} + W_in x_t)``)
      * memory   the same ``EngramHopfield(engram_slots, k_wta, beta)``
                 with successor binding
                 ``pattern = [norm(h_{t-1}); norm(x_t)]``
      * readout  ``x̂ = (1−α)·W_out h + α·mem``,
                 ``α = σ(gate_gamma·(c − gate_tau))``,
                 ``scale_match`` rescaling — identical formulas to
                 ``TEMCore.predict_observation`` (gated mode).

    Budget parity: the runner sets ``d_model = n_g``, so a slot holds
    ``n_p = n_g + n_x`` floats — exactly SW-ETEM's engram budget
    ``engram_slots × (n_g + n_x)``.

    Interface parity with TEMCore (what the R-probe / eval machinery of
    the runners needs): ``reset_state()``, ``reset_memory()``,
    ``forward(x_t, bind=True) -> TEMOutput`` (step-wise, for short query
    prefixes), ``forward_sequence(seq)`` (teacher-forced one-pass, for
    training / validation), ``bind_sequence(seq)`` (one-pass online
    binding for long context walks), ``project()``,
    ``retrieve_from_memory()``, and a ``memory`` attribute holding the
    plain (unregistered) ``EngramHopfield`` so the runners'
    snapshot/restore works unchanged.
    """

    def __init__(
        self,
        n_x: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        engram_slots: int = 128,
        engram_k_wta: int = 8,
        engram_beta: float = 10.0,
        engram_top_k: int | None = 12,
        bind_mode: str = "successor",
        memory_hint_weight: float = 0.25,
        normalize_pred: bool = False,
        readout_mode: str = "gated",
        scale_match: bool = True,
        seed: int = 42,
    ) -> None:
        """
        Args:
            n_x: Observation dimensionality.
            d_model: Transformer width. Set equal to TEM's n_g by the
                runner so the engram slot budget matches exactly.
            nhead, num_layers, dim_feedforward, dropout: standard
                Transformer hyper-parameters (ff defaults to 2 × d_model,
                the ratio used by ``TransformerBaseline``).
            max_seq_len: Positional-encoding table length.
            engram_slots / engram_k_wta / engram_beta / engram_top_k:
                identical meaning to ``TEMCore`` (Stage-8 recipe).
            bind_mode: only ``"successor"`` is supported (the Stage-6+
                recipe: bind g_{t-1} ⊗ x_t so retrieval predicts x_{t+1}).
            memory_hint_weight: λ of the ``readout_mode="fixed"`` blend
                (unused in gated mode, kept for recipe parity).
            normalize_pred: L2-normalise the final prediction.
            readout_mode: ``"gated"`` (Stage 7.5) or ``"fixed"``.
            scale_match: rescale mem to ‖W_out h‖ before blending.
            seed: Random seed (passed to the engram).
        """
        super().__init__()
        if bind_mode != "successor":
            raise ValueError(
                "HopfieldTransformer supports bind_mode='successor' only "
                f"(got {bind_mode!r})"
            )
        if readout_mode not in ("gated", "fixed"):
            raise ValueError(f"unknown readout_mode {readout_mode!r}")

        self.n_x = n_x
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.bind_mode = bind_mode
        self.memory_type = "engram"
        self.readout_mode = readout_mode
        self.scale_match = scale_match
        self.normalize_pred = normalize_pred
        self.memory_hint_weight = memory_hint_weight
        self.engram_top_k = engram_top_k

        # Backbone: input projection + learned positions + causal encoder
        self.input_proj = nn.Linear(n_x, d_model)
        self.pos_encoding = nn.Parameter(
            torch.randn(1, max_seq_len, d_model) * 0.1
        )
        ff = int(dim_feedforward) if dim_feedforward else 2 * d_model
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff,
            dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer,
                                                 num_layers=num_layers)

        # Structural branch (the TEMCore linear decoder, W_out: d -> n_x)
        self.W_out = nn.Linear(d_model, n_x)

        # Same EngramHopfield as TEMCore's successor-mode memory:
        # slot pattern = [norm(key=h); norm(value=x)] -> n_p = d + n_x
        self.memory = EngramHopfield(
            n_slots=engram_slots, n_p=d_model + n_x, k_wta=engram_k_wta,
            beta=engram_beta, seed=seed,
        )

        # Confidence gate (Stage 7.5), identical to TEMCore
        self.gate_gamma = nn.Parameter(torch.tensor(4.0))
        self.gate_tau = nn.Parameter(torch.tensor(0.5))
        self.last_gate: torch.Tensor | None = None
        self.last_confidence: torch.Tensor | None = None
        self.last_scale_ratio: torch.Tensor | None = None

        # Step-wise state: accepted tokens (for the forward() re-encode)
        self._tokens: list[torch.Tensor] = []
        self._prev_h: torch.Tensor | None = None

    # ------------------------------------------------------------- state
    def reset_state(self) -> None:
        """Clear the token buffer (the memory is kept)."""
        self._tokens = []
        self._prev_h = None

    def reset_memory(self) -> None:
        """Clear memory and state (call between independent runs)."""
        self.memory.reset()
        self.reset_state()

    # ---------------------------------------------------------- encoding
    def _encode(self, seq: torch.Tensor) -> torch.Tensor:
        """Causal encode (L, n_x) -> (L, d_model)."""
        if seq.dim() != 2:
            raise ValueError(f"expected (L, n_x) sequence, got {seq.shape}")
        L = seq.shape[0]
        if L > self.max_seq_len:
            raise ValueError(
                f"sequence length {L} exceeds max_seq_len={self.max_seq_len}"
            )
        x = self.input_proj(seq).unsqueeze(0)          # (1, L, d)
        x = x + self.pos_encoding[:, :L, :]
        # causal: position t attends only to tokens <= t
        mask = torch.triu(
            torch.full((L, L), float("-inf"), dtype=x.dtype,
                       device=x.device), diagonal=1
        )
        h = self.transformer(x, mask=mask)
        return h.squeeze(0)                            # (L, d)

    def _bind_pair(self, key: torch.Tensor, value: torch.Tensor) -> None:
        """Bind (h_{t-1}, x_t) into the engram without gradient flow."""
        pattern = torch.cat([
            F.normalize(key.detach(), p=2, dim=-1),
            F.normalize(value.detach(), p=2, dim=-1),
        ])
        self.memory.allocate(pattern)

    # ----------------------------------------------------------- readout
    def project(self, h_t: torch.Tensor) -> torch.Tensor:
        """Structural branch: W_out h (the TEMCore linear decoder)."""
        return self.W_out(h_t)

    def _retrieve_with_confidence(
        self, h_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Memory-only readout + retrieval confidence (no gradient)."""
        with torch.no_grad():
            key = F.normalize(h_t.detach(), p=2, dim=-1)
            cue = torch.cat(
                [key, torch.zeros(self.n_x, dtype=key.dtype,
                                  device=key.device)]
            )
            x_mem, confidence = self.memory.retrieve(
                cue, top_k=self.engram_top_k
            )
            return x_mem[self.d_model:], confidence

    def retrieve_from_memory(self, h_t: torch.Tensor) -> torch.Tensor:
        """Raw memory-only retrieval for a hidden state (no W_out term)."""
        x_mem, _ = self._retrieve_with_confidence(h_t)
        return x_mem

    def _readout(self, h_t: torch.Tensor) -> torch.Tensor:
        """TEMCore.predict_observation's formula, on h_t instead of g_t.

        gated:  α = σ(gate_gamma·(c − gate_tau)),  x̂ = (1−α)·W_out h + α·mem
        fixed:  x̂ = W_out h + λ·mem
        With ``scale_match`` the memory term is first rescaled to
        ‖W_out h‖ so α (or λ) is a true mixing weight.
        """
        x_proj = self.project(h_t)
        x_mem, confidence = self._retrieve_with_confidence(h_t)

        if self.scale_match:
            ratio = (x_proj.norm()
                     / x_mem.norm().clamp_min(1e-8))
            x_mem = x_mem * ratio
            self.last_scale_ratio = ratio.detach()
        else:
            self.last_scale_ratio = torch.ones((), device=x_proj.device)

        if self.readout_mode == "gated":
            c = confidence.detach()
            alpha = torch.sigmoid(self.gate_gamma * (c - self.gate_tau))
            x_pred = (1.0 - alpha) * x_proj + alpha * x_mem
            self.last_gate = alpha.detach()
        else:
            x_pred = x_proj + self.memory_hint_weight * x_mem
            self.last_gate = None

        self.last_confidence = confidence.detach()
        if self.normalize_pred:
            x_pred = F.normalize(x_pred, p=2, dim=-1)
        return x_pred

    # ------------------------------------------------------------ forward
    def forward(self, x_t: torch.Tensor, bind: bool = True) -> TEMOutput:
        """Step-wise pass (TEMCore parity) — for short query prefixes.

        Re-encodes the accepted prefix each call (causal ⇒ earlier
        positions are unchanged; eval-mode dropout ⇒ deterministic), so
        use ``forward_sequence`` / ``bind_sequence`` for long inputs.
        """
        if x_t.dim() == 2 and x_t.shape[0] == 1:
            x_t = x_t.squeeze(0)
        if x_t.dim() != 1:
            raise ValueError(
                "HopfieldTransformer.forward takes a single (n_x,) "
                f"observation, got {tuple(x_t.shape)}"
            )
        self._tokens.append(x_t.detach())
        h = self._encode(torch.stack(self._tokens))
        h_t = h[-1]

        # successor binding: (h_{t-1} -> x_t), skipped for the first token
        # (TEMCore's _prev_g is None there too)
        if bind and len(self._tokens) >= 2:
            self._bind_pair(h[-2], x_t)

        self._prev_h = h_t.detach().clone()
        x_pred = self._readout(h_t)

        metadata = {
            "memory_type": self.memory_type,
            "bind_mode": self.bind_mode,
            "readout_mode": self.readout_mode,
            "state_norm": torch.norm(h_t).item(),
            "has_topology_mask": False,
            "gate_alpha": self.last_gate,
            "confidence": self.last_confidence,
            "scale_ratio": (
                float(self.last_scale_ratio.reshape(-1)[0])
                if self.last_scale_ratio is not None else 1.0
            ),
        }
        return TEMOutput(g_t=h_t, x_pred=x_pred, metadata=metadata)

    def forward_sequence(self, seq: torch.Tensor) -> torch.Tensor:
        """Teacher-forced one-pass: encode once, bind online, read out.

        Equivalent to calling :meth:`forward` step by step (the causal
        mask makes h_t depend only on tokens ≤ t, and eval-mode dropout
        makes the two bit-identical) but O(L) encodes instead of O(L²).
        Used for training and validation; bindings happen sequentially
        before each read-out, exactly like TEM's per-step loop, and the
        memory persists across sequences during training (TEM recipe).

        Returns:
            (L, n_x): ``preds[t]`` predicts ``x_{t+1}`` — the last row has
            no target, so the loss is ``mse(preds[:-1], seq[1:])``.
        """
        h = self._encode(seq)
        preds = []
        for t in range(h.shape[0]):
            if t >= 1:
                self._bind_pair(h[t - 1], seq[t])
            preds.append(self._readout(h[t]))
        self._prev_h = h[-1].detach().clone()
        self._tokens = [seq[i].detach() for i in range(seq.shape[0])]
        return torch.stack(preds)

    def bind_sequence(self, seq: torch.Tensor) -> None:
        """Bind an entire context walk in ONE encode.

        Eval-time equivalent of ``for x in walk: forward(x, bind=True)``
        (binds (h_{t-1} → x_t) for t ≥ 1) — used by the runners for the
        long zero-shot / R-probe walks, where the step-wise re-encode
        would cost O(L³).
        """
        h = self._encode(seq)
        for t in range(1, h.shape[0]):
            self._bind_pair(h[t - 1], seq[t])
        self._prev_h = h[-1].detach().clone()
        self._tokens = [seq[i].detach() for i in range(seq.shape[0])]


if __name__ == "__main__":
    # Standalone demo
    print("=" * 60)
    print("Baselines — Standalone Demo")
    print("=" * 60)

    torch.manual_seed(42)

    n_x = 16
    seq_len = 10
    batch_size = 4

    # === Test 1: GRU single step ===
    print("\n--- Test 1: GRU single step ---")

    gru = GRUBaseline(n_x=n_x, hidden_dim=32)
    x1 = torch.randn(n_x)

    out1 = gru.forward(x1)
    print(f"  Input shape:      {x1.shape}")
    print(f"  Prediction shape: {out1.prediction.shape}")
    print(f"  Hidden shape:     {out1.hidden.shape}")
    print(f"  Model:            {out1.metadata['model']}")

    # === Test 2: GRU sequence ===
    print("\n--- Test 2: GRU sequence ---")

    seq = torch.randn(seq_len, n_x)
    predictions, hidden = gru.forward_sequence(seq)
    print(f"  Sequence shape:   {seq.shape}")
    print(f"  Predictions shape: {predictions.shape}")
    print(f"  Hidden shape:     {hidden.shape}")

    # === Test 3: Transformer sequence ===
    print("\n--- Test 3: Transformer sequence ---")

    transformer = TransformerBaseline(n_x=n_x, d_model=32, nhead=4, num_layers=2)

    seq = torch.randn(seq_len, n_x)
    out_t = transformer.forward(seq)
    print(f"  Sequence shape:   {seq.shape}")
    print(f"  Predictions shape: {out_t.prediction.shape}")
    print(f"  Model:            {out_t.metadata['model']}")
    print(f"  d_model:          {out_t.metadata['d_model']}")

    # === Test 4: Batch processing ===
    print("\n--- Test 4: Batch processing ---")

    batch_seq = torch.randn(batch_size, seq_len, n_x)

    # GRU batch
    gru_batch = GRUBaseline(n_x=n_x, hidden_dim=32)
    pred_gru, _ = gru_batch.forward_sequence(batch_seq)
    print(f"  GRU batch output: {pred_gru.shape}")

    # Transformer batch
    transformer_batch = TransformerBaseline(n_x=n_x, d_model=32, nhead=4, num_layers=2)
    out_batch = transformer_batch.forward(batch_seq)
    print(f"  Transformer batch output: {out_batch.prediction.shape}")

    # === Test 5: Parameter count ===
    print("\n--- Test 5: Parameter count ---")

    gru_params = sum(p.numel() for p in gru.parameters())
    transformer_params = sum(p.numel() for p in transformer.parameters())

    print(f"  GRU parameters:       {gru_params}")
    print(f"  Transformer parameters: {transformer_params}")

    # === Test 6: Training step (loss + gradient) ===
    print("\n--- Test 6: Training step ---")

    # Create simple training data
    x_seq = torch.randn(seq_len, n_x)
    y_seq = torch.randn(seq_len, n_x)  # Target: next observation

    # GRU training step
    gru_train = GRUBaseline(n_x=n_x, hidden_dim=32)
    optimizer = torch.optim.Adam(gru_train.parameters(), lr=0.001)

    pred, _ = gru_train.forward_sequence(x_seq)
    loss = F.mse_loss(pred[:-1], y_seq[1:])  # Predict next

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    grad_norm = gru_train.output_proj.weight.grad.norm().item()
    print(f"  GRU loss: {loss.item():.4f}, grad norm: {grad_norm:.6f}")

    # Transformer training step
    transformer_train = TransformerBaseline(n_x=n_x, d_model=32, nhead=4, num_layers=2)
    optimizer_t = torch.optim.Adam(transformer_train.parameters(), lr=0.001)

    out_t = transformer_train.forward(x_seq)
    loss_t = F.mse_loss(out_t.prediction[:-1], y_seq[1:])

    optimizer_t.zero_grad()
    loss_t.backward()
    optimizer_t.step()

    grad_norm_t = transformer_train.output_proj.weight.grad.norm().item()
    print(f"  Transformer loss: {loss_t.item():.4f}, grad norm: {grad_norm_t:.6f}")

    # === Test 7: EWC regularizer ===
    print("\n--- Test 7: EWC (diagonal Fisher) ---")

    ewc = EWCRegularizer(lam=10.0)
    gru_e = GRUBaseline(n_x=n_x, hidden_dim=16)
    opt_e = torch.optim.Adam(gru_e.parameters(), lr=0.001)

    # stage 0: train, then consolidate
    for _ in range(3):
        preds, _ = gru_e.forward_sequence(seq)
        loss_e = F.mse_loss(preds[:-1], seq[1:])
        opt_e.zero_grad(); loss_e.backward(); opt_e.step()
    assert ewc.penalty(gru_e) == 0.0, "no penalty before consolidation"
    fisher = empirical_diagonal_fisher(
        gru_e, [seq],
        lambda m, s: F.mse_loss(m.forward_sequence(s)[0][:-1], s[1:]),
    )
    ewc.consolidate(gru_e, fisher)
    p0 = ewc.penalty(gru_e)
    assert torch.is_tensor(p0) and float(p0) < 1e-8, \
        f"penalty at theta=theta* must be ~0, got {p0}"

    # stage 1: move the parameters -> penalty grows, gradients flow
    with torch.no_grad():
        for p in gru_e.parameters():
            p.add_(0.5)
    p1 = ewc.penalty(gru_e)
    assert float(p1) > float(p0), "penalty must grow with drift"
    loss1 = F.mse_loss(gru_e.forward_sequence(seq)[0][:-1], seq[1:])
    (loss1 + ewc.penalty(gru_e)).backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                   for p in gru_e.parameters())
    sd = ewc.state_dict()
    ewc2 = EWCRegularizer(); ewc2.load_state_dict(sd)
    assert ewc2.n_terms == 1 and torch.allclose(
        ewc2.penalty(gru_e), torch.as_tensor(float(p1)))
    print(f"  terms={ewc.n_terms}  penalty(theta*)={float(p0):.2e} -> "
          f"penalty(drifted)={float(p1):.4f}  grads_flow={has_grad}  "
          f"state_dict roundtrip OK")

    # === Test 8: budget-capped reservoir replay ===
    print("\n--- Test 8: ReservoirReplay (budget = engram floats) ---")

    # budget that fits exactly 5 trajectories of 20 floats
    rep = ReservoirReplayBuffer(max_floats=100, floats_per_seq=20, seed=0)
    assert rep.capacity == 5
    for task in range(3):                    # 3 tasks x 4 seqs > capacity
        rep.add([torch.full((20,), float(task)) for _ in range(4)])
    assert len(rep) == 5 and rep.floats <= rep.max_floats
    past = sum(1 for s in rep.buf if s[0] == 0.0)   # task-0 survivors
    drawn = rep.sample(3)
    sd_r = rep.state_dict()
    rep2 = ReservoirReplayBuffer(max_floats=100, floats_per_seq=20, seed=0)
    rep2.load_state_dict(sd_r)
    assert len(rep2) == len(rep) and rep2.n_seen == rep.n_seen
    print(f"  capacity={rep.capacity} stored={len(rep)} "
          f"floats={rep.floats}/{rep.max_floats}  task-0 survivors={past} "
          f"sample={len(drawn)}  state_dict roundtrip OK")

    # === Test 9: HopfieldTransformer (state, memory, readout) ===
    print("\n--- Test 9: HopfieldTransformer ---")

    n_x_h, d_h, slots_h = 16, 32, 32
    ht = HopfieldTransformer(
        n_x=n_x_h, d_model=d_h, nhead=4, num_layers=2, dropout=0.1,
        max_seq_len=64, engram_slots=slots_h, engram_k_wta=4,
        engram_top_k=4, readout_mode="gated", scale_match=True, seed=0,
    )
    seq_h = torch.randn(12, n_x_h)

    # (a) step-wise == one-pass in eval mode (causal + no dropout);
    #     both runs must start from a clean memory (identical bindings)
    ht.eval()
    with torch.no_grad():
        ht.reset_memory()
        preds_1p = ht.forward_sequence(seq_h.clone())
        n_bound = int(ht.memory.active_mask.sum())
        ht.reset_memory()
        preds_step = []
        for x in seq_h:
            preds_step.append(ht.forward(x, bind=True).x_pred)
        preds_step = torch.stack(preds_step)
    assert torch.allclose(preds_1p, preds_step, atol=1e-4), \
        "step-wise and one-pass readouts must match"
    assert n_bound == len(seq_h) - 1, \
        f"successor binding must store L-1 pairs, got {n_bound}"
    conf_walk = float(ht._retrieve_with_confidence(ht._prev_h)[1])
    ht.reset_memory()
    assert int(ht.memory.active_mask.sum()) == 0
    assert not ht._tokens and ht._prev_h is None
    print(f"  one-pass == step-wise readout  max|Δ|="
          f"{(preds_1p - preds_step).abs().max():.2e}")
    print(f"  bound pairs after walk={n_bound}  confidence={conf_walk:.3f} "
          f"-> reset_memory clears tokens+slots OK")

    # (c) TEMCore-parity readout: gated blend, scale_match, bind flag
    ht.reset_memory()
    with torch.no_grad():
        out = ht.forward(seq_h[0], bind=True)      # first token: no bind
        assert int(ht.memory.active_mask.sum()) == 0
        out = ht.forward(seq_h[1], bind=True)      # second: binds
        assert int(ht.memory.active_mask.sum()) == 1
        x_mem_only = ht.retrieve_from_memory(out.g_t)
        assert out.x_pred.shape == (n_x_h,)
        assert out.metadata["gate_alpha"] is not None
        assert 0.0 <= float(out.metadata["confidence"]) <= 1.0
        assert float(out.metadata["scale_ratio"]) > 0
    # bind=False must not write to memory
    ht.reset_memory()
    with torch.no_grad():
        ht.forward(seq_h[0], bind=False)
        ht.forward(seq_h[1], bind=False)
    assert int(ht.memory.active_mask.sum()) == 0, "bind=False wrote memory"
    print(f"  TEMOutput shapes/metadata OK  "
          f"gate α={float(out.metadata['gate_alpha']):.3f} "
          f"c={float(out.metadata['confidence']):.3f}  bind=False inert")

    # (d) budget parity: slots x (d_model + n_x) == sw_etem's slots x (n_g+n_x)
    budget_h = ht.memory.E.numel()
    assert budget_h == slots_h * (d_h + n_x_h)
    print(f"  engram budget = {budget_h} floats "
          f"(= {slots_h} slots x ({d_h}+{n_x_h})); "
          f"params={sum(p.numel() for p in ht.parameters())}")

    # (e) gradients flow through backbone + gate (memory stays detached)
    ht.train()
    preds_g = ht.forward_sequence(seq_h)
    loss_g = F.mse_loss(preds_g[:-1], seq_h[1:])
    loss_g.backward()
    g_ok = ht.input_proj.weight.grad is not None \
        and ht.W_out.weight.grad is not None \
        and ht.gate_gamma.grad is not None
    print(f"  loss={loss_g.item():.4f}  grads flow "
          f"(input_proj/W_out/gate_gamma)={g_ok}")

    print("\nDemo complete.")
