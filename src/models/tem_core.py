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

Prediction (two readout modes, see `readout_mode`):
- "gated" (default, Stage 7.5): confidence-gated blend
  $$\\hat{\\mathbf{x}}_{t+1} = (1 - \\alpha_t) W_{out}\\mathbf{g}_t +
  \\alpha_t \\cdot \\text{mem}_t, \\qquad
  \\alpha_t = \\sigma\\big(\\gamma_{gate}(c_t - \\tau)\\big)$$
  where $c_t \\in [0,1]$ is the memory's retrieval confidence (peak
  Hopfield attention for the Engram, normalized query-key match strength
  for the Hebbian) and $\\gamma_{gate}, \\tau$ are learnable scalars
  (sharpness, threshold). High confidence → trust the recalled successor;
  low confidence → fall back to the learned linear projection.
- "fixed" (Stages 4–7 recipe): $\\hat{\\mathbf{x}}_{t+1} = W_{out}
  \\mathbf{g}_t + \\lambda \\cdot \\text{retrieve}(\\mathbf{g}_t)$
  with fixed $\\lambda$ = `memory_hint_weight`.

Both modes accept `scale_match=True`, which rescales the memory term to
$\\|W_{out}\\mathbf{g}_t\\|$ before blending. Stage 7.5 measured
$\\|W_{out}\\mathbf{g}\\| \\approx 2.0$–$2.4$ vs
$\\|\\text{mem}\\| \\approx 0.4$–$0.5$: the projection is 2–5× larger than
the recall, so any weight below 1 leaves the blend projection-dominated
(the actual dilution mechanism behind Stage 7's $\\lambda = 0.25$
collapse). With scale matching the blend weight becomes a true mixing
weight ($\\alpha = 0 \\to$ pure projection, $\\alpha = 1 \\to$ pure memory
up to a positive scale, so cosine Top-1 endpoints are unchanged).

Structural branch (Stage 8, `proj_type`):
- "linear" (default, Stages 4–7.5): $x_{proj} = W_{out}\\mathbf{g}_t$
- "mlp": $x_{proj} = W_2\\,\\text{GELU}(W_1\\mathbf{g}_t + b_1) + b_2$,
  a compact 2-layer GELU head ($h = $ `proj_hidden`, default
  $\\max(n_g/2, n_x)$) that replaces $W_{out}$ — a nonlinear decoder for
  the structural prediction while the memory readout, the confidence gate
  and `scale_match` stay exactly as in Stage 7.5.

optionally L2-normalized (`normalize_pred`, legacy behaviour).

Relation-conditioned recurrence (Stage 12b, `relation_mode`):
by default the recurrent operator is relation-blind,
$W_{rec} = W_a \\odot S$, exactly as in Stages 4–13. With
`n_relations > 0` an optional relation pathway is ACTIVE: each call may
pass `rel_id` $r$ and the recurrent operator becomes a per-relation
$W_r$ (still topology-masked by $S$), parameterized by `relation_mode`:
- "full":     $W_r = S \\odot W^{rel}_r$ with a dense learned matrix per
  relation ($n_{rel} \\cdot n_g^2$ parameters — the full-rank reference).
- "factorized": $W_r = S \\odot (U \\,\\text{diag}(\\mathbf{v}_r) \\, V^\\top)$,
  rank $r_f =$ `rel_rank` — two shared factors $U, V \\in \\mathbb{R}^{n_g \\times r_f}$
  plus one $r_f$-vector per relation
  ($2 n_g r_f + n_{rel} r_f$ parameters, i.e. a Kronecker/modulation
  factorization of the relation operator).

With `n_relations == 0` (the default) the pathway does not exist: no
extra parameters, `rel_id` is ignored, and the forward numerics are
bit-identical to Stages 4–13. With the pathway active but `rel_id=None`
a step falls back to $W_a \\odot S$.

Stage-14 architectural flags (both default-off, state_dict keys and
default numerics unchanged):
- `g_top_k` (k-WTA on $g_t$): after the recurrent update only the $k$
  largest-magnitude state entries are kept (rest zeroed, masked
  gradient flow) and the state is renormalized to unit norm — sparsity
  of the STRUCTURAL state itself, not just the engram slots.
- `attractor_steps` (iterative attractor cleanup): `cleanup()` runs
  that many Modern-Hopfield updates through the bound engram to refine
  a predicted observation before the next hop of a model-chained
  rollout (0 → identity).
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
        readout_mode: Literal["fixed", "gated"] = "gated",
        scale_match: bool = False,
        proj_type: Literal["linear", "mlp"] = "linear",
        proj_hidden: int | None = None,
        engram_top_k: int | None = None,
        seed: int = 42,
        relation_mode: Literal["full", "factorized"] = "full",
        n_relations: int = 0,
        rel_rank: int = 64,
        attractor_steps: int = 0,
        g_top_k: int | None = None,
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
            memory_hint_weight: λ, weight of memory retrieval in prediction
                (only used by readout_mode="fixed").
            normalize_pred: L2-normalize the final prediction (legacy).
            readout_mode: "gated" (Stage 7.5) blends the projection and the
                memory recall with α = σ(γ_gate·(c − τ)); "fixed" uses
                x̂ = W_out·g + λ·mem (Stages 4–7 recipe).
            scale_match: rescale the memory term to ‖W_out·g‖ before it is
                blended (both readout modes). Stage 7.5 measured
                ‖W_out·g‖ ≈ 2.0–2.4 vs ‖mem‖ ≈ 0.4–0.5, i.e. the linear
                projection is 2–5× larger than the recall, so any weight
                < 1 leaves the blend projection-dominated — the actual
                dilution mechanism behind Stage 7's λ=0.25 collapse.
                With scale matching α (or λ) becomes a true mixing weight:
                α=0 → pure projection, α=1 → pure memory up to a positive
                scale (cosine Top-1 endpoints unchanged).
            proj_type: "linear" (Stages 4–7.5, `x_proj = W_out g`) or
                "mlp" (Stage 8): a compact 2-layer GELU head
                `Linear(n_g, h) → GELU → Linear(h, n_x)` that REPLACES
                W_out as the structural branch. The memory readout, the
                confidence gate and `scale_match` are unchanged, so the
                only difference between the two is how the structural
                channel is decoded.
            proj_hidden: hidden width h of the MLP branch (default
                `max(n_g // 2, n_x)`). Ignored by `proj_type="linear"`.
            engram_top_k: Stage 8 — attend only to the top-k engram slots
                at retrieval (`None` = every active slot, the exact
                Stage-3b..7.5 behaviour). Only used by
                `memory_type="engram"`; irrelevant for the Hebbian memory.
            seed: Random seed.
            relation_mode: Stage 12b — parameterization of the optional
                relation-conditioned recurrent operator $W_r$ (only used
                when `n_relations > 0`): "full" = one dense learned
                matrix per relation, "factorized" =
                $W_r = S \\odot (U \\,\\text{diag}(\\mathbf{v}_r) V^\\top)$
                of rank `rel_rank`. The default "full" with the default
                `n_relations=0` leaves the model EXACTLY as Stages 4–13
                (no relation parameters exist, `rel_id` is ignored).
            n_relations: Number of relations of the relation pathway;
                0 (default) = pathway inactive (legacy behaviour).
            rel_rank: $r_f$, rank of the factorized relation operator
                (ignored by `relation_mode="full"`).
            attractor_steps: Stage 14 — number of iterative Hopfield
                attractor updates applied by ``cleanup()`` to a predicted
                sensory vector before it is fed to the next hop of a
                model-chained rollout (0 = default: ``cleanup()`` is the
                identity, so Stages 4–13 inference is unchanged).
            g_top_k: Stage 14 — k-WTA activation sparsity on the
                recurrent state $g_t$ itself: after the recurrent update
                only the $k$ largest-magnitude entries are kept (the rest
                zeroed, masked gradient flow) and the state is
                renormalized to unit norm so ONLY the sparsity pattern
                changes. ``None`` (default) = dense state, exact Stages
                4–13 behaviour.
        """
        super().__init__()

        self.n_g = n_g
        self.n_x = n_x
        self.memory_type = memory_type
        self.bind_mode = bind_mode
        self.memory_hint_weight = memory_hint_weight
        self.normalize_pred = normalize_pred
        self.readout_mode = readout_mode
        self.scale_match = scale_match
        self.proj_type = proj_type
        self.engram_top_k = engram_top_k

        # Relation pathway (Stage 12b) — inactive when n_relations == 0
        if relation_mode not in ("full", "factorized"):
            raise ValueError(
                f"Unknown relation_mode: {relation_mode!r} "
                "(expected 'full' or 'factorized')"
            )
        if n_relations < 0:
            raise ValueError(f"n_relations must be >= 0, got {n_relations}")
        if rel_rank <= 0:
            raise ValueError(f"rel_rank must be > 0, got {rel_rank}")
        self.relation_mode = relation_mode
        self.n_relations = int(n_relations)
        self.rel_rank = int(rel_rank)

        # Stage-14 architectural flags — plain attributes (NOT parameters
        # or buffers), so state_dict keys are identical with or without
        # them and default models stay bit-identical to Stages 4–13.
        if attractor_steps < 0:
            raise ValueError(
                f"attractor_steps must be >= 0, got {attractor_steps}")
        if g_top_k is not None and int(g_top_k) < 1:
            raise ValueError(
                f"g_top_k must be >= 1 or None, got {g_top_k}")
        self.attractor_steps = int(attractor_steps)
        self.g_top_k = None if g_top_k is None else int(g_top_k)

        # Recurrent weights W_a
        self.W_a = nn.Parameter(torch.randn(n_g, n_g) * 0.1)

        # Input weights W_in: x -> g
        self.W_in = nn.Parameter(torch.randn(n_g, n_x) * 0.1)

        # Structural projection branch g -> x (Stage 8: linear or MLP).
        # The two are mutually exclusive so each arm carries exactly one
        # decoder — `project()` below hides the difference.
        if proj_type == "linear":
            self.W_out = nn.Parameter(torch.randn(n_x, n_g) * 0.1)
            self.proj_mlp = None
            self.proj_hidden = None
        elif proj_type == "mlp":
            h = int(proj_hidden) if proj_hidden else max(n_g // 2, n_x)
            self.proj_hidden = h
            self.W_out = None                    # replaced by the MLP head
            self.proj_mlp = nn.Sequential(
                nn.Linear(n_g, h),
                nn.GELU(),
                nn.Linear(h, n_x),
            )
        else:
            raise ValueError(
                f"Unknown proj_type: {proj_type!r} (expected 'linear' or 'mlp')"
            )

        # Topology mask (fixed, not learned). The dense fallback is a
        # NON-persistent buffer so `.to(device)` moves it on GPU runs
        # while state_dict keys stay identical to the CPU-era checkpoints.
        if topology_mask is not None:
            self.register_buffer("S", topology_mask)
        else:
            self.register_buffer("S", torch.ones(n_g, n_g,
                                                 dtype=torch.float32),
                                 persistent=False)

        # Relation-conditioned recurrent operators W_r (Stage 12b).
        # Inactive (n_relations == 0) → no parameters at all, so default
        # models keep the exact Stage 4–13 parameter set.
        if self.n_relations == 0:
            self.W_rel = None    # (n_rel, n_g, n_g) dense, mode "full"
            self.U = None        # (n_g, r_f) shared factor, mode "factorized"
            self.V = None        # (n_g, r_f) shared factor, mode "factorized"
            self.v_rel = None    # (n_rel, r_f) per-relation codes
        elif self.relation_mode == "full":
            self.W_rel = nn.Parameter(
                torch.randn(self.n_relations, n_g, n_g) * 0.1
            )
            self.U = None
            self.V = None
            self.v_rel = None
        else:  # factorized: W_r = S ⊙ (U diag(v_r) Vᵀ)
            self.W_rel = None
            self.U = nn.Parameter(torch.randn(n_g, self.rel_rank) * 0.1)
            self.V = nn.Parameter(torch.randn(n_g, self.rel_rank) * 0.1)
            self.v_rel = nn.Parameter(
                torch.randn(self.n_relations, self.rel_rank) * 0.1
            )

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

        # State (follows the parameter device: CPU by default, CUDA
        # after model.to("cuda") — numerics unchanged on CPU)
        self.g_t = torch.zeros(n_g, dtype=torch.float32,
                               device=self.W_a.device)
        self._prev_g: torch.Tensor | None = None

        # Confidence gate (Stage 7.5): α = σ(gate_gamma · (c − gate_tau)).
        # Registered for both readout modes so fixed/gated runs share an
        # identical parameter set (they are simply unused in "fixed").
        self.gate_gamma = nn.Parameter(torch.tensor(4.0))   # sharpness γ
        self.gate_tau = nn.Parameter(torch.tensor(0.5))     # threshold τ
        self.last_gate: torch.Tensor | None = None          # α of last predict
        self.last_confidence: torch.Tensor | None = None    # c of last predict
        self.last_scale_ratio: torch.Tensor | None = None   # ||p||/||m|| if scale_match

    def reset_state(self) -> None:
        """Reset the recurrent state g_t (and the pending successor key)."""
        self.g_t = torch.zeros(self.n_g, dtype=torch.float32,
                               device=self.W_a.device)
        self._prev_g = None

    def reset_memory(self) -> None:
        """Clear memory and state (call between independent runs)."""
        self.memory.reset()
        self.reset_state()

    def _recurrent_weight(self, rel_id: Any = None) -> torch.Tensor:
        """Masked recurrent operator for `rel_id`.

        Returns:
            (n_g, n_g) — or (B, n_g, n_g) if `rel_id` is a batched
            LongTensor — the topology-masked operator to apply to
            ``g_{t-1}``:
              * pathway inactive (``n_relations == 0``) or
                ``rel_id is None`` → ``W_a ⊙ S`` (Stage 4–13 operator,
                bit-identical);
              * ``relation_mode="full"`` → ``W_r = S ⊙ W_rel[r]``;
              * ``relation_mode="factorized"`` →
                ``W_r = S ⊙ (U diag(v_r) Vᵀ)``.
        """
        if self.n_relations == 0 or rel_id is None:
            return self.W_a * self.S
        if not torch.is_tensor(rel_id):
            rid = int(rel_id)
            if not 0 <= rid < self.n_relations:
                raise IndexError(
                    f"rel_id {rid} out of range [0, {self.n_relations})"
                )
            rel_id = rid
        elif rel_id.dim() == 0:
            rid = int(rel_id.item())
            if not 0 <= rid < self.n_relations:
                raise IndexError(
                    f"rel_id {rid} out of range [0, {self.n_relations})"
                )
        elif rel_id.numel() and int(rel_id.min()) < 0:
            raise IndexError(
                f"rel_id has negative entries: {int(rel_id.min())}"
            )
        if self.relation_mode == "full":
            return self.S * self.W_rel[rel_id]
        # factorized: S ⊙ (U diag(v_r) Vᵀ)
        v = self.v_rel[rel_id]                       # (r_f,) or (B, r_f)
        if v.dim() == 1:
            return self.S * ((self.U * v) @ self.V.T)
        return self.S * torch.einsum("ir,br,jr->bij", self.U, v, self.V)

    def relation_weight(self, rel_id: int) -> torch.Tensor:
        """Effective masked recurrent operator ``W_r`` for a relation.

        Public accessor used by tests/ablations; ``n_relations == 0``
        returns ``W_a ⊙ S`` (the legacy operator).
        """
        return self._recurrent_weight(rel_id)

    def relation_param_count(self) -> int:
        """Number of parameters held by the relation pathway (0 if off)."""
        if self.n_relations == 0:
            return 0
        if self.relation_mode == "full":
            return self.n_relations * self.n_g * self.n_g
        return (2 * self.n_g * self.rel_rank
                + self.n_relations * self.rel_rank)

    def _g_kwta(self, g: torch.Tensor) -> torch.Tensor:
        """Stage-14 k-WTA on the recurrent state: keep top-|g| entries.

        Masked-gradient flow: the binary mask multiplies the state, so
        silenced units receive exactly zero gradient (the top-k SELECTION
        is treated as a constant — no straight-through estimator needed).
        Works row-wise on (n_g,) or (B, n_g).
        """
        k = min(int(self.g_top_k), g.shape[-1])
        idx = g.abs().topk(k, dim=-1).indices
        mask = torch.zeros_like(g)
        mask.scatter_(-1, idx, 1.0)
        return g * mask

    def update_state(
        self, x_t: torch.Tensor, rel_id: Any = None
    ) -> torch.Tensor:
        """Update abstract state from observation.

        g_t = norm(W_r @ g_{t-1} + W_in @ x_t)

        where ``W_r`` is the relation-conditioned operator of
        ``_recurrent_weight(rel_id)`` — ``W_a ⊙ S`` whenever the
        relation pathway is inactive or ``rel_id`` is None.

        Stage 14 (`g_top_k` set): the normalized state is passed through
        k-WTA (top-|g| magnitudes kept, rest zeroed) and renormalized, so
        ``g_t`` is exactly k-sparse with the same unit scale as the dense
        default.

        Args:
            x_t: Observation, shape (n_x,) or (batch, n_x).
            rel_id: Optional relation id (int, scalar tensor, or a
                LongTensor of ids for the batched path). Ignored when
                the pathway is inactive.

        Returns:
            Updated abstract state g_t.
        """
        W_rec = self._recurrent_weight(rel_id)
        if x_t.dim() == 1:
            # Single sample
            recurrent = W_rec @ self.g_t
            input_drive = self.W_in @ x_t
            g_new = F.normalize(recurrent + input_drive, p=2, dim=-1)
            if self.g_top_k is not None:
                # Stage-14 entorhinal k-WTA: silence the non-winners,
                # then restore unit scale (only sparsity changes).
                g_new = F.normalize(self._g_kwta(g_new), p=2, dim=-1)
            self.g_t = g_new
        else:
            # Batch
            batch_size = x_t.shape[0]
            g_prev = self.g_t.unsqueeze(0).expand(batch_size, -1)
            if W_rec.dim() == 3:
                recurrent = torch.bmm(W_rec, g_prev.unsqueeze(-1)).squeeze(-1)
            else:
                recurrent = g_prev @ W_rec.T
            input_drive = x_t @ self.W_in.T
            g_new = F.normalize(recurrent + input_drive, p=2, dim=-1)
            if self.g_top_k is not None:
                g_new = F.normalize(self._g_kwta(g_new), p=2, dim=-1)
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

    def project(self, g_t: torch.Tensor) -> torch.Tensor:
        """Structural branch: decode g_t into an observation space vector.

        ``proj_type="linear"`` (Stages 4–7.5):  ``x = W_out g``
        ``proj_type="mlp"`` (Stage 8):          ``x = W_2·GELU(W_1 g + b_1) + b_2``

        Handles both a single vector ``(n_g,)`` and a batch ``(B, n_g)``.
        The returned tensor keeps the gradient so the branch trains end
        to end; only the memory readout is detached (see
        ``_retrieve_with_confidence``).

        Args:
            g_t: Abstract state(s), shape (n_g,) or (B, n_g).

        Returns:
            Projected vector(s), shape (n_x,) or (B, n_x).
        """
        if self.proj_type == "linear":
            if g_t.dim() == 1:
                return self.W_out @ g_t
            return g_t @ self.W_out.T
        # proj_type == "mlp":  Sequential handles (B, n_g) naturally.
        return self.proj_mlp(g_t)

    def predict_observation(
        self, g_t: torch.Tensor | None = None, x_t: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Predict next observation from current abstract state.

        readout_mode="gated" (default, Stage 7.5):
            α_t = σ(γ_gate · (c_t − τ)),  c_t = retrieval confidence
            x̂ = (1 − α_t) · project(g_t) + α_t · mem_t
        readout_mode="fixed" (Stages 4–7):
            x̂ = project(g_t) + λ · mem_t

        ``project(g_t)`` is ``W_out g_t`` for ``proj_type="linear"``
        (Stages 4–7.5) or the 2-layer GELU head for ``proj_type="mlp"``
        (Stage 8) — the readout logic below is identical for both.

        With ``scale_match=True`` the memory term is first rescaled to
        ‖project(g_t)‖ so the blend weight is a true mixing weight (the raw
        projection is 2–5× larger than the recall — see the constructor).

        The confidence c_t comes from the memory (no gradient — bindings
        are stored under no_grad), but γ_gate and τ are learnable: the
        gradient of the loss w.r.t. them flows through α_t, so the model
        learns where to place the trust threshold.

        Args:
            g_t: Optional override for abstract state.
            x_t: Current observation (needed for engram retrieval).

        Returns:
            Predicted observation, shape (n_x,) or (batch, n_x).
        """
        if g_t is None:
            g_t = self.g_t

        # Learned projection (differentiable) — linear or MLP per proj_type
        x_proj = self.project(g_t)

        # Memory retrieval + confidence (not differentiable through memory)
        x_mem, confidence = self._retrieve_with_confidence(g_t, x_t=x_t)

        # Optional scale match: ||mem|| -> ||project(g)|| so that the blend
        # weight controls the trade-off instead of the two channels' norms
        if self.scale_match:
            if x_proj.dim() == 1:
                ratio = (x_proj.norm() / x_mem.norm().clamp_min(1e-8))
            else:
                ratio = (x_proj.norm(dim=-1, keepdim=True)
                         / x_mem.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            x_mem = x_mem * ratio
            self.last_scale_ratio = ratio.detach()
        else:
            self.last_scale_ratio = torch.ones((), device=x_proj.device)

        if self.readout_mode == "gated":
            c = confidence.detach()
            alpha = torch.sigmoid(self.gate_gamma * (c - self.gate_tau))
            if alpha.dim() == 1:                 # batch: (B,) → (B, 1)
                alpha = alpha.unsqueeze(-1)
            x_pred = (1.0 - alpha) * x_proj + alpha * x_mem
            self.last_gate = alpha.detach()
        else:
            # Fixed λ blend (Stage 4–7 recipe)
            x_pred = x_proj + self.memory_hint_weight * x_mem
            self.last_gate = None

        self.last_confidence = (
            confidence.detach() if torch.is_tensor(confidence) else confidence
        )

        if self.normalize_pred:
            x_pred = F.normalize(x_pred, p=2, dim=-1)

        return x_pred

    def _retrieve_with_confidence(
        self, g_t: torch.Tensor | None = None, x_t: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Memory-only readout together with its retrieval confidence.

        Returns:
            (x_mem, confidence):
                x_mem: Retrieved observation, shape (n_x,) or (batch, n_x).
                confidence: c ∈ [0, 1] — peak Hopfield attention (engram)
                    or normalized query-key match strength (hebbian).
                    0 when the memory has nothing to return.
        """
        if g_t is None:
            g_t = self.g_t

        with torch.no_grad():
            if self.memory_type == "hebbian":
                return self.memory.retrieve(g_t.detach())

            if self.memory_type == "engram":
                tk = self.engram_top_k          # Stage 8: sparse top-k attention
                if self.bind_mode == "successor":
                    # Hetero-associative cue: [key ; zeros] → take value part
                    key = F.normalize(g_t.detach(), p=2, dim=-1)
                    cue = torch.cat(
                        [key, torch.zeros(self.n_x, dtype=key.dtype,
                                           device=key.device)]
                    )
                    x_mem, confidence = self.memory.retrieve(cue, top_k=tk)
                    return x_mem[self.n_g:], confidence
                if x_t is not None:
                    # Legacy: retrieve with the observation as cue
                    cue = x_t.detach()
                    if cue.dim() == 2:
                        cue = cue.mean(dim=0)
                    return self.memory.retrieve(cue, top_k=tk)
                return (
                    torch.zeros(self.n_x, dtype=g_t.dtype,
                                device=g_t.device),
                    torch.zeros((), dtype=g_t.dtype, device=g_t.device),
                )

            return (
                torch.zeros(self.n_x, dtype=g_t.dtype, device=g_t.device),
                torch.zeros((), dtype=g_t.dtype, device=g_t.device),
            )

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
            zeros if memory has nothing relevant to return. The matching
            confidence is available from ``predict_observation`` metadata
            (``confidence``) or via ``_retrieve_with_confidence``.
        """
        x_mem, _ = self._retrieve_with_confidence(g_t, x_t=x_t)
        return x_mem

    def cleanup(self, x: torch.Tensor,
                steps: int | None = None) -> torch.Tensor:
        """Stage-14 iterative attractor cleanup of a sensory vector.

        Runs ``steps`` Modern-Hopfield updates through the bound engram
        ($\\xi \\leftarrow E^\\top \\softmax(\\beta E \\xi)$ per update,
        i.e. ``EngramHopfield.retrieve`` iterated) to refine a predicted
        observation before it is fed to the next hop of a MODEL-CHAINED
        rollout — the multi-hop chaining fix: single-step drift that
        compounds across hops is pulled back toward the stored
        attractors before the argmax snaps it to a node.

        Args:
            x: sensory vector ``(n_x,)`` to refine.
            steps: number of attractor updates; defaults to
                ``self.attractor_steps``. 0 (the default) returns ``x``
                untouched — bit-exact Stages 4–13 behaviour.

        Returns:
            Refined vector ``(n_x,)``. With ``bind_mode="successor"`` the
            slots are hetero-associative ``[key; value]`` patterns, so
            the cue is seeded with a zero key and only the value part is
            returned (the key part is filled in by the attractor itself).
            An empty memory returns the input unchanged — a zero recall
            must not destroy the prediction.
        """
        n = self.attractor_steps if steps is None else int(steps)
        if n <= 0 or self.memory_type != "engram":
            return x
        if x.dim() != 1:
            raise ValueError(f"cleanup expects a 1-D vector, got {x.shape}")
        if self.bind_mode == "successor":
            xi = torch.cat([
                torch.zeros(self.n_g, dtype=x.dtype, device=x.device), x
            ])
        else:
            xi = x
        for _ in range(n):
            nxt, _conf = self.memory.retrieve(xi, top_k=self.engram_top_k)
            if not bool(torch.any(nxt)):     # no active slots → keep xi
                break
            xi = nxt
        if self.bind_mode == "successor":
            return xi[self.n_g:]
        return xi

    def forward(
        self, x_t: torch.Tensor, bind: bool = True, rel_id: Any = None
    ) -> TEMOutput:
        """Full TEM forward pass.

        1. Update state: g_t = f(g_{t-1}, x_t; rel_id)
        2. Bind memory: M_t = update(M_{t-1}, g_t, x_t)
        3. Predict: x_{t+1} = g(M_t, g_t)

        Args:
            x_t: Current observation, shape (n_x,) or (batch, n_x).
            bind: Whether to bind into memory.
            rel_id: Optional relation id for the Stage-12b relation
                pathway (ignored when `n_relations == 0`).

        Returns:
            TEMOutput with state, prediction, and metadata.
        """
        # Update state
        g_t = self.update_state(x_t, rel_id=rel_id)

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
            "readout_mode": self.readout_mode,
            "state_norm": torch.norm(g_t).item(),
            "has_topology_mask": self.S is not None and self.S.sum() < self.S.numel(),
            # Stage 12b: relation pathway status (inactive unless
            # n_relations > 0 AND rel_id was supplied for this step)
            "relation_mode": self.relation_mode,
            "relation_active": (
                self.n_relations > 0 and rel_id is not None
            ),
            # Stage 7.5: trust gate α (None in "fixed" mode) and the
            # retrieval confidence it is computed from
            "gate_alpha": self.last_gate,
            "confidence": self.last_confidence,
            "scale_ratio": (
                float(self.last_scale_ratio.reshape(-1)[0])
                if self.last_scale_ratio is not None else 1.0
            ),
        }

        return TEMOutput(
            g_t=g_t,
            x_pred=x_pred,
            metadata=metadata,
        )

    def compute_loss(
        self, x_t: torch.Tensor, x_target: torch.Tensor,
        rel_id: Any = None,
    ) -> torch.Tensor:
        """Compute prediction loss.

        Args:
            x_t: Current observation (for state update).
            x_target: Target observation to predict.
            rel_id: Optional relation id (Stage 12b pathway).

        Returns:
            MSE loss between prediction and target.
        """
        output = self.forward(x_t, bind=True, rel_id=rel_id)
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

    # === Test 7: Confidence-gated readout (Stage 7.5) ===
    print("\n--- Test 7: Confidence-gated readout ---")

    torch.manual_seed(0)
    seq = [torch.randn(n_x) for _ in range(8)]

    tem_g = TEMCore(n_g=n_g, n_x=n_x, memory_type="engram",
                    bind_mode="successor", readout_mode="gated",
                    normalize_pred=False)
    tem_f = TEMCore(n_g=n_g, n_x=n_x, memory_type="engram",
                    bind_mode="successor", readout_mode="fixed",
                    memory_hint_weight=0.25, normalize_pred=False)

    for m in (tem_g, tem_f):
        m.reset_state()
        for x in seq:
            m.forward(x, bind=True)

    out_g = tem_g.forward(seq[-1], bind=False)
    out_f = tem_f.forward(seq[-1], bind=False)

    print(f"  gated:  confidence={out_g.metadata['confidence'].item():.3f}, "
          f"α={out_g.metadata['gate_alpha'].item():.3f}")
    print(f"  fixed:  confidence={out_f.metadata['confidence'].item():.3f}, "
          f"α={out_f.metadata['gate_alpha']}")
    print(f"  learned gate scalars: γ={tem_g.gate_gamma.item():.3f}, "
          f"τ={tem_g.gate_tau.item():.3f}")

    diff = torch.norm(out_g.x_pred - out_f.x_pred).item()
    print(f"  ‖x̂_gated − x̂_fixed‖ = {diff:.4f} "
          f"{'✓ modes differ' if diff > 1e-6 else '✗ identical'}")

    # Gradient must reach the gate scalars (they learn where to threshold)
    tem_g.zero_grad()
    loss = F.mse_loss(out_g.x_pred, torch.randn(n_x))
    loss.backward()
    g_gamma = tem_g.gate_gamma.grad
    g_tau = tem_g.gate_tau.grad
    print(f"  ∂L/∂γ_gate = {g_gamma.item():+.6f}, "
          f"∂L/∂τ = {g_tau.item():+.6f} "
          f"{'✓' if g_gamma is not None and g_tau is not None else '✗'}")

    # Empty memory → confidence 0 → gate falls back to W_out·g
    tem_e = TEMCore(n_g=n_g, n_x=n_x, memory_type="engram",
                    bind_mode="successor", readout_mode="gated",
                    normalize_pred=False)
    out_e = tem_e.forward(seq[0], bind=False)
    alpha_e = out_e.metadata["gate_alpha"].item()
    print(f"  empty memory: confidence="
          f"{out_e.metadata['confidence'].item():.3f}, α={alpha_e:.3f} "
          f"{'✓ falls back to projection' if alpha_e < 0.6 else '✗'}")

    # === Test 8: scale_match (the Stage-7.5 dilution mechanism) ===
    print("\n--- Test 8: scale_match — ‖W_out·g‖ vs ‖mem‖ ---")

    tem_t = TEMCore(n_g=n_g, n_x=n_x, memory_type="engram",
                    bind_mode="successor", readout_mode="gated",
                    normalize_pred=False)
    tem_t.reset_state()
    for x in seq:
        tem_t.forward(x, bind=True)
    g_q = tem_t.g_t.clone()

    tem_t.scale_match = False
    x_raw = tem_t.predict_observation(g_q, x_t=seq[-1])
    ratio = float(
        (tem_t.W_out @ g_q).norm()
        / tem_t._retrieve_with_confidence(g_q, x_t=seq[-1])[0].norm())
    tem_t.scale_match = True
    x_sm = tem_t.predict_observation(g_q, x_t=seq[-1])

    print(f"  ‖W_out·g‖ / ‖mem‖ = {ratio:.2f}×  "
          f"({'projection dominates' if ratio > 1.5 else 'balanced'})")
    print(f"  metadata scale_ratio = "
          f"{tem_t.last_scale_ratio.item():.2f} "
          f"{'✓' if abs(tem_t.last_scale_ratio.item() - ratio) < 1e-4 else '✗'}")
    diff = torch.norm(x_raw - x_sm).item()
    print(f"  ‖x̂(scale_match) − x̂(raw)‖ = {diff:.4f} "
          f"{'✓ scale matching changes the blend' if diff > 1e-6 else '✗'}")
    # α = 1 endpoint: the rescaled memory term must have the projection's
    # norm, so the gate's top end is genuinely memory-dominant
    m_sm, _ = tem_t._retrieve_with_confidence(g_q, x_t=seq[-1])
    p_sm = tem_t.W_out @ g_q
    print(f"  ‖scaled mem‖ = {(m_sm * tem_t.last_scale_ratio).norm():.3f} "
          f"vs ‖p‖ = {p_sm.norm():.3f} "
          f"{'✓ endpoints match' if abs((m_sm * tem_t.last_scale_ratio).norm() - p_sm.norm()) < 1e-4 else '✗'}")

    # === Test 9: proj_type="mlp" (Stage 8 structural branch) ===
    print("\n--- Test 9: proj_type='mlp' — 2-layer GELU head ---")

    torch.manual_seed(0)
    tem_lin = TEMCore(n_g=n_g, n_x=n_x, memory_type="engram",
                      bind_mode="successor", readout_mode="gated",
                      scale_match=True, normalize_pred=False)
    tem_mlp = TEMCore(n_g=n_g, n_x=n_x, memory_type="engram",
                      bind_mode="successor", readout_mode="gated",
                      scale_match=True, normalize_pred=False,
                      proj_type="mlp")

    n_lin = sum(p.numel() for p in tem_lin.parameters())
    n_mlp = sum(p.numel() for p in tem_mlp.parameters())
    h_mlp = tem_mlp.proj_hidden
    n_mlp_head = n_g * h_mlp + h_mlp + h_mlp * n_x + n_x
    print(f"  params: linear={n_lin}, mlp={n_mlp} "
          f"(W_out={n_x * n_g} vs MLP head={n_mlp_head})")
    print(f"  proj_hidden = {tem_mlp.proj_hidden} "
          f"(default max(n_g//2, n_x))")
    print(f"  W_out is None: {tem_mlp.W_out is None} "
          f"{'✓' if tem_mlp.W_out is None else '✗'}")

    # Same forward recipe, different decoder: outputs must differ
    tem_lin.reset_state()
    tem_mlp.reset_state()
    for x in seq:
        tem_lin.forward(x, bind=True)
        tem_mlp.forward(x, bind=True)

    out_l = tem_lin.forward(seq[-1], bind=False)
    out_m = tem_mlp.forward(seq[-1], bind=False)
    diff = torch.norm(out_l.x_pred - out_m.x_pred).item()
    print(f"  ‖x̂_linear − x̂_mlp‖ = {diff:.4f} "
          f"{'✓ decoders differ' if diff > 1e-6 else '✗ identical'}")

    # Gradients must reach every MLP weight (and the gate stays intact)
    tem_mlp.zero_grad()
    loss = F.mse_loss(out_m.x_pred, torch.randn(n_x))
    loss.backward()
    grads = [p.grad for p in tem_mlp.proj_mlp.parameters()]
    all_grad = all(g is not None and torch.isfinite(g).all() for g in grads)
    gate_ok = (tem_mlp.gate_gamma.grad is not None
               and tem_mlp.gate_tau.grad is not None)
    print(f"  MLP weight grads finite & present: {all_grad} "
          f"{'✓' if all_grad else '✗'};  gate grads: {gate_ok} "
          f"{'✓' if gate_ok else '✗'}")

    # scale_match + MLP: the ratio must use the MLP's projection norm
    tem_mlp.scale_match = False
    p_mlp = tem_mlp.project(g_q)
    m_mlp, _ = tem_mlp._retrieve_with_confidence(g_q, x_t=seq[-1])
    ratio_mlp = float(p_mlp.norm() / m_mlp.norm().clamp_min(1e-8))
    tem_mlp.scale_match = True
    tem_mlp.predict_observation(g_q, x_t=seq[-1])
    print(f"  scale ratio metadata = "
          f"{tem_mlp.last_scale_ratio.item():.2f} vs "
          f"‖project(g)‖/‖mem‖ = {ratio_mlp:.2f} "
          f"{'✓' if abs(tem_mlp.last_scale_ratio.item() - ratio_mlp) < 1e-4 else '✗'}")

    # Default must stay linear (Stages 4–7.5 regression guard)
    print(f"  default proj_type = {TEMCore(n_g=n_g, n_x=n_x).proj_type} "
          f"{'✓' if TEMCore(n_g=n_g, n_x=n_x).proj_type == 'linear' else '✗'}")

    # === Test 10: relation pathway (Stage 12b relation_mode) ===
    print("\n--- Test 10: relation_mode — full vs factorized W_r ---")

    torch.manual_seed(0)
    n_rel, r_f = 6, 8

    # (a) Default model: pathway INACTIVE — no relation params, rel_id ignored
    tem_d1 = TEMCore(n_g=n_g, n_x=n_x, memory_type="hebbian", seed=7)
    sd = {k: v.clone() for k, v in tem_d1.state_dict().items()}
    tem_d2 = TEMCore(n_g=n_g, n_x=n_x, memory_type="hebbian", seed=7,
                     relation_mode="factorized", n_relations=0)
    keys_same = set(sd) == set(tem_d2.state_dict())
    if keys_same:
        tem_d2.load_state_dict(sd)          # identical weights
    x_q = torch.randn(n_x)
    tem_d1.reset_state()
    o_d1 = tem_d1.forward(x_q, bind=False, rel_id=3)   # rel_id must be ignored
    tem_d2.reset_state()
    o_d2 = tem_d2.forward(x_q, bind=False, rel_id=3)
    same = keys_same and torch.equal(o_d1.x_pred, o_d2.x_pred)
    rel_keys = [k for k in tem_d1.state_dict()
                if k.split(".")[0] in ("W_rel", "U", "V", "v_rel")]
    print(f"  default params: rel-pathway keys={rel_keys} "
          f"(0 expected) {'✓' if not rel_keys else '✗'}")
    print(f"  state_dict keys unchanged by relation args: "
          f"{'✓' if keys_same else '✗'};  rel_id ignored when inactive: "
          f"{'✓' if same else '✗'}")
    print(f"  relation_param_count() = {tem_d1.relation_param_count()} "
          f"{'✓' if tem_d1.relation_param_count() == 0 else '✗'}")

    # (b) Parameter counts: full = n_rel*n_g^2, factorized = 2*n_g*r_f + n_rel*r_f
    tem_full = TEMCore(n_g=n_g, n_x=n_x, memory_type="hebbian", seed=7,
                       relation_mode="full", n_relations=n_rel)
    tem_fact = TEMCore(n_g=n_g, n_x=n_x, memory_type="hebbian", seed=7,
                       relation_mode="factorized", n_relations=n_rel,
                       rel_rank=r_f)
    exp_full = n_rel * n_g * n_g
    exp_fact = 2 * n_g * r_f + n_rel * r_f
    print(f"  full:     relation params = {tem_full.relation_param_count()} "
          f"(expect {exp_full}) "
          f"{'✓' if tem_full.relation_param_count() == exp_full else '✗'}")
    print(f"  factorized: relation params = {tem_fact.relation_param_count()} "
          f"(expect {exp_fact}) "
          f"{'✓' if tem_fact.relation_param_count() == exp_fact else '✗'}")
    print(f"  compression = {exp_full / exp_fact:.1f}× "
          f"({'✓' if exp_full > exp_fact else '✗'})")

    # (c) W_r differs across relations and respects the topology mask
    S_t = torch.eye(n_g)
    for i in range(n_g):
        S_t[i, (i + 1) % n_g] = 1.0
        S_t[(i + 1) % n_g, i] = 1.0
    tem_m = TEMCore(n_g=n_g, n_x=n_x, memory_type="hebbian", seed=7,
                    topology_mask=S_t, relation_mode="factorized",
                    n_relations=n_rel, rel_rank=r_f)
    W0, W1 = tem_m.relation_weight(0), tem_m.relation_weight(1)
    diff_rel = torch.norm(W0 - W1).item()
    mask_ok = bool(((W0 * (1 - S_t)).abs().max() < 1e-6)
                   and ((W1 * (1 - S_t)).abs().max() < 1e-6))
    print(f"  ‖W_0 − W_1‖ = {diff_rel:.3f} "
          f"({'✓ relations differ' if diff_rel > 1e-4 else '✗ identical'})")
    print(f"  S-mask respected by W_r: {'✓' if mask_ok else '✗'}")
    # rel_id=None falls back to the legacy W_a ⊙ S operator
    W_none = tem_m._recurrent_weight(None)
    legacy = torch.equal(W_none, tem_m.W_a * tem_m.S)
    print(f"  rel_id=None → W_a ⊙ S fallback: {'✓' if legacy else '✗'}")

    # (d) Relation conditioning changes the state trajectory
    # (needs g_{t-1} ≠ 0 first: at t=0 the recurrent term is W_r @ 0 = 0)
    tem_fact.reset_state()
    tem_fact.forward(x_q, bind=False)              # warm-up: g ≠ 0
    g_r0 = tem_fact.update_state(x_q, rel_id=0).clone()
    tem_fact.reset_state()
    tem_fact.forward(x_q, bind=False)              # identical warm-up
    g_r1 = tem_fact.update_state(x_q, rel_id=1).clone()
    d_dyn = torch.norm(g_r0 - g_r1).item()
    print(f"  ‖g(rel=0) − g(rel=1)‖ = {d_dyn:.3f} "
          f"({'✓ dynamics relation-conditioned' if d_dyn > 1e-4 else '✗'})")

    # (e) Gradients reach the pathway factors (and only the active mode's)
    tem_fact.zero_grad()
    out_f = tem_fact.forward(x_q, bind=False, rel_id=2)
    F.mse_loss(out_f.x_pred, torch.randn(n_x)).backward()
    g_ok = all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in (tem_fact.U, tem_fact.V, tem_fact.v_rel)
    )
    print(f"  factorized grads (U, V, v_rel) finite & present: "
          f"{'✓' if g_ok else '✗'};  W_rel is None: {tem_fact.W_rel is None} "
          f"{'✓' if tem_fact.W_rel is None else '✗'}")
    tem_full.zero_grad()
    out_l = tem_full.forward(x_q, bind=False, rel_id=2)
    F.mse_loss(out_l.x_pred, torch.randn(n_x)).backward()
    gw_ok = (tem_full.W_rel.grad is not None
             and torch.isfinite(tem_full.W_rel.grad).all())
    print(f"  full-mode W_rel grad finite & present: "
          f"{'✓' if gw_ok else '✗'};  U is None: {tem_full.U is None} "
          f"{'✓' if tem_full.U is None else '✗'}")

    # (f) Batched rel_id path (B,) → (B, n_g, n_g) weights
    tem_b = TEMCore(n_g=n_g, n_x=n_x, memory_type="hebbian", seed=7,
                    relation_mode="factorized", n_relations=n_rel,
                    rel_rank=r_f)
    ids = torch.tensor([0, 1, 2, 3])
    W_b = tem_b._recurrent_weight(ids)
    per_row = all(
        torch.allclose(W_b[i], tem_b.relation_weight(int(ids[i])),
                       atol=1e-6) for i in range(len(ids))
    )
    print(f"  batched rel_id: W shape={tuple(W_b.shape)}, "
          f"row-consistent={'✓' if per_row else '✗'}")
    tem_b.reset_state()
    g_b = tem_b.update_state(torch.randn(4, n_x), rel_id=ids)
    print(f"  batched update_state → g shape={tuple(g_b.shape)} "
          f"{'✓' if g_b.shape == (n_g,) else '✗'}")

    # === Test 11: Stage-14 flags — attractor_steps + g_top_k ===
    print("\n--- Test 11: Stage-14 attractor_steps / g_top_k ---")

    # (a) zero-step default invariance: keys unchanged + forward bit-exact
    torch.manual_seed(0)
    tem_a = TEMCore(n_g=n_g, n_x=n_x, memory_type="engram",
                    bind_mode="successor", readout_mode="gated",
                    scale_match=True, normalize_pred=False, seed=3)
    torch.manual_seed(0)
    tem_b14 = TEMCore(n_g=n_g, n_x=n_x, memory_type="engram",
                      bind_mode="successor", readout_mode="gated",
                      scale_match=True, normalize_pred=False, seed=3,
                      attractor_steps=0, g_top_k=None)
    keys_same = set(tem_a.state_dict()) == set(tem_b14.state_dict())
    if keys_same:
        tem_b14.load_state_dict(tem_a.state_dict())     # identical weights
    seq14 = [torch.randn(n_x) for _ in range(6)]
    outs = []
    for m in (tem_a, tem_b14):
        m.reset_state()
        outs.append([m.forward(x, bind=True).x_pred.clone()
                     for x in seq14])
    bit_exact = keys_same and all(
        torch.equal(a, b) for a, b in zip(*outs))
    print(f"  default (attractor_steps=0, g_top_k=None) state_dict keys "
          f"unchanged: {'✓' if keys_same else '✗'};  forward bit-exact "
          f"vs no-flag model: {'✓' if bit_exact else '✗'}")
    # the flags must add NO parameters/buffers at all
    flag_keys = [k for k in tem_b14.state_dict()
                 if k.split(".")[0] in ("attractor_steps", "g_top_k")]
    print(f"  flags are plain attrs (not in state_dict): "
          f"{'✓' if not flag_keys else '✗'}")

    # (b) g_top_k: k-sparse unit state + gradient flow through the mask
    torch.manual_seed(0)
    tem_k = TEMCore(n_g=n_g, n_x=n_x, memory_type="engram",
                    bind_mode="successor", normalize_pred=False, seed=3,
                    g_top_k=8)
    tem_k.reset_state()
    for x in seq14:
        tem_k.forward(x, bind=True)
    g_k = tem_k.g_t
    nnz = int((g_k != 0).sum())
    print(f"  g_top_k=8 → nonzeros={nnz}, ‖g‖={g_k.norm():.4f} "
          f"{'✓' if nnz == 8 and abs(g_k.norm().item() - 1.0) < 1e-5 else '✗'}")
    tem_k.zero_grad()
    out_k = tem_k.forward(torch.randn(n_x), bind=False)
    F.mse_loss(out_k.x_pred, torch.randn(n_x)).backward()
    g_in = tem_k.W_in.grad
    grad_ok = (g_in is not None and torch.isfinite(g_in).all()
               and float(g_in.abs().sum()) > 0)
    print(f"  gradient flows to W_in through the mask "
          f"(finite & nonzero): {'✓' if grad_ok else '✗'}")
    # masked units really are silenced in the recurrent path too
    torch.manual_seed(0)
    tem_dense = TEMCore(n_g=n_g, n_x=n_x, memory_type="engram",
                        bind_mode="successor", normalize_pred=False, seed=3)
    tem_dense.reset_state()
    for x in seq14:
        tem_dense.forward(x, bind=True)
    g_dense = tem_dense.g_t
    diff = torch.norm(g_k - g_dense).item()
    print(f"  dense default keeps ~all units active "
          f"({int((g_dense != 0).sum())}/{n_g}) and differs from the "
          f"k-WTA state (‖Δg‖={diff:.3f}) "
          f"{'✓' if (g_dense != 0).sum() > 0.9 * n_g and diff > 1e-3 else '✗'}")
    # batched path: per-row k-sparse, mean still finite
    tem_k.reset_state()
    g_bk = tem_k.update_state(torch.randn(4, n_x))
    print(f"  batched g_top_k update → shape={tuple(g_bk.shape)}, finite="
          f"{bool(torch.isfinite(g_bk).all())} "
          f"{'✓' if g_bk.shape == (n_g,) else '✗'}")

    # (c) attractor cleanup: identity at 0 steps, refinement at 2
    torch.manual_seed(0)
    tem_ac = TEMCore(n_g=n_g, n_x=n_x, memory_type="engram",
                     bind_mode="successor", normalize_pred=False, seed=3,
                     attractor_steps=0)
    tem_ac.reset_memory()
    for x in seq14:
        tem_ac.forward(x, bind=True)
    x_cue = seq14[-1] + 0.3 * torch.randn(n_x)      # corrupted prediction
    x_id = tem_ac.cleanup(x_cue, steps=0)
    id_ok = torch.equal(x_id, x_cue)
    print(f"  cleanup(steps=0) is the identity (bit-exact): "
          f"{'✓' if id_ok else '✗'}")
    x_ref = tem_ac.cleanup(x_cue, steps=2)          # 2 attractor updates
    moved = (not torch.allclose(x_ref, x_cue)
             and bool(torch.isfinite(x_ref).all())
             and x_ref.shape == x_cue.shape)
    print(f"  cleanup(steps=2) refines the cue (‖Δ‖="
          f"{torch.norm(x_ref - x_cue):.3f}, finite, shape ok): "
          f"{'✓' if moved else '✗'}")
    # default model (attractor_steps=0): cleanup stays identity even
    # with a populated memory — Stages 4-13 inference unchanged
    x_def = tem_ac.cleanup(x_cue)                   # attr is still 0
    print(f"  default attractor_steps=0 → cleanup(x) == x: "
          f"{'✓' if torch.equal(x_def, x_cue) else '✗'}")
    # iterated cleanup actually moves toward the stored attractor
    # (cosine to the clean successor observation must not get worse by
    # much; and repeated application converges)
    x2 = tem_ac.cleanup(x_ref, steps=2)
    conv = torch.norm(x2 - x_ref).item() <= torch.norm(x_ref - x_cue).item() + 1e-6
    print(f"  further updates contract toward a fixed point "
          f"(‖x2−x_ref‖={torch.norm(x2 - x_ref):.3f} ≤ "
          f"‖x_ref−cue‖): {'✓' if conv else '✗'}")
    print(f"  (relation_mode covered by Test 10 ✓; attractor/g_top_k "
          f"validation complete)")

    print("\nDemo complete.")
