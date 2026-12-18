# src/memory/engram_hopfield.py
"""Sparse Engram Attractor Memory (k-WTA + Modern Hopfield) for SW-ETEM.

Replaces TEM's transient Hebbian matrix with:
1. k-Winner-Take-All (k-WTA) sparse engram allocation
2. Modern Hopfield prototype slots E ∈ R^{N_E × n_p} for continual retention

Math
----
k-WTA sparsification:
$$\\text{kWTA}(\\mathbf{v}) = \\mathbf{v} \\odot \\mathbb{1}[\\text{rank}(v_i) \\leq k]$$

Modern Hopfield update (Deng et al., 2020):
$$\\mathbf{\\xi}^{(t+1)} = E^\\top \\text{softmax}(\\beta E \\mathbf{\\xi}^{(t)})$$

where E ∈ R^{N_E × n_p} is the prototype/engram matrix, β is inverse temperature.

Pattern completion:
$$\\hat{\\mathbf{x}} = \\text{softmax}(\\beta E \\mathbf{g})$$

Retrieval confidence (Stage 7.5 gating signal):
$$c = \\max_i \\text{softmax}(\\beta_H E \\tilde{\\mathbf{q}})_i \\in [0, 1]$$

i.e. the peak of the attention distribution: 1 = one slot dominates the
recall, 1/N_active = every active slot matches equally (ambiguous).

Continual learning: new experiences allocate sparse engram slots via k-WTA,
preserving old memories while adding new ones (no catastrophic forgetting).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F


@dataclass
class EngramState:
    """Container for engram memory state."""

    E: torch.Tensor                        # (N_E, n_p) prototype slots
    active_mask: torch.Tensor              # (N_E,) which slots are active
    slot_ages: torch.Tensor                # (N_E,) how many steps since last update
    slot_counts: torch.Tensor              # (N_E,) how many times updated
    step: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


def kwta(v: torch.Tensor, k: int) -> torch.Tensor:
    """k-Winner-Take-All sparsification.

    Keeps top-k values, zeros out the rest.

    Args:
        v: Input tensor, shape (..., n).
        k: Number of winners to keep.

    Returns:
        Sparsified tensor with only top-k values preserved.
    """
    if k <= 0:
        return torch.zeros_like(v)

    n = v.shape[-1]
    k = min(k, n)

    # Get indices of top-k values
    topk_vals, topk_idx = torch.topk(v, k, dim=-1)

    # Create mask
    mask = torch.zeros_like(v)
    mask.scatter_(-1, topk_idx, 1.0)

    return v * mask


class EngramHopfield:
    """k-WTA + Modern Hopfield engram memory for continual learning."""

    def __init__(
        self,
        n_slots: int,
        n_p: int,
        k_wta: int = 4,
        beta: float = 10.0,
        lr: float = 0.1,
        age_decay: float = 0.99,
        similarity_threshold: float = 0.5,
        seed: int = 42,
    ) -> None:
        """
        Args:
            n_slots: Number of engram prototype slots N_E.
            n_p: Dimensionality of each slot n_p.
            k_wta: Number of winners in k-WTA (sparsity control).
            beta: Inverse temperature for Modern Hopfield attention.
            lr: Learning rate for slot updates.
            age_decay: Decay factor for slot ages (relevance scoring).
            similarity_threshold: Minimum similarity to update existing slot.
            seed: Random seed.
        """
        self.n_slots = n_slots
        self.n_p = n_p
        self.k_wta = k_wta
        self.beta = beta
        self.lr = lr
        self.age_decay = age_decay
        self.similarity_threshold = similarity_threshold

        # Initialize prototype slots
        torch.manual_seed(seed)
        self.E = torch.randn(n_slots, n_p) * 0.1
        self.active_mask = torch.zeros(n_slots, dtype=torch.bool)
        self.slot_ages = torch.zeros(n_slots, dtype=torch.float32)
        self.slot_counts = torch.zeros(n_slots, dtype=torch.float32)
        self.step = 0

    def to(self, device) -> "EngramHopfield":
        """Move slot state to `device` (GPU runs; no-op on CPU)."""
        self.E = self.E.to(device)
        self.active_mask = self.active_mask.to(device)
        self.slot_ages = self.slot_ages.to(device)
        self.slot_counts = self.slot_counts.to(device)
        return self

    def _compute_relevance(self) -> torch.Tensor:
        """Compute relevance score for each slot (higher = more relevant).

        Combines activation, recency, and usage frequency:
        relevance_i = active_i * exp(-age_decay * age_i) * (1 + log(1 + count_i))
        """
        relevance = (
            self.active_mask.float()
            * torch.exp(-self.age_decay * self.slot_ages)
            * (1.0 + torch.log1p(self.slot_counts))
        )
        return relevance

    def allocate(self, pattern: torch.Tensor) -> torch.Tensor:
        """Allocate a new pattern to engram slots via k-WTA.

        1. Compute relevance scores for all slots
        2. Find slots with high similarity to pattern
        3. Update similar slots OR allocate to new slots

        Args:
            pattern: Input pattern, shape (n_p,).

        Returns:
            Updated prototype matrix E.
        """
        if pattern.dim() != 1:
            raise ValueError(f"Expected 1D pattern, got {pattern.shape}")

        # Normalize pattern
        pattern_norm = F.normalize(pattern, p=2, dim=-1)

        # Compute similarity to all active slots
        if self.active_mask.any():
            active_indices = torch.where(self.active_mask)[0]
            active_E = self.E[active_indices]
            similarities = F.cosine_similarity(
                active_E, pattern_norm.unsqueeze(0), dim=-1
            )

            # Find slots above threshold
            above_threshold = similarities > self.similarity_threshold

            if above_threshold.any():
                # Update the most similar slot
                best_idx_in_active = similarities[above_threshold].argmax()
                best_slot = active_indices[above_threshold][best_idx_in_active]

                # Update existing slot
                self.E[best_slot] = (
                    (1 - self.lr) * self.E[best_slot]
                    + self.lr * pattern_norm
                )
                self.slot_ages[best_slot] = 0.0
                self.slot_counts[best_slot] += 1.0
            else:
                # No similar slot found — allocate to least relevant inactive or active slot
                relevance = self._compute_relevance()

                # Prefer inactive slots
                inactive_indices = torch.where(~self.active_mask)[0]
                if len(inactive_indices) > 0:
                    # Use slot with lowest count among inactive
                    inactive_counts = self.slot_counts[inactive_indices]
                    best_slot = inactive_indices[inactive_counts.argmin()]
                else:
                    # All active — use least relevant
                    best_slot = relevance.argmin()

                # Initialize new slot
                self.E[best_slot] = pattern_norm.clone()
                self.active_mask[best_slot] = True
                self.slot_ages[best_slot] = 0.0
                self.slot_counts[best_slot] = 1.0
        else:
            # First allocation — use slot 0
            self.E[0] = pattern_norm.clone()
            self.active_mask[0] = True
            self.slot_ages[0] = 0.0
            self.slot_counts[0] = 1.0

        # Age all other slots
        self.slot_ages += 1.0
        self.step += 1

        return self.E

    def retrieve(
        self, cue: torch.Tensor, top_k: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retrieve pattern from cue via Modern Hopfield attention.

        Pattern completion:
        \\hat{x} = softmax(β E^T · E · cue) weighted sum of slots

        Args:
            cue: Query pattern, shape (n_p,).
            top_k: If given (Stage 8, `engram_top_k`), restrict the soft
                attention to the `top_k` best-matching active slots and
                renormalize. A 128-slot memory otherwise averages the
                recall over every active prototype, which blurs the value
                with weakly matching slots; the top-k cut keeps the
                strongest matches and sharpens the confidence (max
                attention over the restricted set, still ∈ [0, 1]).
                ``None`` (default) = attention over all active slots,
                the exact Stage-3b..7.5 behaviour.

        Returns:
            (retrieved, confidence):
                retrieved: Retrieved pattern, shape (n_p,).
                confidence: max attention weight
                    max_i softmax(β_H E q̃)_i ∈ [0, 1] — how sharply the
                    slot population locks onto this cue. 1.0 = a single
                    slot dominates (certain recall); → 1/N_active when
                    all slots match equally (ambiguous / no match);
                    0.0 when no slot is active (empty memory).
        """
        if cue.dim() != 1:
            raise ValueError(f"Expected 1D cue, got {cue.shape}")

        # Only use active slots
        active_indices = torch.where(self.active_mask)[0]
        if len(active_indices) == 0:
            return (torch.zeros(self.n_p, device=self.E.device),
                    torch.zeros((), device=self.E.device))

        active_E = self.E[active_indices]

        # Normalize cue
        cue_norm = F.normalize(cue, p=2, dim=-1)

        # Compute similarity (attention scores)
        similarities = F.cosine_similarity(
            active_E, cue_norm.unsqueeze(0), dim=-1
        )

        if top_k is not None and int(top_k) < similarities.numel():
            # Stage 8: sparse (top-k) attention over the best matches only
            k = max(int(top_k), 1)
            top_vals, top_idx = similarities.topk(k)
            attn = F.softmax(self.beta * top_vals, dim=-1)
            retrieved = attn @ active_E[top_idx]
            confidence = attn.max()
            return retrieved, confidence

        # Softmax attention with temperature
        attn = F.softmax(self.beta * similarities, dim=-1)

        # Weighted sum of active slots
        retrieved = attn @ active_E

        # Confidence = sharpness of the attention distribution
        confidence = attn.max()

        return retrieved, confidence

    def pattern_completion(
        self, partial_cue: torch.Tensor, n_iterations: int = 10
    ) -> torch.Tensor:
        """Iterative pattern completion (Modern Hopfield dynamics).

        \\xi^{(t+1)} = E^T softmax(β E \\xi^{(t)})

        Args:
            partial_cue: Partial/corrupted pattern, shape (n_p,).
            n_iterations: Number of refinement iterations.

        Returns:
            Completed pattern, shape (n_p,).
        """
        xi = partial_cue.clone()

        active_indices = torch.where(self.active_mask)[0]
        if len(active_indices) == 0:
            return xi

        active_E = self.E[active_indices]

        for _ in range(n_iterations):
            # Normalize current estimate
            xi_norm = F.normalize(xi, p=2, dim=-1)

            # Attention over slots
            similarities = F.cosine_similarity(
                active_E, xi_norm.unsqueeze(0), dim=-1
            )
            attn = F.softmax(self.beta * similarities, dim=-1)

            # Update
            xi_new = attn @ active_E

            # Check convergence
            if torch.norm(xi_new - xi) < 1e-5:
                break
            xi = xi_new

        return xi

    def get_state(self) -> EngramState:
        """Get current memory state snapshot."""
        return EngramState(
            E=self.E.clone(),
            active_mask=self.active_mask.clone(),
            slot_ages=self.slot_ages.clone(),
            slot_counts=self.slot_counts.clone(),
            step=self.step,
            metadata={
                "n_slots": self.n_slots,
                "n_p": self.n_p,
                "k_wta": self.k_wta,
                "beta": self.beta,
                "n_active": self.active_mask.sum().item(),
                "active_fraction": (
                    self.active_mask.float().mean().item()
                ),
                "total_updates": self.slot_counts.sum().item(),
            },
        )

    def reset(self) -> None:
        """Clear all engram slots."""
        self.E = torch.randn(self.n_slots, self.n_p,
                             device=self.E.device) * 0.1
        self.active_mask.zero_()
        self.slot_ages.zero_()
        self.slot_counts.zero_()
        self.step = 0


if __name__ == "__main__":
    # Standalone demo
    print("=" * 60)
    print("Engram Hopfield Memory — Standalone Demo")
    print("=" * 60)

    torch.manual_seed(42)

    n_slots = 32
    n_p = 16
    k_wta = 4
    beta = 10.0

    mem = EngramHopfield(
        n_slots=n_slots, n_p=n_p, k_wta=k_wta, beta=beta
    )

    # === Test 1: Single allocation ===
    print("\n--- Test 1: Single allocation ---")

    pattern1 = torch.randn(n_p)
    mem.allocate(pattern1)

    state = mem.get_state()
    print(f"  Active slots: {state.metadata['n_active']}")
    print(f"  Active fraction: {state.metadata['active_fraction']:.3f}")
    print(f"  Total updates: {state.metadata['total_updates']}")

    # === Test 2: Multiple allocations ===
    print("\n--- Test 2: Multiple allocations (5 patterns) ---")

    patterns = [torch.randn(n_p) for _ in range(5)]

    for i, p in enumerate(patterns):
        mem.allocate(p)
        state = mem.get_state()
        print(f"  After pattern {i}: active={state.metadata['n_active']}, "
              f"updates={state.metadata['total_updates']:.0f}")

    # === Test 3: Retrieval quality ===
    print("\n--- Test 3: Retrieval quality ---")

    retrieval_sims = []
    for i, p in enumerate(patterns):
        retrieved, conf = mem.retrieve(p)
        sim = F.cosine_similarity(
            p.unsqueeze(0), retrieved.unsqueeze(0)
        ).item()
        retrieval_sims.append(sim)
        print(f"  Pattern {i}: cos = {sim:.3f}, confidence = {conf.item():.3f}")

    avg_retrieval = sum(retrieval_sims) / len(retrieval_sims)
    print(f"  Average: {avg_retrieval:.3f}")

    # === Test 4: Pattern completion from noise ===
    print("\n--- Test 4: Pattern completion from noise ---")

    target = patterns[0]
    noise_level = 0.5
    noisy = target + noise_level * torch.randn(n_p)

    completed = mem.pattern_completion(noisy, n_iterations=10)

    sim_noisy = F.cosine_similarity(
        target.unsqueeze(0), noisy.unsqueeze(0)
    ).item()
    sim_completed = F.cosine_similarity(
        target.unsqueeze(0), completed.unsqueeze(0)
    ).item()

    print(f"  Noisy input cos:     {sim_noisy:.3f}")
    print(f"  Completed cos:       {sim_completed:.3f}")
    print(f"  Improvement:         {sim_completed - sim_noisy:+.3f}")

    # === Test 5: Continual learning (no catastrophic forgetting) ===
    print("\n--- Test 5: Continual learning test ---")

    mem2 = EngramHopfield(
        n_slots=n_slots, n_p=n_p, k_wta=k_wta, beta=beta
    )

    # Phase 1: Learn environment A
    env_a_patterns = [torch.randn(n_p) for _ in range(3)]
    for p in env_a_patterns:
        mem2.allocate(p)

    # Phase 2: Learn environment B (should not destroy A)
    env_b_patterns = [torch.randn(n_p) for _ in range(3)]
    for p in env_b_patterns:
        mem2.allocate(p)

    # Check retention of environment A
    print("  Environment A retention after learning B:")
    env_a_sims = []
    for i, p in enumerate(env_a_patterns):
        retrieved, conf = mem2.retrieve(p)
        sim = F.cosine_similarity(
            p.unsqueeze(0), retrieved.unsqueeze(0)
        ).item()
        env_a_sims.append(sim)
        print(f"    Pattern {i}: cos = {sim:.3f}, confidence = {conf.item():.3f}")

    print("  Environment B retrieval:")
    env_b_sims = []
    for i, p in enumerate(env_b_patterns):
        retrieved, conf = mem2.retrieve(p)
        sim = F.cosine_similarity(
            p.unsqueeze(0), retrieved.unsqueeze(0)
        ).item()
        env_b_sims.append(sim)
        print(f"    Pattern {i}: cos = {sim:.3f}, confidence = {conf.item():.3f}")

    avg_a = sum(env_a_sims) / len(env_a_sims)
    avg_b = sum(env_b_sims) / len(env_b_sims)
    print(f"  Avg Env A retention: {avg_a:.3f}")
    print(f"  Avg Env B retrieval: {avg_b:.3f}")

    # === Test 6: k-WTA effect ===
    print("\n--- Test 6: Effect of k (sparsity) ---")

    for k in [1, 2, 4, 8, 16]:
        mem_k = EngramHopfield(
            n_slots=n_slots, n_p=n_p, k_wta=k, beta=beta
        )

        # Allocate 5 patterns
        for p in patterns:
            mem_k.allocate(p)

        state = mem_k.get_state()

        # Check retrieval
        sims_k = []
        confs_k = []
        for p in patterns:
            retrieved, conf = mem_k.retrieve(p)
            sim = F.cosine_similarity(
                p.unsqueeze(0), retrieved.unsqueeze(0)
            ).item()
            sims_k.append(sim)
            confs_k.append(conf.item())

        avg_sim_k = sum(sims_k) / len(sims_k)
        avg_conf_k = sum(confs_k) / len(confs_k)

        print(f"  k={k:2d}: active={state.metadata['n_active']:2d}, "
              f"avg_retrieval={avg_sim_k:.3f}, avg_confidence={avg_conf_k:.3f}")

    # === Test 7: Confidence discriminates match vs mismatch ===
    print("\n--- Test 7: Retrieval confidence (match vs mismatch) ---")

    mem_c = EngramHopfield(n_slots=n_slots, n_p=n_p, k_wta=k_wta, beta=beta)
    target_p = torch.randn(n_p)
    for p in [target_p] + [torch.randn(n_p) for _ in range(3)]:
        mem_c.allocate(p)

    _, c_match = mem_c.retrieve(target_p)
    _, c_noise = mem_c.retrieve(torch.randn(n_p))
    print(f"  Match cue:   confidence = {c_match.item():.3f}")
    print(f"  Random cue:  confidence = {c_noise.item():.3f}")
    print("  ✓ discriminates" if c_match > c_noise
          else "  ✗ does not discriminate")

    # Empty memory must report zero confidence (not a fake 1.0)
    mem_empty = EngramHopfield(n_slots=n_slots, n_p=n_p)
    _, c_empty = mem_empty.retrieve(target_p)
    print(f"  Empty memory: confidence = {c_empty.item():.3f} "
          f"{'✓' if c_empty.item() == 0.0 else '✗'}")

    # === Test 8: top-k retrieval (Stage 8 engram_top_k) ===
    print("\n--- Test 8: top-k attention retrieval (engram_top_k) ---")

    mem_tk = EngramHopfield(n_slots=8, n_p=n_p, beta=beta)
    target_tk = torch.randn(n_p)
    for p in [target_tk] + [torch.randn(n_p) for _ in range(5)]:
        mem_tk.allocate(p)

    x_all, c_all = mem_tk.retrieve(target_tk)             # all active slots
    x_top, c_top = mem_tk.retrieve(target_tk, top_k=2)    # best 2 slots
    x_few, c_few = mem_tk.retrieve(target_tk, top_k=1)    # single best slot

    cos_all = F.cosine_similarity(x_all[None], target_tk[None]).item()
    cos_top = F.cosine_similarity(x_top[None], target_tk[None]).item()
    cos_few = F.cosine_similarity(x_few[None], target_tk[None]).item()

    print(f"  slots active = {int(mem_tk.active_mask.sum())}, "
          f"cue = stored pattern")
    print(f"  top_k=None: cos={cos_all:.3f}  conf={c_all.item():.3f}")
    print(f"  top_k=2   : cos={cos_top:.3f}  conf={c_top.item():.3f}")
    print(f"  top_k=1   : cos={cos_few:.3f}  conf={c_few.item():.3f}")

    ok_shape = x_top.shape == target_tk.shape
    # restricting attention can only sharpen the max-attention confidence
    ok_sharp = c_top.item() >= c_all.item() - 1e-6
    # the restricted recall still points at the cued pattern
    ok_match = cos_top > 0.5 and cos_few > 0.5
    # and it is genuinely a different (sharper) weighted sum
    ok_diff = not torch.allclose(x_top, x_all)
    for flag, msg in [(ok_shape, "shape preserved"),
                      (ok_sharp, "top-k confidence ≥ full confidence"),
                      (ok_match, "top-k recall still matches the cue"),
                      (ok_diff, "top-k recall differs from full attention")]:
        print(f"  {'✓' if flag else '✗'} {msg}")

    # Default must stay the legacy behaviour (all active slots)
    x_default, c_default = mem_tk.retrieve(target_tk)
    ok_default = (torch.allclose(x_default, x_all)
                  and torch.allclose(c_default, c_all))
    print(f"  {'✓' if ok_default else '✗'} default top_k=None == "
          f"Stage-3b..7.5 behaviour")

    print("\nDemo complete.")
