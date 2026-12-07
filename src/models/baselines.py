# src/models/baselines.py
"""GRU and Transformer baselines for SW-ETEM comparison.

Provides standard sequence models to compare against TEM:
- GRU: Gated Recurrent Unit (compact, effective for sequences)
- Transformer: Self-attention based (parallel, long-range dependencies)

Math
----
GRU update:
$$\\mathbf{z}_t = \\sigma(W_z [\\mathbf{h}_{t-1}, \\mathbf{x}_t])$$
$$\\mathbf{r}_t = \\sigma(W_r [\\mathbf{h}_{t-1}, \\mathbf{x}_t])$$
$$\\tilde{\\mathbf{h}}_t = \\tanh(W_h [\\mathbf{r}_t \\odot \\mathbf{h}_{t-1}, \\mathbf{x}_t])$$
$$\\mathbf{h}_t = (1 - \\mathbf{z}_t) \\odot \\mathbf{h}_{t-1} + \\mathbf{z}_t \\odot \\tilde{\\mathbf{h}}_t$$

Transformer attention:
$$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right) V$$
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any

if "." not in sys.path:
    sys.path.insert(0, ".")

import torch
import torch.nn as nn
import torch.nn.functional as F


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
            1, batch_size, self.hidden_dim, dtype=torch.float32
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

    print("\nDemo complete.")
