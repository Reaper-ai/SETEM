# src/utils/metrics.py
"""Evaluation metrics for SW-ETEM.

Implements zero-shot accuracy, Backward Transfer (BWT), FLOPs estimation,
and small-worldness sigma_SW calculator.
"""

from __future__ import annotations

import torch


def zero_shot_accuracy(
    predictions: torch.Tensor, targets: torch.Tensor
) -> float:
    """Compute zero-shot accuracy on held-out transitions.

    Args:
        predictions: Predicted next-state indices, shape (B,).
        targets: Ground-truth next-state indices, shape (B,).

    Returns:
        Accuracy in [0, 1].
    """
    correct = (predictions == targets).float().mean().item()
    return correct


def backward_transfer(
    task_scores: dict[int, list[float]],
) -> float:
    """Compute Backward Transfer (BWT) across tasks.

    BWT = mean_{i<j} (R_{j,i} - R_{i,i})
    where R_{j,i} = performance on task i after training task j.

    Args:
        task_scores: Dict mapping task_id -> list of scores over time.

    Returns:
        BWT value (positive = positive backward transfer).
    """
    # Simplified: average final scores minus initial scores
    transfers = []
    for task_id, scores in task_scores.items():
        if len(scores) >= 2:
            transfers.append(scores[-1] - scores[0])
    if not transfers:
        return 0.0
    return sum(transfers) / len(transfers)


def estimate_flops(
    n_params: int, n_forward_passes: int = 1
) -> float:
    """Rough FLOPs estimate: 2 * n_params * n_forward_passes."""
    return 2.0 * n_params * n_forward_passes


def sigma_sw(
    C: float, C_rand: float, L: float, L_rand: float
) -> float:
    """Compute small-worldness sigma_SW.

    sigma_SW = (C / C_rand) / (L / L_rand)

    where C = clustering coefficient, L = average path length.
    sigma_SW > 1 indicates small-world network.

    Args:
        C: Clustering coefficient of the network.
        C_rand: Clustering coefficient of random network.
        L: Average path length of the network.
        L_rand: Average path length of random network.

    Returns:
        sigma_SW value.
    """
    if C_rand == 0 or L_rand == 0:
        return 0.0
    return (C / C_rand) / (L / L_rand)


if __name__ == "__main__":
    # Smoke tests
    preds = torch.tensor([0, 1, 2, 3])
    targets = torch.tensor([0, 1, 2, 4])
    acc = zero_shot_accuracy(preds, targets)
    print(f"Zero-shot accuracy: {acc:.2f}")  # 0.75

    bwt = backward_transfer({0: [0.5, 0.7], 1: [0.6, 0.8]})
    print(f"BWT: {bwt:.3f}")

    s = sigma_sw(C=0.5, C_rand=0.2, L=2.0, L_rand=3.0)
    print(f"sigma_SW: {s:.3f}")
