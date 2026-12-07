# src/utils/metrics.py
"""Evaluation metrics for SW-ETEM.

Implements zero-shot accuracy, Backward Transfer (BWT), FLOPs estimation,
and the three small-worldness metrics: sigma_SW, omega, SWI.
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


def omega(
    L: float, L_rand: float, C: float, C_latt: float
) -> float:
    """Compute Telesford's small-world coefficient omega.

    omega = L_rand / L - C / C_latt

    L and C are the path length and clustering of the network under test,
    L_rand is the path length of an equivalent *random* network and C_latt
    is the clustering of an equivalent *lattice* network.

    omega ∈ [-1, 1]:
        ≈ -1 lattice-like, ≈ 0 small-world, ≈ +1 random-like.
        The small-world region is approximately [-0.5, 0.5].

    Args:
        L: Average path length of the network.
        L_rand: Average path length of the random control.
        C: Clustering coefficient of the network.
        C_latt: Clustering coefficient of the lattice control.

    Returns:
        omega clipped to [-1, 1].
    """
    if L == 0 or L == float("inf") or L_rand == float("inf") or C_latt == 0:
        return 0.0
    value = (L_rand / L) - (C / C_latt)
    return max(-1.0, min(1.0, value))


def swi(
    L: float,
    L_latt: float,
    L_rand: float,
    C: float,
    C_rand: float,
    C_latt: float,
) -> float:
    """Compute Neal's Small-World Index (SWI), bounded in [0, 1].

    SWI = t_L * t_C
        t_L = clip((L - L_latt) / (L_rand - L_latt), 0, 1)
        t_C = clip((C - C_rand) / (C_latt - C_rand), 0, 1)

    SWI = 1 for an ideal small-world network (random-like path length and
    lattice-like clustering simultaneously); SWI = 0 for a pure lattice or
    a pure random graph.

    Args:
        L, L_latt, L_rand: path length of test / lattice / random networks.
        C, C_rand, C_latt: clustering of test / random / lattice networks.

    Returns:
        SWI in [0, 1].
    """
    t_L = 0.0 if L_rand == L_latt else (L - L_latt) / (L_rand - L_latt)
    t_C = 0.0 if C_latt == C_rand else (C - C_rand) / (C_latt - C_rand)
    t_L = max(0.0, min(1.0, t_L))
    t_C = max(0.0, min(1.0, t_C))
    return t_L * t_C


if __name__ == "__main__":
    # Smoke tests
    preds = torch.tensor([0, 1, 2, 3])
    targets = torch.tensor([0, 1, 2, 4])
    acc = zero_shot_accuracy(preds, targets)
    print(f"Zero-shot accuracy: {acc:.2f}")  # 0.75

    bwt = backward_transfer({0: [0.5, 0.7], 1: [0.6, 0.8]})
    print(f"BWT: {bwt:.3f}")

    s = sigma_sw(C=0.5, C_rand=0.2, L=2.0, L_rand=3.0)
    print(f"sigma_SW: {s:.3f}")  # (0.5/0.2)/(2/3) = 3.75

    # Lattice-like: long L, high C  -> omega -> -1, SWI -> 0
    w_lat = omega(L=3.5, L_rand=2.3, C=0.50, C_latt=0.50)
    s_lat = swi(L=3.5, L_latt=3.5, L_rand=2.3, C=0.50, C_rand=0.16,
                C_latt=0.50)
    print(f"lattice:  omega={w_lat:+.3f} (≈-1), SWI={s_lat:.3f} (≈0)")

    # Small-world: short L, high C  -> omega ≈ 0, SWI -> 1
    w_sw = omega(L=2.4, L_rand=2.3, C=0.45, C_latt=0.50)
    s_sw = swi(L=2.4, L_latt=3.5, L_rand=2.3, C=0.45, C_rand=0.16,
               C_latt=0.50)
    print(f"small-world: omega={w_sw:+.3f} (≈0), SWI={s_sw:.3f} (→1)")

    # Random-like: short L, low C  -> omega -> +1, SWI -> 0
    w_rnd = omega(L=2.3, L_rand=2.3, C=0.16, C_latt=0.50)
    s_rnd = swi(L=2.3, L_latt=3.5, L_rand=2.3, C=0.16, C_rand=0.16,
                C_latt=0.50)
    print(f"random:    omega={w_rnd:+.3f} (≈+1), SWI={s_rnd:.3f} (≈0)")
