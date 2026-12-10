# experiments/step3_explore_engrams.py
"""Step 3: Explore Hebbian Memory (Stage 3a) and Engram Hopfield (Stage 3b).

This script covers both memory modules. For now, focuses on Stage 3a.
"""

from __future__ import annotations

from pathlib import Path

# Switch between stages by changing this path
CONFIG_PATH = "configs/experiments/exp3a_hebbian.yaml"


def main(config_path: str = CONFIG_PATH) -> None:
    """Run the memory exploration experiment."""
    import sys
    sys.path.insert(0, ".")

    import torch
    import torch.nn.functional as F

    from src.memory.hebbian_std import HebbianMemory
    from src.utils.tracking import WandbTracker, load_config

    exp_config = load_config(config_path)
    wandb_config = load_config("configs/wandb.yaml")

    print("=" * 60)
    print(f"Experiment: {exp_config.get('experiment_name', 'unknown')}")
    print("=" * 60)

    tracker = WandbTracker(wandb_config, exp_config)

    torch.manual_seed(exp_config["seed"])

    n_g = exp_config["n_g"]
    n_x = exp_config["n_x"]
    gamma = exp_config["gamma"]
    eta = exp_config["eta"]

    mem = HebbianMemory(n_g=n_g, n_x=n_x, gamma=gamma, eta=eta)

    # === Test 1: Single binding quality ===
    print("\n--- Test 1: Single binding quality ---")

    g1 = torch.randn(n_g)
    x1 = torch.randn(n_x)
    mem.bind(g1, x1)
    x1_hat, _ = mem.retrieve(g1)

    sim1 = F.cosine_similarity(x1.unsqueeze(0), x1_hat.unsqueeze(0)).item()
    print(f"  cos(x, x_hat) after 1 binding: {sim1:.3f}")

    tracker.log({"test1_single_binding_sim": sim1})

    # === Test 2: Sequential binding interference ===
    print("\n--- Test 2: Sequential binding interference ---")

    mem.reset()
    n_pairs = exp_config["n_test_pairs"]

    # Generate test pairs
    gs = [torch.randn(n_g) for _ in range(n_pairs)]
    xs = [torch.randn(n_x) for _ in range(n_pairs)]

    # Bind sequentially and track interference
    sims_over_time = {i: [] for i in range(n_pairs)}

    for t in range(n_pairs):
        mem.bind(gs[t], xs[t])

        # Check retrieval for all previously bound pairs
        for i in range(t + 1):
            x_hat, _ = mem.retrieve(gs[i])
            sim = F.cosine_similarity(
                xs[i].unsqueeze(0), x_hat.unsqueeze(0)
            ).item()
            sims_over_time[i].append(sim)

        # Log memory norm
        tracker.log({
            f"step_{t}/memory_norm": torch.norm(mem.M).item(),
            f"step_{t}/last_pair_sim": sims_over_time[t][-1],
        })

    # Print interference pattern
    print(f"  Bound {n_pairs} pairs sequentially")
    print(f"  Final retrieval quality per pair:")
    for i in range(n_pairs):
        final_sim = sims_over_time[i][-1]
        print(f"    Pair {i}: cos = {final_sim:.3f} "
              f"(was {sims_over_time[i][0]:.3f} at binding)")

    # Average final retrieval
    avg_final_sim = sum(
        sims_over_time[i][-1] for i in range(n_pairs)
    ) / n_pairs
    print(f"  Average final retrieval: {avg_final_sim:.3f}")
    tracker.log({"test2_avg_final_sim": avg_final_sim})

    # === Test 3: Decay sweep ===
    print("\n--- Test 3: Decay sweep (gamma) ---")

    gamma_sweep = [0.0, 0.5, 0.9, 0.99, 0.999]
    gamma_results = []

    for g_val in gamma_sweep:
        mem_g = HebbianMemory(n_g=n_g, n_x=n_x, gamma=g_val, eta=eta)

        # Bind first pair
        mem_g.bind(gs[0], xs[0])

        # Bind 9 more pairs
        for i in range(1, n_pairs):
            mem_g.bind(gs[i], xs[i])

        # Check retention of first pair
        x_hat, _ = mem_g.retrieve(gs[0])
        sim = F.cosine_similarity(
            xs[0].unsqueeze(0), x_hat.unsqueeze(0)
        ).item()

        print(f"  γ={g_val:.3f}: retention of pair 0 = {sim:.3f}, "
              f"‖M‖ = {torch.norm(mem_g.M).item():.3f}")

        gamma_results.append({
            "gamma": g_val,
            "retention_sim": sim,
            "memory_norm": torch.norm(mem_g.M).item(),
        })

        tracker.log({
            f"gamma_{g_val}/retention_sim": sim,
            f"gamma_{g_val}/memory_norm": torch.norm(mem_g.M).item(),
        })

    # === Test 4: Inverse binding ===
    print("\n--- Test 4: Inverse binding (x → g) ---")

    mem.reset()
    g_inv = torch.randn(n_g)
    x_inv = torch.randn(n_x)
    mem.bind(g_inv, x_inv)

    g_hat = mem.retrieve_g(x_inv)
    sim_g = F.cosine_similarity(
        g_inv.unsqueeze(0), g_hat.unsqueeze(0)
    ).item()
    print(f"  cos(g, g_hat): {sim_g:.3f}")
    tracker.log({"test4_inverse_binding_sim": sim_g})

    # === Test 5: Batch binding ===
    print("\n--- Test 5: Batch binding ---")

    mem.reset()
    batch_g = torch.randn(8, n_g)
    batch_x = torch.randn(8, n_x)

    mem.bind(batch_g, batch_x)
    print(f"  Batch: g={batch_g.shape}, x={batch_x.shape} → "
          f"M={mem.M.shape}")

    # === Visualization ===
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(10, 8))

        # Plot 1: Interference over time
        for i in range(min(n_pairs, 5)):
            axes[0, 0].plot(
                range(len(sims_over_time[i])),
                sims_over_time[i],
                "o-",
                label=f"Pair {i}",
            )
        axes[0, 0].set_xlabel("Binding step")
        axes[0, 0].set_ylabel("Retrieval cosine similarity")
        axes[0, 0].set_title("Interference over sequential bindings")
        axes[0, 0].legend(fontsize=8)
        axes[0, 0].grid(True, alpha=0.3)

        # Plot 2: Gamma sweep
        gammas = [r["gamma"] for r in gamma_results]
        retentions = [r["retention_sim"] for r in gamma_results]
        axes[0, 1].semilogx(gammas, retentions, "s-", color="purple")
        axes[0, 1].set_xlabel("γ (decay factor)")
        axes[0, 1].set_ylabel("Retention similarity")
        axes[0, 1].set_title("Memory retention vs decay factor")
        axes[0, 1].grid(True, alpha=0.3)

        # Plot 3: Memory matrix heatmap
        im = axes[1, 0].imshow(
            mem.M.numpy(), cmap="RdBu_r", aspect="auto"
        )
        axes[1, 0].set_title(f"Hebbian Memory M ({n_g}×{n_x})")
        axes[1, 0].set_xlabel("x dim")
        axes[1, 0].set_ylabel("g dim")
        plt.colorbar(im, ax=axes[1, 0])

        # Plot 4: Memory norm over steps
        norms = []
        mem_test = HebbianMemory(n_g=n_g, n_x=n_x, gamma=gamma)
        for i in range(n_pairs):
            mem_test.bind(gs[i], xs[i])
            norms.append(torch.norm(mem_test.M).item())
        axes[1, 1].plot(range(n_pairs), norms, "o-", color="green")
        axes[1, 1].set_xlabel("Binding step")
        axes[1, 1].set_ylabel("‖M‖")
        axes[1, 1].set_title("Memory matrix norm growth")
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = Path("experiments/plots/step3a_hebbian.png")
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=100)
        plt.close()

        print(f"\nPlot saved: {plot_path}")
        tracker.log_artifact(plot_path)
    except ImportError:
        print("\n(matplotlib not available — skipping plot)")

    tracker.finish()
    print("\n✓ Experiment complete.")


if __name__ == "__main__":
    main(CONFIG_PATH)
