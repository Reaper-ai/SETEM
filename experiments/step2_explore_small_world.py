# experiments/step2_explore_small_world.py
"""Step 2: Explore Small-World Topology.

Loads config, generates Watts-Strogatz masks with varying parameters,
computes sigma_SW, and logs to W&B.
"""

from __future__ import annotations

from pathlib import Path

CONFIG_PATH = "configs/experiments/exp2_small_world.yaml"


def main(config_path: str = CONFIG_PATH) -> None:
    """Run the small-world topology exploration."""
    import sys
    sys.path.insert(0, ".")

    from src.topology.small_world import SmallWorldTopology
    from src.utils.tracking import WandbTracker, load_config

    exp_config = load_config(config_path)
    wandb_config = load_config("configs/wandb.yaml")

    print("=" * 60)
    print(f"Experiment: {exp_config.get('experiment_name', 'unknown')}")
    print("=" * 60)

    tracker = WandbTracker(wandb_config, exp_config)

    # === Part 1: Vary beta ===
    print("\n--- Effect of beta (k=4) ---")
    beta_results = []

    for beta in [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]:
        topo = SmallWorldTopology(
            n=exp_config["n"],
            k=exp_config["k"],
            beta=beta,
            seed=exp_config["seed"],
            n_random_controls=exp_config["n_random_controls"],
        )
        result = topo.generate()

        print(f"  β={beta:.2f}: σ_SW={result.sigma_sw:.3f}, "
              f"ω={result.omega:+.3f}, SWI={result.swi:.3f}, "
              f"C={result.clustering_coeff:.3f}, "
              f"L={result.path_length:.3f}, "
              f"⟨k⟩={result.avg_degree:.2f}")

        beta_results.append({
            "beta": beta,
            "sigma_sw": result.sigma_sw,
            "omega": result.omega,
            "swi": result.swi,
            "clustering": result.clustering_coeff,
            "path_length": result.path_length,
            "avg_degree": result.avg_degree,
        })

        # Log to W&B
        tracker.log({
            f"beta_{beta}/sigma_sw": result.sigma_sw,
            f"beta_{beta}/omega": result.omega,
            f"beta_{beta}/swi": result.swi,
            f"beta_{beta}/clustering": result.clustering_coeff,
            f"beta_{beta}/path_length": result.path_length,
            f"beta_{beta}/avg_degree": result.avg_degree,
        })

    # === Part 2: Vary k ===
    print("\n--- Effect of k (beta=0.1) ---")
    k_results = []

    for k in [2, 4, 6, 8]:
        topo = SmallWorldTopology(
            n=exp_config["n"],
            k=k,
            beta=0.1,
            seed=exp_config["seed"],
            n_random_controls=exp_config["n_random_controls"],
        )
        result = topo.generate()

        print(f"  k={k}: σ_SW={result.sigma_sw:.3f}, "
              f"ω={result.omega:+.3f}, SWI={result.swi:.3f}, "
              f"C={result.clustering_coeff:.3f}, "
              f"L={result.path_length:.3f}, "
              f"⟨k⟩={result.avg_degree:.2f}")

        k_results.append({
            "k": k,
            "sigma_sw": result.sigma_sw,
            "omega": result.omega,
            "swi": result.swi,
            "clustering": result.clustering_coeff,
            "path_length": result.path_length,
        })

        tracker.log({
            f"k_{k}/sigma_sw": result.sigma_sw,
            f"k_{k}/omega": result.omega,
            f"k_{k}/swi": result.swi,
            f"k_{k}/clustering": result.clustering_coeff,
            f"k_{k}/path_length": result.path_length,
        })

    # === Part 3: Best config from exp2 ===
    print("\n--- Best config from exp2_small_world.yaml ---")
    topo = SmallWorldTopology(
        n=exp_config["n"],
        k=exp_config["k"],
        beta=exp_config["beta"],
        seed=exp_config["seed"],
        n_random_controls=exp_config["n_random_controls"],
    )
    result = topo.generate()

    print(f"  σ_SW:           {result.sigma_sw:.3f}")
    print(f"  ω (in [-1,1]):  {result.omega:+.3f}  "
          f"→ {result.metadata['omega_regime']}")
    print(f"  SWI (in [0,1]): {result.swi:.3f}  "
          f"→ {result.metadata['swi_regime']}")
    print(f"  C:              {result.clustering_coeff:.3f}  "
          f"(latt {result.clustering_latt:.3f}, "
          f"rand {result.clustering_rand:.3f})")
    print(f"  L:              {result.path_length:.3f}  "
          f"(latt {result.path_length_latt:.3f}, "
          f"rand {result.path_length_rand:.3f})")
    print(f"  Small-world?:   {result.metadata['is_small_world']}")

    tracker.log({
        "final/sigma_sw": result.sigma_sw,
        "final/omega": result.omega,
        "final/swi": result.swi,
        "final/clustering": result.clustering_coeff,
        "final/path_length": result.path_length,
        "final/is_small_world": float(result.metadata["is_small_world"]),
    })

    # === Visualization ===
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(14, 8))

        betas = [r["beta"] for r in beta_results]
        sigmas = [r["sigma_sw"] for r in beta_results]
        omegas = [r["omega"] for r in beta_results]
        swis = [r["swi"] for r in beta_results]

        # Plot 1: sigma_SW vs beta
        axes[0, 0].plot(betas, sigmas, "o-", color="blue")
        axes[0, 0].axhline(y=1.0, color="red", linestyle="--", label="σ=1")
        axes[0, 0].set_xlabel("β (rewiring probability)")
        axes[0, 0].set_ylabel("σ_SW")
        axes[0, 0].set_title("Small-worldness σ vs β")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Plot 2: omega vs beta  (Telesford, ∈ [-1, 1])
        axes[0, 1].plot(betas, omegas, "o-", color="orange")
        axes[0, 1].axhline(y=0.0, color="red", linestyle="--",
                           label="ω=0 (small-world)")
        axes[0, 1].axhspan(-0.5, 0.5, color="green", alpha=0.12,
                           label="small-world region")
        axes[0, 1].set_xlabel("β (rewiring probability)")
        axes[0, 1].set_ylabel("ω  (lattice −1 … random +1)")
        axes[0, 1].set_title("Telesford ω vs β")
        axes[0, 1].legend(fontsize=8)
        axes[0, 1].grid(True, alpha=0.3)

        # Plot 3: SWI vs beta  (Neal, ∈ [0, 1])
        axes[0, 2].plot(betas, swis, "o-", color="green")
        axes[0, 2].axhline(y=1.0, color="red", linestyle="--",
                           label="SWI=1 (ideal)")
        axes[0, 2].set_xlabel("β (rewiring probability)")
        axes[0, 2].set_ylabel("SWI  (0 … 1)")
        axes[0, 2].set_title("Small-World Index SWI vs β")
        axes[0, 2].set_ylim(-0.05, 1.05)
        axes[0, 2].legend(fontsize=8)
        axes[0, 2].grid(True, alpha=0.3)

        # Plot 4: Clustering vs beta
        clusters = [r["clustering"] for r in beta_results]
        axes[1, 0].plot(betas, clusters, "o-", color="green")
        axes[1, 0].set_xlabel("β (rewiring probability)")
        axes[1, 0].set_ylabel("Clustering coefficient C")
        axes[1, 0].set_title("Clustering vs β")
        axes[1, 0].grid(True, alpha=0.3)

        # Plot 5: sigma_SW vs k
        ks = [r["k"] for r in k_results]
        sigmas_k = [r["sigma_sw"] for r in k_results]
        axes[1, 1].plot(ks, sigmas_k, "s-", color="purple")
        axes[1, 1].axhline(y=1.0, color="red", linestyle="--", label="σ=1")
        axes[1, 1].set_xlabel("k (ring lattice degree)")
        axes[1, 1].set_ylabel("σ_SW")
        axes[1, 1].set_title("Small-worldness vs k (β=0.1)")
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        # Plot 6: Adjacency heatmap of best config
        axes[1, 2].imshow(
            result.mask.numpy(), cmap="Greys", aspect="auto"
        )
        axes[1, 2].set_title(
            f"Adjacency (β={exp_config['beta']}, k={exp_config['k']})"
        )
        axes[1, 2].set_xlabel("Node")
        axes[1, 2].set_ylabel("Node")

        plt.tight_layout()
        plot_path = Path("experiments/plots/step2_small_world.png")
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
