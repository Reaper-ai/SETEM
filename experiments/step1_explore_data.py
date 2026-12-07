# experiments/step1_explore_data.py
"""Step 1: Explore the Tiny Grid World dataset.

Loads config, generates dataset, logs stats to W&B, and visualizes.
No CLI arguments — config-driven via YAML.
"""

from __future__ import annotations

from pathlib import Path

# Config path — change this to switch experiments
CONFIG_PATH = "configs/experiments/exp1_explore_data.yaml"


def main(config_path: str = CONFIG_PATH) -> None:
    """Run the exploration experiment."""
    import sys
    sys.path.insert(0, ".")

    from src.data.tiny_grid_world import TinyGridWorld
    from src.utils.tracking import WandbTracker, load_config

    # Load configs
    exp_config = load_config(config_path)
    wandb_config = load_config("configs/wandb.yaml")

    print("=" * 60)
    print(f"Experiment: {exp_config.get('experiment_name', 'unknown')}")
    print("=" * 60)

    # Initialize W&B tracker
    tracker = WandbTracker(wandb_config, exp_config)

    # Generate dataset
    generator = TinyGridWorld(
        grid_size=exp_config["grid_size"],
        n_envs=exp_config["n_envs"],
        obs_dim=exp_config["obs_dim"],
        heldout_frac=exp_config["heldout_frac"],
        seed=exp_config["seed"],
        traj_length=exp_config["traj_length"],
        n_train_trajectories=exp_config["n_train_trajectories"],
        n_val_trajectories=exp_config["n_val_trajectories"],
    )

    dataset = generator.generate()

    # Log dataset stats to W&B
    stats = {
        "n_states": dataset.metadata["n_states"],
        "n_envs": dataset.metadata["n_envs"],
        "obs_dim": dataset.metadata["obs_dim"],
        "n_total_edges": dataset.metadata["n_total_edges"],
        "n_heldout_edges": dataset.metadata["n_heldout_edges"],
        "n_train_edges": dataset.metadata["n_train_edges"],
        "n_train_trajectories": len(dataset.train_trajectories),
        "n_val_trajectories": len(dataset.val_trajectories),
        "heldout_frac_actual": (
            dataset.metadata["n_heldout_edges"]
            / dataset.metadata["n_total_edges"]
        ),
    }

    print("\nDataset Statistics:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    tracker.log(stats)

    # Print sample trajectory
    sample_traj = dataset.train_trajectories[0]
    print(f"\nSample trajectory (len={len(sample_traj)}):")
    print(f"  States: {sample_traj.tolist()[:10]}...")

    # Print sample observations
    print(f"\nObservations shape: {dataset.observations.shape}")
    print(f"  Env 0, State 0 (first 8 dims): "
          f"{dataset.observations[0, 0, :8].tolist()}")

    # Verify held-out edges
    n_verified = 0
    for u, v in dataset.heldout_edges:
        if dataset.adjacency_train[u, v] == 0.0:
            n_verified += 1
    print(f"\nHeld-out edge verification: {n_verified}/"
          f"{len(dataset.heldout_edges)} edges absent from training adj.")

    tracker.log({"heldout_edges_verified": n_verified})

    # Optional: visualize if matplotlib available
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        # Plot full adjacency as heatmap
        axes[0].imshow(
            dataset.adjacency.numpy(), cmap="Blues", aspect="auto"
        )
        axes[0].set_title("Full Adjacency")
        axes[0].set_xlabel("State")
        axes[0].set_ylabel("State")

        # Plot training adjacency
        axes[1].imshow(
            dataset.adjacency_train.numpy(), cmap="Blues", aspect="auto"
        )
        axes[1].set_title("Training Adjacency (held-out removed)")
        axes[1].set_xlabel("State")
        axes[1].set_ylabel("State")

        plt.tight_layout()
        plot_path = Path("experiments/plots/step1_adjacency.png")
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=100)
        plt.close()

        print(f"\nPlot saved: {plot_path}")
        tracker.log_artifact(plot_path)
    except ImportError:
        print("\n(matplotlib not available — skipping plot)")

    # Finish W&B run
    tracker.finish()
    print("\n✓ Experiment complete.")


if __name__ == "__main__":
    main(CONFIG_PATH)
