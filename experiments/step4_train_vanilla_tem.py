# experiments/step4_train_vanilla_tem.py
"""Step 4: Train Vanilla TEM on grid-world data.

Loads config, creates TEM model, trains on sequences, logs to W&B.
"""

from __future__ import annotations

from pathlib import Path

CONFIG_PATH = "configs/experiments/exp4_tem_core.yaml"


def main(config_path: str = CONFIG_PATH) -> None:
    """Train vanilla TEM on synthetic sequences."""
    import sys
    sys.path.insert(0, ".")

    import torch
    import torch.nn.functional as F

    from src.data.tiny_grid_world import TinyGridWorld
    from src.models.tem_core import TEMCore
    from src.topology.small_world import SmallWorldTopology
    from src.utils.tracking import WandbTracker, load_config

    exp_config = load_config(config_path)
    wandb_config = load_config("configs/wandb.yaml")

    from src.utils.device import get_device, place
    device = get_device()

    print("=" * 60)
    print(f"Experiment: {exp_config.get('experiment_name', 'unknown')}")
    print("=" * 60)

    tracker = WandbTracker(wandb_config, exp_config)

    torch.manual_seed(exp_config["seed"])

    # === Setup ===
    n_g = exp_config["n_g"]
    n_x = exp_config["n_x"]
    memory_type = exp_config["memory_type"]

    # Create topology mask if needed
    topology_mask = None
    if exp_config.get("use_small_world", False):
        print("\n--- Creating small-world topology ---")
        sw_topo = SmallWorldTopology(
            n=n_g,
            k=exp_config["sw_k"],
            beta=exp_config["sw_beta"],
            seed=exp_config["seed"],
        )
        sw_result = sw_topo.generate()
        topology_mask = sw_result.mask
        print(f"  σ_SW: {sw_result.sigma_sw:.3f}")
        print(f"  Mask density: {topology_mask.mean().item():.3f}")

        tracker.log({
            "topology/sigma_sw": sw_result.sigma_sw,
            "topology/mask_density": topology_mask.mean().item(),
        })

    # Create TEM model
    tem = TEMCore(
        n_g=n_g,
        n_x=n_x,
        memory_type=memory_type,
        topology_mask=topology_mask,
        gamma=exp_config["gamma"],
        eta=exp_config["eta"],
        engram_slots=exp_config["engram_slots"],
        engram_k_wta=exp_config["engram_k_wta"],
        engram_beta=exp_config["engram_beta"],
        readout_mode="fixed",   # Stage-4 recipe (pre-dates the Stage-7.5 gate)
        seed=exp_config["seed"],
    )
    place(tem, device)

    print(f"\n--- Model Summary ---")
    print(f"  Memory type: {memory_type}")
    print(f"  n_g: {n_g}, n_x: {n_x}")
    print(f"  Parameters: {sum(p.numel() for p in tem.parameters())}")

    # === Generate training data ===
    print("\n--- Generating training sequences ---")

    # Use grid world to generate observation sequences
    grid = TinyGridWorld(
        grid_size=5,
        n_envs=1,
        obs_dim=n_x,
        heldout_frac=0.0,  # No held-out for training
        seed=exp_config["seed"],
        traj_length=exp_config["seq_length"],
        n_train_trajectories=exp_config["n_sequences"],
        n_val_trajectories=5,
    )
    dataset = grid.generate()

    # Use observations from env 0
    observations = dataset.observations[0]  # (n_states, n_x)

    # Create sequences: (seq_length, n_x) — on the run device
    sequences = []
    for traj in dataset.train_trajectories:
        seq = observations[traj].to(device)  # (seq_length, n_x)
        sequences.append(seq)

    print(f"  Generated {len(sequences)} sequences of length {exp_config['seq_length']}")

    # === Training loop ===
    print("\n--- Training ---")

    optimizer = torch.optim.Adam(tem.parameters(), lr=exp_config["lr"])
    n_epochs = exp_config["n_epochs"]

    epoch_losses = []

    for epoch in range(n_epochs):
        tem.train()
        tem.reset_state()

        epoch_loss = 0.0
        n_batches = 0

        for seq in sequences:
            # Reset state for each sequence
            tem.reset_state()

            seq_loss = 0.0
            for t in range(len(seq) - 1):
                x_t = seq[t]
                x_target = seq[t + 1]

                # Forward pass
                out = tem.forward(x_t, bind=True)

                # Prediction loss
                loss = F.mse_loss(out.x_pred, x_target)
                seq_loss += loss.item()

            # Backprop through sequence (simplified: use last loss)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tem.parameters(), 1.0)
            optimizer.step()

            epoch_loss += seq_loss / (len(seq) - 1)
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        epoch_losses.append(avg_loss)

        # Log every 10 epochs
        if epoch % 10 == 0 or epoch == n_epochs - 1:
            print(f"  Epoch {epoch:3d}: loss={avg_loss:.4f}")
            tracker.log({"epoch": epoch, "loss": avg_loss})

    # === Evaluation ===
    print("\n--- Evaluation ---")

    tem.eval()
    tem.reset_state()

    # Test prediction quality on held sequence
    test_seq = sequences[0]
    predictions = []
    targets = []

    for t in range(len(test_seq) - 1):
        x_t = test_seq[t]
        x_target = test_seq[t + 1]

        with torch.no_grad():
            out = tem.forward(x_t, bind=False)

        predictions.append(out.x_pred)
        targets.append(x_target)

    predictions = torch.stack(predictions)
    targets = torch.stack(targets)

    # Compute metrics
    mse = F.mse_loss(predictions, targets).item()

    # Cosine similarity per step
    cos_sims = F.cosine_similarity(predictions, targets, dim=-1)
    avg_cos = cos_sims.mean().item()

    print(f"  Test MSE: {mse:.4f}")
    print(f"  Avg cosine similarity: {avg_cos:.3f}")

    tracker.log({
        "eval/test_mse": mse,
        "eval/avg_cosine": avg_cos,
        "eval/final_loss": epoch_losses[-1],
    })

    # === Visualization ===
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

        # Plot 1: Training loss
        axes[0].plot(epoch_losses, "b-")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Training Loss")
        axes[0].set_yscale("log")
        axes[0].grid(True, alpha=0.3)

        # Plot 2: Prediction vs target (first dim)
        steps = range(len(predictions))
        axes[1].plot(steps, targets[:, 0].detach().cpu().numpy(), "b-", label="Target", alpha=0.7)
        axes[1].plot(steps, predictions[:, 0].detach().cpu().numpy(), "r--", label="Predicted", alpha=0.7)
        axes[1].set_xlabel("Step")
        axes[1].set_ylabel("Value (dim 0)")
        axes[1].set_title("Prediction vs Target")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # Plot 3: Cosine similarity over steps
        axes[2].plot(steps, cos_sims.detach().cpu().numpy(), "g-")
        axes[2].set_xlabel("Step")
        axes[2].set_ylabel("Cosine similarity")
        axes[2].set_title("Prediction Similarity")
        axes[2].set_ylim(0, 1)
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = Path("experiments/plots/step4_tem_core.png")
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
