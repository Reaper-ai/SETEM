# experiments/step5_ablation_runner.py
"""Step 5: Compare baselines (GRU, Transformer) against TEM.

Loads config, trains all models on same data, compares metrics, logs to W&B.
"""

from __future__ import annotations

from pathlib import Path

CONFIG_PATH = "configs/experiments/exp5_baselines.yaml"


def main(config_path: str = CONFIG_PATH) -> None:
    """Train and compare all models."""
    import sys
    sys.path.insert(0, ".")

    import torch
    import torch.nn.functional as F

    from src.data.tiny_grid_world import TinyGridWorld
    from src.models.tem_core import TEMCore
    from src.models.baselines import GRUBaseline, TransformerBaseline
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

    n_x = exp_config["n_x"]
    seq_length = exp_config["seq_length"]
    n_sequences = exp_config["n_sequences"]
    n_epochs = exp_config["n_epochs"]
    lr = exp_config["lr"]

    # === Generate shared dataset ===
    print("\n--- Generating shared dataset ---")

    grid = TinyGridWorld(
        grid_size=5,
        n_envs=1,
        obs_dim=n_x,
        heldout_frac=0.0,
        seed=exp_config["seed"],
        traj_length=seq_length,
        n_train_trajectories=n_sequences,
        n_val_trajectories=5,
    )
    dataset = grid.generate()

    observations = dataset.observations[0]  # (n_states, n_x)

    # Create sequences — on the run device
    train_seqs = []
    for traj in dataset.train_trajectories:
        seq = observations[traj].to(device)
        train_seqs.append(seq)

    val_seqs = []
    for traj in dataset.val_trajectories:
        seq = observations[traj].to(device)
        val_seqs.append(seq)

    print(f"  Train: {len(train_seqs)} sequences")
    print(f"  Val:   {len(val_seqs)} sequences")

    # === Create models ===
    print("\n--- Creating models ---")

    # Small-world mask for TEM
    sw_topo = SmallWorldTopology(
        n=32, k=4, beta=0.1, seed=exp_config["seed"]
    )
    sw_result = sw_topo.generate()
    topology_mask = sw_result.mask

    models = {
        "tem_hebbian": TEMCore(
            n_g=32, n_x=n_x, memory_type="hebbian",
            topology_mask=topology_mask, seed=exp_config["seed"],
            readout_mode="fixed",   # Stage-5 recipe (pre-gate)
        ),
        "tem_engram": TEMCore(
            n_g=32, n_x=n_x, memory_type="engram",
            engram_slots=32, engram_k_wta=4,
            topology_mask=topology_mask, seed=exp_config["seed"],
            readout_mode="fixed",   # Stage-5 recipe (pre-gate)
        ),
        "gru": GRUBaseline(n_x=n_x, hidden_dim=exp_config["hidden_dim"]),
        "transformer": TransformerBaseline(
            n_x=n_x,
            d_model=exp_config["d_model"],
            nhead=exp_config["nhead"],
            num_layers=exp_config["num_layers"],
        ),
    }

    for name, model in models.items():
        place(model, device)
        params = sum(p.numel() for p in model.parameters())
        print(f"  {name}: {params} parameters")

        tracker.log({f"params/{name}": params})

    # === Training loop ===
    print("\n--- Training all models ---")

    results = {}

    for name, model in models.items():
        print(f"\n  Training {name}...")

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        epoch_losses = []

        for epoch in range(n_epochs):
            model.train()
            epoch_loss = 0.0

            for seq in train_seqs:
                # Reset state for recurrent models
                if hasattr(model, "reset_state"):
                    model.reset_state()

                # Forward
                if name.startswith("tem"):
                    # TEM: step through sequence
                    seq_loss = 0.0
                    for t in range(len(seq) - 1):
                        x_t = seq[t]
                        x_target = seq[t + 1]
                        out = model.forward(x_t, bind=True)
                        loss = F.mse_loss(out.x_pred, x_target)
                        seq_loss += loss.item()
                    epoch_loss += seq_loss / (len(seq) - 1)

                    # Backprop on last step
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()

                elif name == "gru":
                    # GRU: full sequence
                    predictions, _ = model.forward_sequence(seq)
                    loss = F.mse_loss(predictions[:-1], seq[1:])
                    epoch_loss += loss.item()

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()

                elif name == "transformer":
                    # Transformer: full sequence
                    out = model.forward(seq)
                    loss = F.mse_loss(out.prediction[:-1], seq[1:])
                    epoch_loss += loss.item()

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()

            avg_loss = epoch_loss / len(train_seqs)
            epoch_losses.append(avg_loss)

            if epoch % 10 == 0 or epoch == n_epochs - 1:
                tracker.log({f"loss/{name}/epoch_{epoch}": avg_loss})

        results[name] = {"train_losses": epoch_losses}
        print(f"    Final loss: {epoch_losses[-1]:.4f}")

    # === Evaluation ===
    print("\n--- Evaluation on validation set ---")

    eval_metrics = {}

    for name, model in models.items():
        model.eval()

        total_mse = 0.0
        total_cos = 0.0
        n_evals = 0

        for seq in val_seqs:
            if hasattr(model, "reset_state"):
                model.reset_state()

            with torch.no_grad():
                if name.startswith("tem"):
                    predictions = []
                    for t in range(len(seq) - 1):
                        out = model.forward(seq[t], bind=False)
                        predictions.append(out.x_pred)
                    predictions = torch.stack(predictions)
                    targets = seq[1:]

                elif name == "gru":
                    predictions, _ = model.forward_sequence(seq)
                    predictions = predictions[:-1]
                    targets = seq[1:]

                elif name == "transformer":
                    out = model.forward(seq)
                    predictions = out.prediction[:-1]
                    targets = seq[1:]

            mse = F.mse_loss(predictions, targets).item()
            cos = F.cosine_similarity(predictions, targets, dim=-1).mean().item()

            total_mse += mse
            total_cos += cos
            n_evals += 1

        avg_mse = total_mse / n_evals
        avg_cos = total_cos / n_evals

        eval_metrics[name] = {"mse": avg_mse, "cosine": avg_cos}

        print(f"  {name:15s}: MSE={avg_mse:.4f}, cos={avg_cos:.3f}")

        tracker.log({
            f"eval/{name}/mse": avg_mse,
            f"eval/{name}/cosine": avg_cos,
        })

    # === Comparison table ===
    print("\n--- Comparison Table ---")
    print(f"  {'Model':15s} {'Params':>8s} {'Train Loss':>12s} {'Val MSE':>10s} {'Val Cos':>10s}")
    print(f"  {'-'*55}")

    for name in models:
        params = sum(p.numel() for p in models[name].parameters())
        train_loss = results[name]["train_losses"][-1]
        val_mse = eval_metrics[name]["mse"]
        val_cos = eval_metrics[name]["cosine"]

        print(f"  {name:15s} {params:8d} {train_loss:12.4f} {val_mse:10.4f} {val_cos:10.3f}")

        tracker.log({
            f"comparison/{name}/params": params,
            f"comparison/{name}/train_loss": train_loss,
            f"comparison/{name}/val_mse": val_mse,
            f"comparison/{name}/val_cosine": val_cos,
        })

    # === Visualization ===
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

        # Plot 1: Training loss curves
        for name in models:
            axes[0].plot(results[name]["train_losses"], label=name, alpha=0.8)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Training Loss Comparison")
        axes[0].set_yscale("log")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3)

        # Plot 2: Validation MSE
        model_names = list(eval_metrics.keys())
        mse_values = [eval_metrics[n]["mse"] for n in model_names]
        axes[1].bar(model_names, mse_values, color=["#2196F3", "#FF9800", "#4CAF50", "#E91E63"])
        axes[1].set_ylabel("MSE")
        axes[1].set_title("Validation MSE")
        axes[1].tick_params(axis="x", rotation=45)
        axes[1].grid(True, alpha=0.3, axis="y")

        # Plot 3: Validation Cosine Similarity
        cos_values = [eval_metrics[n]["cosine"] for n in model_names]
        axes[2].bar(model_names, cos_values, color=["#2196F3", "#FF9800", "#4CAF50", "#E91E63"])
        axes[2].set_ylabel("Cosine Similarity")
        axes[2].set_title("Validation Cosine Similarity")
        axes[2].set_ylim(0, 1)
        axes[2].tick_params(axis="x", rotation=45)
        axes[2].grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plot_path = Path("experiments/plots/step5_baselines.png")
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
