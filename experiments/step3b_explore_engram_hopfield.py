# experiments/step3b_explore_engram_hopfield.py
"""Step 3b: Explore Engram Hopfield Memory.

Tests k-WTA allocation, Modern Hopfield retrieval, pattern completion,
and continual learning (no catastrophic forgetting).
"""

from __future__ import annotations

from pathlib import Path

CONFIG_PATH = "configs/experiments/exp3b_engram.yaml"


def main(config_path: str = CONFIG_PATH) -> None:
    """Run the engram hopfield exploration."""
    import sys
    sys.path.insert(0, ".")

    import torch
    import torch.nn.functional as F

    from src.memory.engram_hopfield import EngramHopfield
    from src.utils.tracking import WandbTracker, load_config

    exp_config = load_config(config_path)
    wandb_config = load_config("configs/wandb.yaml")

    print("=" * 60)
    print(f"Experiment: {exp_config.get('experiment_name', 'unknown')}")
    print("=" * 60)

    tracker = WandbTracker(wandb_config, exp_config)

    torch.manual_seed(exp_config["seed"])

    n_slots = exp_config["n_slots"]
    n_p = exp_config["n_p"]
    k_wta = exp_config["k_wta"]
    beta = exp_config["beta"]
    n_patterns = exp_config["n_patterns"]
    noise_level = exp_config["noise_level"]

    mem = EngramHopfield(
        n_slots=n_slots,
        n_p=n_p,
        k_wta=k_wta,
        beta=beta,
        lr=exp_config["lr"],
        age_decay=exp_config["age_decay"],
        seed=exp_config["seed"],
    )

    # === Test 1: Allocation and slot usage ===
    print("\n--- Test 1: Allocation tracking ---")

    patterns = [torch.randn(n_p) for _ in range(n_patterns)]

    for i, p in enumerate(patterns):
        mem.allocate(p)
        state = mem.get_state()
        tracker.log({
            f"alloc_{i}/n_active": state.metadata["n_active"],
            f"alloc_{i}/active_fraction": state.metadata["active_fraction"],
        })

    state = mem.get_state()
    print(f"  Allocated {n_patterns} patterns")
    print(f"  Active slots: {state.metadata['n_active']}/{n_slots}")
    print(f"  Active fraction: {state.metadata['active_fraction']:.3f}")

    # === Test 2: Retrieval quality ===
    print("\n--- Test 2: Retrieval quality ---")

    retrieval_sims = []
    for i, p in enumerate(patterns):
        retrieved, _ = mem.retrieve(p)
        sim = F.cosine_similarity(
            p.unsqueeze(0), retrieved.unsqueeze(0)
        ).item()
        retrieval_sims.append(sim)
        tracker.log({f"retrieval_{i}/sim": sim})
        print(f"  Pattern {i}: cos = {sim:.3f}")

    avg_retrieval = sum(retrieval_sims) / len(retrieval_sims)
    print(f"  Average retrieval: {avg_retrieval:.3f}")
    tracker.log({"avg_retrieval_sim": avg_retrieval})

    # === Test 3: Pattern completion ===
    print("\n--- Test 3: Pattern completion from noise ---")

    target = patterns[0]
    noisy = target + noise_level * torch.randn(n_p)
    completed = mem.pattern_completion(noisy, n_iterations=10)

    sim_noisy = F.cosine_similarity(
        target.unsqueeze(0), noisy.unsqueeze(0)
    ).item()
    sim_completed = F.cosine_similarity(
        target.unsqueeze(0), completed.unsqueeze(0)
    ).item()

    print(f"  Noisy input cos:  {sim_noisy:.3f}")
    print(f"  Completed cos:    {sim_completed:.3f}")
    print(f"  Improvement:      {sim_completed - sim_noisy:+.3f}")

    tracker.log({
        "completion/noisy_sim": sim_noisy,
        "completion/completed_sim": sim_completed,
        "completion/improvement": sim_completed - sim_noisy,
    })

    # === Test 4: Continual learning ===
    print("\n--- Test 4: Continual learning (env A → env B) ---")

    mem_cl = EngramHopfield(
        n_slots=n_slots, n_p=n_p, k_wta=k_wta, beta=beta, seed=42
    )

    # Environment A
    env_a = [torch.randn(n_p) for _ in range(3)]
    for p in env_a:
        mem_cl.allocate(p)

    # Environment B
    env_b = [torch.randn(n_p) for _ in range(3)]
    for p in env_b:
        mem_cl.allocate(p)

    # Check retention
    print("  Env A retention after learning B:")
    env_a_sims = []
    for i, p in enumerate(env_a):
        retrieved, _ = mem_cl.retrieve(p)
        sim = F.cosine_similarity(
            p.unsqueeze(0), retrieved.unsqueeze(0)
        ).item()
        env_a_sims.append(sim)
        tracker.log({f"cl_envA_{i}/sim": sim})
        print(f"    Pattern {i}: cos = {sim:.3f}")

    print("  Env B retrieval:")
    env_b_sims = []
    for i, p in enumerate(env_b):
        retrieved, _ = mem_cl.retrieve(p)
        sim = F.cosine_similarity(
            p.unsqueeze(0), retrieved.unsqueeze(0)
        ).item()
        env_b_sims.append(sim)
        tracker.log({f"cl_envB_{i}/sim": sim})
        print(f"    Pattern {i}: cos = {sim:.3f}")

    avg_env_a = sum(env_a_sims) / len(env_a_sims)
    avg_env_b = sum(env_b_sims) / len(env_b_sims)
    tracker.log({
        "cl/avg_envA_retention": avg_env_a,
        "cl/avg_envB_retrieval": avg_env_b,
        "cl/forgetting": avg_env_a - avg_env_a,  # baseline
    })

    # === Test 5: k-WTA sweep ===
    print("\n--- Test 5: k-WTA sweep ---")

    k_results = []
    for k in [1, 2, 4, 8, 16]:
        mem_k = EngramHopfield(
            n_slots=n_slots, n_p=n_p, k_wta=k, beta=beta, seed=42
        )

        # Allocate patterns
        for p in patterns:
            mem_k.allocate(p)

        state = mem_k.get_state()

        # Check retrieval
        sims_k = []
        for p in patterns:
            retrieved, _ = mem_k.retrieve(p)
            sim = F.cosine_similarity(
                p.unsqueeze(0), retrieved.unsqueeze(0)
            ).item()
            sims_k.append(sim)

        avg_sim_k = sum(sims_k) / len(sims_k)

        print(f"  k={k:2d}: active={state.metadata['n_active']:2d}, "
              f"avg_retrieval={avg_sim_k:.3f}")

        k_results.append({
            "k": k,
            "n_active": state.metadata["n_active"],
            "avg_retrieval": avg_sim_k,
        })

        tracker.log({
            f"k_{k}/n_active": state.metadata["n_active"],
            f"k_{k}/avg_retrieval": avg_sim_k,
        })

    # === Test 6: Beta sweep ===
    print("\n--- Test 6: Beta sweep (attention sharpness) ---")

    beta_results = []
    for b in [1.0, 5.0, 10.0, 50.0, 100.0]:
        mem_b = EngramHopfield(
            n_slots=n_slots, n_p=n_p, k_wta=k_wta, beta=b, seed=42
        )

        for p in patterns:
            mem_b.allocate(p)

        # Test completion quality
        target = patterns[0]
        noisy = target + noise_level * torch.randn(n_p)
        completed = mem_b.pattern_completion(noisy, n_iterations=10)

        sim_noisy = F.cosine_similarity(
            target.unsqueeze(0), noisy.unsqueeze(0)
        ).item()
        sim_completed = F.cosine_similarity(
            target.unsqueeze(0), completed.unsqueeze(0)
        ).item()

        print(f"  β={b:6.1f}: completion {sim_noisy:.3f} → "
              f"{sim_completed:.3f} ({sim_completed - sim_noisy:+.3f})")

        beta_results.append({
            "beta": b,
            "noisy_sim": sim_noisy,
            "completed_sim": sim_completed,
        })

        tracker.log({
            f"beta_{b}/noisy_sim": sim_noisy,
            f"beta_{b}/completed_sim": sim_completed,
        })

    # === Visualization ===
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(10, 8))

        # Plot 1: k-WTA effect
        ks = [r["k"] for r in k_results]
        actives = [r["n_active"] for r in k_results]
        retrievals = [r["avg_retrieval"] for r in k_results]

        ax1 = axes[0, 0]
        ax1.bar(ks, actives, alpha=0.6, color="steelblue", label="Active slots")
        ax1.set_xlabel("k (WTA winners)")
        ax1.set_ylabel("Active slots", color="steelblue")
        ax1.tick_params(axis="y", labelcolor="steelblue")

        ax1b = ax1.twinx()
        ax1b.plot(ks, retrievals, "o-", color="red", label="Retrieval")
        ax1b.set_ylabel("Avg retrieval cos", color="red")
        ax1b.tick_params(axis="y", labelcolor="red")
        ax1.set_title("k-WTA effect on slots and retrieval")

        # Plot 2: Beta effect on completion
        betas = [r["beta"] for r in beta_results]
        completions = [r["completed_sim"] for r in beta_results]
        axes[0, 1].semilogx(betas, completions, "s-", color="purple")
        axes[0, 1].set_xlabel("β (inverse temperature)")
        axes[0, 1].set_ylabel("Completion similarity")
        axes[0, 1].set_title("Pattern completion vs β")
        axes[0, 1].grid(True, alpha=0.3)

        # Plot 3: Prototype heatmap
        im = axes[1, 0].imshow(
            mem.E.detach().numpy(), cmap="viridis", aspect="auto"
        )
        axes[1, 0].set_title(f"Engram Prototypes E ({n_slots}×{n_p})")
        axes[1, 0].set_xlabel("n_p dim")
        axes[1, 0].set_ylabel("Slot")
        plt.colorbar(im, ax=axes[1, 0])

        # Plot 4: Continual learning retention
        labels = [f"A{i}" for i in range(3)] + [f"B{i}" for i in range(3)]
        sims = env_a_sims + env_b_sims
        colors = ["steelblue"] * 3 + ["coral"] * 3
        axes[1, 1].bar(labels, sims, color=colors)
        axes[1, 1].axhline(y=0.5, color="red", linestyle="--", alpha=0.5)
        axes[1, 1].set_xlabel("Pattern")
        axes[1, 1].set_ylabel("Retrieval cos")
        axes[1, 1].set_title("Continual learning retention")
        axes[1, 1].set_ylim(0, 1)

        plt.tight_layout()
        plot_path = Path("experiments/plots/step3b_engram.png")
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
