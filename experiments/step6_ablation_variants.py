# experiments/step6_ablation_variants.py
"""Step 6: TEM ablation study.

Compares six TEM variants against GRU/Transformer baselines and against
analytical prediction ceilings:

  tem_legacy         dense + Hebbian   (stage5 recipe: current bind, hint 0.5,
                                        unit-norm prediction, last-step loss)
  vanilla_tem        dense + Hebbian   (fixed recipe)
  random_sparse_tem  Erdős-Rényi mask + Hebbian
  sw_tem             Watts-Strogatz mask + Hebbian
  engram_tem         dense + Engram Hopfield
  sw_etem            Watts-Strogatz mask + Engram  (full SW-ETEM)

Fixed recipe (from diagnostic probes):
  * loss averaged over every timestep of the sequence (one backward/sequence)
  * prediction NOT L2-normalized (targets have ||x|| ~ sqrt(n_x))
  * successor binding  g_{t-1} -> x_t  so retrieval estimates E[x_{t+1} | g_t]
  * memory hint weight lambda = 0.25

Ceilings evaluated on the same validation trajectories:
  Bayes   = neighbour-mean predictor  E[x_{t+1} | state]
  Linear  = least-squares map x_t -> neighbour-mean (best any linear readout)
"""

from __future__ import annotations

from pathlib import Path

CONFIG_PATH = "configs/experiments/exp6_ablation.yaml"


def main(config_path: str = CONFIG_PATH) -> None:
    import sys
    sys.path.insert(0, ".")

    import numpy as np
    import torch
    import torch.nn.functional as F

    from src.data.tiny_grid_world import TinyGridWorld
    from src.models.tem_core import TEMCore
    from src.models.baselines import GRUBaseline, TransformerBaseline
    from src.topology.small_world import (
        SmallWorldTopology,
        erdos_renyi_mask,
    )
    from src.utils.tracking import WandbTracker, load_config

    exp_config = load_config(config_path)
    wandb_config = load_config("configs/wandb.yaml")

    from src.utils.device import get_device, place
    device = get_device()

    print("=" * 72)
    print(f"Experiment: {exp_config.get('experiment_name', 'unknown')}")
    print("=" * 72)

    tracker = WandbTracker(wandb_config, exp_config)

    # ------------------------------------------------------------------ data
    n_x = exp_config["n_x"]
    n_g = exp_config["n_g"]
    tr_cfg = exp_config["training"]
    tem_cfg = exp_config["tem"]
    topo_cfg = exp_config["topology"]
    seeds = exp_config["seeds"]

    grid = TinyGridWorld(
        grid_size=5,
        n_envs=1,
        obs_dim=n_x,
        heldout_frac=0.0,
        seed=42,
        traj_length=tr_cfg["seq_length"],
        n_train_trajectories=tr_cfg["n_sequences"],
        n_val_trajectories=tr_cfg["n_val_sequences"],
    )
    dataset = grid.generate()
    obs = dataset.observations[0]                       # (25, n_x)
    # ceilings below stay on CPU (pure linear algebra on `obs`); only
    # model-facing sequences move to the run device
    train_seqs = [obs[t].to(device) for t in dataset.train_trajectories]
    val_seqs = [obs[t].to(device) for t in dataset.val_trajectories]
    adj_train = dataset.adjacency_train

    print(f"\nData: {len(train_seqs)} train / {len(val_seqs)} val sequences, "
          f"obs_dim={n_x}")

    # ------------------------------------------------- analytical ceilings
    neighbour_mean = torch.stack([
        obs[torch.where(adj_train[s] > 0)[0]].mean(dim=0)
        for s in range(obs.shape[0])
    ])
    W_lin = torch.linalg.lstsq(obs, neighbour_mean).solution

    def eval_pred_fn(pred_fn) -> tuple[float, float]:
        """Evaluate a predictor s -> x_hat on validation trajectories."""
        mse = cos = n = 0
        for traj in dataset.val_trajectories:
            for t in range(len(traj) - 1):
                s, sn = traj[t].item(), traj[t + 1].item()
                p = pred_fn(s)
                tgt = obs[sn]
                mse += F.mse_loss(p, tgt).item()
                cos += F.cosine_similarity(p[None], tgt[None]).item()
                n += 1
        return mse / n, cos / n

    bayes_mse, bayes_cos = eval_pred_fn(lambda s: neighbour_mean[s])
    lin_mse, lin_cos = eval_pred_fn(lambda s: obs[s] @ W_lin)
    print(f"\nCeilings:  Bayes  MSE={bayes_mse:.3f} cos={bayes_cos:.3f}"
          f"   |  Linear  MSE={lin_mse:.3f} cos={lin_cos:.3f}")
    tracker.log({
        "ceiling/bayes_mse": bayes_mse,
        "ceiling/bayes_cos": bayes_cos,
        "ceiling/linear_mse": lin_mse,
        "ceiling/linear_cos": lin_cos,
    })

    # ---------------------------------------------------------------- masks
    def build_mask(kind: str, seed: int):
        if kind == "dense":
            return None, {}
        if kind == "random":
            m = erdos_renyi_mask(
                n_g, topo_cfg["k"], seed=seed
            )
            return m, {"mask_kind": "random", "mask_density":
                       float(m.sum() / m.numel())}
        if kind == "small_world":
            res = SmallWorldTopology(
                n=n_g,
                k=topo_cfg["k"],
                beta=topo_cfg["beta"],
                seed=seed,
                n_random_controls=topo_cfg["n_random_controls"],
            ).generate()
            return res.mask, {
                "mask_kind": "small_world",
                "mask_density": float(res.mask.sum() / res.mask.numel()),
                "sigma_sw": res.sigma_sw,
                "omega": res.omega,
                "swi": res.swi,
            }
        raise ValueError(f"Unknown topology: {kind}")

    masks: dict[str, tuple] = {}
    for kind in ["random", "small_world"]:
        masks[kind] = build_mask(kind, seeds[0])
        if masks[kind][1]:
            print(f"  mask[{kind}]: {masks[kind][1]}")
            tracker.log({f"topology/{k}": v for k, v in masks[kind][1].items()
                         if isinstance(v, (int, float))})

    # ------------------------------------------------------------ helpers
    def evaluate_tem(model: TEMCore) -> tuple[float, float]:
        model.eval()
        mse = cos = n = 0
        for traj, seq in zip(dataset.val_trajectories, val_seqs):
            model.reset_state()
            with torch.no_grad():
                for t in range(len(traj) - 1):
                    out = model.forward(seq[t], bind=False)
                    tgt = seq[t + 1]
                    mse += F.mse_loss(out.x_pred, tgt).item()
                    cos += F.cosine_similarity(
                        out.x_pred[None], tgt[None]
                    ).item()
                    n += 1
        return mse / n, cos / n

    def train_tem(variant: dict, mask, seed: int) -> tuple[TEMCore, dict]:
        legacy = variant.get("legacy", False)
        bind_mode = "current" if legacy else tem_cfg["bind_mode"]
        hint = 0.5 if legacy else tem_cfg["memory_hint_weight"]
        normalize = True if legacy else tem_cfg["normalize_pred"]
        full_loss = False if legacy else tem_cfg["full_sequence_loss"]

        torch.manual_seed(seed)
        model = TEMCore(
            n_g=n_g,
            n_x=n_x,
            memory_type=variant["memory"],
            topology_mask=mask,
            gamma=tem_cfg["gamma"],
            engram_slots=tem_cfg["engram_slots"],
            engram_k_wta=tem_cfg["engram_k_wta"],
            engram_beta=tem_cfg["engram_beta"],
            bind_mode=bind_mode,
            memory_hint_weight=hint,
            normalize_pred=normalize,
            readout_mode="fixed",   # Stage-6 ablation predates the 7.5 gate
            seed=seed,
        )
        place(model, device)
        opt = torch.optim.Adam(model.parameters(), lr=tr_cfg["lr"])
        losses = []

        for _ in range(tr_cfg["n_epochs"]):
            model.train()
            epoch_loss = 0.0
            for seq in train_seqs:
                model.reset_state()
                opt.zero_grad()
                total = torch.zeros(1, device=device)
                last = None
                for t in range(len(seq) - 1):
                    out = model.forward(seq[t], bind=True)
                    last = F.mse_loss(out.x_pred, seq[t + 1])
                    total = total + last
                loss = last if not full_loss else total / (len(seq) - 1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), tr_cfg["grad_clip"]
                )
                opt.step()
                epoch_loss += loss.item()
            losses.append(epoch_loss / len(train_seqs))

        metrics = {"final_train_loss": losses[-1], "train_losses": losses}
        return model, metrics

    def train_baseline(name: str, seed: int):
        cfg_b = exp_config["baselines"]
        torch.manual_seed(seed)
        if name == "gru":
            model = GRUBaseline(n_x=n_x, hidden_dim=cfg_b["hidden_dim"])
        else:
            model = TransformerBaseline(
                n_x=n_x,
                d_model=cfg_b["d_model"],
                nhead=cfg_b["nhead"],
                num_layers=cfg_b["num_layers"],
            )
        place(model, device)
        opt = torch.optim.Adam(model.parameters(), lr=tr_cfg["lr"])
        losses = []

        for _ in range(tr_cfg["n_epochs"]):
            model.train()
            epoch_loss = 0.0
            for seq in train_seqs:
                opt.zero_grad()
                if name == "gru":
                    preds, _ = model.forward_sequence(seq)
                    loss = F.mse_loss(preds[:-1], seq[1:])
                else:
                    out = model.forward(seq)
                    loss = F.mse_loss(out.prediction[:-1], seq[1:])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), tr_cfg["grad_clip"]
                )
                opt.step()
                epoch_loss += loss.item()
            losses.append(epoch_loss / len(train_seqs))

        model.eval()
        mse = cos = n = 0
        with torch.no_grad():
            for seq in val_seqs:
                if name == "gru":
                    preds, _ = model.forward_sequence(seq)
                    preds = preds[:-1]
                else:
                    preds = model.forward(seq).prediction[:-1]
                tgt = seq[1:]
                mse += F.mse_loss(preds, tgt).item()
                cos += F.cosine_similarity(preds, tgt, dim=-1).mean().item()
                n += 1
        return model, {
            "final_train_loss": losses[-1],
            "train_losses": losses,
            "val_mse": mse / n,
            "val_cos": cos / n,
        }

    # ------------------------------------------------------------ run all
    variants = exp_config["variants"]
    results: dict[str, dict] = {}

    print("\n--- Training TEM variants ---")
    for variant in variants:
        name = variant["name"]
        if variant["topology"] == "dense":
            mask, minfo = None, {}
        elif variant["topology"] in masks:
            mask, minfo = masks[variant["topology"]]
        else:
            mask, minfo = build_mask(variant["topology"], seeds[0])

        runs = []
        for seed in seeds:
            model, m = train_tem(variant, mask, seed)
            m["val_mse"], m["val_cos"] = evaluate_tem(model)
            runs.append(m)

        params = sum(p.numel() for p in model.parameters())
        agg = {
            "params": params,
            "val_mse": float(np.mean([r["val_mse"] for r in runs])),
            "val_mse_std": float(np.std([r["val_mse"] for r in runs])),
            "val_cos": float(np.mean([r["val_cos"] for r in runs])),
            "val_cos_std": float(np.std([r["val_cos"] for r in runs])),
            "final_train_loss": float(
                np.mean([r["final_train_loss"] for r in runs])
            ),
            "train_losses": runs[0]["train_losses"],
            "mask_info": minfo,
        }
        results[name] = agg

        print(f"  {name:20s} params={params:6d}  "
              f"valMSE={agg['val_mse']:.3f}±{agg['val_mse_std']:.3f}  "
              f"valCos={agg['val_cos']:.3f}±{agg['val_cos_std']:.3f}")

        tracker.log({
            f"ablation/{name}/val_mse": agg["val_mse"],
            f"ablation/{name}/val_mse_std": agg["val_mse_std"],
            f"ablation/{name}/val_cos": agg["val_cos"],
            f"ablation/{name}/val_cos_std": agg["val_cos_std"],
            f"ablation/{name}/params": params,
            f"ablation/{name}/final_train_loss": agg["final_train_loss"],
        })

    # ------------------------------------------------------- baselines
    if exp_config.get("include_baselines", False):
        print("\n--- Training baselines ---")
        for name in ["gru", "transformer"]:
            runs = []
            for seed in seeds:
                model, m = train_baseline(name, seed)
                runs.append(m)

            params = sum(p.numel() for p in model.parameters())
            agg = {
                "params": params,
                "val_mse": float(np.mean([r["val_mse"] for r in runs])),
                "val_mse_std": float(np.std([r["val_mse"] for r in runs])),
                "val_cos": float(np.mean([r["val_cos"] for r in runs])),
                "val_cos_std": float(np.std([r["val_cos"] for r in runs])),
                "final_train_loss": float(
                    np.mean([r["final_train_loss"] for r in runs])
                ),
                "train_losses": runs[0]["train_losses"],
                "mask_info": {},
            }
            results[name] = agg

            print(f"  {name:20s} params={params:6d}  "
                  f"valMSE={agg['val_mse']:.3f}±{agg['val_mse_std']:.3f}  "
                  f"valCos={agg['val_cos']:.3f}±{agg['val_cos_std']:.3f}")

            tracker.log({
                f"ablation/{name}/val_mse": agg["val_mse"],
                f"ablation/{name}/val_cos": agg["val_cos"],
                f"ablation/{name}/params": params,
            })

    # ------------------------------------------------------------ table
    print("\n" + "=" * 78)
    print(f"  {'Variant':20s} {'Params':>7s} {'Maskρ':>6s} "
          f"{'Val MSE':>13s} {'Val Cos':>13s}")
    print("  " + "-" * 74)
    for name, r in results.items():
        density = r["mask_info"].get("mask_density")
        density_s = f"{density:.3f}" if density else "1.000"
        print(f"  {name:20s} {r['params']:7d} {density_s:>6s} "
              f"{r['val_mse']:8.3f}±{r['val_mse_std']:.3f} "
              f"{r['val_cos']:8.3f}±{r['val_cos_std']:.3f}")
    print("  " + "-" * 74)
    print(f"  {'Bayes ceiling':20s} {'-':>7s} {'-':>6s} "
          f"{bayes_mse:13.3f} {bayes_cos:13.3f}")
    print(f"  {'Linear ceiling':20s} {'-':>7s} {'-':>6s} "
          f"{lin_mse:13.3f} {lin_cos:13.3f}")
    print("=" * 78)

    # -------------------------------------------------------- visualization
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = list(results.keys())
        colors = ["#9E9E9E", "#2196F3", "#00BCD4", "#4CAF50",
                  "#FF9800", "#E91E63", "#7E57C2", "#607D8B"]

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

        # Panel 1: validation MSE
        mse_vals = [results[n]["val_mse"] for n in names]
        mse_err = [results[n]["val_mse_std"] for n in names]
        axes[0].bar(range(len(names)), mse_vals, yerr=mse_err,
                    color=colors[:len(names)], capsize=3, alpha=0.85)
        axes[0].axhline(bayes_mse, color="red", ls="--", lw=1.5,
                        label=f"Bayes ceiling ({bayes_mse:.2f})")
        axes[0].set_xticks(range(len(names)))
        axes[0].set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        axes[0].set_ylabel("Validation MSE")
        axes[0].set_title("Next-observation prediction error")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3, axis="y")

        # Panel 2: validation cosine similarity (higher = better)
        cos_vals = [results[n]["val_cos"] for n in names]
        cos_err = [results[n]["val_cos_std"] for n in names]
        axes[1].bar(range(len(names)), cos_vals, yerr=cos_err,
                    color=colors[:len(names)], capsize=3, alpha=0.85)
        axes[1].axhline(bayes_cos, color="red", ls="--", lw=1.5,
                        label=f"Bayes ceiling ({bayes_cos:.2f})")
        axes[1].axhline(lin_cos, color="black", ls=":", lw=1.5,
                        label=f"Linear ceiling ({lin_cos:.2f})")
        axes[1].set_xticks(range(len(names)))
        axes[1].set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        axes[1].set_ylabel("Cosine similarity  (higher = better)")
        axes[1].set_title("Prediction direction accuracy")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, alpha=0.3, axis="y")

        # Panel 3: parameter efficiency
        for i, n in enumerate(names):
            axes[2].scatter(results[n]["params"], results[n]["val_cos"],
                            s=90, color=colors[i], zorder=3, edgecolor="white")
            axes[2].annotate(n, (results[n]["params"], results[n]["val_cos"]),
                             fontsize=7, xytext=(5, 4),
                             textcoords="offset points")
        axes[2].axhline(bayes_cos, color="red", ls="--", lw=1.5)
        axes[2].set_xlabel("Parameters")
        axes[2].set_ylabel("Val cosine similarity")
        axes[2].set_xscale("log")
        axes[2].set_title("Accuracy vs. model size")
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = Path("experiments/plots/step6_ablation.png")
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=110)
        plt.close()
        print(f"\nPlot saved: {plot_path}")
        tracker.log_artifact(plot_path)
    except ImportError:
        print("\n(matplotlib not available — skipping plot)")

    tracker.finish()
    print("\n✓ Experiment complete.")


if __name__ == "__main__":
    main(CONFIG_PATH)
