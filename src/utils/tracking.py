# src/utils/tracking.py
"""W&B experiment tracking wrapper for SW-ETEM.

Provides a clean WandbTracker class that initializes wandb runs,
logs metrics/artifacts, and finishes cleanly. Config-driven — no CLI args.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML config file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class WandbTracker:
    """Wraps wandb.init / wandb.log / wandb.finish with config-driven setup."""

    def __init__(self, wandb_config: dict, experiment_config: dict) -> None:
        """
        Initialize a wandb run.

        Args:
            wandb_config: Global wandb config (entity, project, mode).
            experiment_config: Experiment-specific config (merged into wandb config).
        """
        import wandb

        self._wandb = wandb

        # Merge experiment config into wandb config for logging
        merged_config = {**experiment_config}
        # Extract wandb-specific keys (tags, notes) but keep the rest as run config
        wandb_tags = merged_config.pop("wandb", {}).get("tags", [])
        wandb_notes = merged_config.pop("wandb", {}).get("notes", "")

        self.run = wandb.init(
            entity=wandb_config["entity"],
            project=wandb_config["project"],
            mode=wandb_config.get("mode", "online"),
            config=merged_config,
            tags=wandb_tags,
            notes=wandb_notes,
        )

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Log metrics to the current run."""
        if step is not None:
            self.run.log(metrics, step=step)
        else:
            self.run.log(metrics)

    def log_table(
        self, name: str, columns: list[str], data: list[list]
    ) -> None:
        """Log a tabular summary (e.g. a benchmark table) to the run.

        Args:
            name: Key for the logged table (e.g. "table/unified").
            columns: Column headers.
            data: One row per entry, aligned with `columns`.
        """
        table = self._wandb.Table(columns=columns, data=data)
        self.run.log({name: table})

    def log_artifact(self, file_path: str | Path) -> None:
        """Log a file as an artifact to the current run."""
        # offline runs have no run name yet (wandb.name is None) — a
        # fallback keeps artifact logging working in offline mode
        artifact = self._wandb.Artifact(
            name=self.run.name or Path(file_path).stem, type="file"
        )
        artifact.add_file(str(file_path))
        self.run.log_artifact(artifact)

    def finish(self) -> None:
        """Finish the run and upload remaining data."""
        self.run.finish()


if __name__ == "__main__":
    # Quick smoke test
    wandb_cfg = load_config("configs/wandb.yaml")
    exp_cfg = load_config("configs/experiments/exp1_explore_data.yaml")

    tracker = WandbTracker(wandb_cfg, exp_cfg)
    tracker.log({"test_metric": 0.95, "test_loss": 0.05})
    tracker.finish()
    print("WandbTracker smoke test passed.")
