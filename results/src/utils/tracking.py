# src/utils/tracking.py
"""W&B experiment tracking wrapper for SW-ETEM.

Provides a clean WandbTracker class that initializes wandb runs,
logs metrics/artifacts, and finishes cleanly. Config-driven — no CLI args.

Time-series telemetry
---------------------
``WandbTracker`` maintains a monotonic ``step`` counter and exposes
``log_series`` so successive calls form genuine W&B curves rather than
isolated summary scalars.  ``TrainingCurveLogger`` wraps a run's per-epoch
and per-stage metrics on a single global-epoch step axis and attaches the
recorded curve to ``results.json`` for reproducibility.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML config file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def clean_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Convert non-finite floats to ``None`` (W&B-safe) and flatten one level."""
    out: dict[str, Any] = {}
    for k, v in metrics.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                key = f"{k}/{kk}"
                out[key] = (None if isinstance(vv, float)
                            and not math.isfinite(vv) else vv)
        elif isinstance(v, float) and not math.isfinite(v):
            out[k] = None
        else:
            out[k] = v
    return out


def top1_from_obs(preds, targets, obs_bank, max_samples: int = 128) -> float:
    """Next-observation Top-1 accuracy in the entity observation bank.

    ``preds`` and ``targets`` are observation vectors ``[N, obs_dim]``;
    ``obs_bank`` is ``[n_entities, obs_dim]``.  Nearest neighbour is taken
    by cosine similarity.  Deterministically subsamples at most
    ``max_samples`` vectors so per-epoch telemetry stays cheap.  Runs under
    ``torch.no_grad()`` so it cannot perturb training gradients or RNG.
    """
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        d = obs_bank.shape[-1]
        p = preds.detach().reshape(-1, d)
        t = targets.detach().reshape(-1, d)
        n = min(len(p), max_samples)
        if n == 0:
            return float("nan")
        idx = torch.linspace(0, len(p) - 1, steps=n,
                             device=p.device).long() if len(p) > n else \
            torch.arange(len(p), device=p.device)
        p, t = p[idx], t[idx]
        bank = F.normalize(obs_bank.detach(), dim=-1)
        pred_idx = (F.normalize(p, dim=-1) @ bank.T).argmax(dim=-1)
        tgt_idx = (F.normalize(t, dim=-1) @ bank.T).argmax(dim=-1)
        return float((pred_idx == tgt_idx).float().mean().item())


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
        self.step = 0

        # Merge experiment config into wandb config for logging
        merged_config = {**experiment_config}
        # Extract wandb-specific keys (tags, notes) but keep the rest as run config
        wandb_tags = merged_config.pop("wandb", {}).get("tags", [])
        wandb_notes = merged_config.pop("wandb", {}).get("notes", "")

        import os
        mode = os.environ.get("WANDB_MODE",
                              wandb_config.get("mode", "online"))
        self.run = wandb.init(
            entity=wandb_config["entity"],
            project=wandb_config["project"],
            mode=mode,
            config=merged_config,
            tags=wandb_tags,
            notes=wandb_notes,
        )

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Log metrics to the current run.

        If ``step`` is omitted, uses the tracker's monotonic step counter so
        successive calls form a time series instead of scattered single points.
        """
        payload = clean_metrics(metrics)
        if step is not None:
            self.step = max(self.step, int(step))
            self.run.log(payload, step=self.step)
        else:
            # Keep summary scalars on the current curve step rather than
            # advancing it, so interleaved summary logs never break W&B's
            # monotonic-step requirement for time-series curves.
            self.run.log(payload, step=self.step)

    def log_series(self, metrics: dict[str, Any], step: int) -> None:
        """Log one point of a named time series at an explicit step."""
        self.run.log(clean_metrics(metrics), step=int(step))
        self.step = max(self.step, int(step))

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
        self.run.log({name: table}, step=self.step)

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


class TrainingCurveLogger:
    """Record and stream per-epoch / per-stage training telemetry.

    Every call uses a single monotonic ``step`` axis (global epoch index
    ``stage * epochs_per_stage + epoch + 1``), so W&B renders real curves
    for train loss, train/validation accuracy, validation MSE, continual
    accuracy (ACC/BWT/R matrix), and zero-shot retrieval.  Records are kept
    in ``self.records`` and can be attached to ``results.json``.
    """

    def __init__(self, tracker: WandbTracker | None, name: str, seed: int,
                 epochs_per_stage: int = 1, start_stage: int = 0,
                 step_offset: int | None = None, enabled: bool = True) -> None:
        self.tracker = tracker
        self.name = name
        self.seed = seed
        self.epochs_per_stage = max(1, int(epochs_per_stage))
        self.start_stage = int(start_stage)
        # When several (arm, seed) runs share one W&B run, offset each
        # curve past the tracker's current step so W&B's global step axis
        # stays monotonic; metric keys are arm/seed-qualified so each
        # curve is still a clean time series in the UI.
        self.offset = (int(step_offset) if step_offset is not None
                       else int(tracker.step) if tracker is not None else 0)
        self.enabled = enabled and tracker is not None
        self.records: list[dict[str, Any]] = []

    def _emit(self, rec: dict[str, Any], metrics: dict[str, Any]) -> None:
        self.records.append(rec)
        if self.enabled:
            self.tracker.log_series(metrics, rec["step"])

    def step_for(self, stage: int, epoch: int = 0) -> int:
        return (self.offset
                + (int(stage) - self.start_stage) * self.epochs_per_stage
                + int(epoch) + 1)

    def record_epoch(self, stage: int, epoch: int, *,
                     train_loss: float | None = None,
                     train_top1: float | None = None,
                     extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Log one training epoch's metrics at its global-epoch step."""
        step = self.step_for(stage, epoch)
        prefix = f"train/{self.name}/s{self.seed}"
        metrics: dict[str, Any] = {
            f"{prefix}/stage": stage,
            f"{prefix}/epoch_in_stage": epoch,
            f"{prefix}/global_epoch": step,
        }
        rec: dict[str, Any] = {
            "kind": "epoch", "stage": stage, "epoch": epoch, "step": step,
        }
        if train_loss is not None:
            val = float(train_loss)
            metrics[f"{prefix}/loss"] = val
            rec["train_loss"] = val
        if train_top1 is not None:
            val = float(train_top1)
            metrics[f"{prefix}/top1"] = val
            rec["train_top1"] = val
        if extra:
            for k, v in extra.items():
                metrics[f"{prefix}/{k}"] = v
                rec[k] = v
        self._emit(rec, metrics)
        return rec

    def record_val(self, stage: int, *, epoch: int | None = None,
                   val_mse: float | None = None,
                   val_cos: float | None = None, val_top1: float | None = None,
                   extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Log validation metrics on the same global-epoch step axis.

        ``epoch`` defaults to the last epoch of the stage (end-of-stage
        validation); pass the current epoch when streaming per-epoch curves
        so the step never runs backwards.
        """
        ep = (self.epochs_per_stage - 1 if epoch is None else int(epoch))
        step = self.step_for(stage, ep)
        prefix = f"val/{self.name}/s{self.seed}"
        metrics: dict[str, Any] = {}
        rec: dict[str, Any] = {
            "kind": "val", "stage": stage, "epoch": ep, "step": step,
        }
        for k, v in [("mse", val_mse), ("cos", val_cos), ("top1", val_top1)]:
            if v is not None:
                val = float(v)
                metrics[f"{prefix}/{k}"] = val
                rec[f"val_{k}"] = val
        if extra:
            for k, v in extra.items():
                metrics[f"{prefix}/{k}"] = v
                rec[k] = v
        if metrics:
            self._emit(rec, metrics)
        return rec

    def record_stage(self, stage: int, *,
                     r_row: list[float] | None = None,
                     acc: float | None = None, bwt: float | None = None,
                     zs_top1: float | None = None,
                     zs_cov: float | None = None,
                     extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Log continual-probe and zero-shot metrics at a stage boundary."""
        step = self.step_for(stage, self.epochs_per_stage - 1)
        prefix = f"continual/{self.name}/s{self.seed}"
        metrics: dict[str, Any] = {}
        rec: dict[str, Any] = {
            "kind": "stage", "stage": stage, "epoch": self.epochs_per_stage - 1,
            "step": step,
        }
        if r_row is not None:
            for j, v in enumerate(r_row):
                metrics[f"{prefix}/R_{stage + 1}_{j + 1}"] = float(v)
                rec[f"R_{stage + 1}_{j + 1}"] = float(v)
        for k, v in [("acc", acc), ("bwt", bwt)]:
            if v is not None:
                metrics[f"model/{self.name}/s{self.seed}/{k}"] = float(v)
                rec[k] = float(v)
        if zs_top1 is not None:
            metrics[f"zs/{self.name}/s{self.seed}/top1"] = float(zs_top1)
            rec["zs_top1"] = float(zs_top1)
        if zs_cov is not None:
            metrics[f"zs/{self.name}/s{self.seed}/coverage"] = float(zs_cov)
            rec["zs_coverage"] = float(zs_cov)
        if extra:
            for k, v in extra.items():
                metrics[f"{prefix}/{k}"] = v
                rec[k] = v
        if metrics:
            self._emit(rec, metrics)
        return rec

    def attach(self, run: dict[str, Any], key: str = "training_curve"
               ) -> dict[str, Any]:
        """Attach the recorded time series to a results dict before saving."""
        run[key] = self.records
        return run

    def flush(self) -> None:
        """Replay all recorded metrics to W&B (e.g. after resuming a run)."""
        if not self.enabled:
            return
        for rec in self.records:
            prefix = f"train/{self.name}/s{self.seed}"
            payload: dict[str, Any] = {
                "stage": rec["stage"], "epoch": rec["epoch"],
            }
            for k, v in rec.items():
                if k in ("kind", "stage", "epoch", "step"):
                    continue
                if k.startswith("val_"):
                    payload[f"val/{self.name}/s{self.seed}/{k[4:]}"] = v
                else:
                    payload[f"{prefix}/{k}"] = v
            self.tracker.log_series(payload, rec["step"])


if __name__ == "__main__":
    # Quick smoke test (offline so no credentials needed)
    tracker = WandbTracker({"entity": "local", "project": "TEM-smoke",
                            "mode": "offline"}, {"smoke": True})
    curve = TrainingCurveLogger(tracker, "smoke_arm", 42,
                                epochs_per_stage=3)
    for ep in range(3):
        curve.record_epoch(0, ep, train_loss=1.0 - 0.1 * ep,
                           train_top1=0.1 + 0.2 * ep)
    curve.record_val(0, val_mse=0.7, val_cos=0.4, val_top1=0.3)
    curve.record_stage(0, r_row=[0.1, 0.2], acc=0.15, bwt=0.0,
                       zs_top1=0.25, zs_cov=0.3)
    assert len(curve.records) == 5
    tracker.finish()
    print("WandbTracker + TrainingCurveLogger smoke test passed.")
