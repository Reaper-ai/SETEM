#!/usr/bin/env python3
"""Backfill W&B time-series curves from already-saved per-seed results.json.

Historical runs logged only final summary scalars and a per-stage
``stage_losses`` list (one final epoch loss per continual stage), plus the
``R`` probe matrix.  This tool replays those existing measurements as proper
step-indexed W&B curves so older experiments have curves without retraining.

Usage:
  source .venv/bin/activate
  PYTHONPATH=results python agent/tools/backfill_wandb_curves.py --dry-run
  PYTHONPATH=results python agent/tools/backfill_wandb_curves.py --mode offline

Note: per-epoch (sub-stage) curves are only available for runs executed
with the updated training runners; this backfill covers per-stage loss,
per-stage continual accuracy, and final validation / zero-shot metrics.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results"))

from src.utils.tracking import (TrainingCurveLogger, WandbTracker,
                                load_config)


def collect(patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    for pat in patterns:
        files += [Path(p) for p in glob.glob(str(ROOT / pat), recursive=True)]
    return sorted(set(files))


def finite(v):
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="Count curve points without contacting W&B")
    ap.add_argument("--mode", default="offline",
                    choices=["online", "offline", "disabled"])
    ap.add_argument("--pattern", action="append", default=None,
                    help="Glob (relative to repo root) of results.json files; "
                         "defaults to all results/stage*/**/*_seed*/results.json")
    ap.add_argument("--limit", type=int, default=None,
                    help="Process at most N files")
    args = ap.parse_args()

    patterns = args.pattern or ["results/stage*/**/*_seed*/results.json"]
    files = collect(patterns)
    if args.limit:
        files = files[:args.limit]

    wandb_cfg = {**load_config(ROOT / "configs" / "wandb.yaml"),
                 "mode": "disabled" if args.dry_run else args.mode,
                 "project": "TEM-backfill"}
    tracker = WandbTracker(wandb_cfg, {"backfill": True, "n_files": len(files)})
    total_points = 0
    n_files = 0

    for path in files:
        try:
            d = json.loads(path.read_text())
        except Exception:
            continue
        losses = d.get("stage_losses") or []
        R = d.get("R")
        if not losses and R is None:
            continue
        parts = path.relative_to(ROOT).parts
        seed = parts[-2].split("_seed")[-1]
        arm = parts[-2].split("_seed")[0]
        stage_name = parts[1] if len(parts) > 1 else "unknown"
        name = f"{stage_name}/{arm}"
        K = max(len(losses), len(R) if R is not None else 0)
        if K == 0:
            continue

        curve = TrainingCurveLogger(tracker, name, seed,
                                    epochs_per_stage=1, enabled=not args.dry_run)
        for k in range(K):
            loss = finite(losses[k]) if k < len(losses) else None
            curve.record_epoch(k, 0, train_loss=loss)
            r_row = None
            if R is not None:
                try:
                    r_row = [finite(float(R[k][j]))
                             for j in range(len(R[k]))]
                except Exception:
                    r_row = None
            curve.record_stage(k, r_row=r_row,
                               acc=(finite(float(sum(v for v in r_row
                                                     if v is not None)
                                                  / max(1, sum(v is not None
                                                               for v in r_row))))
                                    if r_row else None))
        curve.record_stage(K - 1,
                           acc=finite(d.get("acc")),
                           bwt=finite(d.get("bwt")),
                           extra={"val_mse": finite(d.get("val_mse")),
                                  "val_cos": finite(d.get("val_cos"))})
        total_points += len(curve.records)
        n_files += 1
        if not args.dry_run:
            # Attach the backfilled curve to the raw log under a separate key
            # so subsequent aggregations ignore it.
            d["wandb_backfill_curve"] = curve.records
            path.write_text(json.dumps(d, indent=1))

    tracker.finish()
    print(f"{'[DRY RUN] ' if args.dry_run else ''}Backfill: "
          f"{n_files} files, {total_points} curve points")


if __name__ == "__main__":
    main()
