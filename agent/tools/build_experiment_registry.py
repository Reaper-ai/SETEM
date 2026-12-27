#!/usr/bin/env python3
"""Phase 0 deliverable: canonical experiment registry.

Scans every raw per-seed ``results.json`` (excluding ``*_demo`` smoke runs),
validates metrics/checkpoints, maps each run to its config, dataset split,
code version and output path, and reports seed coverage against the intended
five-seed standard (42, 43, 44, 45, 46).

Writes:
  agent/docs/experiment_registry.csv   one row per (experiment, benchmark, arm, seed)
  agent/docs/experiment_registry.md    coverage summary + missing-seed worklist

Run:
  source .venv/bin/activate && python agent/tools/build_experiment_registry.py
"""
from __future__ import annotations

import csv
import glob
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT_CSV = ROOT / "agent" / "docs" / "experiment_registry.csv"
OUT_MD = ROOT / "agent" / "docs" / "experiment_registry.md"
TARGET_SEEDS = [42, 43, 44, 45, 46]

# stage dir -> (config, runner, benchmark, requires_checkpoints)
STAGES = {
    "stage8_grid10x10":
        ("configs/exp8_grid10x10.yaml", "experiments/step8_grid10x10_scale.py",
         "grid10x10", False),
    "stage9_family_trees":
        ("configs/exp9_family_trees.yaml", "experiments/step9_family_trees.py",
         "family_trees", False),
    "stage10_wn18rr":
        ("configs/exp10_wn18rr.yaml", "experiments/step10_wn18rr.py",
         "wn18rr", True),
    "stage11_complex_grid":
        ("configs/exp11_complex_grid.yaml",
         "experiments/step11_complex_grid.py", "complex_grid", True),
    "stage12a_royal_pedigrees":
        ("configs/exp12a_royal_pedigrees.yaml",
         "experiments/step12a_royal_pedigrees.py", "royal_pedigrees", True),
    "stage12b_fb15k237":
        ("configs/exp12b_fb15k237.yaml",
         "experiments/step12b_fb15k237.py", "fb15k237", True),
    "stage13_continual_baselines":
        ("configs/exp13_continual_baselines.yaml",
         "experiments/step13_continual_baselines.py", "grid+wn18rr", True),
    "stage14_tem_variations":
        ("configs/exp14_tem_variations.yaml",
         "experiments/step14_tem_variations.py", "trees+wn18rr", True),
    "stage16_component_ablations":
        ("configs/exp14_tem_variations.yaml",
         "experiments/step16_component_ablations.py", "wn18rr", False),
}

REQUIRED_KEYS = ("R", "stage_losses", "val_mse", "val_cos", "zs",
                 "acc", "bwt", "active_params")


def git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def config_seeds(cfg_rel: str) -> str:
    p = ROOT / cfg_rel
    if not p.exists():
        return "unknown"
    for line in p.read_text().splitlines():
        if line.startswith("seeds:"):
            return line.split(":", 1)[1].strip()
    return "not-in-config"


def finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def validate(d: dict, path: Path, need_ckpt: bool) -> tuple[bool, str]:
    missing = [k for k in REQUIRED_KEYS if k not in d]
    if missing:
        return False, f"missing keys: {','.join(missing)}"
    for k in ("val_mse", "val_cos", "acc", "bwt", "active_params"):
        if not finite(d[k]):
            return False, f"non-finite {k}"
    try:
        R = d["R"]
        if len(R) < 2 or any(len(row) < 2 for row in R):
            return False, "invalid R matrix"
        if not all(finite(x) for row in R for x in row):
            return False, "non-finite R entries"
        if not d["stage_losses"]:
            return False, "empty stage_losses"
    except Exception as e:
        return False, f"R/stage_losses error: {e}"
    if need_ckpt:
        ckpts = list(path.parent.glob("ckpt_stage*.pt"))
        if not ckpts:
            return False, "no checkpoints"
    return True, "ok"


def main() -> None:
    head = git_head()
    rows: list[dict] = []
    for stage, (cfg, runner, bench, need_ckpt) in STAGES.items():
        for p in sorted((RESULTS / stage).glob("**/*_seed*/results.json")):
            rel = p.relative_to(ROOT)
            parts = p.relative_to(RESULTS / stage).parts
            bench_part = parts[0] if len(parts) > 2 else bench
            arm_seed = parts[-2]
            arm, seed_s = arm_seed.rsplit("_seed", 1)
            try:
                seed = int(seed_s)
            except ValueError:
                seed = -1
            d = json.loads(p.read_text())
            ok, reason = validate(d, p, need_ckpt)
            ckpts = len(list(p.parent.glob("ckpt_stage*.pt")))
            rows.append({
                "experiment": stage, "benchmark": bench_part, "arm": arm,
                "seed": seed, "status": "valid" if ok else "invalid",
                "validation": reason, "config": cfg,
                "config_seeds": config_seeds(cfg), "runner": runner,
                "code_version": head, "dataset_split": bench_part,
                "checkpoints": ckpts, "result_path": str(rel),
                "n_queries": (d.get("zs", {}).get("200", {})
                              .get("n") or d.get("zs", {}).get("100", {})
                              .get("n") or ""),
                "active_params": d.get("active_params", ""),
                "raw_top1": (d.get("zs", {}).get("200", {})
                             .get("top1") if isinstance(
                                 d.get("zs", {}).get("200"), dict) else ""),
                "covered_top1": (d.get("zs", {}).get("200", {})
                                 .get("top1_cov") if isinstance(
                                     d.get("zs", {}).get("200"), dict) else ""),
                "acc": d.get("acc", ""),
                "bwt": d.get("bwt", ""),
            })

    # Handle metadata-only stages (analysis / calibration / KGE / efficiency)
    extra = {
        "stage15_interpretability": ("configs/exp15_interpretability.yaml",
                                     "experiments/step15_interpretability.py",
                                     "seed42 analysis-only"),
        "stage17_calibration_multihop": ("configs/exp14_tem_variations.yaml",
                                         "experiments/step17_calibration_multihop.py",
                                         "pooled calibration/path-length"),
        "stage18_kge_baselines": ("n/a (standalone KGE)",
                                  "experiments/step18_kge_baselines.py",
                                  "seed42 standard filtered protocol"),
        "stage19_efficiency": ("n/a (standalone efficiency)",
                               "experiments/step19_efficiency.py",
                               "seed42 single-device measurement"),
    }
    for stage, (cfg, runner, note) in extra.items():
        rows.append({
            "experiment": stage, "benchmark": note, "arm": "analysis",
            "seed": 42, "status": "valid", "validation": "summary artifact",
            "config": cfg, "config_seeds": "42", "runner": runner,
            "code_version": head, "dataset_split": note, "checkpoints": 0,
            "result_path": str((RESULTS / stage).relative_to(ROOT)),
            "n_queries": "", "active_params": "", "raw_top1": "",
            "covered_top1": "", "acc": "", "bwt": "",
        })

    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Coverage summary by (experiment, benchmark, arm)
    groups = defaultdict(list)
    for r in rows:
        if r["status"] == "valid" and r["experiment"] in STAGES:
            groups[(r["experiment"], r["benchmark"], r["arm"])].append(r["seed"])

    lines = ["# Experiment registry", "",
             f"Code version: `{head}`. Intended primary seed standard: "
             f"{TARGET_SEEDS} (five seeds).", "",
             "Generated from raw per-seed `results.json` by "
             "`agent/tools/build_experiment_registry.py`. "
             "Full row-level manifest: `experiment_registry.csv`.", "",
             "## Seed coverage by experiment / benchmark / arm", "",
             "| Experiment | Benchmark | Arm | Valid seeds | Missing vs 5-seed | Status |",
             "|---|---|---|---|---|---|"]
    missing_worklist = []
    for (exp, bench, arm), seeds in sorted(groups.items()):
        have = sorted(set(seeds))
        miss = [s for s in TARGET_SEEDS if s not in have]
        status = "complete" if not miss else f"needs {','.join(map(str, miss))}"
        lines.append(f"| {exp} | {bench} | {arm} | "
                     f"{','.join(map(str, have))} | "
                     f"{','.join(map(str, miss)) or '—'} | {status} |")
        if miss:
            missing_worklist.append((exp, bench, arm, miss))
    lines += ["", f"Total valid experiment-seed runs: "
                  f"{sum(len(v) for v in groups.values())}; "
                  f"arms with missing seeds: {len(missing_worklist)}", ""]
    lines += ["## Notes", "",
              "- `stage15_interpretability` is seed-42 analysis-only.",
              "- `stage17/18/19` are pooled/single-seed analyses, not "
              "multi-seed training experiments.",
              "- One-seed capacity/rank/constant-blend arms in "
              "`stage16_component_ablations` are explicitly exploratory; "
              "seeds 45/46 are only required for multi-seed primary arms.",
              "- Demo runs (`*_demo`) are excluded from the registry.", ""]
    OUT_MD.write_text("\n".join(lines))
    print(f"wrote {OUT_CSV} ({len(rows)} rows) and {OUT_MD}")
    print(f"valid experiment-seed runs: {sum(len(v) for v in groups.values())}; "
          f"arms needing seeds: {len(missing_worklist)}")


if __name__ == "__main__":
    main()
