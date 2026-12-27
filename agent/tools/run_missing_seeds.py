#!/usr/bin/env python3
"""Sequential five-seed completion driver (Phase 0/3A of REVISION_v2).

Runs ONLY the missing seeds 45 and 46 for primary multi-seed arms that
currently have valid seeds 42-44.  Never reruns completed seeds.  One heavy
process at a time, low priority, thread-capped; W&B runs are written offline
so they can be synced deliberately after validation.

Usage:
  source .venv/bin/activate
  PYTHONPATH=results OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 \
      python agent/tools/run_missing_seeds.py --batch priority
  ... --batch rest
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MISSING = [45, 46]
LOG = ROOT / "results" / "missing_seeds_chain.log"
TMP_CFG = Path("/tmp/opencode")

MULTI_SEED_16_ARMS = [
    "budget_hebbian", "cosine_top1", "hopfield_all_slots",
    "hopfield_fifo", "no_gate_additive", "no_memory", "no_scale_match",
]

BATCHES = {
    "priority": [
        ("step13_continual_baselines", "configs/exp13_continual_baselines.yaml"),
        ("step14_tem_variations", "configs/exp14_tem_variations.yaml"),
        ("stage16", None),
    ],
    "rest": [
        ("step11_complex_grid", "configs/exp11_complex_grid.yaml"),
        ("step12a_royal_pedigrees", "configs/exp12a_royal_pedigrees.yaml"),
    ],
}


def make_temp_cfg(cfg_rel: str) -> Path:
    src = (ROOT / cfg_rel).read_text()
    out = TMP_CFG / ("seeds45_46_" + Path(cfg_rel).name)
    lines = []
    for line in src.splitlines():
        if line.startswith("seeds:"):
            lines.append("seeds: [45, 46]")
        else:
            lines.append(line)
    out.write_text("\n".join(lines) + "\n")
    return out


def run(cmd: list[str], label: str) -> None:
    t0 = time.time()
    with LOG.open("a") as f:
        f.write(f"[START] {label} {time.strftime('%H:%M:%S')}\n")
        f.flush()
        p = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT,
                           env={**os.environ, "PYTHONPATH": "results",
                                "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                                "WANDB_MODE": "offline"})
        f.write(f"[END] {label} rc={p.returncode} "
                f"{time.time() - t0:.1f}s {time.strftime('%H:%M:%S')}\n")
        f.flush()
    print(f"{label}: rc={p.returncode} ({time.time() - t0:.1f}s)", flush=True)
    if p.returncode != 0:
        raise SystemExit(f"FAILED: {label}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", choices=list(BATCHES) + ["all"],
                    default="priority")
    args = ap.parse_args()
    batches = BATCHES["priority"] + BATCHES["rest"] if args.batch == "all" \
        else BATCHES[args.batch]
    TMP_CFG.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)

    for name, cfg_rel in batches:
        if name == "stage16":
            for arm in MULTI_SEED_16_ARMS:
                for seed in MISSING:
                    d = ROOT / "results" / "stage16_component_ablations" \
                        / "wn18rr" / f"{arm}_seed{seed}"
                    if (d / "results.json").exists():
                        print(f"skip {arm} seed{seed} (complete)", flush=True)
                        continue
                    run([sys.executable,
                         "experiments/step16_component_ablations.py",
                         "--arm", arm, "--seed", str(seed)],
                        f"stage16/{arm}/seed{seed}")
            continue
        cfg = make_temp_cfg(cfg_rel)
        # Runners hardcode CONFIG_PATH in __main__, so call main(cfg) directly.
        code = (f"import sys; sys.path.insert(0, 'experiments'); "
                f"import {name} as m; m.main({str(cfg)!r})")
        run([sys.executable, "-c", code], name)

    print("BATCH COMPLETE", flush=True)


if __name__ == "__main__":
    main()
