#!/usr/bin/env python3
"""Uniform five-seed completion: mask seed 42 for all five seeds, no exceptions.

Replaces the previously completed seeds 45/46 (which used mask seed 45 due
to a two-seed completion config) with runs from the canonical five-seed
configs so seeds[0]=42 determines the topology mask identically for all
seeds.  Also completes one-seed exploratory sweeps and single-seed analyses
(calibration, KGE, efficiency) to five seeds.

One heavy process at a time, low priority, thread caps.  W&B offline.

Usage:
  source .venv/bin/activate
  PYTHONPATH=results OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 \
      python agent/tools/uniform_five_seeds.py --phase u1
  ... --phase u2
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "results" / "uniform_five_seeds.log"
SEEDS = [42, 43, 44, 45, 46]
SWEEP_ARMS = ["fixed_blend_0.5", "slots_64", "slots_128", "slots_512",
              "rank_8", "rank_16", "rank_32", "rank_128"]
S16_MULTI = ["budget_hebbian", "cosine_top1", "hopfield_all_slots",
             "hopfield_fifo", "no_gate_additive", "no_memory",
             "no_scale_match"]


def run(cmd: list[str], label: str) -> None:
    t0 = time.time()
    with LOG.open("a") as f:
        f.write(f"[START] {label} {time.strftime('%H:%M:%S')}\n")
        f.flush()
        p = subprocess.run(cmd, cwd=str(ROOT), stdout=f,
                           stderr=subprocess.STDOUT,
                           env={**os.environ, "PYTHONPATH": "results",
                                "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                                "WANDB_MODE": "offline"})
        f.write(f"[END] {label} rc={p.returncode} "
                f"{time.time() - t0:.1f}s {time.strftime('%H:%M:%S')}\n")
        f.flush()
    print(f"{label}: rc={p.returncode} ({time.time() - t0:.1f}s)", flush=True)
    if p.returncode != 0:
        raise SystemExit(f"FAILED: {label}")


def clear_seeds(stage_dir: Path, seeds=(45, 46)) -> None:
    removed = 0
    for p in stage_dir.glob("**/*_seed*"):
        if not p.is_dir():
            continue
        name = p.name
        for s in seeds:
            if name.endswith(f"_seed{s}"):
                shutil.rmtree(p)
                removed += 1
                break
    print(f"cleared {removed} seed{list(seeds)} dirs under {stage_dir.name}",
          flush=True)


def phase_u1():
    # Remove only the 45/46 runs that used mask seed 45; 42-44 stay intact.
    for stage in ["stage11_complex_grid", "stage12a_royal_pedigrees",
                  "stage13_continual_baselines", "stage14_tem_variations"]:
        clear_seeds(ROOT / "results" / stage)
    clear_seeds(ROOT / "results" / "stage16_component_ablations")

    # Canonical configs list all five seeds -> runners skip 42-44 and run
    # 45/46 with masks[0] = seed 42, matching seeds 42-44 exactly.
    for mod in ["step11_complex_grid", "step12a_royal_pedigrees",
                "step13_continual_baselines", "step14_tem_variations"]:
        run([sys.executable, "-c",
             f"import sys; sys.path.insert(0, 'experiments'); "
             f"import {mod} as m; m.main()"], mod)

    # Stage 16 multi-seed arms: seeds 45/46; sweep arms: seeds 42-46.
    for arm in S16_MULTI:
        for s in (45, 46):
            run([sys.executable, "experiments/step16_component_ablations.py",
                 "--arm", arm, "--seed", str(s)], f"stage16/{arm}/seed{s}")
    for arm in SWEEP_ARMS:
        for s in SEEDS:
            d = (ROOT / "results" / "stage16_component_ablations" / "wn18rr"
                 / f"{arm}_seed{s}")
            if (d / "results.json").exists():
                continue
            run([sys.executable, "experiments/step16_component_ablations.py",
                 "--arm", arm, "--seed", str(s)], f"stage16/{arm}/seed{s}")
    print("PHASE U1 COMPLETE", flush=True)


def phase_u2():
    # Step 17 calibration reads exp["seeds"] = [42..46] from updated configs.
    run([sys.executable, "experiments/step17_calibration_multihop.py"],
        "step17_calibration_5seed")
    # Step 18 KGE: six (dataset, model) combos x five seeds.
    for ds in ("wn18rr", "fb15k237"):
        for model in ("transe", "complex", "rotate"):
            for s in SEEDS:
                out = (ROOT / "results" / "stage18_kge_baselines"
                       / f"{ds}_{model}_seed{s}.json")
                if out.exists():
                    continue
                run([sys.executable, "experiments/step18_kge_baselines.py",
                     "--dataset", ds, "--model", model, "--seed", str(s)],
                    f"kge/{ds}_{model}/seed{s}")
    # Step 19 efficiency: five seeds in one process.
    run([sys.executable, "experiments/step19_efficiency.py"],
        "step19_efficiency_5seed")
    print("PHASE U2 COMPLETE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["u1", "u2", "all", "remaining"],
                    default="u1")
    args = ap.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    if args.phase in ("u1", "all"):
        phase_u1()
    if args.phase == "remaining":
        # Stages 11/12a/13/14 already have uniform mask seed 42 for all
        # five seeds; complete only Step 16 and the analysis stages.
        clear_seeds(ROOT / "results" / "stage16_component_ablations",
                    seeds=(45, 46))
        for arm in S16_MULTI:
            for s in (45, 46):
                run([sys.executable,
                     "experiments/step16_component_ablations.py",
                     "--arm", arm, "--seed", str(s)],
                    f"stage16/{arm}/seed{s}")
        for arm in SWEEP_ARMS:
            for s in SEEDS:
                d = (ROOT / "results" / "stage16_component_ablations"
                     / "wn18rr" / f"{arm}_seed{s}")
                if (d / "results.json").exists():
                    continue
                run([sys.executable,
                     "experiments/step16_component_ablations.py",
                     "--arm", arm, "--seed", str(s)],
                    f"stage16/{arm}/seed{s}")
    if args.phase in ("u2", "all", "remaining"):
        phase_u2()


if __name__ == "__main__":
    main()
