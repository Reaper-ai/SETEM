# kaggle_runner.py
"""Stage 10 starter entry point for Kaggle (T4 / P100, 16 GB VRAM).

Bundled by `scripts/package_kaggle.py` into dist/sw_etem_kaggle.zip for
direct upload as a Kaggle Dataset.

Usage inside a Kaggle notebook (GPU attached, this dataset added as
input):

    !python kaggle_runner.py

What it does
  1. chdir to the dataset root (repo layout: src/, configs/,
     experiments/).
  2. Runs experiments/step10_wn18rr_kaggle.main() with the YAML config —
     no CLI arguments, everything is configured in
     configs/exp10_wn18rr.yaml.
  3. On Kaggle (/kaggle/working present) W&B automatically switches to
     offline mode; sync later with `wandb sync` from a machine with the
     wandb/ directory.

Checkpointing (9-hour session limits)
  Every model x seed writes results/stage10_wn18rr/<variant>_seed<seed>/:
    - ckpt_stage1.pt ... ckpt_stage5.pt  (model + optimizer + R so far,
      written after every continual stage E0..E4)
    - results.json                       (run complete)
  Re-running the same cell SKIPS completed model-seeds and resumes
  mid-model from the highest checkpoint. To resume across Kaggle
  sessions, persist results/ to an output dataset (or commit the kernel
  output) and re-attach it next time.

Knobs
  Full experiment .... configs/exp10_wn18rr.yaml
  Smoke test (mock graph, all 8 arms, 1 seed, <60 s):
      SW_ETEM_DEMO=1 python kaggle_runner.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    # run from the dataset root regardless of how the kernel invokes us
    os.chdir(Path(__file__).resolve().parent)
    sys.path.insert(0, ".")

    # keep W&B local on Kaggle unless the user explicitly overrides
    os.environ.setdefault("WANDB_MODE", "offline")

    from experiments.step10_wn18rr_kaggle import main as run_stage10

    demo = os.environ.get("SW_ETEM_DEMO", "0") == "1"
    run_stage10("configs/exp10_wn18rr.yaml", demo=demo)


if __name__ == "__main__":
    main()
