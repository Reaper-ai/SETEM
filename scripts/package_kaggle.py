# scripts/package_kaggle.py
"""Bundle Stages 10 + 12b into dist/sw_etem_kaggle.zip for a Kaggle Dataset.

Includes:
  src/                                 data pipeline + models + memory
  configs/exp10_wn18rr.yaml            WN18RR experiment (YAML only)
  configs/exp12b_fb15k237.yaml         FB15k-237 experiment (YAML only)
  configs/wandb.yaml                   W&B entity/project (offline on Kaggle)
  experiments/step10_wn18rr_kaggle.py  Stage 10 runner (checkpoint/resume)
  experiments/step12b_fb15k237_kaggle.py  Stage 12b runner (relation_mode)
  kaggle_runner.py                     starter entry point (stage selector)
  README.md                            Kaggle instructions (generated)
  data/wn18rr_cache.npz                if present -> offline Stage 10
  data/fb15k237_cache.npz              if present -> offline Stage 12b

Excludes __pycache__, wandb/, results/, dist/, .venv.

Run `python scripts/package_kaggle.py` and upload the zip (or its
contents) as a Kaggle Dataset, then attach it to a GPU kernel and run
`!python kaggle_runner.py` (stage10 by default;
`SW_ETEM_STAGE=12b python kaggle_runner.py` for FB15k-237).
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "sw_etem_kaggle.zip"

# (source path inside repo, arcname inside zip)
INCLUDE = [
    "configs/exp10_wn18rr.yaml",
    "configs/exp12b_fb15k237.yaml",
    "configs/wandb.yaml",
    "experiments/step10_wn18rr_kaggle.py",
    "experiments/step12b_fb15k237_kaggle.py",
    "kaggle_runner.py",
]
INCLUDE_DIRS = ["src"]                    # all *.py under src/
OPTIONAL = [                              # offline data after 1 download
    "data/wn18rr_cache.npz",
    "data/fb15k237_cache.npz",
]
EXCLUDE_PARTS = {"__pycache__", "wandb", ".venv", "results", "dist"}

README = """\
SW-ETEM on WN18RR + FB15k-237 — Kaggle starter (Stages 10 & 12b)
==================================================================

Two experiments in one dataset, both YAML-configured (no CLI):

  Stage 10   zero-shot link prediction + 5-stage continual learning on
             WN18RR, 8 model arms x 5 seeds
  Stage 12b  sequential FB15k-237 (K=2 tasks) with a learned relation
             pathway — factorized rank-64 W_r vs dense W_r ablation,
             8 arms x 5 seeds, per-stage checkpoints

Quick start
-----------
1. Upload this zip as a Kaggle Dataset (Dataset -> New Dataset ->
   upload zip or its contents).
2. New Notebook -> Add Input -> select the dataset; attach GPU
   (T4 or P100).
3. Run:

       !python kaggle_runner.py                     # Stage 10 (WN18RR)
       !SW_ETEM_STAGE=12b python kaggle_runner.py   # Stage 12b (FB15k-237)

   Smoke test first (mock graph, all arms, 1 seed, <60 s):

       SW_ETEM_DEMO=1 python kaggle_runner.py

Checkpointing across 9-hour sessions
------------------------------------
Each model x seed writes results/stage10_wn18rr/ or
results/stage12b_fb15k237/<variant>_seed<seed>/:
  ckpt_stage1.pt ... ckpt_stage5.pt  after every stage (model +
                                    optimizer + memory so far)
  results.json                      marks the run complete
Re-running skips completed model-seeds and resumes mid-model from the
highest checkpoint. Persist results/ to an output dataset (or commit
kernel output) to continue in the next session.

Configuration
-------------
Everything lives in configs/exp10_wn18rr.yaml and
configs/exp12b_fb15k237.yaml (seeds, epochs, topology, engram size,
relation_mode: full|factorized, context lengths, ...). No CLI arguments.

Data
----
data/wn18rr_cache.npz and data/fb15k237_cache.npz are bundled when
present -> fully offline. Without them, the first run downloads from
HuggingFace (mirror fallbacks included; run `!pip install datasets` if
needed).

Weights & Biases
----------------
On Kaggle the runner forces W&B offline mode (/kaggle/working detected);
metrics accumulate in wandb/ and can be synced later with `wandb sync`.
Set WANDB_MODE=online manually to log live instead.

Outputs
-------
  experiments/plots/step10_wn18rr.png     2x2 summary figure (Stage 10)
  experiments/plots/step12b_fb15k237.png  2x2 summary figure (Stage 12b)
  results/stage10_wn18rr/summary.json     per-model aggregates
  results/stage12b_fb15k237/summary.json  per-model aggregates
  console                                 unified table (Model | Active
                                          Params | rho | Val MSE | Val Cos |
                                          ZS Link Top-1|cov | ACC | BWT)
"""


def collect() -> list[tuple[Path, str]]:
    entries: list[tuple[Path, str]] = []
    for rel in INCLUDE:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"required file missing: {rel}")
        entries.append((p, rel))
    for d in INCLUDE_DIRS:
        for p in sorted((ROOT / d).rglob("*.py")):
            if EXCLUDE_PARTS & set(p.parts):
                continue
            entries.append((p, str(p.relative_to(ROOT))))
    for rel in OPTIONAL:
        p = ROOT / rel
        if p.exists():
            entries.append((p, rel))
        else:
            print(f"  (optional) {rel} not found — Kaggle will download "
                  "WN18RR on first run")
    return entries


def main() -> None:
    entries = collect()
    OUT.parent.mkdir(parents=True, exist_ok=True)

    # de-duplicate by arcname (defensive)
    seen: dict[str, Path] = {}
    for p, arc in entries:
        seen[arc] = p

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for arc, p in sorted(seen.items()):
            zf.write(p, arc)
        zf.writestr("README.md", README)

    total = sum(p.stat().st_size for p in seen.values())
    print(f"\nWrote {OUT.relative_to(ROOT)} "
          f"({OUT.stat().st_size / 1e6:.1f} MB zipped, "
          f"{total / 1e6:.1f} MB raw, {len(seen) + 1} files):")
    for arc in sorted(seen) + ["README.md"]:
        print(f"  {arc}")


if __name__ == "__main__":
    main()
