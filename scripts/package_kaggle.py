# scripts/package_kaggle.py
"""Bundle Stage 10 into dist/sw_etem_kaggle.zip for a Kaggle Dataset.

Includes:
  src/                                 data pipeline + models + memory
  configs/exp10_wn18rr.yaml            the experiment (YAML only, no CLI)
  configs/wandb.yaml                   W&B entity/project (offline on Kaggle)
  experiments/step10_wn18rr_kaggle.py  the runner (checkpoint/resume)
  kaggle_runner.py                     starter entry point
  README.md                            Kaggle instructions (generated)
  data/wn18rr_cache.npz                if present -> fully offline Kaggle

Excludes __pycache__, wandb/, results/, dist/, .venv.

Run `python scripts/package_kaggle.py` and upload the zip (or its
contents) as a Kaggle Dataset, then attach it to a GPU kernel and run
`!python kaggle_runner.py`.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "sw_etem_kaggle.zip"

# (source path inside repo, arcname inside zip)
INCLUDE = [
    "configs/exp10_wn18rr.yaml",
    "configs/wandb.yaml",
    "experiments/step10_wn18rr_kaggle.py",
    "kaggle_runner.py",
]
INCLUDE_DIRS = ["src"]                    # all *.py under src/
OPTIONAL = ["data/wn18rr_cache.npz"]      # offline WN18RR after 1 download
EXCLUDE_PARTS = {"__pycache__", "wandb", ".venv", "results", "dist"}

README = """\
SW-ETEM on WN18RR — Kaggle starter (Stage 10)
==============================================

Zero-shot link prediction + 5-stage continual learning on a REAL
knowledge graph (WN18RR), 8 model arms x 5 seeds, packaged for a
T4/P100 (16 GB VRAM) session.

Quick start
-----------
1. Upload this zip as a Kaggle Dataset (Dataset -> New Dataset ->
   upload zip or its contents).
2. New Notebook -> Add Input -> select the dataset; attach GPU
   (T4 or P100).
3. Run:

       !python kaggle_runner.py

   Smoke test first (mock graph, all 8 arms, 1 seed, <60 s):

       SW_ETEM_DEMO=1 python kaggle_runner.py

Checkpointing across 9-hour sessions
------------------------------------
Each model x seed writes results/stage10_wn18rr/<variant>_seed<seed>/:
  ckpt_stage1.pt ... ckpt_stage5.pt  after every stage E0..E4
                                    (model + optimizer + R so far)
  results.json                      marks the run complete
Re-running skips completed model-seeds and resumes mid-model from the
highest checkpoint. Persist results/ to an output dataset (or commit
kernel output) to continue in the next session.

Configuration
-------------
Everything lives in configs/exp10_wn18rr.yaml (seeds, epochs, topology,
engram size, context lengths, ...). No CLI arguments.

Data
----
data/wn18rr_cache.npz is bundled when present -> fully offline. Without
it, the first run downloads WN18RR from HuggingFace (mirror fallbacks
included; requires `pip install datasets`, already available in Kaggle
images is NOT guaranteed -- run `!pip install datasets` if needed).

Weights & Biases
----------------
On Kaggle the runner forces W&B offline mode (/kaggle/working detected);
metrics accumulate in wandb/ and can be synced later with `wandb sync`.
Set WANDB_MODE=online manually to log live instead.

Outputs
-------
  experiments/plots/step10_wn18rr.png   2x2 summary figure
  results/stage10_wn18rr/summary.json   per-model aggregates
  console                               unified table (Model | Active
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
