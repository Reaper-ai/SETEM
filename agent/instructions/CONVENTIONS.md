# Code Conventions & Style Guide

## Package Management
- **Use `uv add <package>` to add dependencies** — never create requirements.txt
- `uv sync` to install all dependencies
- `uv run <script>` to execute scripts

## Python Style
- Python 3.11+, strictly typed (`from __future__ import annotations`)
- Type hints on all function signatures and class attributes
- Dataclasses for data structures
- No opaque wrapper frameworks — clean, modular, self-contained

## File Layout
```
src/<module>/<file>.py:
    - Module docstring with math equations in LaTeX
    - Imports (stdlib → third-party → local)
    - Constants
    - Classes / Functions
    - if __name__ == "__main__": demo block

experiments/stepN_<name>.py:
    - CONFIG_PATH = "configs/experiments/expN_<name>.yaml" at top
    - main(config_path: str) -> None
    - if __name__ == "__main__": main(CONFIG_PATH)
```

## Config Files (YAML)
- Global: `configs/wandb.yaml`
- Per-stage: `configs/tiny_grid.yaml`
- Per-experiment: `configs/experiments/expN_<name>.yaml`
- Loaded via `yaml.safe_load()` — no CLI arguments

## Git Workflow
- Commit after every meaningful change
- Message format: `<stage>: <description>`
- Example: `stage1: implement tiny grid world data generator`

## W&B Tracking
- Use `src/utils/tracking.py` → `WandbTracker` class
- Log metrics every epoch/step
- Log config at init
- Call `finish()` at end
