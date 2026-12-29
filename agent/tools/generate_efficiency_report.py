#!/usr/bin/env python3
"""Phase 3D deliverable: verified efficiency report from raw measurements.

Reads `results/stage19_efficiency/efficiency.json` and emits
`agent/docs/efficiency_report.md`, distinguishing theoretical/active
capacity metrics from measured dense-masked implementation costs.

Run:
  source .venv/bin/activate && python agent/tools/generate_efficiency_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
E = json.loads((ROOT / "results" / "stage19_efficiency" / "efficiency.json").read_text())


SD = E.get("models_sd", {})


def fmt(v, nd=3, sv=None):
    if v is None or (isinstance(v, float) and v != v):
        return "---"
    if isinstance(v, int):
        return f"{v:,}"
    t = f"{v:.{nd}f}"
    if sv is not None and isinstance(sv, (int, float)) and sv == sv:
        t += f"$\\pm${sv:.{nd}f}"
    return t


def main() -> None:
    md = ["# Efficiency report (verified measurements)", "",
          f"Device: {E.get('device_name', E.get('device'))}; "
          f"{E.get('n_seeds', 5)} seeds {E.get('seeds')}; mean $\\pm$ SD from "
          "`results/stage19_efficiency/efficiency.json`.", "",
          "## Methodology", "",
          "- **Stored MB** = parameters + buffers + memory tensors actually "
          "allocated by the PyTorch implementation.",
          "- **Total / active parameters** = all `nn.Parameter` elements vs "
          "non-deleted entries under the sparse mask (capacity metric).",
          "- **Impl FLOPs/step** = observed matrix products and elementwise "
          "ops on one forward pass (multiply-add = 2 FLOPs), counted via "
          "`TorchDispatchMode`.",
          "- **Analytic active FLOPs/step** = lower bound for a true sparse "
          "kernel (`2 × active W_a entries`), not achieved by the dense "
          "masked implementation.",
          "- **Query latency / throughput / retrieval / update cost** = "
          "CUDA-synchronised repeated timings after warm-up.",
          "",
          "## Results", "",
          "| Model | Stored MB | Total params | Active params | "
          "Impl FLOPs/step | Analytic active FLOPs | Query ms | "
          "Steps/s | Retrieval $\\mu$s | Update $\\mu$s | Train s/epoch |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    def pair(path, nd=3, with_sd=True):
        def walk(d):
            cur = d
            for k in path.split("/"):
                cur = cur.get(k) if isinstance(cur, dict) else None
            return cur
        return fmt(walk(r), nd, walk(SD.get(name, {})) if with_sd else None)

    for name, r in E["models"].items():
        qms = r.get("query_step_ms", r.get("latency_ms_per_step",
                                           r.get("latency_ms_per_token")))
        md.append(f"| `{name}` | {pair('storage/total_mb')} | "
                  f"{pair('storage/total_params', 0, False)} | "
                  f"{pair('storage/active_params', 0, False)} | "
                  f"{pair('flops_per_step', 0, False)} | "
                  f"{pair('active_step_flops_analytic', 0, False)} | "
                  f"{pair('query_step_ms')} | {pair('steps_per_s', 0, False)} | "
                  f"{pair('retrieval_us', 1)} | "
                  f"{pair('memory_update_us', 1)} | "
                  f"{pair('train_seconds_per_epoch')} |")
    md += ["", "## Interpretation and caveats", "",
           "1. The current implementation stores $W_a$ as a **dense masked "
           "tensor** and materialises the factorised $W_r$ per step. Active "
           "parameters and analytic active FLOPs therefore describe "
           "*capacity/lower-bound arithmetic*, not achieved runtime savings.",
           "2. Sparse and dense masked TEM arms have nearly identical stored "
           "MB and measured query latency: the mask saves parameters in the "
           "accounting, not FLOPs or memory in this implementation.",
           "3. Factorised relation pathways reduce stored parameters/MB "
           "substantially (e.g. `rel_factorized_r8` 0.956 MB vs `rel_full` "
           "6.690 MB), but materialising $W_r$ per step raises measured "
           "FLOPs with rank while latency changes only modestly.",
           "4. Memory-capacity sweep (`cap_slots_*`) separates the cost of "
           "the episodic bank from the recurrent operator.",
           "5. All timings are mean $\\pm$ SD over five seeds on one "
           "device; no across-device CI is claimed.", ""]
    (ROOT / "agent" / "docs" / "efficiency_report.md").write_text("\n".join(md))
    print("wrote agent/docs/efficiency_report.md")


if __name__ == "__main__":
    main()
