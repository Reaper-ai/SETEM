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


def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and v != v):
        return "---"
    if isinstance(v, int):
        return f"{v:,}"
    return f"{v:.{nd}f}"


def main() -> None:
    md = ["# Efficiency report (verified measurements)", "",
          f"Device: {E.get('device_name', E.get('device'))}; "
          f"seed {E.get('seed')}; active measurements from "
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
    for name, r in E["models"].items():
        st = r["storage"]
        qms = r.get("query_step_ms", r.get("latency_ms_per_step",
                                           r.get("latency_ms_per_token")))
        md.append(f"| `{name}` | {fmt(st['total_mb'])} | "
                  f"{fmt(st['total_params'])} | {fmt(st['active_params'])} | "
                  f"{fmt(r.get('flops_per_step'), 0)} | "
                  f"{fmt(r.get('active_step_flops_analytic'), 0)} | "
                  f"{fmt(qms)} | {fmt(r.get('steps_per_s'), 0)} | "
                  f"{fmt(r.get('retrieval_us'), 1)} | "
                  f"{fmt(r.get('memory_update_us'), 1)} | "
                  f"{fmt(r.get('train_seconds_per_epoch'))} |")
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
           "5. All timings are single-seed, single-device measurements; "
           "no across-device or multi-seed latency CI is claimed.", ""]
    (ROOT / "agent" / "docs" / "efficiency_report.md").write_text("\n".join(md))
    print("wrote agent/docs/efficiency_report.md")


if __name__ == "__main__":
    main()
