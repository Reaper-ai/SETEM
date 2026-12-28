#!/usr/bin/env python3
"""Phase 2 deliverable: generate all manuscript tables from raw aggregates.

Reads `results/aggregated_tables.json` (produced by `aggregate_results.py`
directly from per-seed `results.json`) and writes `agent/docs/paper_tables.tex`
with LaTeX tables for the manuscript and appendix. No metric is typed by
hand; every cell is derived from raw seed-level outputs.

Run:
  source .venv/bin/activate
  python agent/tools/aggregate_results.py
  python agent/tools/generate_paper_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGG = json.loads((ROOT / "results" / "aggregated_tables.json").read_text())
OUT = ROOT / "agent" / "docs" / "paper_tables.tex"


def tt(name):
    return r"\texttt{" + name.replace("_", r"\_") + "}"


def fm(m, nd=4):
    if not m or m.get("mean") is None:
        return "---"
    val = f"{m['mean']:.{nd}f}"
    if m.get("sd") and m["n"] > 1:
        val += f"$\\pm${m['sd']:.{nd}f}"
    elif m["n"] == 1:
        val += "$^{*}$"
    return val


def arm(key, name):
    return AGG[key]["arms"][name]


def header(title, label, cols, rows, note="", tabcolsep=2):
    out = ["\\begin{table}[t]", "\\centering", "\\small",
           f"\\caption{{{title}}}", f"\\label{{{label}}}",
           f"\\setlength{{\\tabcolsep}}{{{tabcolsep}pt}}", "\\scriptsize",
           f"\\begin{{tabular}}{{{cols}}}", "\\toprule"]
    for r in rows[:1]:
        out.extend(r if isinstance(r, list) else [r])
    out += ["\\midrule"]
    for r in rows[1:]:
        out.extend(r if isinstance(r, list) else [r])
    out += ["\\bottomrule", "\\end{tabular}"]
    if note:
        out += ["\\\\[2pt]", "{\\footnotesize " + note + "}"]
    out += ["\\end{table}", ""]
    return out


def main() -> None:
    L = ["% Auto-generated from results/aggregated_tables.json by "
         "agent/tools/generate_paper_tables.py",
         "% Do not edit by hand: regenerate with aggregate_results.py then "
         "generate_paper_tables.py", ""]

    # --- Table 1: benchmark summary (SE-TEM primary arm, per protocol) ---
    rows = [["Benchmark & Seeds & Chance & Raw Top-1 & Coverage & "
             "Top-1\\,$|\\,$cov & $n$ queries \\\\"]]
    specs = [
        ("WN18RR (relation-blind)", "stage10_wn18rr", "sw_etem", "0.0012"),
        ("WN18RR (relation-aware)", "stage13_wn18rr", "sw_etem", "0.0012"),
        ("WN18RR (relation-aware, dense)", "stage14_wn18rr",
         "sw_etem_base", "0.0012"),
        ("FB15k-237", "stage12b_fb15k237", "sw_etem", "0.0013"),
        ("Royal pedigrees", "stage12a_royal_pedigrees", "sw_etem", "0.0040"),
        ("Grid $10{\\times}10$ (revealed)", "stage13_grid_revealed",
         "sw_etem", "0.0100"),
        ("Grid $10{\\times}10$ (strict)", "stage13_grid_strict",
         "sw_etem", "0.0100"),
        ("Family trees", "stage14_trees", "sw_etem_base", "0.0278"),
        ("Complex grid doorway (revealed)",
         "stage11_complex_grid_doorway", "sw_etem", "0.0083"),
        ("Complex grid doorway (strict)",
         "stage11_complex_grid_doorway_strict", "sw_etem", "0.0083"),
    ]
    for label, key, a_name, chance in specs:
        a = arm(key, a_name)
        m = a["metrics"]
        cacc = fm(m["covered_top1"])
        rows.append([f"{label} & {a['n_seeds']} & {chance} & "
                     f"{fm(m['raw_top1'])} & {fm(m['coverage'])} & "
                     f"{cacc} & {a['n_queries']:,} \\\\"])
    L += header(
        "Context-conditioned relational retrieval across benchmarks. "
        "Raw Top-1 and Top-1 on covered queries ($\\tocr$), with query "
        "counts and seeds. Strict conditions have zero coverage.",
        "tab:auto_summary", "lcccccc", rows,
        "Representative sparse engram arm per protocol. "
        "Covered-query accuracy is direct associative lookup from context "
        "memory, not general zero-shot inference.")

    # --- Table 2: fair continual-learning baselines ---
    for bench, key, chance, note in [
        ("Grid $10{\\times}10$ (revealed)", "stage13_grid_revealed",
         "0.010", "3 seeds (42--44); strict coverage = 0."),
        ("WN18RR (relation-blind)", "stage13_wn18rr",
         "0.0012", "3 seeds (42--44)."),
    ]:
        rows = [["Arm & Seeds & Act. params & Raw Top-1 & Coverage & "
                 "$\\tocr$ & ACC & BWT \\\\"]]
        for a_name, a in AGG[key]["arms"].items():
            m = a["metrics"]
            rows.append([f"{tt(a_name)} & {a['n_seeds']} & "
                         f"{a['active_params']:,} & {fm(m['raw_top1'])} & "
                         f"{fm(m['coverage'])} & {fm(m['covered_top1'])} & "
                         f"{fm(m['acc'])} & {fm(m['bwt'])} \\\\"])
        L += header(f"Continual-learning baseline comparison: {bench}.",
                    f"tab:auto_baselines_{key}", "lccrcccrr", rows, note)

    # --- Table 3: memory-policy / component comparison (WN18RR) ---
    s16 = AGG["stage16_component_ablations"]
    rows = [["Policy / arm & Seeds & Act. params & Raw Top-1 & Coverage & "
             "$\\tocr$ & ACC & BWT \\\\"]]
    for a_name in ["reference_full", "no_memory", "budget_hebbian",
                   "hopfield_fifo", "hopfield_all_slots", "cosine_top1",
                   "no_gate_additive", "no_scale_match"]:
        a = s16["arms"].get(a_name)
        if not a:
            continue
        m = a["metrics"]
        rows.append([f"{tt(a_name)} & {a['n_seeds']} & "
                     f"{a['active_params']:,} & {fm(m['raw_top1'])} & "
                     f"{fm(m['coverage'])} & {fm(m['covered_top1'])} & "
                     f"{fm(m['acc'])} & {fm(m['bwt'])} \\\\"])
    L += header(
        "Controlled memory-policy comparison on WN18RR (relation-aware, "
        "context $t=200$). FIFO may exceed competitive allocation.",
        "tab:auto_memory_policies", "lccrcccrr", rows,
        "One-seed capacity/rank/constant-blend sweep points are omitted "
        "here and labelled exploratory in \texttt{generated\_tables.md}.")

    # --- Table 4: sparsity comparison (dense vs WS vs random sparse) ---
    for bench, key, arm_names in [
        ("WN18RR (relation-blind)", "stage10_wn18rr",
         ["vanilla_tem", "sw_tem", "random_sparse_tem",
          "engram_tem", "sw_etem", "random_sparse_etem"]),
        ("FB15k-237", "stage12b_fb15k237",
         ["vanilla_tem", "sw_etem", "random_sparse_etem",
          "engram_tem", "sw_etem_full"]),
    ]:
        rows = [["Arm & Seeds & Act. params & Rel. params & "
                 "Raw Top-1 & $\\tocr$ & ACC & BWT \\\\"]]
        for a_name in arm_names:
            a = arm(key, a_name)
            m = a["metrics"]
            rp = f"{a['rel_params']:,}" if a.get("rel_params") else "---"
            rows.append([f"{tt(a_name)} & {a['n_seeds']} & "
                         f"{a['active_params']:,} & {rp} & "
                         f"{fm(m['raw_top1'])} & {fm(m['covered_top1'])} & "
                         f"{fm(m['acc'])} & {fm(m['bwt'])} \\\\"])
        L += header(f"Sparsity and topology control: {bench}.",
                    f"tab:auto_sparsity_{key}", "lcrrccrr", rows,
                    "WS vs density-matched random sparse isolates topology; "
                    "sparsity reduces active parameters at matched retrieval.")

    # --- Table 5: calibration ---
    rows = [["Arm & Seeds & AUC$_{cov}$ & AUC$_{hit}$ & "
             "ECE & Brier & Corr & AURC \\\\"]]
    for bench, a_name in [("stage10_wn18rr", "sw_etem"),
                          ("stage13_wn18rr", "sw_etem"),
                          ("stage13_wn18rr", "engram_tem"),
                          ("stage14_wn18rr", "sw_etem_base"),
                          ("stage13_wn18rr", "hopfield_transformer"),
                          ("stage10_wn18rr", "sw_tem"),
                          ("stage10_wn18rr", "vanilla_tem")]:
        c = AGG["stage17_calibration"][bench][a_name]["calibration"]
        bench_l = {"stage10_wn18rr": "S10", "stage13_wn18rr": "S13",
                   "stage14_wn18rr": "S14"}.get(bench, bench.replace("_", r"\_"))
        rows.append([f"{tt(a_name)} ({bench_l}) & "
                     f"{len(AGG['stage17_calibration'][bench][a_name]['seeds'])} & "
                     f"{fm(c['auroc_cov'])} & {fm(c['auroc_hit'])} & "
                     f"{fm(c['ece_alpha'])} & {fm(c['brier_alpha'])} & "
                     f"{fm(c['alpha_acc_corr'])} & {fm(c['aurc'])} \\\\"])
    L += header(
        "Confidence-gate calibration: coverage detection vs prediction "
        "correctness (WN18RR, pooled over seeds).",
        "tab:auto_calibration", "lccccccc", rows,
        "The gate separates covered from uncovered queries far better than "
        "hit from miss; high ECE indicates miscalibration as a correctness "
        "probability.", tabcolsep=1)

    # --- Table 6: KGE baselines ---
    def fm_d(d, nd=3):
        return "---" if d is None or f"{d}" == "nan" else f"{d:.{nd}f}"
    rows = [["Dataset & Model & Params & Emb MB & MRR & Hits@1 & Hits@3 & "
             "Hits@10 \\\\"]]
    for ds, models in AGG["stage18_kge_baselines"].items():
        for model, a in models.items():
            m = a["metrics"]
            rows.append([f"{ds} & {tt(model)} & {a['n_params']:,} & "
                         f"{a['embedding_storage_mb']:.2f} & "
                         f"{fm_d(m['mrr']['mean'])} & "
                         f"{fm_d(m['hits@1']['mean'])} & "
                         f"{fm_d(m['hits@3']['mean'])} & "
                         f"{fm_d(m['hits@10']['mean'])} \\\\"])
    L += header(
        "Standard KGE baselines, filtered protocol (single seed; separate "
        "from the continual retrieval evaluation).",
        "tab:auto_kge", "llcrcccc", rows)

    # --- Table 7: measured efficiency ---
    e = AGG["stage19_efficiency"]
    rows = [["Model & Stored MB & Params & Active & Impl FLOPs/step & "
             "Query ms & Retrieval $\\mu$s & Update $\\mu$s \\\\"]]
    for name, r in e["models"].items():
        if not (name.startswith(("sw_", "dense_", "gru", "transformer",
                                 "hopfield_", "rel_", "cap_slots_"))):
            continue
        st = r["storage"]
        def num(v, nd=3):
            if v is None or (isinstance(v, float) and v != v):
                return "---"
            if isinstance(v, int):
                return f"{v:,}"
            return f"{v:.{nd}f}"
        rows.append([f"{tt(name)} & {num(st['total_mb'])} & "
                     f"{num(st['total_params'])} & {num(st['active_params'])} & "
                     f"{num(r.get('flops_per_step'), 0)} & "
                     f"{num(r.get('query_step_ms', r.get('latency_ms_per_step')))} & "
                     f"{num(r.get('retrieval_us'), 1)} & "
                     f"{num(r.get('memory_update_us'), 1)} \\\\"])
    L += header(
        "Measured efficiency (seed 42, RTX 4050 Laptop). Dense masked "
        "implementation: active counts are capacity metrics; stored MB.",
        "tab:auto_efficiency", "lrrrcrrr", rows,
        "Impl FLOPs count observed matrix products and elementwise ops; "
        "factorized pathways materialise $W_r$ per step.")

    OUT.write_text("\n".join(L))
    print(f"wrote {OUT} ({len(L)} lines)")

    # --- Appendix: full per-arm tables for every benchmark key ---
    A = ["% Auto-generated appendix tables from results/aggregated_tables.json",
         "% Regenerate with aggregate_results.py then generate_paper_tables.py", ""]
    keys = [
        "stage10_wn18rr", "stage11_complex_grid_object",
        "stage11_complex_grid_doorway", "stage11_complex_grid_doorway_strict",
        "stage12a_royal_pedigrees", "stage12b_fb15k237",
        "stage13_grid_revealed", "stage13_grid_strict", "stage13_wn18rr",
        "stage14_trees", "stage14_wn18rr", "stage16_component_ablations",
    ]
    for key in keys:
        b = AGG.get(key)
        if not b:
            continue
        rows = [["Arm & Seeds & Act. params & Raw Top-1 & Coverage & "
                 "$\\tocr$ & ACC & BWT \\\\"]]
        for a_name, a in b["arms"].items():
            m = a["metrics"]
            rows.append([f"{tt(a_name)} & {a['n_seeds']} & "
                         f"{a['active_params']:,} & "
                         f"{fm(m['raw_top1'])} & {fm(m['coverage'])} & "
                         f"{fm(m['covered_top1'])} & {fm(m['acc'])} & "
                         f"{fm(m['bwt'])} \\\\"])
        A += header(f"Full per-arm results: {tt(key)} "
                    f"($n={next(iter(b['arms'].values()))['n_queries']:,}$ "
                    "queries; raw metrics).",
                    f"tab:app_{key}", "lccrccrr", rows,
                    "One-seed sweep points are marked $^{*}$ and are "
                    "exploratory; no inferential claim is made from them.",
                    tabcolsep=1)
    app_out = ROOT / "agent" / "docs" / "paper_appendix_tables.tex"
    app_out.write_text("\n".join(A))
    print(f"wrote {app_out} ({len(A)} lines)")


if __name__ == "__main__":
    main()
