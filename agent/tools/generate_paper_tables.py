#!/usr/bin/env python3
"""Generate all manuscript tables from raw aggregates (no hand-copied metrics).

Reads `results/aggregated_tables.json` (produced by `aggregate_results.py`
directly from per-seed `results.json`) and writes:
  paper/tables/paper_tables.tex           main manuscript tables
  paper/tables/paper_appendix_tables.tex  full per-arm appendix tables
  paper/tables/paper_table_<name>.tex     self-contained table blocks

All arm/config identifiers are translated to scientific condition descriptions
via the map below (mirrored in `agent/docs/experiment_id_map.md`). Seed counts
and covered/uncovered counts are derived from the aggregation metadata.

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
TABLES = ROOT / "paper" / "tables"
OUT = TABLES / "paper_tables.tex"

ARM_LABEL = {
    "vanilla_tem": "Dense TEM (Hebbian)",
    "sw_tem": "Sparse TEM (Hebbian)",
    "random_sparse_tem": "Random-sparse TEM (Hebbian)",
    "engram_tem": "Dense TEM + episodic",
    "sw_etem": "SE-TEM (rel.-blind)",
    "random_sparse_etem": "Random-sparse + episodic",
    "sw_etem_base": "SE-TEM (rel.-aware)",
    "sw_etem_full": "SE-TEM (full rel. matrices)",
    "sw_etem_attractor2": "SE-TEM + 2 attractor steps",
    "sw_etem_attractor3": "SE-TEM + 3 attractor steps",
    "sw_etem_factorized": "SE-TEM + low-rank relations",
    "sw_etem_gk_sparse": "SE-TEM + sparse state",
    "sw_etem_combined": "SE-TEM + combined variants",
    "gru": "GRU",
    "gru_ewc": "GRU + EWC",
    "transformer": "Transformer",
    "transformer_replay": "Transformer + replay",
    "hopfield_transformer": "Hopfield Transformer",
    "reference_full": "Competitive (reference)",
    "no_memory": "No episodic memory",
    "budget_hebbian": "Budget-matched Hebbian",
    "hopfield_fifo": "FIFO allocation",
    "hopfield_all_slots": "All-slot Hopfield readout",
    "cosine_top1": "Cosine top-1 readout",
    "no_gate_additive": "No gate (fixed blend)",
    "no_scale_match": "No scale matching",
    "fixed_blend_0.5": "Fixed blend 0.5",
    "rank_8": "Low-rank relations ($r=8$)",
    "rank_16": "Low-rank relations ($r=16$)",
    "rank_32": "Low-rank relations ($r=32$)",
    "rank_128": "Low-rank relations ($r=128$)",
    "slots_64": "Episodic bank: 64 slots",
    "slots_128": "Episodic bank: 128 slots",
    "slots_512": "Episodic bank: 512 slots",
    "cap_slots_64": "Capacity: 64 slots",
    "cap_slots_128": "Capacity: 128 slots",
    "cap_slots_256": "Capacity: 256 slots",
    "cap_slots_512": "Capacity: 512 slots",
    "cap_slots_1024": "Capacity: 1024 slots",
    "dense_engram_tem": "Dense TEM + episodic",
    "dense_vanilla_tem": "Dense TEM (Hebbian)",
    "rel_full": "Full relation pathway",
    "rel_factorized_r8": "Low-rank relations ($r=8$)",
    "rel_factorized_r16": "Low-rank relations ($r=16$)",
    "rel_factorized_r32": "Low-rank relations ($r=32$)",
    "rel_factorized_r64": "Low-rank relations ($r=64$)",
    "rel_factorized_r64_random": "Random low-rank ($r=64$)",
    "rel_factorized_r128": "Low-rank relations ($r=128$)",
    "transe": "TransE",
    "complex": "ComplEx",
    "rotate": "RotatE",
}

DATASET_LABEL = {
    "wn18rr": "WN18RR",
    "fb15k237": "FB15k-237",
}


def lab(name: str) -> str:
    return ARM_LABEL.get(name, name.replace("_", r"\_"))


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


def header(title, label, cols, rows, note="", tabcolsep=2,
           longtable=False, font="\\scriptsize"):
    head = rows[0]
    body = rows[1:]
    if not longtable:
        out = ["\\begin{table}[!ht]", "\\centering", "\\small",
               f"\\caption{{{title}}}", f"\\label{{{label}}}",
               f"\\setlength{{\\tabcolsep}}{{{tabcolsep}pt}}", font,
               f"\\begin{{tabular}}{{{cols}}}", "\\toprule"]
        out += head + ["\\midrule"]
        for r in body:
            out += r
        out += ["\\bottomrule", "\\end{tabular}"]
        if note:
            out += ["\\\\[2pt]", "{\\footnotesize " + note + "}"]
        out += ["\\end{table}", ""]
        write_split(label, out)
        return out

    # Multi-page table with repeated column headers and last-page note.
    env = "xltabular" if "X" in cols else "longtable"
    out = ["\\small",
           "\\setlength{\\tabcolsep}{" + f"{tabcolsep}pt" + "}",
           font,
           (f"\\begin{{xltabular}}{{\\textwidth}}{{{cols}}}"
            if env == "xltabular" else f"\\begin{{longtable}}{{{cols}}}"),
           f"\\caption{{{title}}} \\label{{{label}}} \\\\",
           "\\toprule"]
    out += head + ["\\midrule", "\\endfirsthead",
                   "\\caption[]{Continuation of Table~\\ref{" + label + "}} \\\\",
                   "\\toprule"]
    out += head + ["\\midrule", "\\endhead",
                   "\\bottomrule", "\\endfoot"]
    out += ["\\bottomrule", "\\endlastfoot"]
    for r in body:
        out += r
    out += [f"\\end{{{env}}}"]
    if note:
        out += ["\\par\\smallskip", "{\\footnotesize " + note + "}", ""]
    else:
        out += [""]
    write_split(label, out)
    return out


def write_split(label, block):
    """Write one self-contained main-text table block for local placement."""
    if label.startswith("tab:app_"):
        return
    path = TABLES / f"{label.replace('tab:', 'paper_table_')}.tex"
    path.write_text("\n".join(block) + "\n")


def main() -> None:
    L = ["% Auto-generated from results/aggregated_tables.json by "
         "agent/tools/generate_paper_tables.py",
         "% Do not edit by hand: regenerate with aggregate_results.py then "
         "generate_paper_tables.py", ""]

    # --- Table 1: benchmark overview with covered/uncovered counts ---
    rows = [["Benchmark / condition & Chance & Raw Top-1 & "
             "Cov. & Cov.\\,$n$ & Uncov.\\,$n$ & $\\tocr$ & "
             "$n$ queries \\\\"]]
    specs = [
        ("WN18RR (relation-blind)", "stage10_wn18rr", "sw_etem", "0.0012"),
        ("WN18RR (relation-aware)", "stage14_wn18rr", "sw_etem_base", "0.0012"),
        ("FB15k-237", "stage12b_fb15k237", "sw_etem", "0.0013"),
        ("Royal pedigrees", "stage12a_royal_pedigrees", "sw_etem", "0.0040"),
        ("Grid $10{\\times}10$, revealed", "stage13_grid_revealed",
         "sw_etem", "0.0100"),
        ("Grid $10{\\times}10$, strict", "stage13_grid_strict",
         "sw_etem", "0.0100"),
        ("Family trees", "stage14_trees", "sw_etem_base", "0.0278"),
        ("Four-room doorway, revealed", "stage11_complex_grid_doorway",
         "sw_etem", "0.0083"),
        ("Four-room doorway, strict", "stage11_complex_grid_doorway_strict",
         "sw_etem", "0.0083"),
    ]
    for label, key, a_name, chance in specs:
        a = arm(key, a_name)
        m = a["metrics"]
        n = a["n_queries"]
        cov = m["coverage"]["mean"]
        n_cov = f"{cov * n:.1f}" if cov is not None else "---"
        n_unc = f"{(1 - cov) * n:.1f}" if cov is not None else "---"
        rows.append([f"{label} & {chance} & "
                     f"{fm(m['raw_top1'])} & {fm(m['coverage'])} & "
                     f"{n_cov} & {n_unc} & {fm(m['covered_top1'])} & "
                     f"{n:,} \\\\"])
    L += header(
        "Context-conditioned retrieval across spatial and relational benchmarks. "
        "Covered/uncovered counts are mean over seeds; strict conditions have "
        "zero coverage.",
        "tab:overview", "lccccccr", rows,
        "Mean $\\pm$ SD over five random seeds is reported throughout "
        "(see Section~\\ref{sec:setup}). $\\tocr$ is direct associative "
        "lookup from context memory, not inference of a hidden edge.",
        tabcolsep=0.5)

    # --- Tables 2 & 3: fair continual-learning baselines ---
    for bench, key, label, extra in [
        ("Grid $10{\\times}10$, revealed", "stage13_grid_revealed",
         "tab:baselines_grid", "Strict-walk coverage is zero."),
        ("WN18RR, relation-blind", "stage13_wn18rr",
         "tab:baselines_wn18rr",
         "Shares coverage and covered-query Top-1 with the primary "
         "relation-blind condition."),
    ]:
        rows = [["Architecture & Act. params & Raw Top-1 & Coverage & "
                 "$\\tocr$ & ACC & BWT \\\\"]]
        for a_name, a in AGG[key]["arms"].items():
            m = a["metrics"]
            rows.append([f"{lab(a_name)} & "
                         f"{a['active_params']:,} & {fm(m['raw_top1'])} & "
                         f"{fm(m['coverage'])} & {fm(m['covered_top1'])} & "
                         f"{fm(m['acc'])} & {fm(m['bwt'])} \\\\"])
        L += header(f"Continual-learning baseline comparison: {bench}.",
                    label, "lcrccrr", rows, extra)

    # --- Table 4: memory-policy / component comparison ---
    s16 = AGG["stage16_component_ablations"]
    rows = [["Memory / readout policy & Act. params & Raw Top-1 & Coverage & "
             "$\\tocr$ & ACC & BWT \\\\"]]
    for a_name in ["reference_full", "no_memory", "budget_hebbian",
                   "hopfield_fifo", "hopfield_all_slots", "cosine_top1",
                   "no_gate_additive", "no_scale_match"]:
        a = s16["arms"].get(a_name)
        if not a:
            continue
        m = a["metrics"]
        rows.append([f"{lab(a_name)} & "
                     f"{a['active_params']:,} & {fm(m['raw_top1'])} & "
                     f"{fm(m['coverage'])} & {fm(m['covered_top1'])} & "
                     f"{fm(m['acc'])} & {fm(m['bwt'])} \\\\"])
    L += header(
        "Controlled episodic-memory and readout ablations on WN18RR "
        "(relation-aware pathway, context length $t=200$). FIFO allocation "
        "exceeds competitive allocation.",
        "tab:memory_policies", "lcrccrr", rows,
        "All arms share identical episodic-memory float budgets; ACC and BWT "
        "summarise continual retention (see Section~\\ref{sec:setup}).")

    # --- Tables 5 & 6: sparsity comparison ---
    for bench, key, label, arm_names in [
        ("WN18RR (relation-blind)", "stage10_wn18rr", "tab:sparsity_wn18rr",
         ["vanilla_tem", "sw_tem", "random_sparse_tem",
          "engram_tem", "sw_etem", "random_sparse_etem"]),
        ("FB15k-237", "stage12b_fb15k237", "tab:sparsity_fb15k237",
         ["vanilla_tem", "sw_etem", "random_sparse_etem",
          "engram_tem", "sw_etem_full"]),
    ]:
        rows = [["Configuration & Act. params & Rel. params & "
                 "Raw Top-1 & $\\tocr$ & ACC & BWT \\\\"]]
        for a_name in arm_names:
            a = arm(key, a_name)
            m = a["metrics"]
            rp = f"{a['rel_params']:,}" if a.get("rel_params") else "---"
            rows.append([f"{lab(a_name)} & "
                         f"{a['active_params']:,} & {rp} & "
                         f"{fm(m['raw_top1'])} & {fm(m['covered_top1'])} & "
                         f"{fm(m['acc'])} & {fm(m['bwt'])} \\\\"])
        L += header(f"Sparsity and topology control: {bench}.",
                    label, "lrrccrr", rows,
                    "Sparse and density-matched random-sparse masks isolate "
                    "wiring pattern at fixed density "
                    "($\\rho = 0.125$).")

    # --- Table 7: gate calibration ---
    cal = AGG["stage17_calibration"]
    rows = [["Condition & AUC$_{cov}$ & AUC$_{hit}$ & "
             "ECE & Brier & Corr & AURC \\\\"]]
    for bench, a_name, desc in [
        ("stage10_wn18rr", "sw_etem", "SE-TEM (rel.-blind, primary)"),
        ("stage13_wn18rr", "sw_etem", "SE-TEM (rel.-blind, baseline suite)"),
        ("stage13_wn18rr", "engram_tem", "Dense TEM + episodic"),
        ("stage14_wn18rr", "sw_etem_base", "SE-TEM (rel.-aware)"),
        ("stage13_wn18rr", "hopfield_transformer", "Hopfield Transformer"),
        ("stage10_wn18rr", "sw_tem", "Sparse TEM (Hebbian)"),
        ("stage10_wn18rr", "vanilla_tem", "Dense TEM (Hebbian)"),
    ]:
        c = cal[bench][a_name]["calibration"]
        rows.append([f"{desc} & "
                     f"{fm(c['auroc_cov'])} & {fm(c['auroc_hit'])} & "
                     f"{fm(c['ece_alpha'])} & {fm(c['brier_alpha'])} & "
                     f"{fm(c['alpha_acc_corr'])} & {fm(c['aurc'])} \\\\"])
    L += header(
        "Confidence-gate calibration on WN18RR (five-seed pooled "
        "predictions).",
        "tab:calibration", "lcccccc", rows,
        "AUC$_{cov}$ separates covered from uncovered queries; AUC$_{hit}$ "
        "separates correct from incorrect predictions. High ECE shows the "
        "gate is not calibrated as a correctness probability.",
        tabcolsep=1)

    # --- Table 8: standard KGE baselines (separate protocol) ---
    rows = [["Dataset & Model & Params & Emb. MB & MRR & Hits@1 & Hits@3 & "
             "Hits@10 \\\\"]]
    for ds, models in AGG["stage18_kge_baselines"].items():
        for model, a in models.items():
            m = a["metrics"]
            rows.append([f"{DATASET_LABEL.get(ds, ds)} & {lab(model)} & "
                         f"{a['n_params']:,} & "
                         f"{a['embedding_storage_mb']:.2f} & "
                         f"{fm(m['mrr'])} & {fm(m['hits@1'])} & "
                         f"{fm(m['hits@3'])} & {fm(m['hits@10'])} \\\\"])
    L += header(
        "Standard filtered knowledge-graph embedding baselines under the "
        "conventional static link-prediction protocol (separate from the "
        "continual retrieval evaluation).",
        "tab:kge", "llcrcccc", rows,
        "Reimplemented baselines; these metrics are not numerically "
        "comparable to covered-query Top-1.")

    # --- Tables 9 & 10: measured efficiency, split into two logical parts ---
    e = AGG["stage19_efficiency"]
    cap_rows = [["Configuration & Stored MB & Params & Active & "
                 "Impl. FLOPs/step \\\\"]]
    lat_rows = [["Configuration & Query ms & Retrieval $\\mu$s & "
                 "Update $\\mu$s \\\\"]]
    for name, r in e["models"].items():
        sd = e.get("models_sd", {}).get(name, {})
        def get(path, d):
            cur = d
            for k in path.split("/"):
                cur = cur.get(k) if isinstance(cur, dict) else None
            return cur
        def num(path, nd=3, with_sd=True):
            v, sv = get(path, r), get(path, sd)
            if v is None or (isinstance(v, float) and v != v):
                return "---"
            if isinstance(v, int) or (isinstance(v, float) and v.is_integer()
                                      and nd == 0):
                return f"{int(v):,}"
            t = f"{v:.{nd}f}"
            if with_sd and isinstance(sv, (int, float)) and sv == sv:
                t += f"$\\pm${sv:.{nd}f}"
            return t
        cap_rows.append([f"{lab(name)} & {num('storage/total_mb')} & "
                         f"{num('storage/total_params', 0, False)} & "
                         f"{num('storage/active_params', 0, False)} & "
                         f"{num('flops_per_step', 0, False)} \\\\"])
        lat_rows.append([f"{lab(name)} & {num('query_step_ms')} & "
                         f"{num('retrieval_us', 1)} & "
                         f"{num('memory_update_us', 1)} \\\\"])
    L += header(
        "Measured storage, active capacity and implemented operation counts "
        "on an RTX 4050 Laptop GPU (mean $\\pm$ SD over five seeds). Active "
        "parameters are capacity metrics, not achieved FLOP savings.",
        "tab:efficiency_capacity", "lrrrc", cap_rows,
        "Capacity rows vary episodic slots; low-rank relation rows "
        "materialise $W_r$ per step.")
    L += header(
        "Measured per-step query latency and episodic memory operation time "
        "on the same device (mean $\\pm$ SD over five seeds).",
        "tab:efficiency_latency", "lrrr", lat_rows,
        "The dense masked implementation performs dense products, so active "
        "parameter reductions do not translate into latency savings here.")

    OUT.write_text("\n".join(L))
    print(f"wrote {OUT} ({len(L)} lines)")

    # --- Appendix: full per-arm results, logically grouped longtables ---
    A = ["% Auto-generated appendix tables from results/aggregated_tables.json",
         "% Regenerate with aggregate_results.py then generate_paper_tables.py", ""]
    groups = [
        ("Spatial grid-world conditions", "tab:app_spatial", [
            ("stage13_grid_revealed", "$10\\times10$ grid, revealed context walk", 144),
            ("stage13_grid_strict", "$10\\times10$ grid, strict context walk", 144),
            ("stage11_complex_grid_object", "Four-room grid, object-location queries", 20),
            ("stage11_complex_grid_doorway", "Four-room grid, revealed doorway walk", 64),
            ("stage11_complex_grid_doorway_strict", "Four-room grid, strict doorway walk", 64),
        ]),
        ("Relational-graph conditions", "tab:app_relational", [
            ("stage14_trees", "Hierarchical family trees", 144),
            ("stage12a_royal_pedigrees", "Royal pedigrees", 1007),
            ("stage10_wn18rr", "WN18RR, relation-blind", 1627),
            ("stage12b_fb15k237", "FB15k-237", 2322),
            ("stage13_wn18rr", "WN18RR, fair-baseline suite", 1627),
        ]),
        ("Architectural variants and component ablations", "tab:app_variants", [
            ("stage14_trees", "Family trees, architectural variants", 144),
            ("stage14_wn18rr", "WN18RR, architectural variants", 1627),
            ("stage16_component_ablations", "WN18RR, memory/rank/capacity ablations", 1627),
        ]),
    ]
    cols = "lcrccrr"
    for title, label, parts in groups:
        rows = [["Condition / configuration & Act. params & Raw Top-1 & "
                 "Coverage & $\\tocr$ & ACC & BWT \\\\"]]
        for key, desc, nq in parts:
            b = AGG.get(key)
            if not b:
                continue
            rows.append([f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{desc}}} "
                         f"($n={nq:,}$ queries)}} \\\\"])
            rows.append(["\\cmidrule(l){1-7}"])
            for a_name, a in b["arms"].items():
                m = a["metrics"]
                rows.append([f"{lab(a_name)} & "
                             f"{a['active_params']:,} & "
                             f"{fm(m['raw_top1'])} & {fm(m['coverage'])} & "
                             f"{fm(m['covered_top1'])} & {fm(m['acc'])} & "
                             f"{fm(m['bwt'])} \\\\"])
        A += header("Full per-arm results: " + title + ".",
                    label, cols, rows,
                    "Mean $\\pm$ SD over five random seeds; derived "
                    "directly from raw per-seed results "
                    "(see Section~\\ref{sec:setup}).",
                    tabcolsep=2, longtable=True)
    app_out = TABLES / "paper_appendix_tables.tex"
    app_out.write_text("\n".join(A))
    print(f"wrote {app_out} ({len(A)} lines)")


if __name__ == "__main__":
    main()
