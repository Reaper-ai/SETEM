#!/usr/bin/env python3
"""Aggregate every result table directly from per-seed raw result logs.

Reads results/stage*/**/results.json (per seed), computes mean, sample SD,
SE, 95% t-based CI, query counts, covered/uncovered accuracies, and exact
paired permutation tests for the key comparisons. Writes:

  results/aggregated_tables.json   machine-readable full record
  agent/docs/generated_tables.md   formatted Markdown tables

Run:
  source .venv/bin/activate && python agent/tools/aggregate_results.py
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT_JSON = RESULTS / "aggregated_tables.json"
OUT_MD = ROOT / "agent" / "docs" / "generated_tables.md"

# two-sided 95% t critical values by degrees of freedom
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
       6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def stats(vals):
    vals = [float(v) for v in vals
            if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "se": None, "ci95": None,
                "values": []}
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    ci = float(T95.get(n - 1, 1.96) * se) if n > 1 else 0.0
    return {"n": n, "mean": m, "sd": sd, "se": se, "ci95": ci,
            "values": vals}


def paired_test(a_vals, b_vals):
    """Exact paired permutation test over all 2^n sign flips (n <= 8)."""
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    n = len(a)
    if n == 0 or n != len(b):
        return {"n": 0}
    d = a - b
    obs = float(d.mean())
    if n <= 10:
        total = 1 << n
        cnt = 0
        for mask in range(total):
            signs = np.array([1.0 if (mask >> i) & 1 else -1.0
                              for i in range(n)])
            if abs(float((d * signs).mean())) >= abs(obs) - 1e-15:
                cnt += 1
        p = cnt / total
    else:
        p = float("nan")
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    ci = float(T95.get(n - 1, 1.96) * se) if n > 1 else 0.0
    return {"n": n, "mean_diff": obs, "sd_diff": sd, "ci95": ci,
            "p_exact_perm": float(p), "diffs": d.tolist()}


def load_seed_runs(pattern):
    runs = []
    for p in sorted(glob.glob(str(pattern))):
        d = json.loads(Path(p).read_text())
        seed = Path(p).parent.name.split("_seed")[-1]
        try:
            seed = int(seed)
        except ValueError:
            pass
        d["_seed"] = seed
        d["_path"] = str(Path(p).relative_to(ROOT))
        runs.append(d)
    return runs


def collect_arms(base, bench_subdir="", arm_filter=None):
    """Return arm -> list of per-seed raw results."""
    arms = {}
    pattern = (f"{base}/{bench_subdir}/*_seed*/results.json"
               if bench_subdir else f"{base}/*_seed*/results.json")
    for p in sorted(glob.glob(pattern)):
        d = json.loads(Path(p).read_text())
        arm = Path(p).parent.name.split("_seed")[0]
        if arm_filter and arm not in arm_filter:
            continue
        seed = Path(p).parent.name.split("_seed")[-1]
        try:
            seed = int(seed)
        except ValueError:
            pass
        d["_seed"] = seed
        d["_path"] = str(Path(p).relative_to(ROOT))
        arms.setdefault(arm, []).append(d)
    for arm in arms:
        arms[arm].sort(key=lambda r: r["_seed"])
    return arms


def zs_point(run, key):
    z = run["zs"][key]
    n = z.get("n")
    if n is None and isinstance(z.get("by_rel"), dict):
        try:
            n = int(sum(int(v.get("n", 0))
                        for v in z["by_rel"].values()))
        except Exception:
            n = None
    return {
        "top1": z.get("top1"),
        "top1_cov": z.get("top1_cov"),
        "top1_uncov": z.get("top1_uncov"),
        "coverage": z.get("coverage"),
        "top1_chained": z.get("top1_chained"),
        "alpha": z.get("alpha"),
        "conf": z.get("conf"),
        "n": n,
    }


def summarize_bench(base, bench_subdir, key, arm_order=None,
                    arm_filter=None):
    arms = collect_arms(base, bench_subdir, arm_filter)
    out = {"arms": {}, "comparisons": {}, "key": key,
           "base": str(Path(base).relative_to(ROOT)),
           "benchmark": bench_subdir or "wn18rr"}
    for arm, runs in arms.items():
        runs = sorted(runs, key=lambda r: r["_seed"])
        first = runs[0]
        zs = [zs_point(r, key) for r in runs]
        n_vals = [z["n"] for z in zs if z["n"] is not None]
        n = int(n_vals[0]) if n_vals else None
        cov_vals = [z["coverage"] for z in zs]
        cov_acc = [z["top1_cov"] for z in zs]
        raw = [z["top1"] for z in zs]
        rec = {
            "seeds": [r["_seed"] for r in runs],
            "n_seeds": len(runs),
            "params": first.get("params"),
            "active_params": first.get("active_params"),
            "rel_params": first.get("rel_params"),
            "memory_floats": first.get("memory_floats"),
            "rho": first.get("rho"),
            "flags": first.get("flags"),
            "spec": first.get("spec"),
            "n_queries": n,
            "n_covered_mean": (float(np.mean([c * n for c in cov_vals]))
                               if n else None),
            "metrics": {
                "val_mse": stats([r.get("val_mse") for r in runs]),
                "val_cos": stats([r.get("val_cos") for r in runs]),
                "raw_top1": stats(raw),
                "coverage": stats(cov_vals),
                "covered_top1": stats(cov_acc),
                "uncovered_top1": stats([z["top1_uncov"] for z in zs]),
                "chained_top1": stats([z["top1_chained"] for z in zs]),
                "alpha": stats([z["alpha"] for z in zs]),
                "conf": stats([z["conf"] for z in zs]),
                "acc": stats([r.get("acc") for r in runs]),
                "bwt": stats([r.get("bwt") for r in runs]),
            },
            "per_seed": [
                {"seed": r["_seed"], **z,
                 "acc": r.get("acc"), "bwt": r.get("bwt"),
                 "val_mse": r.get("val_mse"), "R": r.get("R")}
                for r, z in zip(runs, zs)
            ],
        }
        out["arms"][arm] = rec
    if arm_order:
        out["arms"] = {a: out["arms"][a] for a in arm_order if a in out["arms"]}

    per_seed_key = {
        "raw_top1": "top1",
        "covered_top1": "top1_cov",
        "coverage": "coverage",
        "chained_top1": "top1_chained",
        "uncovered_top1": "top1_uncov",
        "alpha": "alpha",
        "conf": "conf",
        "acc": "acc",
        "bwt": "bwt",
        "val_mse": "val_mse",
    }

    def comps(metric, pairs):
        for a, b in pairs:
            if a not in out["arms"] or b not in out["arms"]:
                continue
            if metric not in out["arms"][a]["metrics"]:
                continue
            # align by seed
            sa = {p["seed"]: p for p in out["arms"][a]["per_seed"]}
            sb = {p["seed"]: p for p in out["arms"][b]["per_seed"]}
            seeds = sorted(set(sa) & set(sb))
            pk = per_seed_key.get(metric, metric)
            va = [sa[s].get(pk) for s in seeds]
            vb = [sb[s].get(pk) for s in seeds]
            if any(v is None or (isinstance(v, float) and math.isnan(v))
                   for v in va + vb):
                continue
            out["comparisons"][f"{a}__vs__{b}__{metric}"] = paired_test(
                va, vb)

    # default comparisons: key metrics for all pairs vs first arm
    if out["arms"]:
        first = list(out["arms"].keys())[0]
        pairs = [(first, a) for a in list(out["arms"].keys())[1:]]
        for metric in ("raw_top1", "covered_top1", "chained_top1",
                       "acc", "bwt"):
            comps(metric, pairs)
    return out


def main():
    out = {}
    # ------------------------------------------------------------------ S10
    out["stage10_wn18rr"] = summarize_bench(
        RESULTS / "stage10_wn18rr", "", "200")
    # ------------------------------------------------------------------ S11
    for name, key in [("object", "100|object|revealed"),
                      ("doorway", "100|doorway|revealed"),
                      ("doorway_strict", "100|doorway|strict")]:
        out[f"stage11_complex_grid_{name}"] = summarize_bench(
            RESULTS / "stage11_complex_grid", "", key)
    # ------------------------------------------------------------------ S12a
    out["stage12a_royal_pedigrees"] = summarize_bench(
        RESULTS / "stage12a_royal_pedigrees", "", "100")
    # ------------------------------------------------------------------ S12b
    out["stage12b_fb15k237"] = summarize_bench(
        RESULTS / "stage12b_fb15k237", "", "200")
    # ------------------------------------------------------------------ S13
    out["stage13_grid_revealed"] = summarize_bench(
        RESULTS / "stage13_continual_baselines", "grid", "100|revealed")
    out["stage13_grid_strict"] = summarize_bench(
        RESULTS / "stage13_continual_baselines", "grid", "100|strict")
    out["stage13_wn18rr"] = summarize_bench(
        RESULTS / "stage13_continual_baselines", "wn18rr", "200|guided")
    # ------------------------------------------------------------------ S14
    out["stage14_trees"] = summarize_bench(
        RESULTS / "stage14_tem_variations", "trees", "100")
    out["stage14_wn18rr"] = summarize_bench(
        RESULTS / "stage14_tem_variations", "wn18rr", "200")
    # ------------------------------------------------------------------ S16
    s16_base = RESULTS / "stage16_component_ablations"
    if s16_base.exists() and list(s16_base.glob("**/results.json")):
        s16 = summarize_bench(s16_base, "wn18rr", "200")
        # Add the full relation-aware reference from Stage 14 (identical
        # WN18RR protocol, same seeds 42-44) as the comparison anchor.
        if "stage14_wn18rr" in out:
            import copy as _copy
            ref = _copy.deepcopy(
                out["stage14_wn18rr"]["arms"]["sw_etem_base"])
            ref["reference"] = "stage14_tem_variations/wn18rr/sw_etem_base"
            s16["arms"] = {"reference_full": ref, **s16["arms"]}
            s16["comparisons"] = {}
            first = "reference_full"
            for arm, a in s16["arms"].items():
                if arm == first:
                    continue
                sa = {p["seed"]: p for p in ref["per_seed"]}
                sb = {p["seed"]: p for p in a["per_seed"]}
                seeds = sorted(set(sa) & set(sb))
                for metric, pk in [("raw_top1", "top1"),
                                   ("covered_top1", "top1_cov"),
                                   ("chained_top1", "top1_chained"),
                                   ("acc", "acc"), ("bwt", "bwt")]:
                    va = [sa[s].get(pk) for s in seeds]
                    vb = [sb[s].get(pk) for s in seeds]
                    if any(v is None or (isinstance(v, float) and math.isnan(v))
                           for v in va + vb):
                        continue
                    s16["comparisons"][
                        f"{first}__vs__{arm}__{metric}"] = paired_test(va, vb)
        out["stage16_component_ablations"] = s16
    # ------------------------------------------------------------------ S17
    s17 = RESULTS / "stage17_calibration_multihop" / "summary.json"
    if s17.exists():
        raw17 = json.loads(s17.read_text())
        out["stage17_calibration_raw"] = raw17
        cal_fields = [
            "n", "coverage", "hit_rate", "hit_cov", "hit_uncov",
            "auroc_cov", "auroc_hit", "ece_alpha", "brier_alpha",
            "ece_conf", "brier_conf", "alpha_acc_corr",
            "conf_acc_corr", "mean_alpha", "mean_conf",
            "mean_alpha_cov", "mean_alpha_uncov", "acc_at_cov10",
            "acc_at_cov20", "acc_at_cov50", "aurc",
        ]
        depth_fields = ["n", "coverage", "guided_top1",
                        "guided_top1_cov", "chained_top1"]
        agg17 = {}
        for bench, arms in raw17.items():
            agg17[bench] = {}
            for arm, v in arms.items():
                per = v.get("per_seed", {})
                cal = {}
                for f in cal_fields:
                    vals = []
                    for rec in per.values():
                        c = rec.get("calibration", rec)
                        val = c.get(f)
                        if val is None:
                            continue
                        if isinstance(val, float) and math.isnan(val):
                            continue
                        vals.append(val)
                    cal[f] = stats(vals)
                depth = {}
                deps = set()
                for rec in per.values():
                    deps.update((rec.get("by_depth") or {}).keys())
                for d in sorted(deps, key=lambda x: (x == "5+", x)):
                    dm = {}
                    for f in depth_fields:
                        vals = []
                        for rec in per.values():
                            val = (rec.get("by_depth") or {}).get(d, {}).get(f)
                            if val is None:
                                continue
                            if isinstance(val, float) and math.isnan(val):
                                continue
                            vals.append(val)
                        dm[f] = stats(vals)
                    depth[str(d)] = dm
                agg17[bench][arm] = {
                    "seeds": sorted(per.keys()),
                    "calibration": cal,
                    "by_depth": depth,
                    "pooled_calibration_n": (
                        v.get("pooled_calibration", {}).get("n")),
                }
        out["stage17_calibration"] = agg17
    # ------------------------------------------------------------------ S18
    s18_base = RESULTS / "stage18_kge_baselines"
    if s18_base.exists():
        import re as _re
        s18 = {}
        for p in sorted(s18_base.glob("*_seed*.json")):
            d = json.loads(p.read_text())
            ds, model = d["dataset"], d["model"]
            s18.setdefault(ds, {}).setdefault(model, []).append(d)
        agg18 = {}
        for ds, models in s18.items():
            agg18[ds] = {}
            for model, runs in models.items():
                runs = sorted(runs, key=lambda r: r["seed"])
                m = {}
                for metric in ("mrr", "hits@1", "hits@3", "hits@10"):
                    m[metric] = stats(
                        [r["metrics"].get(metric) for r in runs])
                agg18[ds][model] = {
                    "seeds": [r["seed"] for r in runs],
                    "n_seeds": len(runs),
                    "epochs": runs[0]["epochs"],
                    "dim": runs[0]["dim"],
                    "n_params": runs[0]["n_params"],
                    "embedding_storage_mb": runs[0]["embedding_storage_mb"],
                    "train_seconds": stats(
                        [r.get("train_seconds") for r in runs]),
                    "eval_seconds": stats(
                        [r.get("eval_seconds") for r in runs]),
                    "n_queries": runs[0]["metrics"].get("n_queries"),
                    "metrics": m,
                }
        out["stage18_kge_baselines"] = agg18
    # ------------------------------------------------------------------ S19
    s19 = RESULTS / "stage19_efficiency" / "efficiency.json"
    if s19.exists():
        out["stage19_efficiency"] = json.loads(s19.read_text())
    # ------------------------------------------------------------------ S15
    s15 = RESULTS / "stage15_interpretability" / "summary.json"
    if s15.exists():
        d = json.loads(s15.read_text())
        out["stage15_interpretability"] = {
            "gate_calibration": d.get("gate_calibration"),
            "rate_maps": d.get("rate_maps"),
            "rollout_drift": d.get("rollout_drift"),
        }

    OUT_JSON.write_text(json.dumps(out, indent=1))

    # ----------------------------------------------------------- Markdown
    md = ["# Generated raw-result tables", "",
          "All entries are recomputed directly from per-seed "
          "`results.json` files by `agent/tools/aggregate_results.py`. "
          "Uncertainty is mean ± sample SD over seeds; 95% CI uses the "
          "two-sided t critical value.", ""]

    def f3(v):
        if v is None:
            return "—"
        return f"{v:.4f}"

    def fmt_metric(m, nd=4):
        if not m or m.get("mean") is None:
            return "—"
        return f"{m['mean']:.{nd}f} ± {m['sd']:.{nd}f}"

    labels = {
        "stage10_wn18rr": "Stage 10 WN18RR (relation-blind, 5 seeds)",
        "stage11_complex_grid_object": "Stage 11 complex grid — object",
        "stage11_complex_grid_doorway": "Stage 11 complex grid — doorway revealed",
        "stage11_complex_grid_doorway_strict": "Stage 11 complex grid — doorway strict",
        "stage12a_royal_pedigrees": "Stage 12a royal pedigrees",
        "stage12b_fb15k237": "Stage 12b FB15k-237",
        "stage13_grid_revealed": "Stage 13 grid (revealed)",
        "stage13_grid_strict": "Stage 13 grid (strict)",
        "stage13_wn18rr": "Stage 13 WN18RR",
        "stage14_trees": "Stage 14 family trees",
        "stage14_wn18rr": "Stage 14 WN18RR (relation-aware)",
        "stage16_component_ablations": "Stage 16 component ablations (WN18RR)",
    }
    for bkey, title in labels.items():
        if bkey not in out:
            continue
        b = out[bkey]
        md += [f"## {title}", "",
               f"Headline key `{b['key']}`; n_queries = "
               f"{next(iter(b['arms'].values()))['n_queries'] if b['arms'] else '—'}",
               "",
               "| Arm | Seeds | Act. params | Mem floats | Raw Top-1 | Coverage | "
               "Top-1\\|cov | Chained | ACC | BWT | Spec / note |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm, a in b["arms"].items():
            m = a["metrics"]
            spec = a.get("spec")
            if spec:
                note = (f"mem={spec.get('memory')}; read={spec.get('readout_mode')}; "
                        f"scale={spec.get('scale_match')}; "
                        f"alloc={spec.get('allocation_mode')}; "
                        f"retr={spec.get('retrieval_mode')}; "
                        f"rel={spec.get('relation_mode')}/{spec.get('rel_rank')}; "
                        f"slots={spec.get('engram_slots')}/topk={spec.get('engram_top_k')}")
            else:
                note = "reference (Stage 14 full model)"
            md.append(
                f"| {arm} | {a['n_seeds']} | {a['active_params']} | "
                f"{a['memory_floats']} | {fmt_metric(m['raw_top1'])} | "
                f"{fmt_metric(m['coverage'])} | "
                f"{fmt_metric(m['covered_top1'])} | "
                f"{fmt_metric(m['chained_top1'])} | "
                f"{fmt_metric(m['acc'])} | {fmt_metric(m['bwt'])} | {note} |")
        md.append("")
        if b["comparisons"]:
            md += ["Paired exact permutation tests (same seeds):", ""]
            for key, c in b["comparisons"].items():
                if c.get("n", 0) < 2:
                    continue
                md.append(
                    f"- `{key}`: Δ={c['mean_diff']:+.4f} "
                    f"(95% CI ±{c['ci95']:.4f}), "
                    f"p_exact={c['p_exact_perm']:.4f} (n={c['n']})")
            md.append("")

    # ------------------------------------------------- Stage 17 calibration
    if "stage17_calibration" in out:
        md += ["## Stage 17 calibration (pooled over seeds)", "",
               "| Bench / Arm | Seeds | Queries/seed | Coverage | Raw acc | Acc\\|cov | "
               "AUROC cov | AUROC hit | ECE alpha | Brier | Corr(alpha, hit) | "
               "AURC |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for bench, arms in out["stage17_calibration"].items():
            for arm, a in arms.items():
                c = a["calibration"]
                def fm(k, nd=4):
                    return fmt_metric(c.get(k), nd)
                n_str = f"{c['n']['mean']:.0f}" if c["n"]["mean"] else "—"
                md.append(
                    f"| {bench} / {arm} | {len(a['seeds'])} | "
                    f"{n_str} | "
                    f"{fm('coverage')} | {fm('hit_rate')} | "
                    f"{fm('hit_cov')} | {fm('auroc_cov')} | "
                    f"{fm('auroc_hit')} | {fm('ece_alpha')} | "
                    f"{fm('brier_alpha')} | {fm('alpha_acc_corr')} | "
                    f"{fm('aurc')} |")
        md += ["", "### Stage 17 path length (guided vs chained)", "",
               "| Bench / Arm | Depth | Queries/seed | Coverage | Guided raw | "
               "Guided\\|cov | Chained |", "|---|---|---|---|---|---|---|"]
        for bench, arms in out["stage17_calibration"].items():
            for arm, a in arms.items():
                for d, dm in a["by_depth"].items():
                    n_str = (f"{dm['n']['mean']:.0f}"
                             if dm["n"]["mean"] else "—")
                    md.append(
                        f"| {bench} / {arm} | {d} | "
                        f"{n_str} | "
                        f"{fmt_metric(dm['coverage'])} | "
                        f"{fmt_metric(dm['guided_top1'])} | "
                        f"{fmt_metric(dm['guided_top1_cov'])} | "
                        f"{fmt_metric(dm['chained_top1'])} |")
        md.append("")

    # ------------------------------------------------------- Stage 18 KGE
    if "stage18_kge_baselines" in out:
        md += ["## Stage 18 standard KGE baselines (filtered MRR / Hits@k)", "",
               "Single-seed reference baselines trained on the same KG "
               "train split; protocol differs from the continual episodic "
               "retrieval evaluation and is reported separately.", "",
               "| Dataset | Model | Seeds | Queries | Params | Emb MB | MRR | "
               "Hits@1 | Hits@3 | Hits@10 | Train s | Eval s |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for ds, models in out["stage18_kge_baselines"].items():
            for model, a in models.items():
                m = a["metrics"]
                md.append(
                    f"| {ds} | {model} | {a['n_seeds']} | {a['n_queries']} | "
                    f"{a['n_params']} | {a['embedding_storage_mb']:.2f} | "
                    f"{fmt_metric(m['mrr'])} | {fmt_metric(m['hits@1'])} | "
                    f"{fmt_metric(m['hits@3'])} | {fmt_metric(m['hits@10'])} | "
                    f"{a['train_seconds']['mean']:.1f} | "
                    f"{a['eval_seconds']['mean']:.1f} |")
        md.append("")

    # ------------------------------------------------------- Stage 19 efficiency
    if "stage19_efficiency" in out:
        e = out["stage19_efficiency"]
        md += ["## Stage 19 measured efficiency", "",
               f"Device: `{e.get('device_name', e.get('device'))}`; "
               "seed 42; single-step query latency and actual implementation "
               "storage/FLOPs.", "",
               "| Model | Kind | Stored MB | Mem MB | Params | Active params | "
               "Impl FLOPs/step | Active analytic FLOPs/step | Query ms | "
               "Steps/s | Retrieval us | Update us | Train s/epoch |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, r in e.get("models", {}).items():
            st = r.get("storage", {})
            def fm(v, nd=3):
                if v is None:
                    return "—"
                if isinstance(v, (int,)) and not isinstance(v, bool):
                    return f"{v:,}"
                if isinstance(v, float) and math.isnan(v):
                    return "—"
                return f"{v:.{nd}f}"
            fl = r.get("flops_per_step", r.get("flops_per_token"))
            lat = r.get("query_step_ms", r.get(
                "latency_ms_per_step", r.get("latency_ms_per_token")))
            md.append(
                f"| {name} | {r.get('kind','—')} | "
                f"{fm(st.get('total_mb'))} | {fm(st.get('memory_mb'))} | "
                f"{fm(st.get('total_params'))} | "
                f"{fm(st.get('active_params'))} | {fm(fl,0)} | "
                f"{fm(r.get('active_step_flops_analytic'),0)} | "
                f"{fm(lat)} | {fm(r.get('steps_per_s'),1)} | "
                f"{fm(r.get('retrieval_us'),1)} | "
                f"{fm(r.get('memory_update_us'),1)} | "
                f"{fm(r.get('train_seconds_per_epoch'),3)} |")
        md += ["", "Note: the current dense PyTorch implementation stores "
               "`W_a` as a dense masked tensor and materialises the "
               "factorized `W_r` per step, so active parameters and analytic "
               "active-arithmetic FLOPs are capacity/lower-bound metrics "
               "rather than achieved costs; stored MB and implemented "
               "FLOPs/latency are actual costs. `Impl FLOPs` counts matrix "
               "products and elementwise arithmetic observed on the forward "
               "pass (multiply-add = 2 FLOPs).", ""]

    md += ["## Seed coverage by stage", "",
           "| Stage | Seeds available |", "|---|---|"]
    for stage in ["stage10_wn18rr", "stage11_complex_grid",
                  "stage12a_royal_pedigrees", "stage12b_fb15k237",
                  "stage13_continual_baselines", "stage14_tem_variations",
                  "stage16_component_ablations"]:
        pats = glob.glob(str(RESULTS / stage / "**" / "*_seed*"), recursive=True)
        seeds = sorted({p.split("_seed")[-1].split("/")[0]
                        for p in pats if Path(p).is_dir()})
        md.append(f"| {stage} | {', '.join(seeds) if seeds else '—'} |")
    md.append("")

    OUT_MD.write_text("\n".join(md))
    print(f"wrote {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
