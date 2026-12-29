"""Step 19: measured efficiency, storage, latency and throughput.

Measures ACTUAL implementation costs for the WN18RR-scale architectures
(n_g=256, n_x=64) rather than only counting "active parameters":

  * total stored parameters, active (unmasked) parameters, stored MB
  * episodic-memory storage in MB (float bank + bookkeeping)
  * FLOPs per recurrent step (FlopCounterMode on the real forward pass)
  * measured single-step latency and throughput (CUDA, RTX 4050 Laptop)
  * memory update/allocation and retrieval micro-latencies
  * training seconds per epoch for one 30-step x 16-trajectory task
    (measured on one 30-step trajectory then scaled by the 16 trajectories)
  * relation-pathway rank sweep: full dense W_rel vs factorised r in
    {8,16,32,48,64,128}

Important honesty note printed in the output: SW-ETEM stores W_a as a
dense (n_g,n_g) tensor masked by S, so active parameter count is a
capacity metric; the current dense PyTorch implementation does NOT reduce
stored memory or FLOPs unless a sparse layout/kernel is used.  The
factorised relation pathway DOES reduce stored parameters/MB in the
current code (it stores U,V,v_rel instead of n_rel dense matrices), while
its current implementation materialises W_r per step; we report both the
implemented and active-arithmetic FLOP counts.

Run:
  PYTHONPATH=results python experiments/step19_efficiency.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results"))
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.models.baselines import GRUBaseline, TransformerBaseline, HopfieldTransformer
from src.models.tem_core import TEMCore
from src.topology.small_world import SmallWorldTopology, erdos_renyi_mask
from src.utils.device import get_device, place
from src.utils.tracking import load_config
from torch.utils.flop_counter import FlopCounterMode

OUT = ROOT / "results" / "stage19_efficiency"


def tensor_bytes(obj):
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    return 0


def memory_breakdown(model):
    """(total MB, memory MB, params MB, buffers MB, active params)."""
    params = list(model.parameters())
    params_bytes = sum(p.numel() * p.element_size() for p in params)
    buffers_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    mem_bytes = 0
    mem = getattr(model, "memory", None)
    if mem is not None:
        seen = set()
        if hasattr(mem, "E"):
            for a in ("E", "active_mask", "slot_ages", "slot_counts"):
                t = getattr(mem, a, None)
                if t is not None and id(t) not in seen:
                    seen.add(id(t))
                    mem_bytes += tensor_bytes(t)
        if hasattr(mem, "keys"):
            for a in ("keys", "values", "active_mask", "slot_ages",
                      "slot_counts"):
                t = getattr(mem, a, None)
                if t is not None and id(t) not in seen:
                    seen.add(id(t))
                    mem_bytes += tensor_bytes(t)
        if hasattr(mem, "M"):
            for a in ("M",):
                t = getattr(mem, a, None)
                if t is not None and id(t) not in seen:
                    seen.add(id(t))
                    mem_bytes += tensor_bytes(t)
    total_bytes = params_bytes + buffers_bytes + mem_bytes
    # active params: subtract dead entries of masked W_a / full W_rel
    total_params = sum(p.numel() for p in params)
    n_g = getattr(model, "n_g", None)
    active = total_params
    if n_g is not None and hasattr(model, "S") and hasattr(model, "W_a"):
        active_wa = float(model.S.sum().item())
        dead = n_g * n_g - active_wa
        if getattr(model, "W_rel", None) is not None:
            dead += int(model.W_rel.shape[0]) * (n_g * n_g - active_wa)
        active = int(total_params - dead)
    return {
        "params_mb": params_bytes / 1024 ** 2,
        "buffers_mb": buffers_bytes / 1024 ** 2,
        "memory_mb": mem_bytes / 1024 ** 2,
        "total_mb": total_bytes / 1024 ** 2,
        "total_params": int(total_params),
        "active_params": int(active),
        "memory_floats": int(mem_bytes // 4),
    }


def measure_flops(model, x_t, rel_id=None):
    """Count implemented arithmetic per forward step.

    ``FlopCounterMode`` only sees a subset of ATen ops (it misses ``mv``
    and elementwise multiplies), so for TEMCore we use a dispatch mode
    that counts matrix products and elementwise arithmetic explicitly.
    Convention: multiply-add = 2 FLOPs; elementwise op = 1 FLOP/element.
    """
    from torch.utils._python_dispatch import TorchDispatchMode

    class _Count(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.total = 0
            self.by_op = {}

        def _add(self, name, fl):
            self.by_op[name] = self.by_op.get(name, 0) + int(fl)
            self.total += int(fl)

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = (func._overloadpacket.__name__
                    if hasattr(func, "_overloadpacket") else str(func))
            fl = 0
            try:
                if name == "mm":
                    a, b = args[0], args[1]
                    fl = 2 * a.shape[0] * a.shape[1] * b.shape[1]
                elif name == "mv":
                    a, b = args[0], args[1]
                    fl = 2 * a.shape[0] * a.shape[1]
                elif name == "addmm":
                    a, b = args[1], args[2]
                    fl = 2 * a.shape[0] * a.shape[1] * b.shape[1]
                elif name == "bmm":
                    a, b = args[0], args[1]
                    fl = 2 * a.shape[0] * a.shape[1] * b.shape[2]
                elif name == "matmul":
                    a, b = args[0], args[1]
                    if a.dim() == 2 and b.dim() == 2:
                        fl = 2 * a.shape[0] * a.shape[1] * b.shape[1]
                    elif a.dim() == 2 and b.dim() == 1:
                        fl = 2 * a.shape[0] * a.shape[1]
                    elif a.dim() >= 3 and b.dim() >= 3:
                        batches = int(math.prod(a.shape[:-2]))
                        fl = (2 * batches * a.shape[-2] * a.shape[-1]
                              * b.shape[-1])
                elif name in ("mul", "add", "sub", "div", "truediv",
                              "relu", "gelu", "sigmoid", "exp"):
                    if args and hasattr(args[0], "numel") and torch.is_tensor(args[0]):
                        fl = args[0].numel()
                    elif args and torch.is_tensor(args[0]):
                        fl = args[0].numel()
            except Exception:
                fl = 0
            self._add(name, fl)
            return func(*args, **kwargs)

    model.eval()
    model.reset_state()
    # bind a couple of patterns first so memory retrieval is active
    model.reset_memory()
    with torch.no_grad():
        for _ in range(3):
            if rel_id is None:
                model.forward(x_t, bind=True)
            else:
                model.forward(x_t, bind=True, rel_id=rel_id)
    model.reset_state()
    counter = _Count()
    with counter, torch.no_grad():
        if rel_id is None:
            model.forward(x_t, bind=False)
        else:
            model.forward(x_t, bind=False, rel_id=rel_id)
    measure_flops.last_breakdown = dict(sorted(
        counter.by_op.items(), key=lambda kv: -kv[1])[:12])
    return int(counter.total)


def measure_latency(model, x_t, device, rel_id=None, n_iter=200):
    model.eval()
    model.reset_memory()
    # populate memory
    with torch.no_grad():
        for _ in range(8):
            if rel_id is None:
                model.forward(x_t, bind=True)
            else:
                model.forward(x_t, bind=True, rel_id=rel_id)
    # warmup
    with torch.no_grad():
        for _ in range(10):
            model.reset_state()
            if rel_id is None:
                model.forward(x_t, bind=False)
            else:
                model.forward(x_t, bind=False, rel_id=rel_id)
    if device.type == "cuda":
        torch.cuda.synchronize()
    # query (bind=False) latency
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_iter):
            model.reset_state()
            if rel_id is None:
                model.forward(x_t, bind=False)
            else:
                model.forward(x_t, bind=False, rel_id=rel_id)
    if device.type == "cuda":
        torch.cuda.synchronize()
    query_ms = (time.perf_counter() - t0) * 1000 / n_iter
    # update (bind=True) latency
    model.reset_memory()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_iter):
            model.reset_state()
            if rel_id is None:
                model.forward(x_t, bind=True)
            else:
                model.forward(x_t, bind=True, rel_id=rel_id)
    if device.type == "cuda":
        torch.cuda.synchronize()
    bind_ms = (time.perf_counter() - t0) * 1000 / n_iter
    # isolated retrieval micro-latency
    retrieval_us = float("nan")
    update_us = float("nan")
    if hasattr(model, "g_t"):
        with torch.no_grad():
            for _ in range(5):
                model.forward(x_t, bind=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            n_r = 1000
            t0 = time.perf_counter()
            for _ in range(n_r):
                model._retrieve_with_confidence()
            if device.type == "cuda":
                torch.cuda.synchronize()
            retrieval_us = (time.perf_counter() - t0) * 1e6 / n_r
            n_u = 500
            t0 = time.perf_counter()
            for _ in range(n_u):
                model._bind_pair(model.g_t, x_t)
            if device.type == "cuda":
                torch.cuda.synchronize()
            update_us = (time.perf_counter() - t0) * 1e6 / n_u
    return {
        "query_step_ms": query_ms,
        "steps_per_s": 1000.0 / query_ms if query_ms > 0 else None,
        "update_step_ms": bind_ms,
        "retrieval_us": retrieval_us,
        "memory_update_us": update_us,
    }


def measure_train_seconds(model, x_seq, device, n_epochs=2):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    t0 = time.perf_counter()
    for _ in range(n_epochs):
        if isinstance(model, (GRUBaseline,)):
            seq = x_seq
            opt.zero_grad()
            preds, _ = model.forward_sequence(seq)
            loss = F.mse_loss(preds[:-1], seq[1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        elif isinstance(model, TransformerBaseline):
            seq = x_seq
            opt.zero_grad()
            out = model.forward(seq)
            loss = F.mse_loss(out.prediction[:-1], seq[1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        else:
            seq = x_seq
            model.reset_memory()
            opt.zero_grad()
            total = torch.zeros(1, device=device)
            for t in range(len(seq) - 1):
                model.reset_state()
                out = model.forward(seq[t], bind=True)
                total = total + F.mse_loss(out.x_pred, seq[t + 1])
            loss = total / (len(seq) - 1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_epochs



SEEDS = [42, 43, 44, 45, 46]


def _num_leaves(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_num_leaves(v, key))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def _put_num(d, key, val):
    parts = key.split("/")
    cur = d
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = val


def aggregate_seeds(per_seed):
    """Return (mean-structure, sd-structure) over seed runs."""
    names = sorted(set.intersection(*(set(v) for v in per_seed.values())))
    mean_m, sd_m = {}, {}
    for name in names:
        leaves = [_num_leaves(per_seed[s][name]) for s in per_seed]
        keys = set.intersection(*(set(l) for l in leaves))
        mean_m[name], sd_m[name] = {}, {}
        for k in sorted(keys):
            vals = [l[k] for l in leaves]
            mean_v = sum(vals) / len(vals)
            sd_v = (sum((v - mean_v) ** 2 for v in vals)
                    / (len(vals) - 1)) ** 0.5 if len(vals) > 1 else 0.0
            _put_num(mean_m[name], k, mean_v)
            _put_num(sd_m[name], k, sd_v)
    return mean_m, sd_m


def measure_for_seed(seed, device, OUT):
    torch.manual_seed(seed)
    exp13 = load_config(str(ROOT / "configs" / "exp13_continual_baselines.yaml"))
    exp14 = load_config(str(ROOT / "configs" / "exp14_tem_variations.yaml"))
    b13 = exp13["wn18rr"]
    n_x, n_g = b13["n_x"], b13["n_g"]
    topo = b13["topology"]
    sw_mask = SmallWorldTopology(
        n=n_g, k=topo["k"], beta=topo["beta"], seed=42,
        n_random_controls=topo.get("n_random_controls", 10)).generate().mask
    rnd_mask = erdos_renyi_mask(n_g, topo["k"], seed=42)
    tem_cfg = b13["tem"]
    x = torch.randn(n_x, device=device)

    def tem(**kw):
        base = dict(
            n_g=n_g, n_x=n_x, memory_type="engram",
            topology_mask=sw_mask, gamma=tem_cfg["gamma"],
            engram_slots=tem_cfg["engram_slots"],
            engram_k_wta=tem_cfg["engram_k_wta"],
            engram_beta=tem_cfg["engram_beta"],
            engram_top_k=tem_cfg.get("engram_top_k"),
            bind_mode=tem_cfg["bind_mode"],
            memory_hint_weight=tem_cfg["memory_hint_weight"],
            normalize_pred=tem_cfg["normalize_pred"],
            readout_mode=tem_cfg["readout_mode"],
            scale_match=tem_cfg["scale_match"],
            proj_type="linear", seed=seed,
        )
        base.update(kw)
        return place(TEMCore(**base), device)

    models = {}
    models["sw_etem"] = tem()
    models["random_sparse_etem"] = tem(topology_mask=rnd_mask)
    models["dense_engram_tem"] = tem(topology_mask=None)
    models["dense_vanilla_tem"] = tem(
        topology_mask=None, memory_type="hebbian", engram_slots=0)
    models["gru"] = place(GRUBaseline(
        n_x=n_x, hidden_dim=b13["baselines"]["hidden_dim"]), device)
    models["transformer"] = place(TransformerBaseline(
        n_x=n_x, d_model=b13["baselines"]["d_model"],
        nhead=b13["baselines"]["nhead"],
        num_layers=b13["baselines"]["num_layers"],
        dim_feedforward=b13["baselines"]["dim_feedforward"],
        dropout=b13["baselines"]["dropout"],
        max_seq_len=b13["baselines"].get("max_seq_len", 512)), device)
    models["hopfield_transformer"] = place(HopfieldTransformer(
        n_x=n_x, d_model=n_g,
        nhead=exp13["hopfield"]["nhead"],
        num_layers=exp13["hopfield"]["num_layers"],
        dropout=exp13["hopfield"]["dropout"],
        max_seq_len=512,
        engram_slots=tem_cfg["engram_slots"],
        engram_k_wta=tem_cfg["engram_k_wta"],
        engram_beta=tem_cfg["engram_beta"],
        engram_top_k=tem_cfg.get("engram_top_k"),
        bind_mode=tem_cfg["bind_mode"],
        memory_hint_weight=tem_cfg["memory_hint_weight"],
        normalize_pred=tem_cfg["normalize_pred"],
        readout_mode=tem_cfg["readout_mode"],
        scale_match=tem_cfg["scale_match"], seed=seed), device)

    # relation-aware variants (WN18RR n_relations=23, rank sweep)
    n_rel = 23
    def rel_tem(mode="full", rank=64, mask=sw_mask):
        return tem(
            topology_mask=mask, relation_mode=mode, n_relations=n_rel,
            rel_rank=rank)

    models["rel_full"] = rel_tem("full")
    for r in (8, 16, 32, 64, 128):
        models[f"rel_factorized_r{r}"] = rel_tem("factorized", r)
    models["rel_factorized_r64_random"] = rel_tem("factorized", 64, rnd_mask)

    # Memory-capacity latency/storage sweep (REVISION_v2 Phase 3D)
    for slots in (64, 128, 256, 512, 1024):
        models[f"cap_slots_{slots}"] = tem(
            engram_slots=slots, engram_top_k=max(1, slots // 16))

    seq = torch.randn(30, n_x, device=device) * 0.1
    # Warm up CUDA kernels so the first timed model is not penalised by
    # one-off initialisation/compilation overhead.
    measure_train_seconds(models["sw_etem"], seq, device, n_epochs=1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    results = {}
    for name, model in models.items():
        print(f"[efficiency] {name}", flush=True)
        mb = memory_breakdown(model)
        is_state = hasattr(model, "g_t")
        rel_id = 0 if name.startswith("rel_") else None
        rec = {"storage": mb, "kind": type(model).__name__}
        if isinstance(model, TransformerBaseline):
            model.eval()
            with torch.no_grad():
                x_seq = seq
                fc = FlopCounterMode(display=False)
                with fc:
                    model.forward(x_seq)
                total_flops = fc.get_total_flops()
            rec["flops_per_token"] = int(total_flops / len(x_seq))
            rec["flops_note"] = "full causal forward over 30 tokens / 30"
            t0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(20):
                    model.forward(x_seq)
            if device.type == "cuda":
                torch.cuda.synchronize()
            rec["latency_ms_per_token"] = (time.perf_counter() - t0) * 1000 / (20 * len(x_seq))
            rec["steps_per_s"] = 1000.0 / rec["latency_ms_per_token"]
        elif isinstance(model, GRUBaseline):
            model.eval()
            model.reset_state() if hasattr(model, "reset_state") else None
            h = torch.zeros(1, 1, model.hidden_dim, device=device)
            with torch.no_grad():
                fc = FlopCounterMode(display=False)
                with fc:
                    model.forward(x, hidden=h)
                rec["flops_per_step"] = int(fc.get_total_flops())
            with torch.no_grad():
                for _ in range(10):
                    model.forward(x, hidden=h)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(200):
                    model.forward(x, hidden=h)
            if device.type == "cuda":
                torch.cuda.synchronize()
            rec["latency_ms_per_step"] = (time.perf_counter() - t0) * 1000 / 200
            rec["steps_per_s"] = 1000.0 / rec["latency_ms_per_step"]
        else:
            rec["flops_per_step"] = measure_flops(model, x, rel_id=rel_id)
            if name in ("sw_etem", "dense_engram_tem", "rel_full",
                        "rel_factorized_r64"):
                rec["flops_breakdown"] = dict(measure_flops.last_breakdown)
            rec.update(measure_latency(model, x, device, rel_id=rel_id))
            # active-arithmetic recurrent step FLOPs (analytic lower bound)
            rho = float(model.S.sum().item() / model.S.numel()) if hasattr(model, "S") else 1.0
            rec["rho"] = rho
            # recurrent + input + output projections (MAC=2 FLOPs); memory
            # retrieval is O(topk * n_p) and reported separately
            rec["active_step_flops_analytic"] = int(
                2 * (rho * n_g * n_g + n_g * n_x + n_x * n_g))
            traj_s = measure_train_seconds(
                model, seq, device, n_epochs=1)
            rec["train_seconds_per_trajectory"] = traj_s
            rec["train_seconds_per_epoch"] = traj_s * 16  # 16 trajectories
            rec["projected_5stage_20ep_train_s"] = (
                rec["train_seconds_per_epoch"] * 100)
        results[name] = rec

    return results


def main():
    device = get_device()
    OUT.mkdir(parents=True, exist_ok=True)
    per_seed = {}
    for seed in SEEDS:
        print(f"[efficiency] seed {seed}", flush=True)
        per_seed[str(seed)] = measure_for_seed(seed, device, OUT)
    mean_m, sd_m = aggregate_seeds(per_seed)
    summary = {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "n_g": 256, "n_x": 64, "n_relations": 23,
        "seeds": SEEDS, "n_seeds": len(SEEDS),
        "per_seed": per_seed,
        "note": ("Current TEMCore stores W_a as a dense masked (n_g,n_g) "
                 "tensor and materialises the factorized relation matrix "
                 "W_r per step; active_params and active_step_flops_analytic "
                 "are capacity/arithmetic lower bounds, not achieved by the "
                 "dense implementation unless sparse/low-rank kernels are "
                 "used. Stored MB, measured implementation FLOPs (matrix "
                 "products + elementwise ops), and latency are actual costs. "
                 "Stored MB counts parameters + buffers + memory tensors."),
        "models": mean_m,
        "models_sd": sd_m,
    }
    (OUT / "efficiency.json").write_text(json.dumps(summary, indent=1))
    print(f"efficiency complete: {len(SEEDS)} seeds, {len(mean_m)} models")


if __name__ == "__main__":
    main()
