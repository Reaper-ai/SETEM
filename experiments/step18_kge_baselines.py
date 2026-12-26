"""Step 18: standard knowledge-graph embedding baselines.

Implements lightweight TransE, ComplEx and RotatE in PyTorch and evaluates
them on the standard WN18RR and FB15k-237 splits with the standard filtered
protocol (filtered MRR, Hits@1/3/10; both head and tail prediction averaged).

Protocol note: these are standard link-prediction benchmarks, NOT the
custom continual zero-shot splits used by SW-ETEM; their numbers are not
directly comparable to conditioned Top-1 and are reported separately.

Run e.g.:
  PYTHONPATH=results python experiments/step18_kge_baselines.py \
      --dataset wn18rr --model transe --epochs 30
All six (dataset x model) runs can also be launched with --all.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = ROOT / "results" / "stage18_kge_baselines"
HF_CACHE = Path.home() / ".cache" / "huggingface" / "datasets"


def load_kg(name: str):
    """Load standard splits from the local HuggingFace arrow cache."""
    from datasets import Dataset
    if name == "wn18rr":
        base = HF_CACHE / "VLyb___wn18_rr" / "default" / "0.0.0"
        files = {s: glob.glob(str(base / "*" / f"wn18_rr-{s}.arrow"))
                 for s in ("train", "validation", "test")}
        cols = ("head", "relation", "tail")
        raw = {}
        for s, fs in files.items():
            ds = Dataset.from_file(fs[0])
            raw[s] = [(r["head"], r["relation"], r["tail"]) for r in ds]
    elif name == "fb15k237":
        base = HF_CACHE / "KGraph___fb15k-237" / "default" / "0.0.0"
        files = {s: glob.glob(str(base / "*" / f"fb15k-237-{s}.arrow"))
                 for s in ("train", "validation", "test")}
        raw = {}
        for s, fs in files.items():
            ds = Dataset.from_file(fs[0])
            rows = []
            for r in ds:
                h, rel, t = r["text"].split("\t")
                rows.append((h, rel, t))
            raw[s] = rows
    else:
        raise ValueError(name)
    ents, rels = {}, {}
    for s in ("train", "validation", "test"):
        for h, r, t in raw[s]:
            if h not in ents:
                ents[h] = len(ents)
            if t not in ents:
                ents[t] = len(ents)
            if r not in rels:
                rels[r] = len(rels)
    splits = {}
    for s in ("train", "validation", "test"):
        splits[s] = np.array(
            [[ents[h], rels[r], ents[t]] for h, r, t in raw[s]],
            dtype=np.int64)
    return splits, len(ents), len(rels)


class KGEModel(nn.Module):
    def __init__(self, kind: str, n_ent: int, n_rel: int,
                 dim: int = 100, gamma: float = 1.0):
        super().__init__()
        self.kind = kind
        self.n_ent = n_ent
        self.n_rel = n_rel
        self.dim = dim
        self.gamma = gamma
        bound = 6.0 / math.sqrt(dim)
        if kind == "transe":
            self.ent = nn.Embedding(n_ent, dim)
            self.rel = nn.Embedding(n_rel, dim)
            nn.init.uniform_(self.ent.weight, -bound, bound)
            nn.init.uniform_(self.rel.weight, -bound, bound)
        elif kind == "complex":
            self.ent_re = nn.Embedding(n_ent, dim)
            self.ent_im = nn.Embedding(n_ent, dim)
            self.rel_re = nn.Embedding(n_rel, dim)
            self.rel_im = nn.Embedding(n_rel, dim)
            for e in (self.ent_re, self.ent_im):
                nn.init.normal_(e.weight, 0, 0.05)
            for e in (self.rel_re, self.rel_im):
                nn.init.normal_(e.weight, 0, 0.05)
        elif kind == "rotate":
            self.ent_re = nn.Embedding(n_ent, dim)
            self.ent_im = nn.Embedding(n_ent, dim)
            self.rel = nn.Embedding(n_rel, dim)
            for e in (self.ent_re, self.ent_im):
                nn.init.uniform_(e.weight, -bound, bound)
            nn.init.uniform_(self.rel.weight, -math.pi, math.pi)
        else:
            raise ValueError(kind)

    def embed(self, idx):
        if self.kind == "transe":
            return self.ent(idx)
        return self.ent_re(idx), self.ent_im(idx)

    def score_pos_neg(self, h, r, t):
        """Scores (higher = more plausible) for given (h,r,t) index tensors."""
        if self.kind == "transe":
            eh, er, et = self.ent(h), self.rel(r), self.ent(t)
            return -torch.norm(eh + er - et, p=2, dim=-1)
        hr, hi = self.ent_re(h), self.ent_im(h)
        tr, ti = self.ent_re(t), self.ent_im(t)
        if self.kind == "complex":
            rr, ri = self.rel_re(r), self.rel_im(r)
            a = hr * rr - hi * ri
            b = hr * ri + hi * rr
            return (a * tr + b * ti).sum(-1)
        # rotate: h rotated by relation angle, complex L2 distance to t
        ang = self.rel(r)
        ca, sa = torch.cos(ang), torch.sin(ang)
        a = hr * ca - hi * sa
        b = hr * sa + hi * ca
        return -torch.sqrt(((a - tr).pow(2)
                            + (b - ti).pow(2)).sum(-1) + 1e-12)

    @torch.no_grad()
    def score_tail_all(self, h, r):
        """(B,V) scores for (h, r, ?) — higher is better."""
        if self.kind == "transe":
            q = self.ent(h) + self.rel(r)               # (B,D)
            E = self.ent.weight
            return q @ E.T - 0.5 * E.pow(2).sum(-1)[None]
        if self.kind == "complex":
            hr, hi = self.ent_re(h), self.ent_im(h)
            rr, ri = self.rel_re(r), self.rel_im(r)
            a = hr * rr - hi * ri
            b = hr * ri + hi * rr
            return a @ self.ent_re.weight.T + b @ self.ent_im.weight.T
        # rotate: exact L1 distances chunked over entities
        ang = self.rel(r)
        ca, sa = torch.cos(ang), torch.sin(ang)
        hr, hi = self.ent_re(h), self.ent_im(h)
        a = hr * ca - hi * sa
        b = hr * sa + hi * ca
        return self._rotate_dist_scores(a, b)

    @torch.no_grad()
    def score_head_all(self, r, t):
        """(B,V) scores for (?, r, t) — higher is better."""
        if self.kind == "transe":
            q = self.ent(t) - self.rel(r)
            E = self.ent.weight
            return q @ E.T - 0.5 * E.pow(2).sum(-1)[None]
        if self.kind == "complex":
            rr, ri = self.rel_re(r), self.rel_im(r)
            tr, ti = self.ent_re(t), self.ent_im(t)
            C = rr * tr + ri * ti
            D = ri * tr - rr * ti
            return C @ self.ent_re.weight.T - D @ self.ent_im.weight.T
        # rotate: h = t * conj(r) distance to entity h
        ang = self.rel(r)
        ca, sa = torch.cos(ang), torch.sin(ang)
        tr, ti = self.ent_re(t), self.ent_im(t)
        # (tr+i ti)*(ca - i sa) = (tr ca + ti sa) + i(ti ca - tr sa)
        a = tr * ca + ti * sa
        b = ti * ca - tr * sa
        return self._rotate_dist_scores(a, b)

    def _rotate_dist_scores(self, a, b, chunk=512):
        V = self.n_ent
        out = torch.empty(a.shape[0], V, device=a.device, dtype=a.dtype)
        for s in range(0, V, chunk):
            e = min(V, s + chunk)
            er = self.ent_re.weight[s:e]
            ei = self.ent_im.weight[s:e]
            d2 = (a[:, None, :] - er[None]).pow(2) + \
                (b[:, None, :] - ei[None]).pow(2)
            out[:, s:e] = -torch.sqrt(d2.sum(-1) + 1e-12)
        return out


def train_kge(kind, splits, n_ent, n_rel, dim=100, epochs=25,
              batch_size=512, neg=32, lr=1e-3, gamma=1.0, seed=42,
              device=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    model = KGEModel(kind, n_ent, n_rel, dim, gamma).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    tr = torch.from_numpy(splits["train"]).to(device)
    n_train = len(tr)
    log_epochs = set([1, 5, 10, 15, 20, 25, 30, 40, 50])
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        total_loss = 0.0
        nb = 0
        for s in range(0, n_train, batch_size):
            idx = perm[s:s + batch_size]
            pos = tr[idx]
            h, r, t = pos[:, 0], pos[:, 1], pos[:, 2]
            B = h.shape[0]
            # half negatives corrupt tail, half corrupt head
            n_tail = neg // 2
            n_head = neg - n_tail
            e_tail = torch.randint(0, n_ent, (B, n_tail), device=device)
            e_head = torch.randint(0, n_ent, (B, n_head), device=device)
            h_neg_t = h[:, None].expand(B, n_tail)
            r_neg_t = r[:, None].expand(B, n_tail)
            h_neg_h = e_head
            r_neg_h = r[:, None].expand(B, n_head)
            t_neg_h = t[:, None].expand(B, n_head)
            pos_s = model.score_pos_neg(h, r, t)
            neg_s_t = model.score_pos_neg(
                h_neg_t.reshape(-1), r_neg_t.reshape(-1),
                e_tail.reshape(-1)).view(B, n_tail)
            neg_s_h = model.score_pos_neg(
                h_neg_h.reshape(-1), r_neg_h.reshape(-1),
                t_neg_h.reshape(-1)).view(B, n_head)
            if kind == "complex":
                loss = (-F.logsigmoid(pos_s).mean()
                        - 0.5 * F.logsigmoid(-neg_s_t).mean()
                        - 0.5 * F.logsigmoid(-neg_s_h).mean())
            else:
                # scale-free pairwise ranking loss on distance scores
                loss = 0.5 * (
                    -F.logsigmoid(pos_s[:, None] - neg_s_t).mean()
                    - F.logsigmoid(pos_s[:, None] - neg_s_h).mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
            if kind == "transe":
                with torch.no_grad():
                    model.ent.weight.copy_(F.normalize(
                        model.ent.weight, p=2, dim=-1))
            elif kind == "rotate":
                with torch.no_grad():
                    nrm = (model.ent_re.weight.pow(2)
                           + model.ent_im.weight.pow(2)).sum(
                               -1, keepdim=True).sqrt().clamp_min(1e-8)
                    model.ent_re.weight.div_(nrm)
                    model.ent_im.weight.div_(nrm)
            total_loss += loss.item()
            nb += 1
        if ep in log_epochs and (ep == 1 or ep % 5 == 0 or ep == epochs):
            print(f"  [{kind}] epoch {ep:3d} loss={total_loss / nb:.4f}",
                  flush=True)
    return model


def build_filters(splits, n_ent):
    tail_filters = {}
    head_filters = {}
    for s in ("train", "validation", "test"):
        for h, r, t in splits[s].tolist():
            tail_filters.setdefault((h, r), set()).add(t)
            head_filters.setdefault((r, t), set()).add(h)
    return tail_filters, head_filters


@torch.no_grad()
def evaluate_filtered(model, splits, tail_filters, head_filters,
                      batch_size=32):
    model.eval()
    device = next(model.parameters()).device
    test = splits["test"]
    ranks_tail = []
    ranks_head = []

    def run_direction(mode):
        ranks = []
        for s in range(0, len(test), batch_size):
            chunk = test[s:s + batch_size]
            h = torch.from_numpy(chunk[:, 0]).to(device)
            r = torch.from_numpy(chunk[:, 1]).to(device)
            t = torch.from_numpy(chunk[:, 2]).to(device)
            if mode == "tail":
                scores = model.score_tail_all(h, r)
            else:
                scores = model.score_head_all(r, t)
            # filter true entities except the target
            scores = scores.clone()
            B = len(chunk)
            tgt = t if mode == "tail" else h
            for i in range(B):
                hh = int(chunk[i, 0])
                rr = int(chunk[i, 1])
                tt = int(chunk[i, 2])
                fset = (tail_filters.get((hh, rr), set()) if mode == "tail"
                        else head_filters.get((rr, tt), set()))
                if fset:
                    ids = [e for e in fset if e != int(tgt[i])]
                    if ids:
                        scores[i, torch.tensor(ids, device=device)] = -1e9
            tgt_scores = scores[torch.arange(B, device=device),
                                tgt.to(device)]
            rank = 1 + (scores > tgt_scores[:, None]).sum(dim=1)
            ranks.append(rank.float().cpu().numpy())
        return np.concatenate(ranks).astype(np.float64)

    ranks_tail = run_direction("tail")
    ranks_head = run_direction("head")
    ranks = np.concatenate([ranks_tail, ranks_head])
    metrics = {
        "mrr": float(np.mean(1.0 / ranks)),
        "hits@1": float(np.mean(ranks <= 1)),
        "hits@3": float(np.mean(ranks <= 3)),
        "hits@10": float(np.mean(ranks <= 10)),
        "mrr_tail": float(np.mean(1.0 / ranks_tail)),
        "mrr_head": float(np.mean(1.0 / ranks_head)),
        "n_queries": int(len(ranks)),
        "n_test_triples": int(len(test)),
    }
    return metrics


def run_one(dataset: str, model_name: str, seed: int, epochs: int,
            dim: int, batch_size: int, neg: int, lr: float):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    splits, n_ent, n_rel = load_kg(dataset)
    print(f"[KGE] {dataset} {model_name} seed={seed} "
          f"n_ent={n_ent} n_rel={n_rel} train={len(splits['train'])} "
          f"valid={len(splits['validation'])} test={len(splits['test'])}",
          flush=True)
    model = train_kge(model_name, splits, n_ent, n_rel, dim=dim,
                      epochs=epochs, batch_size=batch_size, neg=neg,
                      lr=lr, seed=seed)
    t_train = time.time() - t0
    tf, hf = build_filters(splits, n_ent)
    t_eval0 = time.time()
    # keep evaluation batches small so the (B, n_entities) score matrix and
    # RotatE distance intermediates stay well under ~50 MB
    metrics = evaluate_filtered(model, splits, tf, hf, batch_size=32)
    t_eval = time.time() - t_eval0
    n_params = sum(p.numel() for p in model.parameters())
    rec = {
        "dataset": dataset, "model": model_name, "seed": seed,
        "dim": dim, "epochs": epochs, "batch_size": batch_size,
        "negatives": neg, "lr": lr, "n_entities": n_ent,
        "n_relations": n_rel, "n_train": int(len(splits["train"])),
        "n_test": int(len(splits["test"])), "n_params": int(n_params),
        "embedding_storage_mb": float(n_params * 4 / (1024 ** 2)),
        "train_seconds": t_train, "eval_seconds": t_eval,
        "total_seconds": time.time() - t0, "metrics": metrics,
    }
    p = OUT / f"{dataset}_{model_name}_seed{seed}.json"
    p.write_text(json.dumps(rec, indent=1))
    print(f"[DONE] {dataset} {model_name} seed{seed} "
          f"MRR={metrics['mrr']:.4f} H@1={metrics['hits@1']:.4f} "
          f"H@3={metrics['hits@3']:.4f} H@10={metrics['hits@10']:.4f} "
          f"train={t_train:.0f}s eval={t_eval:.0f}s", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="wn18rr",
                    choices=["wn18rr", "fb15k237"])
    ap.add_argument("--model", default="transe",
                    choices=["transe", "complex", "rotate"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--neg", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    run_one(args.dataset, args.model, args.seed, args.epochs,
            args.dim, args.batch_size, args.neg, args.lr)


if __name__ == "__main__":
    main()
