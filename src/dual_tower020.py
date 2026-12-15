"""Task020 isolated hard-slot/temperature ablation, derived from frozen task018."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class Towers(nn.Module):
    def __init__(self):
        super().__init__()
        self.peaks = nn.EmbeddingBag(120000, 96, mode="sum")
        self.spec = nn.Sequential(nn.Linear(101, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128))
        self.mol = nn.Sequential(nn.Linear(2048, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128))

    def spectrum(self, bins, weights, meta):
        peaks = self.peaks(bins.long(), per_sample_weights=weights.float())
        return F.normalize(self.spec(torch.cat([peaks, meta.float()], dim=1)), dim=-1)

    def molecule(self, bits):
        return F.normalize(self.mol(bits.float()), dim=-1)


class Cache:
    def __init__(self, run):
        data, results = run / "data", run / "results"
        def array(name):
            return np.load(data / (name + ".npy"), mmap_mode="r", allow_pickle=False)
        self.keys = read(data / "keys.json")
        self.index = {k: i for i, k in enumerate(self.keys)}
        structs = read(results / "structures.json")
        self.dev = read(results / "split_dev.json")["keys"]
        train = set(read(results / "split_train.json")["keys"])
        report = read(results / "verify_cache.json")
        if not report["PASS"]:
            raise ValueError("Input cache audit failed")
        identities = [structs[k]["identity"] for k in self.keys]
        if not all(identities):
            raise ValueError("Missing canonical identity")
        _, self.ids = np.unique(identities, return_inverse=True)
        self.cluster = {k: structs[k].get("scaffold") or "identity:" + structs[k]["identity"] for k in self.dev}
        self.y, self.mass, self.bits = array("train_y"), array("masses"), array("morgan")
        self.tr = [array("train_" + x) for x in ("bins", "w", "meta")]
        self.q = [array("query_dev_" + x) for x in ("bins", "w", "meta")]
        self.ranges = read(data / "query_dev_keys.json")
        self.cands = read(data / "candidates_dev.json")
        if (len(self.index) != len(self.keys) or self.bits.shape != (len(self.keys), 2048)
                or len(self.mass) != len(self.keys) or not len(self.y)
                or self.y.min() < 0 or self.y.max() >= len(self.keys)
                or self.tr[0].dtype != np.int32 or self.q[0].dtype != np.int32
                or self.tr[0].shape != (len(self.y), 80) or self.tr[1].shape != self.tr[0].shape
                or self.tr[2].shape != (len(self.y), 5)):
            raise ValueError("Cache schema mismatch")
        trained = np.unique(self.y)
        observed = {self.keys[i] for i in trained}
        if not observed <= train or observed & set(self.dev):
            raise ValueError("Training label whitelist mismatch")
        self.summary = {"spectra": len(self.y), "structure_keys": len(trained),
                        "canonical_identities": len(np.unique(self.ids[trained]))}
        if (report["train_y_rows"], report["train_structures"], report["identity"]["train"]) != tuple(self.summary.values()):
            raise ValueError("Actual cache counts differ from cache audit")
        # A zero vector denotes an unusable fingerprint. Keep its removal visible.
        valid = self.bits.any(axis=1)
        packed = np.ascontiguousarray(np.packbits(self.bits, axis=1))
        _, self.fp_ids = np.unique(packed.view("V256").ravel(), return_inverse=True)
        self.rows = np.flatnonzero(valid[self.y])
        self.summary["usable_spectra"] = len(self.rows)
        self.summary["usable_identities"] = len(np.unique(self.ids[self.y[self.rows]]))
        self.pool = trained[valid[trained]]
        finite = self.pool[np.isfinite(self.mass[self.pool])]
        self.sorted_keys = finite[np.argsort(self.mass[finite], kind="stable")]
        self.sorted_mass = self.mass[self.sorted_keys]
        self.valid = valid

    def negatives(self, targets, rng, hard):
        b = len(targets)
        neg = rng.choice(self.pool, (b, 16))
        is_hard = np.zeros((b, 16), dtype=bool)
        if hard and self.hard_slots:
            mass = self.mass[targets]
            left = self.sorted_mass.searchsorted(mass * (1 - 1e-5))
            right = self.sorted_mass.searchsorted(mass * (1 + 1e-5), side="right")
            good = (right > left) & np.isfinite(mass)
            positions = rng.integers(left[good, None], right[good, None], size=(good.sum(), self.hard_slots))
            neg[good, :self.hard_slots] = self.sorted_keys[positions]
            is_hard[good, :self.hard_slots] = True
        # A fingerprint tower cannot distinguish identical input bit vectors.
        allowed = (self.ids[neg] != self.ids[targets, None]) & (
            self.fp_ids[neg] != self.fp_ids[targets, None])
        self.last_sampling = {"hard_draws": int(is_hard.sum()),
                              "identity_or_fp_rejected": int((is_hard & ~allowed).sum())}
        before_dedup = allowed.copy()
        # Do not give repeated negatives extra votes.
        for j in range(1, neg.shape[1]):
            allowed[:, j] &= ~(self.ids[neg[:, :j]] == self.ids[neg[:, j], None]).any(axis=1)
        self.last_sampling.update(duplicate_rejected=int((is_hard & before_dedup & ~allowed).sum()),
                                  rows_with_hard=int((is_hard & allowed).any(axis=1).sum()))
        return neg, allowed, int((is_hard & allowed).sum())


def tensor(x, device):
    return torch.from_numpy(np.array(x, copy=True)).to(device)


@torch.no_grad()
def evaluate(model, cache, device):
    model.eval()
    ranks = {}
    mass_ranks = {}
    for k in cache.dev:
        candidates = np.asarray(cache.cands.get(k, []), dtype=np.int64)
        if np.any((candidates < 0) | (candidates >= len(cache.keys))):
            raise ValueError("Invalid dev candidate index")
        target = cache.ids[cache.index[k]]
        def rank(order):
            hits = np.flatnonzero(cache.ids[order] == target)
            return int(hits[0] + 1) if len(hits) else None
        mass_ranks[k] = rank(candidates)
        ranks[k] = mass_ranks[k]
        if k in cache.ranges and len(candidates):
            a, b = cache.ranges[k]
            if not 0 <= a < b <= len(cache.q[0]):
                raise ValueError("Invalid dev spectrum slice")
            spec = model.spectrum(*(tensor(v[a:b], device) for v in cache.q)).mean(0)
            mol = model.molecule(tensor(cache.bits[candidates], device))
            scores = (mol @ spec).cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError("Invalid dev scores")
            scores[~cache.valid[candidates]] = -np.inf
            ranks[k] = rank(candidates[np.argsort(-scores, kind="stable")])
    def metrics(values):
        a = np.asarray([r or 1000000000 for r in values.values()])
        return {"n": len(a), "mrr25": float(np.mean(np.where(a <= 25, 1/a, 0))),
                "hit1": float(np.mean(a == 1)), "hit25": float(np.mean(a <= 25)),
                "candidate_recall": float(np.mean(a < 1000000000))}
    return metrics(ranks), metrics(mass_ranks), ranks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--negative", choices=["random", "mixed"], required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--limit", type=int, default=0, help="Seeded train subsample for smoke")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hard-slots", type=int, choices=[0, 4, 8, 12, 16], required=True)
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    deadline = float(os.environ.get("CASMI018_DEADLINE", "inf"))
    if min(args.epochs, args.batch) < 1 or args.limit < 0:
        p.error("invalid size")
    if not 0 < args.temperature < 1 or (args.negative == "random" and args.hard_slots):
        p.error("Invalid temperature or hard slots")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    cache = Cache(args.run)
    cache.hard_slots = args.hard_slots
    model = Towers().to(device)
    bit_bank = tensor(cache.bits, device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    inputs = ["data/" + name for name in ("keys.json", "morgan.npy", "masses.npy", "train_bins.npy",
              "train_w.npy", "train_y.npy", "train_meta.npy", "query_dev_keys.json", "query_dev_bins.npy",
              "query_dev_w.npy", "query_dev_meta.npy", "candidates_dev.json")]
    inputs += ["results/" + n for n in ("verify_cache.json", "split_dev.json", "split_train.json", "structures.json")]
    config = {"negative": args.negative, "batch": args.batch, "seed": args.seed, "epochs": args.epochs,
              "limit": args.limit, "device": args.device, "counts": cache.summary,
              "hard_slots": args.hard_slots, "temperature": args.temperature,
              "code": digest(Path(__file__)), "inputs": {n: digest(args.run / n) for n in inputs}}
    rows = cache.rows
    if args.limit:
        rows = rng.choice(rows, min(len(rows), args.limit), replace=False)
    start, best = 0, -1.0
    if args.resume:
        s = torch.load(args.out / "last.pt", map_location="cpu", weights_only=True)
        if s["config"] != config:
            raise RuntimeError("Resume inputs/config changed")
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["optimizer"])
        schedule.load_state_dict(s["scheduler"])
        rng.bit_generator.state = s["rng"]
        torch.set_rng_state(s["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(s["cuda_rng"])
        start, best = s["epoch"], s["best"]
    else:
        write(args.out / "config.json", config)
    for epoch in range(start + 1, args.epochs + 1):
        model.train()
        began = time.monotonic()
        heartbeat = began
        total_loss = hard_count = updates = 0
        sampling = {}
        drawn = np.random.default_rng([args.seed, epoch]).permutation(rows)
        for offset in range(0, len(drawn), args.batch):
            if time.time() >= deadline:
                raise SystemExit(3)
            batch = drawn[offset:offset + args.batch]
            targets = cache.y[batch]
            neg, allowed, count = cache.negatives(targets, rng, args.negative == "mixed")
            for name, value in cache.last_sampling.items():
                sampling[name] = sampling.get(name, 0) + value
            active = allowed.any(axis=1)
            if not active.any():
                continue
            batch, targets, neg, allowed = batch[active], targets[active], neg[active], allowed[active]
            spec = model.spectrum(*(tensor(v[batch], device) for v in cache.tr))
            keys = np.column_stack([targets, neg])
            unique, inv = np.unique(keys, return_inverse=True)
            mol = model.molecule(bit_bank[tensor(unique, device).long()])[tensor(inv.reshape(keys.shape), device)]
            logits = (mol * spec[:, None]).sum(-1) / args.temperature
            mask = np.column_stack([np.ones(len(batch), dtype=bool), allowed])
            loss = F.cross_entropy(logits.masked_fill(~tensor(mask, device), -torch.inf),
                                   torch.zeros(len(batch), dtype=torch.long, device=device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total_loss += loss.item() * len(batch)
            hard_count += count
            updates += len(batch)
            now = time.monotonic()
            if now - heartbeat >= 120:
                print(json.dumps({"phase": "train", "epoch": epoch, "rows_used": updates,
                                  "rows_total": len(drawn), "spectra_per_second": updates / (now - began),
                                  "peak_gpu_MiB": torch.cuda.max_memory_allocated() / 2**20
                                  if device.type == "cuda" else None}), flush=True)
                heartbeat = now
        if not updates or (args.hard_slots > 0 and not hard_count):
            raise RuntimeError("Requested contrastive signal absent")
        schedule.step()
        train_seconds = time.monotonic() - began
        m, mass, ranks = evaluate(model, cache, device)
        rec = {"epoch": epoch, "train_used": updates, "hard_pairs": hard_count, "loss": total_loss / updates,
               "dev": m, "mass": mass, "sampling": sampling, "train_seconds": train_seconds,
               "validation_seconds": time.monotonic() - began - train_seconds, "seconds": time.monotonic() - began}
        print(json.dumps(rec, allow_nan=False), flush=True)
        improved = m["mrr25"] > best
        best = max(best, m["mrr25"])
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": schedule.state_dict(),
                 "epoch": epoch, "best": best, "config": config, "rng": rng.bit_generator.state,
                 "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None}
        details = {k: {"rank": ranks[k], "cluster": cache.cluster[k]} for k in ranks}
        write(args.out / f"epoch_{epoch:03d}.json", rec)
        write(args.out / "last_dev_ranks.json", details)
        if improved:
            write(args.out / "best_dev_ranks.json", details)
        for name in ["last"]:
            tmp = args.out / (name + ".tmp")
            torch.save(state, tmp)
            tmp.replace(args.out / (name + ".pt"))


if __name__ == "__main__":
    main()
