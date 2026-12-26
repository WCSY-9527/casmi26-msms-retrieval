"""FPNet training on merged competition-train + MassSpecGym 1.5 cache, dual dev eval."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D026 = Path('cache/dev')
MSG = Path('cache/msg15')


class FPNet(nn.Module):
    def __init__(self, width=512, layers=2, dropout=0.1, peaks=96):
        super().__init__()
        self.peaks = nn.EmbeddingBag(120000, peaks, mode='sum')
        seq, dim = [], peaks + 5
        for _ in range(layers):
            seq += [nn.Linear(dim, width), nn.ReLU(), nn.Dropout(dropout)]
            dim = width
        seq += [nn.Linear(dim, 2048)]
        self.net = nn.Sequential(*seq)

    def forward(self, bins, weights, meta):
        h = self.peaks(bins.long(), per_sample_weights=weights.float())
        return self.net(torch.cat([h, meta.float()], dim=1))


def arr(path):
    return np.load(path, mmap_mode='r', allow_pickle=False)


class Dev036:
    def __init__(self):
        self.keys = json.load(open(D026 / 'keys.json'))
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.bins = arr(D026 / 'query_dev_bins.npy')
        self.w = arr(D026 / 'query_dev_w.npy')
        self.meta = arr(D026 / 'query_dev_meta.npy')
        self.cands = json.load(open(D026 / 'candidates_dev.json'))
        self.ranges = json.load(open(D026 / 'query_dev_keys.json'))
        self.morgan = arr(D026 / 'morgan.npy')

    @torch.no_grad()
    def evaluate(self, model, device, batch=1024):
        model.eval()
        scores = {}
        for key, (a, b) in self.ranges.items():
            if b <= a:
                continue
            logits = model(torch.as_tensor(np.asarray(self.bins[a:b]), device=device),
                           torch.as_tensor(np.asarray(self.w[a:b]), device=device),
                           torch.as_tensor(np.asarray(self.meta[a:b]), device=device)).mean(0)
            scores[key] = logits
        ranks = {}
        for key, cand in self.cands.items():
            if key not in scores or not cand:
                ranks[key] = None
                continue
            truth = self.index.get(key)
            cand = np.asarray(cand, dtype=np.int64)
            bits = torch.as_tensor(np.asarray(self.morgan[cand]), device=device).float()
            logit = scores[key].unsqueeze(0)
            logp = F.logsigmoid(logit) * bits + F.logsigmoid(-logit) * (1 - bits)
            s = logp.sum(1).cpu().numpy()
            order = cand[np.argsort(-s, kind='stable')]
            hit = np.flatnonzero(order == truth)
            ranks[key] = int(hit[0] + 1) if len(hit) else None
        vals = np.asarray([r or 10 ** 9 for r in ranks.values()])
        return {'n': len(vals), 'mrr25': float(np.mean(np.where(vals <= 25, 1 / vals, 0))),
                'hit1': float(np.mean(vals == 1)), 'hit25': float(np.mean(vals <= 25)),
                'candidate_recall': float(np.mean(vals < 10 ** 9))}


class DevMSG:
    def __init__(self, fold='val', real_only=True):
        recs = json.load(open(MSG / 'records.json'))
        self.bins = arr(MSG / 'bins.npy')
        self.w = arr(MSG / 'w.npy')
        self.meta = arr(MSG / 'meta.npy')
        self.payload = json.load(open(MSG / f'cands_{fold}.json'))
        self.cand_keys = json.load(open(MSG / f'cand_keys_{fold}.json'))
        self.cand_index = {k: i for i, k in enumerate(self.cand_keys)}
        self.cand_morgan = arr(MSG / f'cand_morgan_{fold}.npy')
        groups = {}
        for i, r in enumerate(recs):
            if r['fold'] != fold or r['key'] not in self.payload['cand_lists']:
                continue
            if real_only and r['sim']:
                continue
            groups.setdefault(r['key'], []).append(i)
        self.groups = groups
        self.n_spectra = sum(len(v) for v in groups.values())
        self.cands = self.payload['cand_lists']

    @torch.no_grad()
    def evaluate(self, model, device, batch=1024):
        model.eval()
        ranks = []
        for key, rows in self.groups.items():
            cand = self.cands[key]
            truth = self.cand_index.get(key)
            if not cand or truth is None:
                ranks.append(None)
                continue
            scores = []
            for a in range(0, len(rows), batch):
                idx = np.asarray(rows[a:a + batch])
                logits = model(torch.as_tensor(np.asarray(self.bins[idx]), device=device),
                               torch.as_tensor(np.asarray(self.w[idx]), device=device),
                               torch.as_tensor(np.asarray(self.meta[idx]), device=device)).mean(0)
                scores.append(logits)
            logit = torch.stack(scores).mean(0).unsqueeze(0)
            ci = np.asarray(cand, dtype=np.int64)
            bits = torch.as_tensor(np.asarray(self.cand_morgan[ci]), device=device).float()
            logp = F.logsigmoid(logit) * bits + F.logsigmoid(-logit) * (1 - bits)
            s = logp.sum(1).cpu().numpy()
            order = ci[np.argsort(-s, kind='stable')]
            hit = np.flatnonzero(order == truth)
            ranks.append(int(hit[0] + 1) if len(hit) else None)
        vals = np.asarray([r or 10 ** 9 for r in ranks])
        if not len(vals):
            return {'n': 0, 'mrr25': 0.0, 'hit1': 0.0, 'hit25': 0.0}
        return {'n': len(vals), 'mrr25': float(np.mean(np.where(vals <= 25, 1 / vals, 0))),
                'hit1': float(np.mean(vals == 1)), 'hit25': float(np.mean(vals <= 25))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, default=Path('cache/merged'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--width', type=int, default=1024)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--init', type=Path, default=None)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--eval-every', type=int, default=1)
    p.add_argument('--max-seconds', type=float, default=1e9)
    p.add_argument('--device', default='cuda')
    p.add_argument('--amp', type=int, default=1)
    p.add_argument('--aug-drop', type=float, default=0.0,
                   help='per-spectrum peak dropout probability during training')
    p.add_argument('--exclude-sim', type=int, default=0)
    args = p.parse_args()
    config = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    keys = json.load(open(args.cache / 'keys.json'))
    tbins = arr(args.cache / 'train_bins.npy')
    tw = arr(args.cache / 'train_w.npy')
    tmeta = arr(args.cache / 'train_meta.npy')
    ty = arr(args.cache / 'train_y.npy')
    morgan = arr(args.cache / 'morgan.npy')
    n = len(ty) if args.limit <= 0 else min(args.limit, len(ty))
    rows = np.arange(n)
    if args.exclude_sim:
        recs = json.load(open(MSG / 'records.json'))
        sim = np.load(MSG / 'sim.npy')
        keep = np.asarray([i for i, r in enumerate(recs) if r['fold'] == 'train' and r['key']])
        src = np.asarray(arr(args.cache / 'train_src.npy'))
        n026 = int((src == 0).sum())
        bad = np.zeros(len(ty), bool)
        bad[n026:] = sim[keep] == 1
        rows = np.flatnonzero(bad[:n] == 0)
        print({'exclude_sim': 1, 'rows_kept': len(rows)}, flush=True)
    print({'device': str(device), 'rows': n, 'width': args.width, 'layers': args.layers,
           'epochs': args.epochs, 'lr': args.lr, 'amp': args.amp}, flush=True)

    dev036 = Dev036()
    try:
        devmsg = DevMSG('val', real_only=True)
    except FileNotFoundError:
        devmsg = None
        print('devmsg candidates missing; 036 dev only', flush=True)
    print({'dev036_queries': len(dev036.cands),
           'devmsg_groups': len(devmsg.groups) if devmsg else 0,
           'devmsg_spectra': devmsg.n_spectra if devmsg else 0}, flush=True)

    model = FPNet(args.width, args.layers, args.dropout).to(device)
    if args.init is not None:
        state = torch.load(args.init, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        print({'init': str(args.init), 'init_dev': state.get('dev')}, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = math.ceil(len(rows) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps * args.epochs,
                                                pct_start=0.05, anneal_strategy='cos')
    scaler = torch.amp.GradScaler('cuda', enabled=bool(args.amp))
    start = time.time()
    best = -1.0
    best_msg = -1.0
    epoch = 0
    for epoch in range(args.epochs):
        model.train()
        order = rows[np.random.permutation(len(rows))]
        total = count = 0
        for a in range(0, len(rows), args.batch):
            idx = np.sort(order[a:a + args.batch])
            bins = torch.as_tensor(np.asarray(tbins[idx]), device=device, dtype=torch.long)
            w = torch.as_tensor(np.asarray(tw[idx]), device=device, dtype=torch.float32)
            if args.aug_drop > 0:
                keep = (torch.rand_like(w) > args.aug_drop).float()
                w = w * keep
            meta = torch.as_tensor(np.asarray(tmeta[idx]), device=device, dtype=torch.float32)
            bits = torch.as_tensor(np.asarray(morgan[np.asarray(ty[idx])]), device=device,
                                   dtype=torch.float32)
            with torch.amp.autocast('cuda', enabled=bool(args.amp)):
                logits = model(bins, w, meta)
                loss = F.binary_cross_entropy_with_logits(logits, bits)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(loss.item()) * len(idx)
            count += len(idx)
        record = {'epoch': epoch + 1, 'loss': total / max(1, count),
                  'lr': sched.get_last_lr()[0], 'seconds': round(time.time() - start, 1)}
        metrics = None
        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            metrics = dev036.evaluate(model, device)
            msgm = devmsg.evaluate(model, device) if devmsg else {'n': 0, 'mrr25': -1.0}
            record['dev036'] = metrics
            record['devmsg'] = msgm
            if metrics['mrr25'] > best:
                best = metrics['mrr25']
                torch.save({'model': model.state_dict(), 'config': config, 'dev': metrics,
                            'devmsg': msgm}, args.out / 'best.pt')
            if msgm['mrr25'] > best_msg:
                best_msg = msgm['mrr25']
                torch.save({'model': model.state_dict(), 'config': config, 'dev': metrics,
                            'devmsg': msgm}, args.out / 'best_msg.pt')
        print(json.dumps(record), flush=True)
        with open(args.out / 'metrics.jsonl', 'a') as fh:
            fh.write(json.dumps(record) + '\n')
        torch.save({'model': model.state_dict(), 'config': config,
                    'dev': record.get('dev036'), 'devmsg': record.get('devmsg')},
                   args.out / 'last.pt')
        if time.time() - start > args.max_seconds:
            print('time budget reached', flush=True)
            break
    json.dump({'config': config, 'epochs_run': epoch + 1,
               'best_dev036_mrr25': best, 'best_devmsg_mrr25': best_msg,
               'seconds': round(time.time() - start, 1)},
              open(args.out / 'summary.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
