"""Second pass of R035. Read the full current-run retrieval, never a saved submission."""
import csv
import gc
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import rdkit
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from peak_encoder023 import encode


def features(rows):
    packed = []
    for row in rows:
        mz, intensity, prec = (row[k] for k in ('ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz'))
        if not prec or not math.isfinite(prec) or prec <= 0 or not mz or not intensity or len(mz) != len(intensity):
            continue
        value = encode(mz, intensity, float(prec))
        if value is None:
            continue
        b, w = value
        adduct = row['adduct'] or ''
        negative = str(row['ionization_mode']).lower().startswith('neg') or ']-' in adduct
        meta = [prec / 1000., -1. if negative else 1., math.log1p(len(mz)), math.log1p(prec),
                float(adduct.startswith('[M+H]'))]
        packed.append((np.pad(b, (0, 80-len(b))), np.pad(w, (0, 80-len(w))), np.array(meta, np.float32)))
    return tuple(np.stack(x) for x in zip(*packed)) if packed else None


def load_member(path):
    import torch
    # Avoid a second full fp32 network and conversion of random initial weights.
    obj = torch.load(path, map_location='cpu', weights_only=True)
    cfg, state = obj['config'], obj['model']
    if (cfg['width'], cfg['layers'], cfg.get('peaks', 96)) != (8192, 2, 96):
        raise ValueError('Incompatible FPNet config')
    emb = state['peaks.weight']
    if tuple(emb.shape) != (120000, 96):
        raise ValueError('Unexpected embedding shape')
    packed = []
    for i, shape in [(0, (8192, 101)), (3, (8192, 8192)), (6, (2048, 8192))]:
        weight, bias = state[f'net.{i}._packed_params._packed_params']
        if weight.dtype != torch.qint8 or tuple(weight.shape) != shape or bias.shape[0] != shape[0]:
            raise ValueError('Invalid int8 layer')
        packed.append(torch.ops.quantized.linear_prepack(weight, bias))
    return emb, packed


def predict(model, query):
    import torch
    emb, packed = model
    bins, weights, meta = map(torch.from_numpy, query)
    h = torch.nn.functional.embedding_bag(bins.long(), emb, mode='sum', per_sample_weights=weights.float())
    x = torch.cat([h, meta.float()], dim=1)
    for i, layer in enumerate(packed):
        x = torch.ops.quantized.linear_dynamic(x, layer, True)
        if i < 2:
            x = torch.relu(x)
    return x.mean(0)


def ensemble(folder, members, queries):
    import torch
    logits = {}
    for name in members:
        model = load_member(folder/name)
        for key, inputs in queries.items():
            if inputs is None:
                continue
            with torch.no_grad():
                x = predict(model, inputs)
            if x.shape != (2048,) or not torch.isfinite(x).all():
                raise ValueError(f'Invalid prediction from {name}')
            logits[key] = logits[key] + x if key in logits else x
        del model
        gc.collect()
        print('FPNet', name, len(logits), 'queries', flush=True)
    return {k: (v / len(members)).numpy() for k, v in logits.items()}


gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
enum = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=16000)
def identity(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    try:
        key = Chem.MolToInchiKey(enum.Canonicalize(mol)).split('-')[0]
        if len(key) == 14:
            return key
    except (ValueError, RuntimeError):
        pass
    return 'unresolved:' + smiles


def shortlist(full, external, logits):
    # Never move a first-occurrence baseline identity down in the installed RDKit.
    old, seen = [], set()
    for s in full[:25]:
        key = identity(s)
        if key is None:
            raise ValueError('Invalid baseline candidate')
        if key not in seen:
            seen.add(key)
            old.append(s)
    if len(old) == 25:
        return old, 0, 0, 0
    options = {}
    for source, group in [('train', full[25:]), ('coconut', external)]:
        for s in group:
            if s not in options and s not in full[:25] and s and ';' not in s:
                mol = Chem.MolFromSmiles(s)
                if mol is not None:
                    options[s] = (source, gen.GetFingerprintAsNumPy(mol))
    ordered = list(options)
    if ordered and logits is not None:
        # Bernoulli log-likelihood up to the same additive constant for every candidate.
        fp = np.stack([options[s][1] for s in ordered]).astype(np.float32)
        score = fp @ logits
        ordered = [ordered[i] for i in np.argsort(-score, kind='stable')]
    new = old.copy()
    counts = Counter()
    for s in ordered:
        key = identity(s)
        if key and key not in seen:
            seen.add(key)
            new.append(s)
            counts[options[s][0]] += 1
            if len(new) == 25:
                break
    if not new or new[:len(old)] != old:
        raise ValueError('Baseline prefix changed')
    return new, counts['train'], counts['coconut'], len(options) if logits is not None else 0


def run(test, folder, here):
    import torch
    torch.set_num_threads(min(4, max(1, int(os.environ.get('OMP_NUM_THREADS', '2')))))
    cols = ['molecule_id','adduct','precursor_mz','ionization_mode','ms2_mzs','ms2_normalized_intensities']
    groups = defaultdict(list)
    for r in pq.read_table(test, columns=cols).to_pylist():
        groups[r['molecule_id']].append(r)
    records = json.loads((here/'pool.json').read_text(encoding='utf-8'))
    if not groups or len(records) != len(groups) or {x[0] for x in records} != set(groups):
        raise ValueError('Current test IDs differ from retrieval IDs')
    with (here/'base.csv').open(encoding='utf-8', newline='') as f:
        base = list(csv.reader(f))
    if base != [['molecule_id', 'smiles']] + [[k, ';'.join(pool[:25])] for k, _, pool in records]:
        raise ValueError('Full ranking does not reproduce this run’s baseline')
    manifest = json.loads((folder/'r035_manifest.json').read_bytes())
    members = manifest['fpnets']
    encoded = {k: features(v) for k,v in groups.items()}
    logits = ensemble(folder, members, encoded)
    bank = pq.read_table(folder/'coconut035.parquet')
    masses = bank['mass'].to_numpy()
    if not np.all(np.isfinite(masses)) or np.any(np.diff(masses)<0):
        raise ValueError('Unsorted mass index')
    result, changes = [], []
    for k, mass, pool in records:
        external = []
        if mass and mass > 0 and math.isfinite(mass):
            start = int(masses.searchsorted(mass * (1-10e-6)))
            stop = int(masses.searchsorted(mass * (1+10e-6), side='right'))
            external = bank['smiles'].slice(start, stop-start).to_pylist()
        new, nt, nc, scored = shortlist(pool, external, logits.get(k))
        ids = [identity(s) for s in new]
        if (not k or not 1 <= len(new) <= 25 or len(set(ids)) != len(ids) or None in ids
                or new[0] != pool[0] or any(not s.strip() or ';' in s for s in new)):
            raise ValueError(f'Invalid output for {k}')
        result.append([k, ';'.join(new)])
        changes.append(dict(id=k, original=min(len(pool),25), final=len(new), backfill_train=nt,
                            backfill_coconut=nc, scored=scored, changed=new != pool[:25]))
    output = here/'ready.csv'
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['molecule_id','smiles'])
        writer.writerows(result)
    stats = dict(version=manifest['version'], torch=str(torch.__version__), rdkit=rdkit.__version__,
                 members=members, molecules=len(groups), with_spectra=len(logits),
                 changed=sum(c['changed'] for c in changes), full_rows=sum(c['final']==25 for c in changes),
                 additions_train=sum(c['backfill_train'] for c in changes),
                 additions_coconut=sum(c['backfill_coconut'] for c in changes),
                 scored=sum(c['scored'] for c in changes),
                 top1_changes=sum(row[1].split(';')[0] != pool[0]
                                  for row, (_, _, pool) in zip(result, records)),
                 csv_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                 baseline_sha256=hashlib.sha256((here/'base.csv').read_bytes()).hexdigest())
    (here/'diagnostics.json').write_text(json.dumps(dict(stats=stats, details=changes), indent=2), encoding='utf-8')
    print('Validated', json.dumps(stats), flush=True)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
