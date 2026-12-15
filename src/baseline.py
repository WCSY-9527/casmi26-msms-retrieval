"""Offline baseline for molecule-level CASMI submission."""
import argparse
import csv
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

import class2_rank as c2
from formula_screen import ADDUCT_SHIFT, formula_mass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-limit', type=int, default=30000)
    args = parser.parse_args()
    pf = pq.ParquetFile(args.train)
    catalog, refs = {}, {'positive': {}, 'negative': {}}
    columns = ['inchikey14', 'normalized_smiles', 'molecular_formula', 'ionization_mode', 'adduct', 'precursor_mz', 'num_peaks']
    offset = 0
    for batch in pf.iter_batches(batch_size=65536, columns=columns):
        for row_id, row in enumerate(zip(*(col.to_pylist() for col in batch.columns)), offset):
            key, smiles, formula, mode, adduct, mz, count = row
            if not key:
                continue
            if smiles and formula and (key not in catalog or (formula, smiles) < catalog[key]):
                catalog[key] = (formula, smiles)
            if ((mode == 'positive' and adduct == '[M+H]+') or (mode == 'negative' and adduct == '[M-H]-')) and mz and math.isfinite(mz) and count:
                quality = min(count, 50)
                previous = refs[mode].get(key)
                if previous is None or quality > previous[0]:
                    refs[mode][key] = (quality, row_id, float(mz))
        offset += batch.num_rows
    mass_fn = lru_cache(maxsize=None)(formula_mass)
    by_mass = sorted((mass, key) for key, (formula, _) in catalog.items() if (mass := mass_fn(formula)) is not None)
    if not by_mass:
        raise ValueError('No usable candidate structures')
    masses = np.array([mass for mass, _ in by_mass])
    ref_keys, ref_rows, requested = {}, {}, {}
    for mode in refs:
        available = sorted(refs[mode].keys() & catalog.keys())
        ids = np.random.default_rng(42).permutation(len(available))[:min(args.reference_limit, len(available))]
        ref_keys[mode] = [available[i] for i in sorted(ids)]
        ref_rows[mode] = [refs[mode][key] for key in ref_keys[mode]]
        requested.update({idx: mz for _, idx, mz in ref_rows[mode]})
    vectors = c2.load_vectors(pf, requested)
    postings = {mode: c2.build_postings(vectors[idx] for _, idx, _ in ref_rows[mode]) for mode in refs}
    test = pq.read_table(args.test, columns=['molecule_id', 'adduct', 'precursor_mz', 'ionization_mode', 'ms2_mzs', 'ms2_normalized_intensities']).to_pylist()
    molecules = defaultdict(list)
    for row in test:
        molecules[row['molecule_id']].append(row)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)

    @lru_cache(maxsize=65536)
    def fingerprint(smiles):
        molecule = Chem.MolFromSmiles(smiles)
        return generator.GetFingerprint(molecule) if molecule else None

    results = []
    for molecule_id, rows in sorted(molecules.items()):
        estimates = [float(r['precursor_mz']) - ADDUCT_SHIFT[r['adduct']] for r in rows if r['adduct'] in ADDUCT_SHIFT and r['precursor_mz'] is not None and math.isfinite(r['precursor_mz'])]
        neutral = float(np.median(estimates)) if estimates else None
        if neutral is None:
            candidate_keys = []
        else:
            tolerance = neutral * 10e-6
            left, right = masses.searchsorted(neutral - tolerance), masses.searchsorted(neutral + tolerance, side='right')
            candidate_keys = [key for _, key in by_mass[left:right]]
            if not candidate_keys:
                center = masses.searchsorted(neutral)
                lo, hi = max(0, center - 30), min(len(masses), center + 30)
                candidate_keys = [key for _, key in by_mass[lo:hi]]
        neighbor_weights = defaultdict(float)
        for mode in refs:
            queries = []
            for row in rows:
                if row['ionization_mode'] == mode and row['precursor_mz'] and row['ms2_mzs'] and row['ms2_normalized_intensities']:
                    queries.append(c2.peak_vector(row['ms2_mzs'], row['ms2_normalized_intensities'], row['precursor_mz']))
            if queries and ref_keys[mode]:
                ids, weights = c2.neighbors(queries, postings[mode], len(ref_keys[mode]))
                for idx, weight in zip(ids, weights):
                    neighbor_weights[ref_keys[mode][idx]] += float(weight)
        neighbors = [(fingerprint(catalog[k][1]), weight) for k, weight in neighbor_weights.items()]
        def score(key):
            fp = fingerprint(catalog[key][1])
            if fp is None:
                return -1.0
            return sum(w * DataStructs.TanimotoSimilarity(fp, nfp) for nfp, w in neighbors if nfp is not None)
        candidate_keys.sort(key=lambda k: (-score(k), abs(mass_fn(catalog[k][0]) - neutral) if neutral else 0, k))
        # If the test row has no supported mass, select valid catalog entries deterministically.
        if not candidate_keys:
            candidate_keys = [key for _, key in by_mass[:100]]
        chosen = [catalog[k][1] for k in candidate_keys if fingerprint(catalog[k][1]) is not None][:25]
        if not chosen:
            raise ValueError(f'No valid candidates for {molecule_id}')
        results.append((molecule_id, ';'.join(chosen)))
    if not results or len(results) != len(molecules):
        raise ValueError('Missing or empty molecule predictions')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['molecule_id', 'smiles'])
        writer.writerows(results)
    print(json.dumps({'molecules': len(results), 'output': str(args.output), 'reference_counts': {k: len(v) for k, v in ref_keys.items()}}))


if __name__ == '__main__':
    main()
