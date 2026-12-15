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

from pairwise_reranker import rerank_keys
import class2_rank as c2
import direct_spectrum_match as direct
from matchms_direct_adapter import match as matchms_match
from formula_screen import ADDUCT_SHIFT, formula_mass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-limit', type=int, default=30000)
    args = parser.parse_args()
    pools = []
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
    # Direct references are retrieved from the complete eligible catalog, not
    # the randomly sampled 30k neighbor library. Read only mass-window rows.
    direct_requested = {}
    for rows in molecules.values():
        estimates = [float(r['precursor_mz']) - ADDUCT_SHIFT[r['adduct']] for r in rows if r['adduct'] in ADDUCT_SHIFT and r['precursor_mz'] is not None and math.isfinite(r['precursor_mz'])]
        if not estimates:
            continue
        neutral_mass = float(np.median(estimates))
        left = masses.searchsorted(neutral_mass * (1 - 10e-6))
        right = masses.searchsorted(neutral_mass * (1 + 10e-6), side='right')
        for _, key in by_mass[left:right]:
            for mode in refs:
                if key in refs[mode]:
                    _, row_id, mz = refs[mode][key]
                    direct_requested[row_id] = mz
    # Only load the exact spectral rows that the unchanged coarse preselection uses.
    for rows in molecules.values():
        for mode in refs:
            queries = [c2.peak_vector(row['ms2_mzs'], row['ms2_normalized_intensities'], row['precursor_mz'])
                       for row in rows if row['ionization_mode'] == mode and row['precursor_mz'] and row['ms2_mzs'] and row['ms2_normalized_intensities']]
            if queries and ref_keys[mode]:
                previous_limit = c2.NEIGHBORS
                c2.NEIGHBORS = 128
                ids, _ = c2.neighbors(queries, postings[mode], len(ref_keys[mode]))
                c2.NEIGHBORS = previous_limit
                for idx in ids:
                    _, ref_id, ref_mz = ref_rows[mode][idx]
                    direct_requested[ref_id] = ref_mz
    direct_spectra = direct.load_spectra(pf, direct_requested)
    promoted = 0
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
                previous_limit = c2.NEIGHBORS
                c2.NEIGHBORS = 128
                ids, _ = c2.neighbors(queries, postings[mode], len(ref_keys[mode]))
                c2.NEIGHBORS = previous_limit
                scored = []
                for idx in ids:
                    _, ref_id, ref_mz = ref_rows[mode][idx]
                    ref = direct_spectra.get(ref_id)
                    if ref is None:
                        continue
                    similarity = 0.0
                    for row in rows:
                        if row['ionization_mode'] != mode or not row['precursor_mz'] or row['ms2_mzs'] is None or row['ms2_normalized_intensities'] is None:
                            continue
                        mzs, w = direct.compact_spectrum(row['ms2_mzs'], row['ms2_normalized_intensities'], row['precursor_mz'])
                        if mzs is not None:
                            val, matched = matchms_match(direct.Spectrum({}, mzs, w, row['precursor_mz']), ref)
                            similarity += val
                    if similarity > 0:
                        scored.append((similarity, int(idx)))
                scored.sort(key=lambda x: (-x[0], x[1]))
                scored = scored[:12]
                total = sum(value * value for value, _ in scored)
                if total:
                    for value, idx in scored:
                        neighbor_weights[ref_keys[mode][idx]] += value * value / total
        neighbors = [(fingerprint(catalog[k][1]), weight) for k, weight in neighbor_weights.items()]
        def score(key):
            fp = fingerprint(catalog[key][1])
            if fp is None:
                return -1.0
            return sum(w * DataStructs.TanimotoSimilarity(fp, nfp) for nfp, w in neighbors if nfp is not None)
        candidate_keys.sort(key=lambda k: (-score(k), abs(mass_fn(catalog[k][0]) - neutral) if neutral else 0, k))
        best_direct = (0.0, 0, None)
        for key in candidate_keys:
            for row in rows:
                mode = row['ionization_mode']
                expected_adduct = '[M+H]+' if mode == 'positive' else '[M-H]-' if mode == 'negative' else None
                if mode not in refs or row['adduct'] != expected_adduct or key not in refs[mode] or not row['precursor_mz'] or row['ms2_mzs'] is None or row['ms2_normalized_intensities'] is None:
                    continue
                _, ref_id, ref_mz = refs[mode][key]
                if ref_id not in direct_spectra or abs(row['precursor_mz'] - ref_mz) > direct.PRECURSOR_TOLERANCE:
                    continue
                mzs, weights = direct.compact_spectrum(row['ms2_mzs'], row['ms2_normalized_intensities'], row['precursor_mz'])
                query = direct.Spectrum({}, mzs, weights, row['precursor_mz'])
                value, matched = direct.spectrum_match(query, direct_spectra[ref_id])
                if matched >= 8 and value >= 0.5 and value > best_direct[0]:
                    best_direct = (value, matched, key)
        if best_direct[2] is not None and candidate_keys.index(best_direct[2]) > 1:
            candidate_keys.remove(best_direct[2])
            candidate_keys.insert(1, best_direct[2])
            promoted += 1
        # If the test row has no supported mass, select valid catalog entries deterministically.
        if not candidate_keys:
            candidate_keys = [key for _, key in by_mass[:100]]
        valid_keys = [k for k in candidate_keys if fingerprint(catalog[k][1]) is not None]
        valid_keys = rerank_keys(valid_keys, catalog, neutral, rows, score, [10.890332923404998, 0.8777691456811908, 2.096386605481343, 0.0, 0.0, 0.0, 3.688178656134847, -18.043974619200686, 10.781334990836827, -1.4620819919464427, 3.6764516768776363, -6.911043157538412, 24.342697443991813, 18.635714578817243, 12.214984897265934], 0.5)
        pools.append([molecule_id, neutral, [catalog[k][1] for k in valid_keys]])
        chosen = [catalog[k][1] for k in valid_keys[:25]]
        if not chosen:
            raise ValueError(f'No valid candidates for {molecule_id}')
        results.append((molecule_id, ';'.join(chosen)))
    if not results or len(results) != len(molecules):
        raise ValueError('Missing or empty molecule predictions')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    (args.output.parent/'pool.json').write_text(json.dumps(pools), encoding='utf-8')
    with args.output.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['molecule_id', 'smiles'])
        writer.writerows(results)
    print(json.dumps({'molecules': len(results), 'output': str(args.output), 'reference_counts': {k: len(v) for k, v in ref_keys.items()}, 'direct_reference_rows': len(direct_requested), 'promoted': promoted}))


if __name__ == '__main__':
    main()
