"""One-bond fragment scoring for positive [M+H]+ spectra only."""
from bisect import bisect_left
import math
from rdkit import Chem
from formula_screen import PROTON


def one_bond_masses(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return []
    mol = Chem.AddHs(mol)
    table = Chem.GetPeriodicTable()
    masses = []
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBeginAtom().GetAtomicNum() == 1 or bond.GetEndAtom().GetAtomicNum() == 1:
            continue
        edit = Chem.RWMol(mol)
        edit.RemoveBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        fragments = Chem.GetMolFrags(edit.GetMol(), asMols=False, sanitizeFrags=False)
        if len(fragments) != 2:
            continue
        for atoms in fragments:
            neutral = sum(table.GetMostCommonIsotopeMass(mol.GetAtomWithIdx(i).GetAtomicNum()) for i in atoms)
            for hydrogen in (-1, 0, 1):
                mass = neutral + PROTON + hydrogen * 1.00782503223
                if mass > 0:
                    masses.append(mass)
    return sorted(set(masses))


def fragment_score(masses, spectra):
    if not masses:
        return 0.0
    best = 0.0
    for row in spectra:
        if row['adduct'] != '[M+H]+' or row['ionization_mode'] != 'positive':
            continue
        if not row['ms2_mzs'] or not row['ms2_normalized_intensities'] or not row['precursor_mz']:
            continue
        pairs = sorted(((float(i), float(m)) for m,i in zip(row['ms2_mzs'], row['ms2_normalized_intensities'])
                        if i is not None and m is not None and math.isfinite(i) and math.isfinite(m)
                        and i > 0 and 0 < m < row['precursor_mz']-1.5), reverse=True)[:40]
        weights = [math.sqrt(i) for i,m in pairs]
        total = sum(weights)
        if not total:
            continue
        explained = 0.0
        for (intensity, mz), weight in zip(pairs, weights):
            pos = bisect_left(masses, mz)
            if any(0 <= j < len(masses) and abs(masses[j]-mz) <= 0.02 for j in (pos-1, pos)):
                explained += weight
        best = max(best, explained/total)
    return best


def rerank(smiles, rows):
    if not any(r.get('adduct') == '[M+H]+' and r.get('ionization_mode') == 'positive' for r in rows):
        return list(smiles)
    scores = [fragment_score(one_bond_masses(s), rows) for s in smiles]
    indices = sorted(range(len(smiles)), key=lambda i: (-(1/(i+1)+scores[i]), i))
    return [smiles[i] for i in indices]
