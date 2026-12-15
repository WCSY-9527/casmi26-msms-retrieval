"""Portable inference-only feature model; coefficients supplied by caller."""
from functools import lru_cache
import math

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from formula_screen import formula_mass
from fragment_scoring import one_bond_masses,fragment_score

GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)


@lru_cache(maxsize=2048)
def structure(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    masses = one_bond_masses(smiles)
    heavy = molecule.GetNumHeavyAtoms()
    hetero = sum(a.GetAtomicNum() not in (1,6) for a in molecule.GetAtoms())/max(1,heavy)
    return masses,heavy,molecule.GetRingInfo().NumRings(),hetero,GENERATOR.GetFingerprint(molecule).GetNumOnBits()


def feature_matrix(keys,catalog,neutral,rows,neighbor_score):
    values = []
    for index,key in enumerate(keys):
        formula,smiles = catalog[key]
        masses,heavy,rings,hetero,bits = structure(smiles)
        neighbor = float(neighbor_score(key))
        ppm = (formula_mass(formula)-neutral)/neutral*1e6 if neutral else 0.
        mass_score = -abs(ppm)/10
        fragment = fragment_score(masses,rows)
        # Direct-match features are fixed at zero in the trained model.
        values.append([neighbor,1/(index+1),mass_score,0.,0.,0.,fragment,
                       math.log1p(len(masses))/8,heavy/100,rings/10,hetero,bits/100,
                       fragment/math.sqrt(len(masses)+1),neighbor*fragment,neighbor*mass_score])
    result = np.asarray(values,dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite pairwise-ranker features')
    return result


def rerank_keys(keys,catalog,neutral,rows,neighbor_score,coefficients,blend):
    if not keys or neutral is None or not any(r.get('adduct')=='[M+H]+' and r.get('ionization_mode')=='positive' for r in rows):
        return list(keys)
    coefficients = np.asarray(coefficients,dtype=np.float64)
    if coefficients.shape!=(15,) or not np.all(coefficients[3:6]==0):
        raise ValueError('Unexpected pairwise-ranker coefficients')
    X = feature_matrix(keys,catalog,neutral,rows,neighbor_score)
    scores = X@coefficients
    order = np.argsort(-scores,kind='stable')
    percentile = np.empty(len(keys))
    percentile[order] = 1-np.arange(len(keys))/max(1,len(keys)-1)
    baseline = 1-np.arange(len(keys))/max(1,len(keys)-1)
    combined = (1-blend)*baseline+blend*percentile
    return [keys[int(i)] for i in np.argsort(-combined,kind='stable')]
