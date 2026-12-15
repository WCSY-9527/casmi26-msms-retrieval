"""Group-safe evaluation utilities. Inputs use a common molecular identity convention."""
from collections import Counter
import hashlib
import math
import numpy as np


def peak_signature(mz, intensity):
    """Exact ordered peak values after float64 conversion. Does not find near duplicates."""
    m, y = (np.asarray(a, dtype='<f8') for a in (mz, intensity))
    if m.ndim != 1 or not len(m) or m.shape != y.shape or not np.isfinite([m,y]).all():
        raise ValueError('Expected two nonempty aligned arrays of finite values')
    return hashlib.sha256(np.column_stack((m,y)).tobytes()).hexdigest()


def exclude_queries(references, queries):
    """Each row is (identity, signature). Exclude a match on either field globally."""
    ids, peaks = set(), set()
    for identity, signature in queries:
        if not identity or not signature:
            raise ValueError('Unidentified query')
        ids.add(identity)
        peaks.add(signature)
    kept, reasons = [], Counter()
    for ident, sig in references:
        if not ident or not sig:
            reasons['missing'] += 1
        elif ident in ids or sig in peaks:
            reasons['both' if ident in ids and sig in peaks else
                    'identity' if ident in ids else 'spectrum'] += 1
        else:
            kept.append((ident, sig))
    return kept, dict(reasons)


def evaluate(truth, rankings):
    """Pass full identity lists to measure retrieval coverage. Repeated guesses occupy slots."""
    if not truth or not all(truth.values()) or set(rankings).difference(truth):
        raise ValueError('Check query IDs and truth identities')
    ranks = {q: next((i for i, candidate in enumerate(rankings.get(q, ()), 1)
                      if candidate == target), None) for q, target in truth.items()}
    n = len(truth)
    present = [r for r in ranks.values() if r is not None]
    return dict(n=n, coverage=len(present)/n, hit1=present.count(1)/n,
                hit25=sum(r <= 25 for r in present)/n,
                mrr25=math.fsum(1/r for r in present if r <= 25)/n), ranks
