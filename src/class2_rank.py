import math
from collections import defaultdict

import numpy as np

PEAK_LIMIT = 40

NEIGHBORS = 12

def peak_vector(mz, intensity, precursor):
    mz = np.asarray(mz, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    keep = np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0) & (mz > 0) & (mz < precursor - 1.5)
    mz, intensity = mz[keep], intensity[keep]
    strongest = np.argsort(-intensity, kind="stable")[:PEAK_LIMIT]
    if not len(strongest):
        return {}
    mz, weights = mz[strongest], np.sqrt(intensity[strongest])
    values = {}
    for channel, masses in enumerate((mz, precursor - mz)):
        bins = np.rint(masses * 10).astype(np.int64)
        collapsed = {}
        for index, weight in zip(bins, weights):
            collapsed[index] = max(weight, collapsed.get(index, 0.0))
        norm = math.sqrt(2 * sum(weight * weight for weight in collapsed.values()))
        for index, weight in collapsed.items():
            values[int(index) * 2 + channel] = weight / norm
    return values

def load_vectors(pf, requested):
    vectors = {}
    rows = np.array(sorted(requested), dtype=np.int64)
    offset = 0
    for group in range(pf.num_row_groups):
        size = pf.metadata.row_group(group).num_rows
        if rows.searchsorted(offset) == rows.searchsorted(offset + size):
            offset += size
            continue
        for batch in pf.iter_batches(row_groups=[group], batch_size=8192,
                                     columns=["ms2_mzs", "ms2_normalized_intensities"]):
            end = offset + batch.num_rows
            for global_row in rows[rows.searchsorted(offset):rows.searchsorted(end)]:
                i = int(global_row - offset)
                vectors[global_row] = peak_vector(batch.column(0)[i].as_py(),
                                                  batch.column(1)[i].as_py(), requested[global_row])
            offset = end
    return vectors

def build_postings(vectors):
    indices = defaultdict(list)
    weights = defaultdict(list)
    for i, vector in enumerate(vectors):
        for bin_id, weight in vector.items():
            indices[bin_id].append(i)
            weights[bin_id].append(weight)
    return {bin_id: (np.asarray(ids, dtype=np.int32), np.array(weights[bin_id]))
            for bin_id, ids in indices.items()}

def neighbors(query_vectors, postings, nreference):
    scores = np.zeros(nreference)
    for vector in query_vectors:
        for bin_id, strength in vector.items():
            if bin_id in postings:
                ids, weights = postings[bin_id]
                scores[ids] += weights * strength
    top = np.argsort(-scores, kind="stable")[:NEIGHBORS]
    top = top[scores[top] > 0]
    if len(top):
        weights = np.square(scores[top])
        return top, weights / weights.sum()
    return [], []
