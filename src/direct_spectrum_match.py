from dataclasses import dataclass
import numpy
import class2_rank as c2

PEAK_TOLERANCE = 0.02

PRECURSOR_TOLERANCE = 0.025

PEAK_LIMIT = 40

@dataclass(slots=True)
class Spectrum:
    vector: dict
    mzs: object
    weights: object
    precursor: float

def compact_spectrum(mzs, intensities, precursor):
    mzs = numpy.asarray(mzs, dtype=numpy.float64)
    intensities = numpy.asarray(intensities, dtype=numpy.float64)
    if len(mzs) != len(intensities):
        return None, None
    keep = (
        numpy.isfinite(mzs) & numpy.isfinite(intensities)
        & (mzs > 0) & (intensities > 0) & (mzs < precursor - 1.5)
    )
    mzs, intensities = mzs[keep], intensities[keep]
    if not len(mzs):
        return None, None
    strongest = numpy.argsort(-intensities, kind="stable")[:PEAK_LIMIT]
    mzs = mzs[strongest]
    weights = numpy.sqrt(intensities[strongest])
    order = numpy.argsort(mzs)
    mzs, weights = mzs[order], weights[order]
    norm = numpy.linalg.norm(weights)
    if not norm:
        return None, None
    return mzs, weights / norm

def load_spectra(pf, requested):
    spectra = {}
    rows = numpy.array(sorted(requested), dtype=numpy.int64)
    offset = 0
    for group in range(pf.num_row_groups):
        size = pf.metadata.row_group(group).num_rows
        if rows.searchsorted(offset) == rows.searchsorted(offset + size):
            offset += size
            continue
        for batch in pf.iter_batches(
            row_groups=[group], batch_size=8192,
            columns=["ms2_mzs", "ms2_normalized_intensities"],
        ):
            end = offset + batch.num_rows
            selected = rows[rows.searchsorted(offset):rows.searchsorted(end)]
            for global_row in selected:
                i = int(global_row - offset)
                raw_mzs = batch.column(0)[i].as_py()
                raw_intensities = batch.column(1)[i].as_py()
                precursor = requested[int(global_row)]
                spectra[int(global_row)] = Spectrum(
                    c2.peak_vector(raw_mzs, raw_intensities, precursor),
                    *compact_spectrum(raw_mzs, raw_intensities, precursor),
                    precursor,
                )
            offset = end
    if set(spectra) != set(requested):
        raise RuntimeError("Not all requested spectra were loaded")
    return spectra

def spectrum_match(query, reference):
    q_mz, q_weight = query.mzs, query.weights
    r_mz, r_weight = reference.mzs, reference.weights
    if q_mz is None or r_mz is None:
        return 0.0, 0
    pairs = []
    for i, mz in enumerate(q_mz):
        lo = numpy.searchsorted(r_mz, mz - PEAK_TOLERANCE, side="left")
        hi = numpy.searchsorted(r_mz, mz + PEAK_TOLERANCE, side="right")
        for j in range(lo, hi):
            pairs.append((float(q_weight[i] * r_weight[j]), i, j))
    pairs.sort(key=lambda pair: (-pair[0], pair[1], pair[2]))
    used_q, used_r = set(), set()
    score = 0.0
    matched = 0
    for value, i, j in pairs:
        if i not in used_q and j not in used_r:
            score += value
            matched += 1
            used_q.add(i)
            used_r.add(j)
    return score, matched
