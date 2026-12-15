"""Exact fixed80 preprocessing extracted from task016."""
import math
import numpy as np
MAX_PEAKS = 80
BIN = 0.02
NBIN = 60000

def encode(mzs, ints, precursor):
    mzs = np.asarray(mzs, dtype=np.float64)
    ints = np.asarray(ints, dtype=np.float64)
    ok = np.isfinite(mzs) & np.isfinite(ints) & (ints > 0) & (mzs > 0) & (mzs < precursor - 1.5)
    mzs, ints = mzs[ok], ints[ok]
    if len(mzs) == 0:
        return None
    keep = np.argsort(-ints, kind="stable")[:MAX_PEAKS]
    mzs, w = mzs[keep], np.sqrt(ints[keep])
    frag = np.floor(mzs / BIN).astype(np.int64)
    loss = np.floor((precursor - mzs) / BIN).astype(np.int64)
    bins = np.concatenate([frag, np.clip(loss, 0, NBIN - 1) + NBIN])
    ww = np.concatenate([w, w])
    okb = np.concatenate([(frag >= 0) & (frag < NBIN) & (loss >= 0) & (loss < NBIN)] * 2)
    bins, ww = bins[okb], ww[okb]
    order = np.lexsort((-ww, bins))
    bins, ww = bins[order], ww[order]
    uniq = np.ones(len(bins), dtype=bool)
    uniq[1:] = bins[1:] != bins[:-1]
    bins, ww = bins[uniq], ww[uniq]
    norm = math.sqrt(float((ww * ww).sum()))
    if not norm:
        return None
    ww = ww / norm
    if len(bins) > MAX_PEAKS:
        top = np.argsort(-ww, kind="stable")[:MAX_PEAKS]
        bins, ww = bins[top], ww[top]
        norm = math.sqrt(float((ww * ww).sum()))
        ww = ww / norm
    return bins.astype(np.int32), ww.astype(np.float32)
