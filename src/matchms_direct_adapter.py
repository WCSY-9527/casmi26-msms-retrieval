from matchms import Spectrum
from matchms.similarity import ModifiedCosineGreedy
SCORER=ModifiedCosineGreedy(tolerance=0.02, mz_power=0.0, intensity_power=1.0)
def match(query, reference):
    if query.mzs is None or reference.mzs is None:
        return 0.0, 0
    q=Spectrum(mz=query.mzs.copy(), intensities=query.weights.copy(), metadata={"precursor_mz":query.precursor})
    r=Spectrum(mz=reference.mzs.copy(), intensities=reference.weights.copy(), metadata={"precursor_mz":reference.precursor})
    value=SCORER.pair(q,r)
    return float(value["score"]), int(value["matches"])
