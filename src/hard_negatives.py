"""Label-safe same-mass negative sampling using training structure identities."""
import numpy as np


class MassWindowSampler:
    def __init__(self, masses, identities, allowed_indices):
        self.masses = np.asarray(masses, dtype=np.float64)
        self.identities = np.asarray(identities, dtype=object)
        allowed = np.asarray(allowed_indices, dtype=np.int64)
        if len(self.masses) != len(self.identities):
            raise ValueError("Molecular masses and identities differ in length")
        if len(allowed) and (allowed.min() < 0 or allowed.max() >= len(self.masses)):
            raise ValueError("Allowed index out of bounds")
        allowed = np.unique(allowed)
        allowed = allowed[np.isfinite(self.masses[allowed]) & (self.masses[allowed] > 0)]
        order = np.argsort(self.masses[allowed], kind="stable")
        self.indices = allowed[order]
        self.sorted_masses = self.masses[self.indices]

    def sample(self, targets, *, rng, ppm=10.0, max_negatives=32):
        if not np.isfinite(ppm) or ppm <= 0 or max_negatives < 1:
            raise ValueError("ppm and max_negatives must be positive")
        targets = np.asarray(targets, dtype=np.int64)
        result = np.full((len(targets), max_negatives), -1, dtype=np.int64)
        for row, target in enumerate(targets):
            if target < 0 or target >= len(self.masses):
                raise ValueError("Target index out of bounds")
            mass, identity = self.masses[target], self.identities[target]
            if not np.isfinite(mass) or mass <= 0 or not identity:
                continue
            tolerance = mass * ppm * 1e-6
            a = np.searchsorted(self.sorted_masses, mass-tolerance, side="left")
            b = np.searchsorted(self.sorted_masses, mass+tolerance, side="right")
            pool = self.indices[a:b]
            pool = pool[(self.identities[pool] != identity) & (self.identities[pool] != "")]
            if not len(pool):
                continue
            count = min(len(pool), max_negatives)
            result[row, :count] = rng.choice(pool, size=count, replace=False)
        return result
