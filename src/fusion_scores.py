"""Label-free fusion for an already-computed full baseline candidate ordering.

The 0.137/blend1 candidate sequence must include its real direct promotion and
positive/negative-mode guards before calling this module. A zero weight returns
the input unchanged. This file has no access to ground-truth structures.
"""
import numpy as np


def fuse_order(baseline, model_scores, weight):
    keys = list(baseline)
    scores = np.asarray(model_scores, dtype=np.float64)
    if len(keys) != len(scores) or len(set(keys)) != len(keys):
        raise ValueError("Candidate ordering must be unique and align with scores")
    if not np.isfinite(scores).all() or not np.isfinite(weight) or weight < 0:
        raise ValueError("Scores and nonnegative weight must be finite")
    if len(keys) < 2 or weight == 0:
        return keys
    # The full baseline is encoded by rank, not a fabricated internal score.
    base = 1.0 - np.arange(len(keys), dtype=np.float64) / (len(keys) - 1)
    sd = scores.std()
    if sd < 1e-12:
        return keys
    feature = (scores - scores.mean()) / sd
    combined = base + weight * feature
    # Stable sort breaks ties by the original baseline position, not truth.
    return [keys[int(i)] for i in np.argsort(-combined, kind="stable")]


def paired_mrr_bootstrap(baseline_ranks, candidate_ranks, clusters, *, repetitions=2000, seed=42):
    """Resample whole scaffold clusters; delta is candidate minus baseline."""
    if not (len(baseline_ranks) == len(candidate_ranks) == len(clusters)) or not clusters:
        raise ValueError("Paired ranks and cluster labels must have matching nonzero length")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    def reciprocal(rank):
        return 1.0 / rank if rank is not None and 1 <= rank <= 25 else 0.0
    delta = np.asarray([reciprocal(b) - reciprocal(a)
                        for a, b in zip(baseline_ranks, candidate_ranks)], dtype=np.float64)
    members = {}
    for i, label in enumerate(clusters):
        members.setdefault(label, []).append(i)
    groups = list(members.values())
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(repetitions):
        picked = rng.integers(0, len(groups), size=len(groups))
        indices = np.concatenate([groups[i] for i in picked])
        samples.append(float(delta[indices].mean()))
    return {"direction": "candidate_minus_baseline", "n": len(delta), "clusters": len(groups),
            "point_delta": float(delta.mean()), "ci95": np.percentile(samples, [2.5, 97.5]).tolist(),
            "seed": seed, "repetitions": repetitions}
