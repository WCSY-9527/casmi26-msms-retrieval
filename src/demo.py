"""A small, synthetic demonstration of reference leakage. Only NumPy is required."""
from audit import peak_signature, exclude_queries, evaluate
from class2_rank import peak_vector, build_postings, neighbors


def demo():
    # Deliberately use the same precursor for these artificial spectra.
    y = [1., .6, .1]
    query = [40., 65., 88.]
    spectra = {'A': query, 'B': [40., 65., 73.], 'C': [32., 53., 97.]}
    vec = {k: peak_vector(peaks, y, 120.) for k, peaks in spectra.items()}
    refs = [(k, peak_signature(x, y)) for k, x in spectra.items()]
    clean, removed = exclude_queries(refs, [refs[0]])
    def rank(pool):
        index = build_postings(vec[k] for k, _ in pool)
        hits, _ = neighbors([vec['A']], index, len(pool))
        order = [pool[i][0] for i in hits]
        # The candidate catalog remains constant. Resolve ties by this fixed order.
        return order + [k for k in ('B', 'A', 'C') if k not in order]
    before, after = rank(refs), rank(clean)
    print('Same catalog, different references')
    print('Self match allowed', before)
    print('Self match removed', after, removed)
    scores, ranks = evaluate({'query':'A', 'missing':'C'}, {'query':after})
    print('Including an unanswered query', scores)
    return before, after, ranks


if __name__ == '__main__':
    demo()
