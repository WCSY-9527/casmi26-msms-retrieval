"""Run the original Notebook driver with the independently validated fusion."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import pyarrow.parquet as pq
import torch

from tower_adapter023 import Scorer, encode_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    scorer = Scorer(args.models, args.train)
    columns = ["molecule_id", "adduct", "precursor_mz", "ionization_mode",
               "ms2_mzs", "ms2_normalized_intensities"]
    rows = defaultdict(list)
    for row in pq.read_table(args.test, columns=columns).to_pylist():
        # test.parquet has no num_peaks; on train it equals len(ms2_mzs) for all
        # 1,784,340 supported non-empty rows.
        row["num_peaks"] = len(row["ms2_mzs"]) if row["ms2_mzs"] is not None else 0
        rows[row["molecule_id"]].append(row)
    encoded = {k: encode_rows(v) for k, v in rows.items()}
    import submission_inference as driver
    original = driver.rerank_keys

    def fused(keys, catalog, neutral, query, neighbor_score, coefficients, blend):
        base = original(keys, catalog, neutral, query, neighbor_score, coefficients, 1.0)
        if not query or len({r["molecule_id"] for r in query}) != 1:
            raise ValueError("Unexpected query grouping")
        return scorer.rerank(base, catalog, encoded[query[0]["molecule_id"]])

    argv = sys.argv
    driver.rerank_keys = fused
    try:
        sys.argv = ["submission_inference.py", "--train", str(args.train), "--test", str(args.test),
                    "--output", str(args.output)]
        driver.main()
    finally:
        sys.argv = argv
        driver.rerank_keys = original


if __name__ == "__main__":
    main()
