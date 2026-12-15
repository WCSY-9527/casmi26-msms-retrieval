"""Offline CPU adapter for the validated ensemble and capacity research models."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from capacity_models022 import Towers
from fusion_scores import fuse_order
from peak_encoder023 import encode


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def encode_rows(rows):
    encoded = []
    for row in rows:
        mode, adduct = row["ionization_mode"], row["adduct"]
        mz, n = row["precursor_mz"], row["num_peaks"]
        if (mode, adduct) not in {("positive", "[M+H]+"), ("negative", "[M-H]-")}:
            continue
        if not mz or not n or not math.isfinite(mz):
            continue
        if row["ms2_mzs"] is None or row["ms2_normalized_intensities"] is None:
            continue
        value = encode(row["ms2_mzs"], row["ms2_normalized_intensities"], float(mz))
        if value is None:
            continue
        bins, weights = value
        b, w = np.zeros(80, dtype=np.int32), np.zeros(80, dtype=np.float32)
        b[:len(bins)], w[:len(weights)] = bins, weights
        meta = np.array([float(mz)/1000, 1. if mode == "positive" else -1.,
                         math.log1p(n), math.log1p(abs(float(mz))),
                         1. if adduct == "[M+H]+" else 0.], dtype=np.float32)
        encoded.append((b, w, meta))
        if len(encoded) == 8:
            break
    if not encoded:
        return None
    return tuple(np.stack([e[i] for e in encoded]) for i in range(3))


class Scorer:
    def __init__(self, folder, catalog_parquet=None):
        self.folder = Path(folder)
        self.first_smiles = None
        if catalog_parquet is not None:
            # The training cache used the first occurrence of each InChIKey14.
            self.first_smiles = {}
            for batch in pq.ParquetFile(catalog_parquet).iter_batches(
                    batch_size=65536, columns=["inchikey14", "normalized_smiles"]):
                keys, smiles = (c.to_pylist() for c in batch.columns)
                for key, smi in zip(keys, smiles):
                    if key and smi and key not in self.first_smiles:
                        self.first_smiles[key] = smi
        self.manifest = json.loads((self.folder / "ensemble023.json").read_text())
        if self.manifest["weight"] != 0.1 or self.manifest["baseline_blend"] != 1.0:
            raise ValueError("Unexpected frozen fusion")
        self.models = []
        for rec in self.manifest["models"]:
            path = self.folder / rec["file"]
            if digest(path) != rec["sha256"]:
                raise ValueError("Model digest mismatch")
            state = torch.load(path, map_location="cpu", weights_only=True)
            model = Towers(rec["architecture"]).cpu().eval()
            model.load_state_dict(state["model"])
            self.models.append(model)
        if len(self.models) != 2:
            raise ValueError("Expected two frozen models")
        self.generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)

    @lru_cache(maxsize=8192)
    def fingerprint(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Unparseable candidate passed to scorer")
        return np.asarray(self.generator.GetFingerprintAsNumPy(mol), dtype=np.uint8)

    def fingerprint_key(self, key):
        if self.first_smiles is None or key not in self.first_smiles:
            raise ValueError(f"No training-catalog SMILES for candidate: {key}")
        return self.fingerprint(self.first_smiles[key])

    @torch.inference_mode()
    def scores(self, smiles, encoded, keys=None):
        entries = keys if keys is not None else smiles
        if encoded is None or not entries:
            return None
        query = [torch.from_numpy(np.array(a, copy=True)) for a in encoded]
        result = []
        for model in self.models:
            spec = model.spectrum(*query).mean(0)
            parts = []
            for start in range(0, len(entries), 512):
                if keys is not None:
                    bits = np.stack([self.fingerprint_key(k) for k in entries[start:start+512]])
                else:
                    bits = np.stack([self.fingerprint(s) for s in entries[start:start+512]])
                parts.append((model.molecule(torch.from_numpy(bits)) @ spec).numpy())
            result.append(np.concatenate(parts))
        return np.mean(result, axis=0)

    def rerank(self, keys, catalog, encoded):
        score = self.scores(None, encoded, keys=keys)
        return list(keys) if score is None else fuse_order(keys, score, self.manifest["weight"])
