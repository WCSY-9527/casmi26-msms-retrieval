# CASMI 2026 | Molecular retrieval from MS/MS

Molecular structure identification from tandem mass spectra using deep learning, spectral retrieval, chemical fingerprints, and leakage-aware evaluation. Research and experiments from Enveda CASMI 2026.

A competition retrospective with runnable examples for [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra). How much of a retrieval score comes from finding the query itself in the reference library?

**Best completed submission** scored **0.142 public / 0.144 private**. The small example below illustrates a failure mode in a separate experiment. It does not estimate the leaderboard score.

## Try the leakage check

Use Python 3.12 or 3.13 in a fresh virtual environment. Only NumPy is required for the first example.

    python -m pip install numpy
    python src/demo.py

The synthetic catalog contains three structures. With a self-match, A ranks first. Remove its identity and peak signature from the reference spectra while retaining the same candidate catalog and A drops to second. A second unanswered query brings MRR@25 to (1/2 + 0)/2 = 0.25.

## Run the retrieval baseline

    python -m pip install -r requirements.txt
    python src/test_pipeline.py -v
    python src/baseline.py --train data/train.parquet --test data/test.parquet --output output/submission.csv

Obtain the Parquet files from the [competition data page](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data) under the applicable rules. Tests create synthetic rows and require no download. The baseline groups spectra by molecule, estimates neutral mass from adducts, retrieves candidates within 10 ppm, and ranks Morgan fingerprints against spectral neighbors. It uses a nearest-mass fallback for empty windows. Missing usable mass can trigger deterministic catalog fallback. Neither fallback implies chemical confidence.

## What changed our interpretation

| Historical experiment | Observation | Limitation |
|---|---|---|
| kNN plus catalog | MRR@25 fell from 0.9523 to 0.3877 when query identities were excluded from references | Same 666 development queries. Exact and near-duplicate spectra require separate checks. |
| Hybrid spectrum encoder | Four-seed mean MRR@25 was 0.8074 with up to eight spectra per identity and 0.7929 with all views | Same 257,986 identities. Optimizer step counts differed. |
| Candidate expansion | Standalone NumPy check added 334 database candidates after removing 13 duplicate slots across 400 public examples | Historical top 25 and dequantized weights. No hidden labels or verified score gain. |

Keep structure availability, training exposure and reference-spectrum overlap separate. Measure candidate coverage before truncating. A missing truth contributes zero. Bootstrap by scaffold when related structures occur together. Exact peak signatures in audit.py do not detect near duplicates.

## Source map

- **Runnable** — demo.py, audit.py, baseline.py and test_pipeline.py cover retrieval, identity filtering, cutoff behavior, encoding and backfill.
- **Training archive** — dual_tower020.py implements contrastive training with mass-matched negatives. Its Cache class documents the expected array layout and split audit. capacity_models022.py adds attention variants. hard_negatives.py is a standalone sampler.
- **Ranking archive** — submission_inference.py combines matching and fragment features. submission_runtime023.py applies two-tower fusion. expand.py preserves the first occurrence of each baseline identity and uses fingerprint logits to fill open slots. A full, unique list cannot change under this policy.

Archive scripts require additional dependencies (PyTorch and matchms), compatible local caches, manifests and checkpoints. The public baseline is an earlier method. Reproducing the final leaderboard submission from this repository alone is not supported. The five-model expansion was assembled locally and has no verified end-to-end server or leaderboard result.

## 中文摘要

本项目公开质谱检索、困难负例采样、双塔模型和候选补位代码。最重要的教训是区分候选库覆盖、模型见过的结构和参考谱泄漏。基础示例与测试无需比赛数据。训练缓存、逐分子预测、权重和第三方数据均未发布。

## License and scope

MIT for the project code. Competition data, model weights, external catalogs and third-party software remain subject to their respective terms. See [competition rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules). The expansion experiment used [COCONUT](https://coconut.naturalproducts.net/). This is an independent participant project.

## FPNet training with peak augmentation

[Training script](src/fpnet034_aug.py) for the experimental spectrum-to-fingerprint model. This separate experiment has no verified Kaggle score. Install PyTorch and NumPy, then run from the project root with prepared caches.

    python src/fpnet034_aug.py --cache cache/merged --out results/fpnet --width 8192 --layers 2 --aug-drop 0.05 --device cuda

The training cache needs keys.json and NumPy arrays train_bins, train_w, train_meta, train_y and morgan (.npy). Place development arrays and candidate metadata under cache/dev and optional MassSpecGym validation inputs under cache/msg15. See the loader classes for the exact layout. Raw competition Parquet files alone are insufficient. Training data, caches and trained weights are excluded. Legacy checkpoints containing Python Path objects may fail safe loading.

增强训练脚本需要预处理后的训练和验证缓存。仓库仅提供代码，不含训练数据、缓存或模型权重。该实验尚未在 Kaggle 上验证。

## Model downloads / 模型下载

[Five FPNet CPU INT8 checkpoints, usage and checksums](models/README.md) from experiment 035. These are separate from the floating-point trainer.
