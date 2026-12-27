# FPNet 035 · CPU INT8

五个独立的质谱到指纹模型，来自比赛训练谱和 MassSpecGym 1.5。未收录三个使用额外 MassBank 数据的成员。五模型组合未独立评分，不能引用八模型成绩或 0.142 榜单成绩。

| File | Arm | Seed | Epochs |
|---|---|---:|---:|
| huge_long_int8.pt | huge_long | 71 | 62 |
| fpnet8192_int8_huge_seed2.pt | huge_seed2 | 91 | 62 |
| seed3b_int8.pt | seed3b | 137 | 34 |
| huge_seed4_int8.pt | huge_seed4 | 211 | 60 |
| aug_p005_int8.pt | aug_p005 | 813 | 70 |

## Download and verify from the repository root

    git lfs pull --include="models/*.pt"
    cd models
    sha256sum -c SHA256SUMS

Windows users can compare Get-FileHash -Algorithm SHA256 with SHA256SUMS. Each file is about 131 MB. Tiny text files are LFS pointers.

## Usage and limitations

PyTorch CPU INT8 state dictionaries under the model key. Loading requires matching FPNet architecture, quantized linear layers, spectrum preprocessing and fingerprint bit order. The floating-point trainer cannot directly load them. The original experiment reranked existing candidates. No standalone submission or five-model inference pipeline is included.

The MIT license covers source code. No additional commercial rights to checkpoints or upstream data are granted here. Review competition and dataset terms before reuse.
