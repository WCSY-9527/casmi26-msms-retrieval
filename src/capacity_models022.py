"""Controlled capacity variants with the same two-tower retrieval interface."""
import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURES = ("baseline", "wide", "deep", "channels", "hybrid2", "hybrid4")


def head(inputs, width, depth):
    layers = []
    for _ in range(depth):
        layers.extend([nn.Linear(inputs, width), nn.ReLU(), nn.Dropout(0.1)])
        inputs = width
    layers.append(nn.Linear(inputs, 128))
    return nn.Sequential(*layers)


class Towers(nn.Module):
    def __init__(self, architecture="baseline"):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(architecture)
        channels = 192 if architecture == "channels" else 96
        width = 512 if architecture == "wide" else 256
        depth = 3 if architecture == "deep" else 1
        self.hybrid = architecture.startswith("hybrid")
        self.peaks = nn.EmbeddingBag(120000, channels, mode="sum")
        self.spec = head(channels * (2 if self.hybrid else 1) + 5, width, depth)
        self.mol = head(2048, width, depth)
        if self.hybrid:
            self.token_features = nn.Linear(3, channels)
            self.attention = nn.ModuleList([
                nn.TransformerEncoderLayer(channels, 4, dim_feedforward=channels * 4,
                                           dropout=0.1, batch_first=True, norm_first=True)
                for _ in range(2 if architecture == "hybrid2" else 4)])

    def spectrum(self, bins, weights, meta):
        bins, weights = bins.long(), weights.float()
        pooled = self.peaks(bins, per_sample_weights=weights)
        features = [pooled]
        if self.hybrid:
            valid = weights > 0
            if not valid.any(dim=1).all():
                raise ValueError("All-padding spectrum")
            extra = torch.stack([(bins % 60000).float() / 60000,
                                 (bins // 60000).float(), weights], dim=-1)
            tokens = F.embedding(bins, self.peaks.weight) + self.token_features(extra)
            for layer in self.attention:
                tokens = layer(tokens, src_key_padding_mask=~valid)
            weighted = (tokens * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True)
            features.append(weighted)
        features.append(meta.float())
        return F.normalize(self.spec(torch.cat(features, dim=1)), dim=-1)

    def molecule(self, bits):
        return F.normalize(self.mol(bits.float()), dim=-1)
