"""Frozen features from open Earth-observation foundation models through TerraTorch.

Models (weights from Hugging Face, downloaded on first use):

- **Prithvi-EO-2.0** (NASA, IBM, Julich): ``prithvi_eo_v2_300`` and ``prithvi_eo_v2_300_tl``
  (with time and location embeddings). Six HLS-style bands.
- **TerraMind 1.0** (IBM, ESA, Julich): ``terramind_v1_tiny`` / ``_small`` / ``_base`` with the
  ``S2L2A`` modality (12 bands).

Each chip goes through the backbone once; we average the patch tokens over the central
part of the chip (the area around the labelled point) to get one vector per point. That is
the "frozen backbone + simple head" protocol used for every feature set in this repo.

Normalisation matters a lot for these models. We standardise each band with the
pre-training statistics that TerraTorch ships for the model when available, and fall back
to the statistics of the chips themselves otherwise; the choice is recorded with the
features so results can be traced.
"""
from __future__ import annotations

import numpy as np

MODELS = {
    "Prithvi-EO-2.0 300M": {"name": "prithvi_eo_v2_300", "bands": "prithvi"},
    "Prithvi-EO-2.0 300M TL": {"name": "prithvi_eo_v2_300_tl", "bands": "prithvi"},
    "TerraMind 1.0 tiny": {"name": "terramind_v1_tiny", "bands": "s2l2a"},
    "TerraMind 1.0 base": {"name": "terramind_v1_base", "bands": "s2l2a"},
}


def available() -> list[str]:
    from terratorch import BACKBONE_REGISTRY
    return sorted(n for n in BACKBONE_REGISTRY if any(k in n for k in ("prithvi", "terramind", "clay")))


def build(key: str):
    from terratorch import BACKBONE_REGISTRY
    spec = MODELS[key]
    if spec["bands"] == "s2l2a":
        return BACKBONE_REGISTRY.build(spec["name"], pretrained=True, modalities=["S2L2A"])
    return BACKBONE_REGISTRY.build(spec["name"], pretrained=True)


def embed(model, chips: np.ndarray, batch: int = 16, centre: int = 2) -> np.ndarray:
    """(n, d) features: mean of the last layer's tokens over the central ``centre`` x ``centre`` patches."""
    import torch
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(chips), batch):
            x = torch.from_numpy(chips[i:i + batch]).float()
            try:
                feats = model(x)
            except Exception:            # temporal backbones want (B, C, T, H, W)
                feats = model(x.unsqueeze(2))
            t = feats[-1] if isinstance(feats, (list, tuple)) else feats
            if isinstance(t, dict):
                t = next(iter(t.values()))
            if t.ndim == 3:                      # (B, tokens, D): drop a CLS token if present
                n = t.shape[1]
                side = int(round(np.sqrt(n)))
                if side * side != n:
                    t = t[:, 1:]
                    side = int(round(np.sqrt(t.shape[1])))
                t = t.reshape(t.shape[0], side, side, -1)
                h = side // 2
                lo, hi = max(0, h - centre // 2), min(side, h + (centre + 1) // 2)
                v = t[:, lo:hi, lo:hi].mean(dim=(1, 2))
            else:                                 # (B, D, h, w)
                h = t.shape[-1] // 2
                v = t[..., h - 1:h + 1, h - 1:h + 1].mean(dim=(-1, -2))
            out.append(v.cpu().numpy())
    return np.vstack(out)


def standardise(chips: np.ndarray, mean=None, std=None):
    """Per-band z-score; with no statistics given, use the chips' own (recorded as 'self')."""
    if mean is None or std is None:
        m = chips.mean(axis=(0, 2, 3))
        s = chips.std(axis=(0, 2, 3)) + 1e-6
        return (chips - m[None, :, None, None]) / s[None, :, None, None], "self"
    m, s = np.asarray(mean, float), np.asarray(std, float)
    return (chips - m[None, :, None, None]) / s[None, :, None, None], "pretraining"
