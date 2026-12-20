"""Tests for neural architectures, variable-K masking, retrieval, and CLI help."""

from __future__ import annotations

import numpy as np
import torch

from kacflow.models import ConditionalFlowUNet, DeterministicDrumNet, SpectralRetrieval
from kacflow.spectral import build_spectral_features


def test_spectral_retrieval_exact_match() -> None:
    rng = np.random.default_rng(0)
    evals = np.sort(rng.uniform(10.0, 200.0, size=(20, 16)), axis=1)
    sdfs = rng.standard_normal((20, 16, 16)).astype(np.float32)
    ret = SpectralRetrieval(k_max=16)
    ret.fit(evals, sdfs)
    idx = ret.query(evals[[3, 7]], k=8, top_m=1)[:, 0]
    assert list(idx) == [3, 7]


def test_detnet_and_flow_unet_forward_variable_k() -> None:
    ev1 = np.linspace(20.0, 300.0, 16)
    ev2 = np.linspace(25.0, 350.0, 16)
    f = np.stack([build_spectral_features(ev1, 16), build_spectral_features(ev2, 16)], axis=0)
    ft = torch.from_numpy(f)
    mask = torch.ones((2, 16), dtype=torch.bool)
    mask[1, 6:] = False

    det = DeterministicDrumNet(grid_size=32, k_max=16, base_channels=16)
    y_det = det(ft, mask)
    assert y_det.shape == (2, 1, 32, 32)
    assert torch.isfinite(y_det).all()

    fm = ConditionalFlowUNet(grid_size=32, k_max=16, base_channels=16, ch_mults=(1, 2, 2, 4))
    xt = torch.randn(2, 1, 32, 32)
    t = torch.tensor([0.2, 0.8])
    drop = torch.tensor([False, True])
    v = fm(xt, t, ft, mask, drop_mask=drop)
    assert v.shape == (2, 1, 32, 32)
    assert torch.isfinite(v).all()
