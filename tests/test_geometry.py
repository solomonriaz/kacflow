"""Tests for geometry generation, E(2) canonicalization, O(2) metrics, and Betti topology."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from kacflow.geometry import (
    ID_FAMILIES,
    OOD_FAMILIES,
    GridSpec,
    count_topology,
    make_preset_drum,
    o2_aligned_iou,
    sample_drum,
)


def test_all_families_generate_valid_unit_area_topology() -> None:
    g = GridSpec(n=64)
    rng = np.random.default_rng(123)
    for fam in ID_FAMILIES + OOD_FAMILIES:
        d = sample_drum(fam, rng, g)
        assert d.sdf.shape == (64, 64)
        assert 0.85 <= d.area <= 1.15
        n_comp, n_holes = count_topology(d.sdf)
        assert n_comp == 1
        expected = 1 if fam == "annulus_hole" else (2 if fam == "two_hole" else 0)
        assert n_holes == expected


def test_o2_aligned_iou_invariance() -> None:
    g = GridSpec(n=64)
    d = make_preset_drum("l_shape", g)
    rot = ndimage.rotate(d.sdf, 53.0, reshape=False, order=1, mode="nearest")
    flipped = rot[:, ::-1]
    iou_rot, _, _ = o2_aligned_iou(rot, d.sdf, n_angles=36)
    iou_flip, _, _ = o2_aligned_iou(flipped, d.sdf, n_angles=36)
    assert iou_rot > 0.95
    assert iou_flip > 0.95


def test_gww_pair_is_unit_area_and_non_congruent() -> None:
    g = GridSpec(n=64)
    da = make_preset_drum("gww_a", g)
    db = make_preset_drum("gww_b", g)
    assert abs(da.area - 1.0) < 0.02
    assert abs(db.area - 1.0) < 0.02
    iou, _, _ = o2_aligned_iou(da.sdf, db.sdf, n_angles=72)
    assert 0.5 < iou < 0.85
