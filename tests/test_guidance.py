"""Tests for Hellmann-Feynman refinement monotonically reducing exact spectral error."""

from __future__ import annotations

from kacflow.geometry import GridSpec, make_preset_drum
from kacflow.guidance import refine_sdf_hellmann_feynman
from kacflow.spectral import solve_gfck_eigenvalues


def test_hf_refinement_reduces_spectral_loss() -> None:
    g = GridSpec(n=48)
    d_init = make_preset_drum("circle", g)
    d_tgt = make_preset_drum("rectangle_2x1", g)
    ev_tgt = solve_gfck_eigenvalues(d_tgt.sdf, g.dx, k=10)
    refined, info = refine_sdf_hellmann_feynman(
        d_init.sdf, ev_tgt, g, n_iters=15, step_init=0.04, smooth_sigma=1.1
    )
    assert refined.shape == (48, 48)
    assert info["final_loss"] < info["initial_loss"] * 0.65
