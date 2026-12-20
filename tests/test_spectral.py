"""Tests for analytical spectra, GFCK convergence, P2 FEM, GWW isospectrality, and Hellmann-Feynman gradients."""

from __future__ import annotations

import numpy as np
import pytest

from kacflow.geometry import GWW_TILE_POLYGONS, GridSpec, make_preset_drum
from kacflow.spectral import (
    circle_dirichlet_eigenvalues,
    fit_weyl_law,
    hellmann_feynman_spectral_loss_and_grad,
    rectangle_dirichlet_eigenvalues,
    right_isosceles_triangle_dirichlet_eigenvalues,
    solve_gfck_dirichlet,
    solve_polygon_tile_fem,
)


def test_gfck_circle_converges_second_order() -> None:
    r = 1.0 / np.sqrt(np.pi)
    exact = circle_dirichlet_eigenvalues(r, 12)
    errs = []
    dxs = []
    for n in (48, 96):
        g = GridSpec(n=n)
        d = make_preset_drum("circle", g)
        res = solve_gfck_dirichlet(d.sdf, g.dx, k=12, return_evecs=False)
        errs.append(float(np.mean(np.abs(res.eigenvalues - exact) / exact)))
        dxs.append(g.dx)
    assert errs[1] < 0.015
    order = np.log(errs[0] / errs[1]) / np.log(dxs[0] / dxs[1])
    assert order > 1.75


def test_p2_fem_square_and_triangle_accuracy() -> None:
    sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    sq_ex = rectangle_dirichlet_eigenvalues(1.0, 1.0, 6)
    e_sq, _, _ = solve_polygon_tile_fem(sq, k=6, subdiv=10, degree=2, bc="dirichlet")
    assert np.max(np.abs(e_sq - sq_ex) / sq_ex) < 5e-3
    assert abs(e_sq[0] - sq_ex[0]) / sq_ex[0] < 2e-4

    tri = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    tr_ex = right_isosceles_triangle_dirichlet_eigenvalues(1.0, 6)
    e_tr, _, _ = solve_polygon_tile_fem(tri, k=6, subdiv=10, degree=2, bc="dirichlet")
    assert abs(e_tr[0] - tr_ex[0]) / tr_ex[0] < 1e-3


def test_gww_exact_isospectral_dirichlet_and_neumann_but_robin_splits() -> None:
    va = GWW_TILE_POLYGONS["gww_a"]
    vb = GWW_TILE_POLYGONS["gww_b"]
    ea_d, _, _ = solve_polygon_tile_fem(va, k=12, subdiv=6, degree=2, bc="dirichlet")
    eb_d, _, _ = solve_polygon_tile_fem(vb, k=12, subdiv=6, degree=2, bc="dirichlet")
    assert np.max(np.abs(ea_d - eb_d) / ea_d) < 1e-11
    # Driscoll (1997): lambda_1(leg=2) = 2.537943999...
    assert abs(ea_d[0] / 4.0 - 2.537944) < 0.02

    ea_n, _, _ = solve_polygon_tile_fem(va, k=12, subdiv=6, degree=2, bc="neumann")
    eb_n, _, _ = solve_polygon_tile_fem(vb, k=12, subdiv=6, degree=2, bc="neumann")
    assert np.max(np.abs(ea_n[1:] - eb_n[1:]) / ea_n[1:]) < 1e-11

    ea_r, _, _ = solve_polygon_tile_fem(va, k=8, subdiv=6, degree=2, bc="robin", robin_beta=1.0)
    eb_r, _, _ = solve_polygon_tile_fem(vb, k=8, subdiv=6, degree=2, bc="robin", robin_beta=1.0)
    assert np.max(np.abs(ea_r - eb_r) / ea_r) > 0.05


@pytest.mark.parametrize("scale_inv", [False, True])
def test_hellmann_feynman_matches_finite_differences(scale_inv: bool) -> None:
    g = GridSpec(n=48)
    x, y = g.meshgrid()
    d_src = make_preset_drum("rectangle_2x1", g)
    sdf_src = d_src.sdf.astype(np.float64) + 0.03 * np.sin(2.3 * x) * np.cos(1.7 * y)
    tgt_e = solve_gfck_dirichlet(
        make_preset_drum("l_shape", g).sdf, g.dx, k=8, return_evecs=False
    ).eigenvalues

    _, grad, _ = hellmann_feynman_spectral_loss_and_grad(
        sdf_src, g.dx, tgt_e, scale_invariant=scale_inv, tol=1e-9
    )
    top_idx = np.argsort(np.abs(grad).ravel())[-4:]
    eps = 1e-5
    for idx in top_idx:
        r, c = np.unravel_index(idx, grad.shape)
        sp = sdf_src.copy()
        sp[r, c] += eps
        sm = sdf_src.copy()
        sm[r, c] -= eps
        lp, _, _ = hellmann_feynman_spectral_loss_and_grad(
            sp, g.dx, tgt_e, scale_invariant=scale_inv, tol=1e-9
        )
        lm, _, _ = hellmann_feynman_spectral_loss_and_grad(
            sm, g.dx, tgt_e, scale_invariant=scale_inv, tol=1e-9
        )
        fd = (lp - lm) / (2.0 * eps)
        assert abs(grad[r, c] - fd) / max(abs(fd), 1e-12) < 1e-4


def test_weyl_law_recovers_area_and_perimeter() -> None:
    r = 1.0 / np.sqrt(np.pi)
    ev = circle_dirichlet_eigenvalues(r, 40)
    w = fit_weyl_law(ev, skip_first=2)
    assert abs(w.area - 1.0) < 0.08
    assert abs(w.perimeter - 2.0 * np.pi * r) < 0.25
    assert w.r2 > 0.99
