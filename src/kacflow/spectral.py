"""Spectral geometry PDE solvers, analytical baselines, and Hellmann-Feynman shape gradients.

Includes:
1. Analytical Dirichlet spectra for circles (Bessel zeros), rectangles, and right isosceles triangles.
2. Symmetric Gibou-Fedkiw-Cheng-Kang (GFCK) ghost-fluid Dirichlet Laplacian eigensolver on arbitrary
   2D SDF grids (handles non-convex curves, sharp corners, and multiply connected holed domains).
3. Exact closed-form discrete Hellmann-Feynman / Hadamard shape gradients w.r.t. the SDF field.
4. Exact conforming P1/P2 triangular FEM eigensolver for tile-union polygons (Dirichlet, Neumann,
   and Robin BCs), used to verify the Gordon-Webb-Wolpert isospectral pair and tie-breaking probes.
5. Weyl's law analytical asymptotic estimator for area, perimeter, and corner/topology invariants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from matplotlib.path import Path
from scipy import sparse, special
from scipy.sparse import linalg as spla

from kacflow.geometry import GridSpec

# ---------------------------------------------------------------------------
# 1. Analytical exact spectra (for solver verification)
# ---------------------------------------------------------------------------


def circle_dirichlet_eigenvalues(radius: float, k: int) -> np.ndarray:
    """First k exact Dirichlet Laplacian eigenvalues of a disk of given radius (with multiplicity)."""
    max_m = max(12, int(np.sqrt(k) * 2.5) + 4)
    max_n = max(10, int(np.sqrt(k) * 2.0) + 4)
    vals: list[float] = []
    inv_r2 = 1.0 / (radius * radius)
    for m in range(max_m):
        zeros = special.jn_zeros(m, max_n)
        for z in zeros:
            lam = float(z * z * inv_r2)
            vals.append(lam)
            if m > 0:
                vals.append(lam)
    vals.sort()
    return np.array(vals[:k], dtype=np.float64)


def rectangle_dirichlet_eigenvalues(a: float, b: float, k: int) -> np.ndarray:
    """First k exact Dirichlet Laplacian eigenvalues of an [0, a] x [0, b] rectangle."""
    max_m = max(10, int(np.sqrt(k * a / max(b, 1e-6)) * 2.5) + 4)
    max_n = max(10, int(np.sqrt(k * b / max(a, 1e-6)) * 2.5) + 4)
    pi2 = np.pi * np.pi
    vals = []
    for m in range(1, max_m + 1):
        for n in range(1, max_n + 1):
            vals.append(pi2 * ((m / a) ** 2 + (n / b) ** 2))
    vals.sort()
    return np.array(vals[:k], dtype=np.float64)


def right_isosceles_triangle_dirichlet_eigenvalues(leg: float, k: int) -> np.ndarray:
    """First k exact Dirichlet eigenvalues of a right isosceles triangle with given leg length."""
    max_m = max(12, int(np.sqrt(k) * 3.0) + 5)
    coeff = (np.pi / leg) ** 2
    vals = []
    for m in range(1, max_m + 1):
        for n in range(m + 1, max_m + 2):
            vals.append(coeff * (m * m + n * n))
    vals.sort()
    return np.array(vals[:k], dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. Symmetric ghost-fluid (GFCK) Dirichlet Laplacian on arbitrary SDFs
# ---------------------------------------------------------------------------


@dataclass
class GFCKResult:
    """Result of solving -Delta u = lambda u (u = 0 on phi = 0) with GFCK."""

    eigenvalues: np.ndarray  # (k,) ascending
    eigenfunctions: np.ndarray  # (k, n, n) normalized with sum(u^2) * dx^2 = 1
    interior_mask: np.ndarray  # (n, n) bool (phi < 0)
    node_index: np.ndarray  # (n, n) int, -1 outside
    n_interior: int


def _assemble_gfck_matrix(
    sdf: np.ndarray,
    dx: float,
    theta_min: float = 0.02,
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, list[tuple]]:
    """Assemble strictly SPD Gibou-Fedkiw-Cheng-Kang Dirichlet Laplacian matrix.

    Returns (A_csr, inside_mask, node_idx, cut_edges) where each entry in cut_edges stores
    (in_r, in_c, out_r, out_c, in_id, theta_clamped, theta_raw, was_clamped).
    """
    n_rows, n_cols = sdf.shape
    inside = sdf < 0.0
    # Never allow boundary cell to be interior (safety margin for box wall).
    inside[0, :] = False
    inside[-1, :] = False
    inside[:, 0] = False
    inside[:, -1] = False

    node_idx = np.full((n_rows, n_cols), -1, dtype=np.int32)
    in_r, in_c = np.nonzero(inside)
    n_in = in_r.shape[0]
    node_idx[in_r, in_c] = np.arange(n_in, dtype=np.int32)

    inv_h2 = 1.0 / (dx * dx)
    diag = np.zeros(n_in, dtype=np.float64)
    rows_list = []
    cols_list = []
    vals_list = []
    cut_edges = []

    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr = in_r + dr
        nc = in_c + dc
        nid = node_idx[nr, nc]
        is_in_nbr = nid >= 0
        # Interior-interior neighbor: symmetric -1/h^2 off-diagonal.
        if np.any(is_in_nbr):
            u_id = node_idx[in_r[is_in_nbr], in_c[is_in_nbr]]
            v_id = nid[is_in_nbr]
            rows_list.append(u_id)
            cols_list.append(v_id)
            vals_list.append(np.full(u_id.shape[0], -inv_h2, dtype=np.float64))
            diag[u_id] += inv_h2

        # Cut edge: neighbor is outside (phi >= 0).
        is_cut = ~is_in_nbr
        if np.any(is_cut):
            cr = in_r[is_cut]
            cc = in_c[is_cut]
            orow = nr[is_cut]
            ocol = nc[is_cut]
            u_id = node_idx[cr, cc]
            phi_i = sdf[cr, cc].astype(np.float64)
            phi_j = sdf[orow, ocol].astype(np.float64)
            denom = phi_j - phi_i
            theta_raw = np.where(denom > 1e-12, -phi_i / denom, 0.5)
            clamped = theta_raw < theta_min
            theta = np.clip(theta_raw, theta_min, 1.0)
            diag[u_id] += inv_h2 / theta
            cut_edges.append((cr, cc, orow, ocol, u_id, theta, phi_i, phi_j, clamped))

    idx_all = np.arange(n_in, dtype=np.int32)
    rows_list.append(idx_all)
    cols_list.append(idx_all)
    vals_list.append(diag)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    A = sparse.csr_matrix((vals, (rows, cols)), shape=(n_in, n_in))
    return A, inside, node_idx, cut_edges


def solve_gfck_dirichlet(
    sdf: np.ndarray,
    dx: float,
    k: int = 32,
    theta_min: float = 0.02,
    tol: float = 1e-7,
    return_evecs: bool = True,
) -> GFCKResult:
    """Solve the 2D Dirichlet Laplacian eigenvalue problem on an SDF grid using GFCK.

    Uses shift-invert ARPACK around sigma=0 (exploiting strict positive definiteness of A).
    """
    A, inside, node_idx, _ = _assemble_gfck_matrix(sdf, dx, theta_min=theta_min)
    n_in = A.shape[0]
    if n_in <= k + 2:
        raise ValueError(f"Too few interior nodes ({n_in}) for k={k} eigenvalues.")

    # Use shift-invert around 0.0 with sparse LU; deterministic v0 for reproducibility.
    rng = np.random.default_rng(0)
    v0 = rng.standard_normal(n_in)
    try:
        evals, evecs = spla.eigsh(
            A,
            k=k,
            sigma=0.0,
            which="LM",
            tol=tol,
            v0=v0,
            maxiter=max(1000, n_in * 4),
        )
    except Exception:
        # Rare fallback with slightly negative shift to avoid exact-zero pivot edge cases.
        evals, evecs = spla.eigsh(A, k=k, sigma=-1e-2, which="LM", tol=max(tol, 1e-6), v0=v0)

    order = np.argsort(evals)
    evals = np.maximum(evals[order], 1e-12)
    evecs = evecs[:, order]

    if return_evecs:
        # Normalize in L2(Omega): sum(u^2) * dx^2 = 1.
        u_grid = np.zeros((k, sdf.shape[0], sdf.shape[1]), dtype=np.float64)
        in_r, in_c = np.nonzero(inside)
        u_scaled = evecs / dx
        for j in range(k):
            u_grid[j, in_r, in_c] = u_scaled[:, j]
    else:
        u_grid = np.zeros((0, sdf.shape[0], sdf.shape[1]), dtype=np.float64)

    return GFCKResult(
        eigenvalues=evals,
        eigenfunctions=u_grid,
        interior_mask=inside,
        node_index=node_idx,
        n_interior=n_in,
    )


def solve_gfck_eigenvalues(sdf: np.ndarray, dx: float, k: int = 32, tol: float = 1e-6) -> np.ndarray:
    """Fast wrapper returning only the first k ascending Dirichlet eigenvalues."""
    return solve_gfck_dirichlet(sdf, dx, k=k, tol=tol, return_evecs=False).eigenvalues


def hellmann_feynman_spectral_loss_and_grad(
    sdf: np.ndarray,
    dx: float,
    target_eigenvalues: np.ndarray,
    scale_invariant: bool = False,
    weights: np.ndarray | None = None,
    theta_min: float = 0.05,
    tol: float = 1e-6,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute log-spectral MSE loss and exact discrete Hellmann-Feynman gradient dL/d(sdf).

    Loss:
        If scale_invariant is False:
            L = 0.5 * sum_k w_k * (log(lambda_k) - log(lambda_k*))^2
        If scale_invariant is True:
            Uses ratios r_k = lambda_k / lambda_1 (k >= 2):
            L = 0.5 * sum_{k>=2} w_k * (log(lambda_k / lambda_1) - log(lambda_k* / lambda_1*))^2

    By the Hellmann-Feynman theorem on the strictly symmetric GFCK matrix A(phi):
        d(lambda_k) / d(theta_{ij}) = -u_{k,i}^2 / (theta_{ij}^2 * dx^2)
    where theta_{ij} = -phi_i / (phi_j - phi_i) is the sub-cell boundary fraction.

    Returns (loss, grad_sdf, current_eigenvalues).
    """
    k = len(target_eigenvalues)
    A, inside, node_idx, cut_edges = _assemble_gfck_matrix(sdf, dx, theta_min=theta_min)
    n_in = A.shape[0]
    if n_in <= k + 3:
        return float("inf"), np.zeros_like(sdf, dtype=np.float64), np.zeros(k, dtype=np.float64)

    rng = np.random.default_rng(0)
    v0 = rng.standard_normal(n_in)
    evals, evecs = spla.eigsh(A, k=k, sigma=0.0, which="LM", tol=tol, v0=v0)
    order = np.argsort(evals)
    evals = np.maximum(evals[order], 1e-12)
    evecs = evecs[:, order]  # columns are unit-norm in l2: ||evecs[:, j]||_2 = 1

    target = np.maximum(np.asarray(target_eigenvalues, dtype=np.float64), 1e-12)
    if weights is None:
        w = np.ones(k, dtype=np.float64) / k
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.maximum(w.sum(), 1e-12)

    if scale_invariant:
        log_cur = np.log(evals) - np.log(evals[0])
        log_tgt = np.log(target) - np.log(target[0])
        diff = log_cur - log_tgt
        w_eff = w.copy()
        w_eff[0] = 0.0
        w_eff = w_eff / np.maximum(w_eff.sum(), 1e-12)
        loss = 0.5 * float(np.sum(w_eff * diff * diff))
        # dL / d(log lambda_k)
        d_log = w_eff * diff
        d_log[0] = -float(np.sum(d_log[1:]))
    else:
        diff = np.log(evals) - np.log(target)
        loss = 0.5 * float(np.sum(w * diff * diff))
        d_log = w * diff

    # dL / d(lambda_k) = dL / d(log lambda_k) / lambda_k
    c_k = d_log / evals  # (k,)

    # Accumulate weighted boundary sensitivity S_i = sum_k c_k * u_{k,i}^2 for interior nodes.
    # For a single weighted matrix-eigenvalue combination, this is exact via Hellmann-Feynman.
    S = (evecs * evecs) @ c_k  # (n_in,)

    inv_h2 = 1.0 / (dx * dx)
    grad = np.zeros_like(sdf, dtype=np.float64)
    for cr, cc, orow, ocol, u_id, theta, phi_i, phi_j, clamped in cut_edges:
        active = ~clamped
        if not np.any(active):
            continue
        cr_a, cc_a = cr[active], cc[active]
        or_a, oc_a = orow[active], ocol[active]
        uid_a = u_id[active]
        th_a = theta[active]
        pi_a = phi_i[active]
        pj_a = phi_j[active]
        denom = pj_a - pi_a
        denom2 = np.maximum(denom * denom, 1e-12)

        # dL / d(theta) = -inv_h2 / theta^2 * S_i
        dL_dtheta = -inv_h2 * S[uid_a] / (th_a * th_a)
        dtheta_dphi_i = -pj_a / denom2
        dtheta_dphi_j = pi_a / denom2

        np.add.at(grad, (cr_a, cc_a), dL_dtheta * dtheta_dphi_i)
        np.add.at(grad, (or_a, oc_a), dL_dtheta * dtheta_dphi_j)

    return loss, grad, evals


# ---------------------------------------------------------------------------
# 3. Exact Conforming P1 / P2 FEM for Right-Isosceles-Tile Polygons (GWW, etc.)
# ---------------------------------------------------------------------------


def build_polygon_tile_mesh(
    verts: np.ndarray,
    subdiv: int = 8,
    degree: Literal[1, 2] = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build an exact conforming P1 or P2 triangular mesh for a lattice polygon aligned to
    unit squares and 45-degree diagonals (e.g., Gordon-Webb-Wolpert drums, squares, L-shapes).

    Every unit square [ix, ix+1] x [iy, iy+1] is split into 4 sub-triangles around its center
    (or subdivided by `subdiv` first, using a diagonal aligned with the polygon's 45-deg edges).
    Only triangles whose centroids lie inside `verts` are retained, yielding zero geometry error
    on polygons whose edges lie on the integer/45-degree lattice.

    Returns (nodes (N, 2), elements (E, 3 or 6), boundary_edge_pairs (B, 2 or 3)).
    """
    verts = np.asarray(verts, dtype=np.float64)
    xmin, ymin = np.floor(verts.min(axis=0)).astype(int)
    xmax, ymax = np.ceil(verts.max(axis=0)).astype(int)
    path = Path(verts)

    nx = (xmax - xmin) * subdiv
    ny = (ymax - ymin) * subdiv
    xs = np.linspace(xmin, xmax, nx + 1)
    ys = np.linspace(ymin, ymax, ny + 1)

    def vid(ix: int, iy: int) -> int:
        return iy * (nx + 1) + ix

    # Use exact integer coordinates scaled by 3*subdiv for centroid-in-polygon tests
    # so 45-degree boundary diagonals never suffer floating-point staircase glitches.
    iverts = np.round(verts).astype(np.int64)
    is_int_poly = np.allclose(verts, iverts, atol=1e-9)

    def _point_in_poly_exact(px6: int, py6: int) -> bool:
        """Exact winding/crossing check on integer-scaled coords (factor 6 * subdiv)."""
        s = 6 * subdiv
        inside = False
        n_v = iverts.shape[0]
        for i in range(n_v):
            j = (i - 1) % n_v
            ax, ay = int(iverts[j, 0]) * s, int(iverts[j, 1]) * s
            bx, by = int(iverts[i, 0]) * s, int(iverts[i, 1]) * s
            if (ay > py6) != (by > py6):
                # Cross product sign avoiding division: check px < ax + (py-ay)*(bx-ax)/(by-ay)
                lhs = (px6 - ax) * (by - ay)
                rhs = (py6 - ay) * (bx - ax)
                if (by > ay and lhs < rhs) or (by < ay and lhs > rhs):
                    inside = not inside
        return inside

    # Build triangles per grid cell using diagonal aligned with polygon's 45-deg edges.
    tris_raw: list[tuple[int, int, int]] = []
    for iy in range(ny):
        for ix in range(nx):
            x0, x1 = xs[ix], xs[ix + 1]
            y0, y1 = ys[iy], ys[iy + 1]
            v00 = vid(ix, iy)
            v10 = vid(ix + 1, iy)
            v11 = vid(ix + 1, iy + 1)
            v01 = vid(ix, iy + 1)

            if is_int_poly:
                # Scaled by 6 * subdiv: cell corners are (6*(xmin*subdiv+ix), 6*(ymin*subdiv+iy)).
                bx0 = 6 * (xmin * subdiv + ix)
                by0 = 6 * (ymin * subdiv + iy)
                # Centroids scaled by 6 (exact integers: sum of 3 corners * 2!).
                in_flags = [
                    _point_in_poly_exact(bx0 + 4, by0 + 2),  # SW-1: (0,0),(1,0),(1,1) -> (2/3, 1/3)
                    _point_in_poly_exact(bx0 + 2, by0 + 4),  # SW-2: (0,0),(1,1),(0,1) -> (1/3, 2/3)
                    _point_in_poly_exact(bx0 + 2, by0 + 2),  # NW-1: (0,0),(1,0),(0,1) -> (1/3, 1/3)
                    _point_in_poly_exact(bx0 + 4, by0 + 4),  # NW-2: (1,0),(1,1),(0,1) -> (2/3, 2/3)
                ]
            else:
                c_sw1 = ((x0 + x1 + x1) / 3.0, (y0 + y0 + y1) / 3.0)
                c_sw2 = ((x0 + x1 + x0) / 3.0, (y0 + y1 + y1) / 3.0)
                c_nw1 = ((x0 + x1 + x0) / 3.0, (y0 + y0 + y1) / 3.0)
                c_nw2 = ((x1 + x1 + x0) / 3.0, (y0 + y1 + y1) / 3.0)
                in_flags = path.contains_points(np.array([c_sw1, c_sw2, c_nw1, c_nw2]))

            n_sw = int(in_flags[0]) + int(in_flags[1])
            n_nw = int(in_flags[2]) + int(in_flags[3])

            if n_sw == 2 and n_nw == 2:
                if (ix + iy) % 2 == 0:
                    tris_raw.append((v00, v10, v11))
                    tris_raw.append((v00, v11, v01))
                else:
                    tris_raw.append((v00, v10, v01))
                    tris_raw.append((v10, v11, v01))
            elif n_sw == 1 and n_nw != 1:
                if in_flags[0]:
                    tris_raw.append((v00, v10, v11))
                if in_flags[1]:
                    tris_raw.append((v00, v11, v01))
            elif n_nw == 1 and n_sw != 1:
                if in_flags[2]:
                    tris_raw.append((v00, v10, v01))
                if in_flags[3]:
                    tris_raw.append((v10, v11, v01))
            elif n_sw == 1 and n_nw == 1:
                tris_raw.append((v00, v10, v11) if in_flags[0] else (v00, v11, v01))

    # Build vertex coordinate table and compact to used vertices only.
    xg, yg = np.meshgrid(xs, ys, indexing="xy")
    all_nodes = np.stack([xg.ravel(), yg.ravel()], axis=1)
    elems_p1 = np.array(tris_raw, dtype=np.int32)
    used, remap = np.unique(elems_p1, return_inverse=True)
    nodes = all_nodes[used].copy()
    elems_p1 = remap.reshape(elems_p1.shape)

    # Identify boundary edges (edges belonging to exactly one triangle).
    edge_count: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for t in elems_p1:
        for a, b in ((int(t[0]), int(t[1])), (int(t[1]), int(t[2])), (int(t[2]), int(t[0]))):
            key = (a, b) if a < b else (b, a)
            edge_count.setdefault(key, []).append((a, b))
    bnd_edges_p1 = np.array(
        [v[0] for v in edge_count.values() if len(v) == 1], dtype=np.int32
    )

    if degree == 1:
        return nodes, elems_p1, bnd_edges_p1

    # Upgrade to P2 quadratic 6-node triangles by adding midpoint nodes on every unique edge.
    mid_map: dict[tuple[int, int], int] = {}
    new_nodes = list(nodes)
    elems_p2 = np.zeros((elems_p1.shape[0], 6), dtype=np.int32)
    elems_p2[:, :3] = elems_p1

    def get_mid(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        if key not in mid_map:
            mid_map[key] = len(new_nodes)
            new_nodes.append(0.5 * (nodes[a] + nodes[b]))
        return mid_map[key]

    for e_idx, t in enumerate(elems_p1):
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        elems_p2[e_idx, 3] = get_mid(a, b)  # midpoint opposite c
        elems_p2[e_idx, 4] = get_mid(b, c)  # midpoint opposite a
        elems_p2[e_idx, 5] = get_mid(c, a)  # midpoint opposite b

    bnd_edges_p2 = np.zeros((bnd_edges_p1.shape[0], 3), dtype=np.int32)
    for idx, (a, b) in enumerate(bnd_edges_p1):
        bnd_edges_p2[idx, 0] = a
        bnd_edges_p2[idx, 1] = b
        bnd_edges_p2[idx, 2] = mid_map[(int(a), int(b)) if a < b else (int(b), int(a))]

    return np.asarray(new_nodes, dtype=np.float64), elems_p2, bnd_edges_p2


def _assemble_p1_fem(
    nodes: np.ndarray, elems: np.ndarray
) -> tuple[sparse.csc_matrix, sparse.csc_matrix]:
    n_e = elems.shape[0]
    p0 = nodes[elems[:, 0]]
    p1 = nodes[elems[:, 1]]
    p2 = nodes[elems[:, 2]]
    d1 = p1 - p0
    d2 = p2 - p0
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    area = 0.5 * np.abs(det)

    # Gradients of barycentric coords: b_i = y_j - y_k, c_i = x_k - x_j
    b0 = p1[:, 1] - p2[:, 1]
    b1 = p2[:, 1] - p0[:, 1]
    b2 = p0[:, 1] - p1[:, 1]
    c0 = p2[:, 0] - p1[:, 0]
    c1 = p0[:, 0] - p2[:, 0]
    c2 = p1[:, 0] - p0[:, 0]
    B = np.stack([b0, b1, b2], axis=1)
    C = np.stack([c0, c1, c2], axis=1)
    inv_4a = 1.0 / (4.0 * area)

    ke = (B[:, :, None] * B[:, None, :] + C[:, :, None] * C[:, None, :]) * inv_4a[:, None, None]
    me_ref = (np.ones((3, 3)) + np.eye(3)) / 12.0
    me = me_ref[None, :, :] * area[:, None, None]

    ii = np.broadcast_to(elems[:, :, None], (n_e, 3, 3)).ravel()
    jj = np.broadcast_to(elems[:, None, :], (n_e, 3, 3)).ravel()
    n = nodes.shape[0]
    K = sparse.coo_matrix((ke.ravel(), (ii, jj)), shape=(n, n)).tocsc()
    M = sparse.coo_matrix((me.ravel(), (ii, jj)), shape=(n, n)).tocsc()
    return K, M


def _assemble_p2_fem(
    nodes: np.ndarray, elems: np.ndarray
) -> tuple[sparse.csc_matrix, sparse.csc_matrix]:
    """Assemble exact P2 (6-node quadratic triangle) stiffness & mass matrices using Dunavant degree-4 quadrature."""
    # Exact 6-point degree-4 symmetric quadrature rule on reference triangle.
    a1, b1 = 0.091576213509771, 0.816847572980459
    a2, b2 = 0.445948490915965, 0.108103018168070
    w1, w2 = 0.109951743655322, 0.223381589678011
    q_pts = np.array(
        [
            [b1, a1, a1],
            [a1, b1, a1],
            [a1, a1, b1],
            [b2, a2, a2],
            [a2, b2, a2],
            [a2, a2, b2],
        ],
        dtype=np.float64,
    )
    q_w = np.array([w1, w1, w1, w2, w2, w2], dtype=np.float64) * 0.5  # ref area = 0.5

    # P2 basis functions and derivatives w.r.t. barycentric (L0, L1, L2) at each quad point.
    # Node ordering matches build_polygon_tile_mesh: (v0, v1, v2, m01, m12, m20).
    L0, L1, L2 = q_pts[:, 0], q_pts[:, 1], q_pts[:, 2]
    phi = np.stack(
        [
            L0 * (2 * L0 - 1),
            L1 * (2 * L1 - 1),
            L2 * (2 * L2 - 1),
            4 * L0 * L1,
            4 * L1 * L2,
            4 * L2 * L0,
        ],
        axis=1,
    )  # (6, 6): (q, local_node)
    # dphi/dL_r: shape (6, 6, 3) -> (q, local_node, r)
    dphi_dL = np.zeros((6, 6, 3), dtype=np.float64)
    dphi_dL[:, 0, 0] = 4 * L0 - 1
    dphi_dL[:, 1, 1] = 4 * L1 - 1
    dphi_dL[:, 2, 2] = 4 * L2 - 1
    dphi_dL[:, 3, 0] = 4 * L1
    dphi_dL[:, 3, 1] = 4 * L0
    dphi_dL[:, 4, 1] = 4 * L2
    dphi_dL[:, 4, 2] = 4 * L1
    dphi_dL[:, 5, 2] = 4 * L0
    dphi_dL[:, 5, 0] = 4 * L2

    n_e = elems.shape[0]
    p0 = nodes[elems[:, 0]]
    p1 = nodes[elems[:, 1]]
    p2 = nodes[elems[:, 2]]
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (
        p2[:, 0] - p0[:, 0]
    )
    abs_det = np.abs(det)
    # Gradients of barycentric coordinates per element: shape (n_e, 3, 2)
    inv_det = 1.0 / det
    grad_L = np.zeros((n_e, 3, 2), dtype=np.float64)
    grad_L[:, 0, 0] = (p1[:, 1] - p2[:, 1]) * inv_det
    grad_L[:, 0, 1] = (p2[:, 0] - p1[:, 0]) * inv_det
    grad_L[:, 1, 0] = (p2[:, 1] - p0[:, 1]) * inv_det
    grad_L[:, 1, 1] = (p0[:, 0] - p2[:, 0]) * inv_det
    grad_L[:, 2, 0] = (p0[:, 1] - p1[:, 1]) * inv_det
    grad_L[:, 2, 1] = (p1[:, 0] - p0[:, 0]) * inv_det

    # Reference mass matrix (exact for P2): (6, 6)
    me_ref = np.einsum("q,qi,qj->ij", q_w, phi, phi)
    me = me_ref[None, :, :] * (2.0 * 0.5 * abs_det)[:, None, None]

    # Reference stiffness: grad_phi[e, q, i, d] = sum_r dphi_dL[q, i, r] * grad_L[e, r, d]
    # ke[e, i, j] = abs_det[e] * sum_q q_w[q] * dot(grad_phi[e, q, i], grad_phi[e, q, j])
    # Factor out element geometry via G[e, r, s] = dot(grad_L[e, r], grad_L[e, s]) * abs_det[e]!
    G = np.einsum("erd,esd->ers", grad_L, grad_L) * abs_det[:, None, None]  # (n_e, 3, 3)
    C_ref = np.einsum("q,qir,qjs->rsij", q_w, dphi_dL, dphi_dL)  # (3, 3, 6, 6)
    ke = np.einsum("ers,rsij->eij", G, C_ref)

    ii = np.broadcast_to(elems[:, :, None], (n_e, 6, 6)).ravel()
    jj = np.broadcast_to(elems[:, None, :], (n_e, 6, 6)).ravel()
    n = nodes.shape[0]
    K = sparse.coo_matrix((ke.ravel(), (ii, jj)), shape=(n, n)).tocsc()
    M = sparse.coo_matrix((me.ravel(), (ii, jj)), shape=(n, n)).tocsc()
    return K, M


def _assemble_robin_boundary(
    nodes: np.ndarray, bnd_edges: np.ndarray, beta: float, degree: Literal[1, 2]
) -> sparse.csc_matrix:
    """Assemble boundary mass term beta * int_{dOmega} u v ds for Robin BC (du/dn + beta*u = 0)."""
    n = nodes.shape[0]
    p0 = nodes[bnd_edges[:, 0]]
    p1 = nodes[bnd_edges[:, 1]]
    seg_len = np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]) * beta
    n_b = bnd_edges.shape[0]

    if degree == 1:
        be_ref = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float64) / 6.0
        be = be_ref[None, :, :] * seg_len[:, None, None]
        ii = np.broadcast_to(bnd_edges[:, :, None], (n_b, 2, 2)).ravel()
        jj = np.broadcast_to(bnd_edges[:, None, :], (n_b, 2, 2)).ravel()
    else:
        # Ordering: (v0, v1, mid) -> Simpson-exact P2 edge mass matrix:
        be_ref = (
            np.array(
                [
                    [4.0, -1.0, 2.0],
                    [-1.0, 4.0, 2.0],
                    [2.0, 2.0, 16.0],
                ],
                dtype=np.float64,
            )
            / 30.0
        )
        be = be_ref[None, :, :] * seg_len[:, None, None]
        ii = np.broadcast_to(bnd_edges[:, :, None], (n_b, 3, 3)).ravel()
        jj = np.broadcast_to(bnd_edges[:, None, :], (n_b, 3, 3)).ravel()
    return sparse.coo_matrix((be.ravel(), (ii, jj)), shape=(n, n)).tocsc()


def solve_polygon_tile_fem(
    verts: np.ndarray,
    k: int = 25,
    subdiv: int = 8,
    degree: Literal[1, 2] = 2,
    bc: Literal["dirichlet", "neumann", "robin"] = "dirichlet",
    robin_beta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve -Delta u = lambda u on an exact lattice polygon with P1 or P2 conforming FEM.

    Returns (eigenvalues (k,), eigenvectors (N, k) M-normalized, nodes (N, 2)).
    """
    nodes, elems, bnd_edges = build_polygon_tile_mesh(verts, subdiv=subdiv, degree=degree)
    K, M = _assemble_p1_fem(nodes, elems) if degree == 1 else _assemble_p2_fem(nodes, elems)

    if bc == "dirichlet":
        bnd_nodes = np.unique(bnd_edges.ravel())
        all_nodes = np.arange(nodes.shape[0])
        free = np.setdiff1d(all_nodes, bnd_nodes, assume_unique=True)
        Kf = K[free][:, free].tocsc()
        Mf = M[free][:, free].tocsc()
        evals, evecs_f = spla.eigsh(Kf, k=k, M=Mf, sigma=0.0, which="LM", tol=1e-10)
        order = np.argsort(evals)
        evals = evals[order]
        evecs_full = np.zeros((nodes.shape[0], k), dtype=np.float64)
        evecs_full[free, :] = evecs_f[:, order]
    else:
        if bc == "robin":
            K = (K + _assemble_robin_boundary(nodes, bnd_edges, robin_beta, degree)).tocsc()
        # Small negative shift safely handles the zero Neumann constant mode.
        shift = -1e-3 if bc == "neumann" else 0.0
        evals, evecs_full = spla.eigsh(K, k=k, M=M, sigma=shift, which="LM", tol=1e-10)
        order = np.argsort(evals)
        evals = np.maximum(evals[order], 0.0)
        evecs_full = evecs_full[:, order]

    return evals, evecs_full, nodes


def compute_ldos_response(
    evals: np.ndarray,
    evecs: np.ndarray,
    nodes: np.ndarray,
    probe_xy: tuple[float, float],
    omega_grid: np.ndarray,
    eta: float = 0.08,
) -> np.ndarray:
    """Compute local density of states (imaginary part of Green's function tap echo) at probe_xy.

    LDOS(x0, omega) = sum_k |u_k(x0)|^2 * (eta / ((omega - sqrt(lambda_k))^2 + eta^2)) / pi
    """
    dists2 = (nodes[:, 0] - probe_xy[0]) ** 2 + (nodes[:, 1] - probe_xy[1]) ** 2
    idx = int(np.argmin(dists2))
    amp2 = evecs[idx, :] ** 2  # (k,)
    freqs = np.sqrt(np.maximum(evals, 0.0))
    diff = omega_grid[:, None] - freqs[None, :]
    lorentz = (eta / (diff * diff + eta * eta)) / np.pi
    return lorentz @ amp2


# ---------------------------------------------------------------------------
# 4. Weyl's Law Analytical Baseline
# ---------------------------------------------------------------------------


@dataclass
class WeylEstimate:
    """Analytical geometric invariants estimated from Weyl's asymptotic law."""

    area: float
    perimeter: float
    isoperimetric: float
    constant_term: float  # (1/6)(1 - genus) + corner contribution
    r2: float


def fit_weyl_law(eigenvalues: np.ndarray, skip_first: int = 2) -> WeylEstimate:
    """Fit Weyl's asymptotic counting law N(lambda) ~ (A / 4pi) lambda - (L / 4pi) sqrt(lambda) + c.

    Uses mid-staircase values N(lambda_k) = k - 0.5 for k = skip_first+1 .. K.
    """
    lam = np.asarray(eigenvalues, dtype=np.float64)
    k = lam.shape[0]
    start = min(skip_first, max(0, k - 4))
    y = np.arange(start + 1, k + 1, dtype=np.float64) - 0.5
    lam_s = lam[start:]
    X = np.stack([lam_s / (4.0 * np.pi), -np.sqrt(lam_s) / (4.0 * np.pi), np.ones_like(lam_s)], axis=1)
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    area = max(float(coef[0]), 1e-4)
    perim = max(float(coef[1]), 1e-4)
    c_term = float(coef[2])
    y_hat = X @ coef
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    iso = float(np.clip(4.0 * np.pi * area / (perim * perim), 0.0, 1.0))
    return WeylEstimate(
        area=area,
        perimeter=perim,
        isoperimetric=iso,
        constant_term=c_term,
        r2=r2,
    )


def weyl_normalized_residuals(eigenvalues: np.ndarray, area: float = 1.0) -> np.ndarray:
    """Compute Weyl-detrended spectral features z_k = lambda_k / (4*pi*k/A) - 1.

    Removing the linear Weyl growth lets neural encoders focus purely on shape-carrying
    spectral fluctuations (perimeter, corners, bottlenecks, and holes).
    """
    lam = np.asarray(eigenvalues, dtype=np.float64)
    idx = np.arange(1, lam.shape[0] + 1, dtype=np.float64)
    weyl_lin = (4.0 * np.pi * idx) / area
    return lam / weyl_lin - 1.0


def build_spectral_features(eigenvalues: np.ndarray, k_max: int = 32) -> np.ndarray:
    """Construct rich scale-normalized, Weyl-detrended per-mode spectral features of shape (k_max, 5).

    Columns per mode k:
        0: log(lambda_k / lambda_1)             (scale-invariant log spectrum)
        1: log(lambda_k) / 5.0                  (log absolute eigenvalue for unit-area drums)
        2: Weyl linear residual lambda_k / (4pi*k) - 1
        3: log spectral gap log(max(lambda_k - lambda_{k-1}, 1e-4) / lambda_1)
        4: normalized mode index k / k_max
    """
    lam = np.asarray(eigenvalues, dtype=np.float64)
    k = min(len(lam), k_max)
    feats = np.zeros((k_max, 5), dtype=np.float32)
    l1 = max(lam[0], 1e-8)
    l_k = lam[:k]
    feats[:k, 0] = np.log(np.maximum(l_k, 1e-8) / l1)
    feats[:k, 1] = np.log(np.maximum(l_k, 1e-8)) / 5.0
    feats[:k, 2] = weyl_normalized_residuals(l_k, area=1.0)
    gaps = np.empty(k, dtype=np.float64)
    gaps[0] = l1
    if k > 1:
        gaps[1:] = np.maximum(np.diff(l_k), 1e-4 * l1)
    feats[:k, 3] = np.log(gaps / l1) / 5.0
    feats[:k, 4] = np.arange(1, k + 1, dtype=np.float32) / float(k_max)
    return feats


def default_grid_for_eval(n: int = 64) -> GridSpec:
    return GridSpec(n=n)
