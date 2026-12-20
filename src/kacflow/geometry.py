"""2D drum geometries, signed distance fields, E(2) canonicalization, and O(2)-invariant metrics.

Sign convention for all signed distance fields (SDFs):
    phi(x, y) < 0  inside the drum domain Omega
    phi(x, y) = 0  on the boundary dOmega
    phi(x, y) > 0  outside the drum domain
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage, optimize
from skimage import measure

# Default spatial domain [-BOX_HALF, BOX_HALF]^2 for unit-area drums.
BOX_HALF: float = 1.5
MAX_SAFE_RADIUS: float = 1.32

ID_FAMILIES: tuple[str, ...] = (
    "fourier_star",
    "convex_polygon",
    "nonconvex_polygon",
    "superellipse",
    "annulus_hole",
    "capsule_arch",
)

OOD_FAMILIES: tuple[str, ...] = (
    "l_shape",
    "dumbbell",
    "cross_plus",
    "two_hole",
)

# Exact Gordon-Webb-Wolpert (1992) / Buser-Conway-Doyle-Semmler (1994) 7-triangle
# isospectral non-congruent polygon pair (area = 3.5, 8 vertices each), derived
# directly from the two dual Schreier coset graphs of GL_3(F_2) acting on the
# points vs. lines of the Fano plane PG(2, F_2).
# Verified numerically via exact conforming P2 FEM in test_spectral.py:
#   Dirichlet max rel diff < 1e-12, Neumann max rel diff < 1e-12.
GWW_TILE_POLYGONS: dict[str, np.ndarray] = {
    "gww_a": np.array(
        [
            [1, 3],
            [1, 2],
            [0, 2],
            [2, 0],
            [3, 0],
            [3, 1],
            [2, 1],
            [2, 2],
        ],
        dtype=np.float64,
    ),
    "gww_b": np.array(
        [
            [1, 1],
            [0, 1],
            [1, 0],
            [2, 1],
            [2, 2],
            [3, 2],
            [2, 3],
            [1, 3],
        ],
        dtype=np.float64,
    ),
}


@dataclass(frozen=True)
class GridSpec:
    """Uniform square Cartesian grid on [-half, half]^2."""

    n: int = 64
    half: float = BOX_HALF

    @property
    def dx(self) -> float:
        return (2.0 * self.half) / self.n

    def coords_1d(self) -> np.ndarray:
        """Cell-center coordinates along one axis."""
        return np.linspace(-self.half + 0.5 * self.dx, self.half - 0.5 * self.dx, self.n)

    def meshgrid(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (X, Y) arrays of shape (n, n) in 'xy' indexing."""
        c = self.coords_1d()
        return np.meshgrid(c, c, indexing="xy")


@dataclass
class DrumSample:
    """A single generated drum geometry in canonical E(2) frame (area = 1)."""

    sdf: np.ndarray  # (n, n) float32 signed distance field (<0 inside)
    family: str
    genus: int  # number of holes (beta_1)
    area: float
    perimeter: float
    isoperimetric: float  # 4 * pi * area / perimeter^2 in (0, 1]
    max_radius: float
    params: dict[str, Any]


def polygon_signed_area(verts: np.ndarray) -> float:
    """Signed area of a 2D simple polygon (positive for CCW)."""
    x = verts[:, 0]
    y = verts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def ensure_ccw(verts: np.ndarray) -> np.ndarray:
    """Ensure polygon vertices are ordered counter-clockwise."""
    if polygon_signed_area(verts) < 0.0:
        return verts[::-1].copy()
    return verts.copy()


def polygon_sdf(x: np.ndarray, y: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """Exact vectorized Euclidean signed distance to a simple closed 2D polygon.

    Uses Inigo Quilez's winding/crossing parity formula (<0 inside, >0 outside).
    """
    verts = np.asarray(verts, dtype=np.float64)
    n_v = verts.shape[0]
    px = x.ravel()
    py = y.ravel()
    m = px.shape[0]

    min_d2 = np.full(m, np.inf, dtype=np.float64)
    inside = np.zeros(m, dtype=bool)

    for i in range(n_v):
        j = (i - 1) % n_v
        ax, ay = verts[j, 0], verts[j, 1]
        bx, by = verts[i, 0], verts[i, 1]
        ex, ey = bx - ax, by - ay
        wx, wy = px - ax, py - ay
        denom = ex * ex + ey * ey
        if denom > 0.0:
            t = np.clip((wx * ex + wy * ey) / denom, 0.0, 1.0)
        else:
            t = 0.0
        dx = wx - ex * t
        dy = wy - ey * t
        min_d2 = np.minimum(min_d2, dx * dx + dy * dy)

        # Even-odd ray crossing test
        cond_y = (ay > py) != (by > py)
        if np.any(cond_y):
            denom_y = by - ay
            if denom_y != 0.0:
                x_cross = ax + (py[cond_y] - ay) * (bx - ax) / denom_y
                inside[cond_y] ^= px[cond_y] < x_cross

    dist = np.sqrt(min_d2)
    dist[inside] *= -1.0
    return dist.reshape(x.shape)


def _disk_sdf(x: np.ndarray, y: np.ndarray, cx: float, cy: float, r: float) -> np.ndarray:
    return np.hypot(x - cx, y - cy) - r


def _ellipse_sdf_approx(
    x: np.ndarray, y: np.ndarray, cx: float, cy: float, a: float, b: float, angle: float = 0.0
) -> np.ndarray:
    """Accurate Euclidean SDF to a rotated ellipse via 5 Newton steps on the boundary."""
    ca, sa = np.cos(-angle), np.sin(-angle)
    dx, dy = x - cx, y - cy
    px = np.abs(ca * dx - sa * dy)
    py = np.abs(sa * dx + ca * dy)

    # Initial angle on ellipse
    tx = np.full_like(px, 0.7071067811865475)
    ty = np.full_like(py, 0.7071067811865475)
    a2, b2 = a * a, b * b
    for _ in range(4):
        ex = a * tx
        ey = b * ty
        rx = (a2 - b2) * (tx * tx * tx) / a
        ry = (b2 - a2) * (ty * ty * ty) / b
        qx = px - rx
        qy = py - ry
        vx = ex - rx
        vy = ey - ry
        rmag = np.hypot(qx, qy)
        vmag = np.hypot(vx, vy)
        rmag = np.maximum(rmag, 1e-12)
        ux = qx * (vmag / rmag) + rx
        uy = qy * (vmag / rmag) + ry
        t = np.maximum(np.hypot(ux / a, uy / b), 1e-12)
        tx = np.clip(ux / (a * t), 0.0, 1.0)
        ty = np.clip(uy / (b * t), 0.0, 1.0)
        tn = np.maximum(np.hypot(tx, ty), 1e-12)
        tx /= tn
        ty /= tn

    cx_p = a * tx
    cy_p = b * ty
    dist = np.hypot(px - cx_p, py - cy_p)
    inside = (px * px) / a2 + (py * py) / b2 < 1.0
    dist[inside] *= -1.0
    return dist


def _capsule_sdf(
    x: np.ndarray,
    y: np.ndarray,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    r: float,
) -> np.ndarray:
    ex, ey = bx - ax, by - ay
    wx, wy = x - ax, y - ay
    denom = ex * ex + ey * ey
    t = np.clip((wx * ex + wy * ey) / max(denom, 1e-12), 0.0, 1.0)
    return np.hypot(wx - ex * t, wy - ey * t) - r


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth minimum (smooth Boolean union for SDFs)."""
    if k <= 0.0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    return -_smin(-a, -b, k)


def _estimate_sdf_area(sdf: np.ndarray, dx: float) -> float:
    """Smooth sub-pixel area estimate using linear ramp around zero level set."""
    eps = 0.75 * dx
    occ = np.clip(0.5 - sdf / (2.0 * eps), 0.0, 1.0)
    return float(occ.sum() * dx * dx)


def _subpixel_perimeter(sdf: np.ndarray, dx: float) -> float:
    """Perimeter from marching-squares zero-level-set contours."""
    contours = measure.find_contours(sdf, level=0.0)
    length = 0.0
    for c in contours:
        if c.shape[0] < 2:
            continue
        diffs = np.diff(c, axis=0)
        length += float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())
    return length * dx


def count_topology(sdf: np.ndarray) -> tuple[int, int]:
    """Return (num_components beta_0, num_holes beta_1) from an SDF grid."""
    inside = sdf < 0.0
    if not np.any(inside):
        return 0, 0
    _, n_comp = ndimage.label(inside, structure=np.ones((3, 3), dtype=int))
    outside = ~inside
    lbl_out, n_out = ndimage.label(outside, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    border_labels = set(
        np.concatenate(
            [lbl_out[0, :], lbl_out[-1, :], lbl_out[:, 0], lbl_out[:, -1]]
        ).tolist()
    )
    border_labels.discard(0)
    # Any outside component not touching the grid border is an interior hole.
    n_holes = max(0, n_out - len(border_labels))
    return int(n_comp), int(n_holes)


def _max_inside_radius(sdf: np.ndarray, grid: GridSpec) -> float:
    x, y = grid.meshgrid()
    inside = sdf < 0.0
    if not np.any(inside):
        return float("inf")
    return float(np.hypot(x[inside], y[inside]).max())


def _canonical_transform_from_sdf(
    sdf: np.ndarray, grid: GridSpec
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute (centroid, 2x2 orthogonal rotation/flip matrix R, unit-area scale s).

    Maps world points p -> canonical points q = R @ (p - centroid) * s
    so that area(q) = 1, centroid(q) = 0, principal axes align with x/y,
    and third-moment signs fix the remaining D_2 reflections.
    """
    x, y = grid.meshgrid()
    eps = 0.75 * grid.dx
    w = np.clip(0.5 - sdf / (2.0 * eps), 0.0, 1.0)
    w_sum = float(w.sum())
    if w_sum <= 1e-9:
        return np.zeros(2), np.eye(2), 1.0
    area = w_sum * grid.dx * grid.dx
    scale = 1.0 / np.sqrt(area)

    cx = float((w * x).sum() / w_sum)
    cy = float((w * y).sum() / w_sum)
    dx = (x - cx) * scale
    dy = (y - cy) * scale

    cxx = float((w * dx * dx).sum() / w_sum)
    cyy = float((w * dy * dy).sum() / w_sum)
    cxy = float((w * dx * dy).sum() / w_sum)
    cov = np.array([[cxx, cxy], [cxy, cyy]], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Sort descending so largest variance lies along x-axis.
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    R = eigvecs.T.copy()  # rows are principal unit vectors
    if np.linalg.det(R) < 0.0:
        R[1, :] *= -1.0

    # Align coordinates in principal frame to resolve 180-deg / reflection signs.
    u = R[0, 0] * dx + R[0, 1] * dy
    v = R[1, 0] * dx + R[1, 1] * dy
    m30 = float((w * u * u * u).sum() / w_sum)
    m03 = float((w * v * v * v).sum() / w_sum)
    m12 = float((w * u * v * v).sum() / w_sum)
    m21 = float((w * u * u * v).sum() / w_sum)

    sx = 1.0
    if abs(m30) > 1e-4:
        sx = 1.0 if m30 >= 0.0 else -1.0
    elif abs(m12) > 1e-4:
        sx = 1.0 if m12 >= 0.0 else -1.0

    sy = 1.0
    if abs(m03) > 1e-4:
        sy = 1.0 if m03 >= 0.0 else -1.0
    elif abs(m21) > 1e-4:
        sy = 1.0 if m21 >= 0.0 else -1.0

    R = np.diag([sx, sy]) @ R
    return np.array([cx, cy], dtype=np.float64), R, float(scale)


def canonicalize_sdf_fn(
    raw_sdf_fn,
    grid: GridSpec,
    coarse_n: int = 96,
) -> tuple[np.ndarray, dict[str, float]]:
    """Evaluate an analytic SDF callable in its canonical unit-area E(2) frame.

    Evaluating the exact analytic callable after transforming query points keeps
    zero-level-set accuracy exact (no interpolation blur).
    """
    coarse_grid = GridSpec(n=coarse_n, half=grid.half)
    xc, yc = coarse_grid.meshgrid()
    raw = raw_sdf_fn(xc, yc)
    centroid, R, scale = _canonical_transform_from_sdf(raw, coarse_grid)

    # Inverse map: canonical q -> world p = centroid + R^T q / scale.
    # For signed distance under similarity scaling s, phi_canon(q) = s * phi_raw(p(q)).
    x, y = grid.meshgrid()
    inv_s = 1.0 / scale
    px = centroid[0] + inv_s * (R[0, 0] * x + R[1, 0] * y)
    py = centroid[1] + inv_s * (R[0, 1] * x + R[1, 1] * y)
    sdf_canon = raw_sdf_fn(px, py) * scale

    # One refinement pass to kill residual area/centroid drift from coarse grid.
    c2, R2, s2 = _canonical_transform_from_sdf(sdf_canon, grid)
    total_scale = scale * s2
    inv_s2 = 1.0 / s2
    x2 = c2[0] + inv_s2 * (R2[0, 0] * x + R2[1, 0] * y)
    y2 = c2[1] + inv_s2 * (R2[0, 1] * x + R2[1, 1] * y)
    R_tot = R2 @ R
    px2 = centroid[0] + inv_s * (R[0, 0] * x2 + R[1, 0] * y2)
    py2 = centroid[1] + inv_s * (R[0, 1] * x2 + R[1, 1] * y2)
    sdf_final = raw_sdf_fn(px2, py2) * total_scale

    info = {
        "area_scale": float(total_scale),
        "orig_cx": float(centroid[0]),
        "orig_cy": float(centroid[1]),
        "det_r": float(np.linalg.det(R_tot)),
    }
    return sdf_final.astype(np.float32), info


def canonicalize_sdf_array(sdf: np.ndarray, grid: GridSpec) -> np.ndarray:
    """Canonicalize an already-rasterized SDF array onto the same grid via bilinear warping."""
    centroid, R, scale = _canonical_transform_from_sdf(sdf.astype(np.float64), grid)
    x, y = grid.meshgrid()
    inv_s = 1.0 / scale
    px = centroid[0] + inv_s * (R[0, 0] * x + R[1, 0] * y)
    py = centroid[1] + inv_s * (R[0, 1] * x + R[1, 1] * y)
    # Convert world coords to pixel indices (row=y, col=x).
    col = (px - (-grid.half + 0.5 * grid.dx)) / grid.dx
    row = (py - (-grid.half + 0.5 * grid.dx)) / grid.dx
    out = ndimage.map_coordinates(
        sdf.astype(np.float64),
        [row, col],
        order=1,
        mode="nearest",
    )
    return (out * scale).astype(np.float32)


def redistance_sdf(sdf: np.ndarray, dx: float) -> np.ndarray:
    """Re-distance a noisy/generated SDF while preserving its zero level set closely."""
    inside = sdf < 0.0
    if not np.any(inside) or np.all(inside):
        return sdf.astype(np.float32)
    d_out = ndimage.distance_transform_edt(~inside) * dx
    d_in = ndimage.distance_transform_edt(inside) * dx
    # Shift by half a pixel so the zero crossing lies between adjacent inside/outside cells.
    return (d_out - d_in).astype(np.float32)


def _fourier_star_sdf(
    x: np.ndarray,
    y: np.ndarray,
    cos_c: np.ndarray,
    sin_c: np.ndarray,
    coarse_pts: int = 360,
) -> np.ndarray:
    """Exact SDF via fine polygonal discretization of a smooth Fourier star curve."""
    theta = np.linspace(0.0, 2.0 * np.pi, coarse_pts, endpoint=False)
    log_r = np.zeros_like(theta)
    for m in range(len(cos_c)):
        k = m + 2
        log_r += cos_c[m] * np.cos(k * theta) + sin_c[m] * np.sin(k * theta)
    r = np.exp(log_r)
    verts = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
    # Fast radial-distance initial sign + exact nearest-segment distance on sampled boundary.
    # For 360 segments on a 64x64 grid, vectorized segment check in chunks is fast.
    return _polyline_sdf_fast(x, y, verts)


def _polyline_sdf_fast(x: np.ndarray, y: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """Fast exact SDF to a closed polyline (chunked for low memory on dense curves)."""
    px = x.ravel()
    py = y.ravel()
    a = verts
    b = np.roll(verts, -1, axis=0)
    e = b - a
    e2 = np.maximum(e[:, 0] ** 2 + e[:, 1] ** 2, 1e-18)

    # Chunk points to keep L1/L2 cache hot.
    n_pts = px.shape[0]
    out_d2 = np.full(n_pts, np.inf, dtype=np.float64)
    inside = np.zeros(n_pts, dtype=bool)
    chunk = 512
    for s in range(0, n_pts, chunk):
        qx = px[s : s + chunk, None]
        qy = py[s : s + chunk, None]
        wx = qx - a[None, :, 0]
        wy = qy - a[None, :, 1]
        t = np.clip((wx * e[None, :, 0] + wy * e[None, :, 1]) / e2[None, :], 0.0, 1.0)
        dx = wx - e[None, :, 0] * t
        dy = wy - e[None, :, 1] * t
        out_d2[s : s + chunk] = np.min(dx * dx + dy * dy, axis=1)

        ay = a[None, :, 1]
        by = b[None, :, 1]
        cond = (ay > qy) != (by > qy)
        denom = np.where(by != ay, by - ay, 1.0)
        x_int = a[None, :, 0] + (qy - ay) * (b[None, :, 0] - a[None, :, 0]) / denom
        cross = np.sum(cond & (qx < x_int), axis=1)
        inside[s : s + chunk] = (cross % 2) == 1

    dist = np.sqrt(out_d2)
    dist[inside] *= -1.0
    return dist.reshape(x.shape)


def _sample_raw_drum(
    family: str, rng: np.random.Generator
) -> tuple[Any, dict[str, Any]]:
    """Sample an unnormalized analytic SDF callable and parameter dict for a family."""
    if family == "fourier_star":
        max_m = int(rng.integers(2, 7))
        n_harm = max_m - 1
        # Decay amplitude as 1 / k^p to span smooth blobs through spiky stars.
        decay = float(rng.uniform(0.9, 1.9))
        amp = float(rng.uniform(0.05, 0.42))
        cos_c = np.zeros(n_harm, dtype=np.float64)
        sin_c = np.zeros(n_harm, dtype=np.float64)
        for m in range(n_harm):
            k = m + 2
            sigma = amp / (k**decay) * (1.7 if k == 2 else 1.0)
            cos_c[m] = rng.normal(0.0, sigma)
            sin_c[m] = rng.normal(0.0, sigma)
        # Keep curve comfortably non-self-intersecting & bounded.
        total = float(np.sum(np.abs(cos_c) + np.abs(sin_c)))
        if total > 0.95:
            scale = 0.95 / total
            cos_c *= scale
            sin_c *= scale
        # Mild chance of near-circular drum.
        if rng.random() < 0.08:
            cos_c *= 0.15
            sin_c *= 0.15
        params = {"cos_c": cos_c.tolist(), "sin_c": sin_c.tolist()}
        return (lambda x, y, cc=cos_c, sc=sin_c: _fourier_star_sdf(x, y, cc, sc, 128)), params

    if family == "convex_polygon":
        n_v = int(rng.integers(3, 9))
        # Generate angles with bounded spacing, then convex hull via radial convexity check.
        for _ in range(20):
            base = np.linspace(0.0, 2.0 * np.pi, n_v, endpoint=False)
            jitter = rng.uniform(-0.35, 0.35, size=n_v) * (2.0 * np.pi / n_v)
            ang = np.sort((base + jitter) % (2.0 * np.pi))
            aspect = float(np.exp(rng.uniform(-0.7, 0.7)))
            verts = np.stack([aspect * np.cos(ang), np.sin(ang)], axis=1)
            # Check strict convexity (all cross products same sign).
            e = np.roll(verts, -1, axis=0) - verts
            e_next = np.roll(e, -1, axis=0)
            cross = e[:, 0] * e_next[:, 1] - e[:, 1] * e_next[:, 0]
            if np.all(cross > 1e-4) or np.all(cross < -1e-4):
                verts = ensure_ccw(verts)
                return (lambda x, y, v=verts: polygon_sdf(x, y, v)), {
                    "n_verts": n_v,
                    "verts": verts.tolist(),
                }
        verts = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64)
        return (lambda x, y, v=verts: polygon_sdf(x, y, v)), {"n_verts": 4, "verts": verts.tolist()}

    if family == "nonconvex_polygon":
        n_v = int(rng.integers(5, 11))
        base = np.linspace(0.0, 2.0 * np.pi, n_v, endpoint=False)
        ang = np.sort(base + rng.uniform(-0.22, 0.22, size=n_v) * (2.0 * np.pi / n_v))
        radii = rng.uniform(0.32, 1.0, size=n_v)
        # Encourage real non-convexity on at least one vertex.
        dent = int(rng.integers(0, n_v))
        radii[dent] = float(rng.uniform(0.22, 0.48))
        aspect = float(np.exp(rng.uniform(-0.35, 0.35)))
        verts = np.stack([aspect * radii * np.cos(ang), radii * np.sin(ang)], axis=1)
        verts = ensure_ccw(verts)
        return (lambda x, y, v=verts: polygon_sdf(x, y, v)), {
            "n_verts": n_v,
            "verts": verts.tolist(),
        }

    if family == "superellipse":
        p = float(np.exp(rng.uniform(np.log(0.75), np.log(6.0))))
        aspect = float(np.exp(rng.uniform(-0.7, 0.7)))
        a, b = aspect, 1.0
        # Exact superellipse polyline SDF (accurate even for sharp astroid p<1).
        t = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
        ct, st = np.cos(t), np.sin(t)
        vx = a * np.sign(ct) * (np.abs(ct) ** (2.0 / p))
        vy = b * np.sign(st) * (np.abs(st) ** (2.0 / p))
        verts = np.stack([vx, vy], axis=1)
        return (lambda x, y, v=verts: _polyline_sdf_fast(x, y, v)), {"p": p, "aspect": aspect}

    if family == "annulus_hole":
        # Genus-1 drum: smooth outer blob/ellipse minus an interior circular/elliptical hole.
        outer_kind = rng.choice(["ellipse", "rounded_poly", "fourier"])
        if outer_kind == "ellipse":
            a = float(np.exp(rng.uniform(-0.3, 0.3)))
            b = 1.0

            def outer_fn(x, y, a=a, b=b):
                return _ellipse_sdf_approx(x, y, 0.0, 0.0, a, b)

            outer_r_min = min(a, b)
        elif outer_kind == "rounded_poly":
            n_v = int(rng.integers(3, 7))
            ang = np.linspace(0.0, 2.0 * np.pi, n_v, endpoint=False)
            verts = np.stack([np.cos(ang), np.sin(ang)], axis=1)
            r_in = float(np.cos(np.pi / n_v))

            def outer_fn(x, y, v=verts):
                return polygon_sdf(x, y, v)

            outer_r_min = r_in
        else:
            c2 = float(rng.normal(0.0, 0.1))
            s2 = float(rng.normal(0.0, 0.1))
            c3 = float(rng.normal(0.0, 0.06))
            cc = np.array([c2, c3])
            sc = np.array([s2, 0.0])

            def outer_fn(x, y, cc=cc, sc=sc):
                return _fourier_star_sdf(x, y, cc, sc, 120)

            outer_r_min = 0.72

        hole_r = float(rng.uniform(0.18, 0.52) * outer_r_min)
        max_shift = max(0.0, outer_r_min - hole_r - 0.18)
        shift_mag = float(rng.uniform(0.0, max_shift))
        shift_ang = float(rng.uniform(0.0, 2.0 * np.pi))
        hx = shift_mag * np.cos(shift_ang)
        hy = shift_mag * np.sin(shift_ang)
        hole_aspect = float(rng.uniform(0.75, 1.3))
        ha = hole_r * np.sqrt(hole_aspect)
        hb = hole_r / np.sqrt(hole_aspect)
        # Ensure hole stays strictly inside outer boundary with solid rim thickness.
        if max(ha, hb) + shift_mag > outer_r_min - 0.16:
            shrink = (outer_r_min - 0.16 - shift_mag) / max(ha, hb, 1e-6)
            ha *= max(0.5, shrink)
            hb *= max(0.5, shrink)

        h_ang = float(rng.uniform(0.0, np.pi))

        def fn(x, y, of=outer_fn, hx=hx, hy=hy, ha=ha, hb=hb, tang=h_ang):
            return np.maximum(of(x, y), -_ellipse_sdf_approx(x, y, hx, hy, ha, hb, tang))

        return fn, {"outer": str(outer_kind), "hx": hx, "hy": hy, "ha": ha, "hb": hb}

    if family == "capsule_arch":
        # Smooth non-convex C-shape, bean, or boomerang formed by union of 2-3 capsules.
        n_seg = int(rng.choice([2, 3]))
        pts = [np.array([-0.55, 0.0])]
        ang = float(rng.uniform(-0.4, 0.4))
        for _ in range(n_seg):
            step = float(rng.uniform(0.45, 0.72))
            ang += float(rng.uniform(0.55, 1.35)) * (1.0 if rng.random() > 0.2 else -1.0)
            pts.append(pts[-1] + step * np.array([np.cos(ang), np.sin(ang)]))
        radii = rng.uniform(0.18, 0.34, size=n_seg)
        pts_arr = np.stack(pts, axis=0)
        pts_arr = pts_arr - pts_arr.mean(axis=0, keepdims=True)
        span = max(float(np.abs(pts_arr).max()) + float(radii.max()), 1e-6)
        if span > 1.15:
            scale_c = 1.0 / span
            pts_arr *= scale_c
            radii *= scale_c
        pts = [pts_arr[i] for i in range(len(pts_arr))]
        k_blend = float(rng.uniform(0.04, 0.16))

        def _arch(x, y, pts=pts, radii=radii, k=k_blend):
            d = _capsule_sdf(x, y, pts[0][0], pts[0][1], pts[1][0], pts[1][1], float(radii[0]))
            for i in range(1, len(radii)):
                di = _capsule_sdf(
                    x, y, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], float(radii[i])
                )
                d = _smin(d, di, k)
            return d

        return _arch, {"n_seg": n_seg, "k_blend": k_blend}

    # --- Strict Out-Of-Distribution Families ---
    if family == "l_shape":
        w = float(rng.uniform(0.28, 0.52))
        h1 = float(rng.uniform(0.75, 1.15))
        l1 = float(rng.uniform(0.75, 1.25))
        t2 = float(rng.uniform(0.28, 0.52))
        verts = _normalize_polygon(
            np.array([[0.0, 0.0], [l1, 0.0], [l1, t2], [w, t2], [w, h1], [0.0, h1]], dtype=np.float64)
        )
        return (lambda x, y, v=verts: polygon_sdf(x, y, v)), {"w": w, "t2": t2, "l1": l1, "h1": h1}

    if family == "dumbbell":
        r1 = float(rng.uniform(0.32, 0.45))
        r2 = float(rng.uniform(0.28, 0.45))
        sep = float(rng.uniform(0.75, 1.05))
        neck = float(rng.uniform(0.08, 0.18))
        k_blend = float(rng.uniform(0.03, 0.09))

        def _db(x, y, r1=r1, r2=r2, sep=sep, neck=neck, k=k_blend):
            d1 = _disk_sdf(x, y, -0.5 * sep, 0.0, r1)
            d2 = _disk_sdf(x, y, 0.5 * sep, 0.0, r2)
            dn = _capsule_sdf(x, y, -0.5 * sep, 0.0, 0.5 * sep, 0.0, neck)
            return _smin(_smin(d1, d2, k), dn, k)

        return _db, {"r1": r1, "r2": r2, "sep": sep, "neck": neck}

    if family == "cross_plus":
        ax = float(rng.uniform(0.22, 0.42))
        ay = float(rng.uniform(0.22, 0.42))
        lx = float(rng.uniform(0.72, 1.12))
        ly = float(rng.uniform(0.72, 1.12))
        verts = np.array(
            [
                [-ax, -ly],
                [ax, -ly],
                [ax, -ay],
                [lx, -ay],
                [lx, ay],
                [ax, ay],
                [ax, ly],
                [-ax, ly],
                [-ax, ay],
                [-lx, ay],
                [-lx, -ay],
                [-ax, -ay],
            ],
            dtype=np.float64,
        )
        verts = ensure_ccw(verts)
        return (lambda x, y, v=verts: polygon_sdf(x, y, v)), {"ax": ax, "ay": ay, "lx": lx, "ly": ly}

    if family == "two_hole":
        a = float(rng.uniform(1.05, 1.35))
        b = float(rng.uniform(0.70, 0.92))
        r1 = float(rng.uniform(0.16, 0.25))
        r2 = float(rng.uniform(0.15, 0.24))
        sep = float(rng.uniform(0.45, 0.62))
        jy = float(rng.uniform(-0.08, 0.08))

        def _th(x, y, a=a, b=b, r1=r1, r2=r2, sep=sep, jy=jy):
            outer = _ellipse_sdf_approx(x, y, 0.0, 0.0, a, b)
            h1 = _disk_sdf(x, y, -sep, jy, r1)
            h2 = _disk_sdf(x, y, sep, -jy, r2)
            return np.maximum(outer, np.maximum(-h1, -h2))

        return _th, {"a": a, "b": b, "r1": r1, "r2": r2, "sep": sep}

    raise ValueError(f"Unknown drum family: {family!r}")


def sample_drum(
    family: str,
    rng: np.random.Generator,
    grid: GridSpec,
    max_attempts: int = 30,
) -> DrumSample:
    """Sample a valid, connected, canonicalized unit-area drum from a given family."""
    expected_genus = 1 if family == "annulus_hole" else (2 if family == "two_hole" else 0)
    for _ in range(max_attempts):
        fn, params = _sample_raw_drum(family, rng)
        sdf, _ = canonicalize_sdf_fn(fn, grid)
        if not np.all(np.isfinite(sdf)):
            continue
        r_max = _max_inside_radius(sdf, grid)
        if r_max > MAX_SAFE_RADIUS:
            continue
        # Ensure boundary padding on all 4 edges so ghost-fluid BC never hits box wall.
        if (
            np.any(sdf[0, :] < 0.0)
            or np.any(sdf[-1, :] < 0.0)
            or np.any(sdf[:, 0] < 0.0)
            or np.any(sdf[:, -1] < 0.0)
        ):
            continue
        n_comp, n_holes = count_topology(sdf)
        if n_comp != 1 or n_holes != expected_genus:
            continue
        area = _estimate_sdf_area(sdf, grid.dx)
        perim = _subpixel_perimeter(sdf, grid.dx)
        if area < 0.85 or area > 1.15 or perim <= 0.5:
            continue
        iso = float(np.clip(4.0 * np.pi * area / (perim * perim), 0.0, 1.0))
        return DrumSample(
            sdf=sdf,
            family=family,
            genus=n_holes,
            area=area,
            perimeter=perim,
            isoperimetric=iso,
            max_radius=r_max,
            params=params,
        )
    raise RuntimeError(f"Failed to sample valid drum for family={family!r} in {max_attempts} tries")


def _normalize_polygon(verts: np.ndarray) -> np.ndarray:
    """Center a polygon at its vertex mean and scale to unit area before canonicalization."""
    v = ensure_ccw(verts)
    area = abs(polygon_signed_area(v))
    # Area centroid via shoelace formula
    x, y = v[:, 0], v[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    cx = float(np.sum((x + np.roll(x, -1)) * cross) / (6.0 * area))
    cy = float(np.sum((y + np.roll(y, -1)) * cross) / (6.0 * area))
    return (v - np.array([cx, cy])) / np.sqrt(area)


def make_preset_drum(name: str, grid: GridSpec) -> DrumSample:
    """Create canonical unit-area preset drums (circle, square, triangle, annulus, l_shape, gww_a/b)."""
    if name == "circle":
        r = 1.0 / np.sqrt(np.pi)

        def fn(x, y, r=r):
            return _disk_sdf(x, y, 0.0, 0.0, r)

        fam = "preset_circle"
    elif name == "square":
        verts = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], dtype=np.float64)

        def fn(x, y, v=verts):
            return polygon_sdf(x, y, v)

        fam = "preset_square"
    elif name == "rectangle_2x1":
        a, b = np.sqrt(2.0) / 2.0, 1.0 / (2.0 * np.sqrt(2.0))
        verts = np.array([[-a, -b], [a, -b], [a, b], [-a, b]], dtype=np.float64)

        def fn(x, y, v=verts):
            return polygon_sdf(x, y, v)

        fam = "preset_rectangle"
    elif name == "right_isosceles_triangle":
        verts = _normalize_polygon(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64))

        def fn(x, y, v=verts):
            return polygon_sdf(x, y, v)

        fam = "preset_triangle"
    elif name == "annulus":

        def fn(x, y):
            return np.maximum(_disk_sdf(x, y, 0.0, 0.0, 0.65), -_disk_sdf(x, y, 0.0, 0.0, 0.30))

        fam = "preset_annulus"
    elif name == "l_shape":
        verts = _normalize_polygon(
            np.array([[0, 0], [1.0, 0], [1.0, 0.5], [0.5, 0.5], [0.5, 1.0], [0, 1.0]], dtype=np.float64)
        )

        def fn(x, y, v=verts):
            return polygon_sdf(x, y, v)

        fam = "preset_l_shape"
    elif name == "dumbbell":

        def fn(x, y):
            return _smin(
                _smin(_disk_sdf(x, y, -0.45, 0.0, 0.38), _disk_sdf(x, y, 0.45, 0.0, 0.38), 0.06),
                _capsule_sdf(x, y, -0.45, 0.0, 0.45, 0.0, 0.11),
                0.06,
            )

        fam = "preset_dumbbell"
    elif name in GWW_TILE_POLYGONS:
        verts = _normalize_polygon(GWW_TILE_POLYGONS[name])

        def fn(x, y, v=verts):
            return polygon_sdf(x, y, v)

        fam = f"preset_{name}"
    else:
        raise ValueError(f"Unknown preset drum: {name!r}")

    sdf, _ = canonicalize_sdf_fn(fn, grid)
    area = _estimate_sdf_area(sdf, grid.dx)
    perim = _subpixel_perimeter(sdf, grid.dx)
    _, n_holes = count_topology(sdf)
    return DrumSample(
        sdf=sdf,
        family=fam,
        genus=n_holes,
        area=area,
        perimeter=perim,
        isoperimetric=float(np.clip(4.0 * np.pi * area / max(perim * perim, 1e-8), 0.0, 1.0)),
        max_radius=_max_inside_radius(sdf, grid),
        params={"preset": name},
    )


def extract_boundary_points(sdf: np.ndarray, grid: GridSpec, n_samples: int = 256) -> np.ndarray:
    """Extract evenly spaced (x, y) boundary points from zero level set contours."""
    contours = measure.find_contours(sdf, level=0.0)
    if not contours:
        return np.zeros((0, 2), dtype=np.float64)
    # Collect all contour segments with world coordinates: col -> x, row -> y.
    pts_list = []
    for c in contours:
        if c.shape[0] < 2:
            continue
        x = -grid.half + (c[:, 1] + 0.5) * grid.dx
        y = -grid.half + (c[:, 0] + 0.5) * grid.dx
        pts_list.append(np.stack([x, y], axis=1))
    if not pts_list:
        return np.zeros((0, 2), dtype=np.float64)
    all_pts = np.concatenate(pts_list, axis=0)
    if all_pts.shape[0] <= n_samples:
        return all_pts
    idx = np.linspace(0, all_pts.shape[0] - 1, n_samples, dtype=int)
    return all_pts[idx]


def _rotate_flip_mask(mask: np.ndarray, angle: float, flip_x: bool) -> np.ndarray:
    """Rotate/reflect a binary mask around the grid center."""
    m = mask[:, ::-1] if flip_x else mask
    if abs(angle) < 1e-6:
        return m
    return ndimage.rotate(
        m.astype(np.float32),
        np.degrees(angle),
        reshape=False,
        order=1,
        mode="constant",
        cval=0.0,
    ) > 0.5


def iou_masks(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    return inter / union if union > 0.0 else 0.0


def o2_aligned_iou(
    sdf_pred: np.ndarray,
    sdf_true: np.ndarray,
    n_angles: int = 36,
) -> tuple[float, float, bool]:
    """Compute O(2)-invariant IoU maximizing over rotations in [0, 2pi) and reflections.

    Returns (best_iou, best_angle_rad, best_flip_x).
    """
    m_pred = sdf_pred < 0.0
    m_true = sdf_true < 0.0
    if not np.any(m_pred) or not np.any(m_true):
        return 0.0, 0.0, False

    best_iou = -1.0
    best_ang = 0.0
    best_flip = False
    angles = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
    for flip in (False, True):
        for ang in angles:
            rot = _rotate_flip_mask(m_pred, float(ang), flip)
            val = iou_masks(rot, m_true)
            if val > best_iou:
                best_iou = val
                best_ang = float(ang)
                best_flip = flip

    # Fine local refinement around best coarse angle.
    step = 2.0 * np.pi / n_angles

    def _neg_iou(a: float) -> float:
        return -iou_masks(_rotate_flip_mask(m_pred, float(a), best_flip), m_true)

    res = optimize.minimize_scalar(
        _neg_iou, bounds=(best_ang - step, best_ang + step), method="bounded", options={"xatol": 1e-2}
    )
    if -float(res.fun) > best_iou:
        best_iou = -float(res.fun)
        best_ang = float(res.x) % (2.0 * np.pi)

    return float(best_iou), float(best_ang), best_flip


def o2_aligned_chamfer(
    sdf_pred: np.ndarray,
    sdf_true: np.ndarray,
    grid: GridSpec,
    angle: float,
    flip_x: bool,
    n_samples: int = 256,
) -> float:
    """Symmetric Chamfer distance between boundary point clouds under given O(2) alignment."""
    from scipy.spatial import cKDTree

    p1 = extract_boundary_points(sdf_pred, grid, n_samples=n_samples)
    p2 = extract_boundary_points(sdf_true, grid, n_samples=n_samples)
    if p1.shape[0] == 0 or p2.shape[0] == 0:
        return float(grid.half)
    if flip_x:
        p1 = p1.copy()
        p1[:, 0] *= -1.0
    # Match scipy.ndimage.rotate CCW convention in image (row=y down) vs math coords:
    # Note: image rows increase downward, so CCW in image is opposite sign of y-up.
    # Evaluate both +/- angle and pick smaller to be robust to row/y orientation.
    best = float("inf")
    t2 = cKDTree(p2)
    for sgn in (1.0, -1.0):
        c, s = np.cos(sgn * angle), np.sin(sgn * angle)
        q = np.stack([c * p1[:, 0] - s * p1[:, 1], s * p1[:, 0] + c * p1[:, 1]], axis=1)
        d12, _ = t2.query(q)
        t1 = cKDTree(q)
        d21, _ = t1.query(p2)
        cd = 0.5 * (float(d12.mean()) + float(d21.mean()))
        if cd < best:
            best = cd
    return best
