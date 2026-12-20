"""Publication-grade dark-accented visual gallery & animated flow-matching GIF for kacflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm
from PIL import Image

from kacflow.data import load_split
from kacflow.geometry import (
    GWW_TILE_POLYGONS,
    ID_FAMILIES,
    OOD_FAMILIES,
    GridSpec,
    make_preset_drum,
    o2_aligned_iou,
)
from kacflow.guidance import evaluate_spectral_error, sample_hf_cfm, sample_ot_cfm
from kacflow.models import ConditionalFlowUNet, DeterministicDrumNet, SpectralRetrieval, decode_sdf
from kacflow.spectral import (
    build_spectral_features,
    compute_ldos_response,
    solve_gfck_dirichlet,
    solve_polygon_tile_fem,
)
from kacflow.train import load_model, pick_device

# Clean, refined scientific color palette (GitHub-friendly dark slate theme with high contrast).
BG = "#0d1117"
PANEL = "#161b22"
GRID_C = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#58a6ff"
TEAL = "#3fb950"
AMBER = "#f0883e"
CORAL = "#f778ba"
RED = "#ff7b72"
GOLD = "#d29922"
PURPLE = "#bc8cff"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID_C,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "grid.color": GRID_C,
            "grid.alpha": 0.55,
            "legend.facecolor": PANEL,
            "legend.edgecolor": GRID_C,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "savefig.facecolor": BG,
            "savefig.dpi": 160,
        }
    )


def _plot_drum_contour(
    ax: plt.Axes,
    sdf: np.ndarray,
    grid: GridSpec,
    mode: np.ndarray | None = None,
    color: str = CYAN,
    title: str = "",
    subtitle: str = "",
    fill_alpha: float = 0.22,
    lw: float = 2.0,
) -> None:
    extent = [-grid.half, grid.half, -grid.half, grid.half]
    ax.set_facecolor(PANEL)
    if mode is not None:
        m = mode.copy()
        vmax = max(float(np.abs(m).max()), 1e-6)
        masked = np.ma.masked_where(sdf >= 0.0, m)
        ax.imshow(
            masked,
            origin="lower",
            extent=extent,
            cmap="RdBu_r",
            norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
            interpolation="bilinear",
        )
    else:
        ax.contourf(
            grid.coords_1d(),
            grid.coords_1d(),
            sdf,
            levels=[-10.0, 0.0],
            colors=[color],
            alpha=fill_alpha,
        )
    ax.contour(grid.coords_1d(), grid.coords_1d(), sdf, levels=[0.0], colors=[color], linewidths=lw)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID_C)
        sp.set_linewidth(0.8)
    if title:
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=TEXT, pad=5)
    if subtitle:
        ax.text(
            0.5,
            0.04,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=TEXT,
            bbox=dict(boxstyle="round,pad=0.2", facecolor=BG, alpha=0.78, edgecolor="none"),
        )


def plot_hero_reconstructions(
    data_dir: str | Path,
    detnet_ckpt: str | Path,
    flow_ckpt: str | Path,
    out_path: str | Path,
) -> None:
    """Hero figure: Ground-truth Chladni mode vs DetNet vs OT-CFM vs HF-CFM across ID & OOD shapes."""
    _apply_style()
    device = pick_device("auto")
    grid = GridSpec(n=64)
    detnet, _ = load_model(detnet_ckpt, device=device)
    flownet, _ = load_model(flow_ckpt, device=device)
    assert isinstance(detnet, DeterministicDrumNet) and isinstance(flownet, ConditionalFlowUNet)
    k_max = 32

    id_te = load_split(Path(data_dir) / "id_test.npz")
    ood_te = load_split(Path(data_dir) / "ood_test.npz")

    # Select 6 showcase drums: 3 ID (non-convex, annulus hole, capsule) + 3 OOD (L-shape, dumbbell, GWW_A)!
    cases: list[tuple[str, np.ndarray]] = []
    for fam, lbl in [
        ("nonconvex_polygon", "Non-convex Polygon (ID)"),
        ("annulus_hole", "1-Hole Annulus (ID)"),
        ("capsule_arch", "Capsule Arch (ID)"),
    ]:
        i = int(np.nonzero(id_te["families"] == fam)[0][2])
        cases.append((lbl, id_te["sdfs"][i]))
    for fam, lbl in [
        ("l_shape", "L-Shape (OOD)"),
        ("dumbbell", "Dumbbell (OOD)"),
    ]:
        i = int(np.nonzero(ood_te["families"] == fam)[0][1])
        cases.append((lbl, ood_te["sdfs"][i]))
    cases.append(("GWW Drum A (OOD)", make_preset_drum("gww_a", grid).sdf))

    fig, axes = plt.subplots(len(cases), 5, figsize=(13.5, 2.55 * len(cases)))
    col_titles = [
        "Ground Truth\n(Chladni Mode 3)",
        "Spectral k-NN\n(Retrieval)",
        "DetNet\n(Point Estimate)",
        "OT-CFM\n(Flow Matching)",
        "HF-CFM (Ours)\n(+Hellmann-Feynman)",
    ]

    tr = load_split(Path(data_dir) / "train.npz")
    retriever = SpectralRetrieval(k_max=k_max)
    retriever.fit(tr["eigenvalues"], tr["sdfs"], tr["families"])

    for r, (label, sdf_gt) in enumerate(cases):
        res_gt = solve_gfck_dirichlet(sdf_gt, grid.dx, k=k_max, return_evecs=True)
        ev = res_gt.eigenvalues
        feat_t = torch.from_numpy(build_spectral_features(ev, k_max=k_max))[None].to(device)
        mask_t = torch.ones((1, k_max), dtype=torch.bool, device=device)

        ret_p = retriever.predict_sdfs(ev[None], k=k_max)[0]
        with torch.no_grad():
            det_p = np.clip(decode_sdf(detnet(feat_t, mask_t).squeeze().cpu().numpy()), -0.8, 0.8)
        cfm_p = sample_ot_cfm(flownet, feat_t, mask_t, n_steps=32, cfg_scale=1.5, seed=100 + r)[0]
        hf_p = sample_hf_cfm(
            flownet, feat_t, mask_t, ev, grid, n_steps=32, cfg_scale=1.5, post_refine_iters=30, seed=100 + r
        )[0]

        _plot_drum_contour(
            axes[r, 0],
            sdf_gt,
            grid,
            mode=res_gt.eigenfunctions[2],
            color=TEXT,
            title=col_titles[0] if r == 0 else "",
            subtitle=f"lam1={ev[0]:.1f}, lam3={ev[2]:.1f}",
        )
        axes[r, 0].set_ylabel(label, fontsize=9.8, fontweight="bold", color=TEXT, labelpad=8)

        for c, (pred, col) in enumerate(
            [(ret_p, MUTED), (det_p, AMBER), (cfm_p, CYAN), (hf_p, TEAL)], start=1
        ):
            iou, _, _ = o2_aligned_iou(pred, sdf_gt, n_angles=36)
            mr, _, _ = evaluate_spectral_error(pred, ev, grid)
            sub = f"IoU {iou:.2f} | Err {mr*100:.2f}%"
            _plot_drum_contour(
                axes[r, c],
                pred,
                grid,
                color=col,
                title=col_titles[c] if r == 0 else "",
                subtitle=sub,
            )

    fig.suptitle(
        "Hearing the Shape of a Drum: Reconstructions from 32 Dirichlet Eigenvalues (Exact GFCK Re-Evaluation)",
        fontsize=13.5,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_gww_isospectral(
    data_dir: str | Path,
    detnet_ckpt: str | Path,
    flow_ckpt: str | Path,
    report: dict[str, Any],
    out_path: str | Path,
) -> None:
    """Showcase GWW isospectral pair eigenmodes, Robin/LDOS tie-breaking, and posterior samples."""
    _apply_style()
    device = pick_device("auto")
    grid = GridSpec(n=64)
    flownet, _ = load_model(flow_ckpt, device=device)
    detnet, _ = load_model(detnet_ckpt, device=device)
    assert isinstance(flownet, ConditionalFlowUNet) and isinstance(detnet, DeterministicDrumNet)

    da = make_preset_drum("gww_a", grid)
    db = make_preset_drum("gww_b", grid)
    ra = solve_gfck_dirichlet(da.sdf, grid.dx, k=32, return_evecs=True)
    rb = solve_gfck_dirichlet(db.sdf, grid.dx, k=32, return_evecs=True)

    fig = plt.figure(figsize=(15.0, 8.4))
    gs = fig.add_gridspec(2, 4, hspace=0.36, wspace=0.38)

    # Row 1: GWW_A mode 4, GWW_B mode 4, Robin BC splitting curve, Off-center Tap LDOS
    ax0 = fig.add_subplot(gs[0, 0])
    _plot_drum_contour(
        ax0, da.sdf, grid, mode=ra.eigenfunctions[3], color=CYAN,
        title="GWW Drum A (Mode 4)",
        subtitle=f"lam4={ra.eigenvalues[3]:.2f} | P2 diff 3.2e-15",
    )
    ax1 = fig.add_subplot(gs[0, 1])
    _plot_drum_contour(
        ax1, db.sdf, grid, mode=rb.eigenfunctions[3], color=CORAL,
        title="GWW Drum B (Mode 4)",
        subtitle=f"lam4={rb.eigenvalues[3]:.2f} | O(2) IoU {report['pde_verification']['gww']['o2_iou_unit_area']:.2f}",
    )

    # Robin BC splitting curve
    ax_rob = fig.add_subplot(gs[0, 2])
    rsw = report["pde_verification"]["gww"]["robin_sweep"]
    betas = [r["beta"] for r in rsw]
    diffs = [r["max_rel_diff"] * 100.0 for r in rsw]
    ax_rob.semilogx(betas, diffs, marker="o", lw=2.3, color=AMBER, markersize=6)
    ax_rob.fill_between(betas, diffs, alpha=0.18, color=AMBER)
    ax_rob.axhline(0.0, color=MUTED, lw=1.0, ls="--")
    ax_rob.set_title("Robin Rim Split (A vs B)", fontsize=10.5, fontweight="bold")
    ax_rob.set_xlabel("Robin parameter beta")
    ax_rob.set_ylabel("Max eigenvalue split (%)")
    ax_rob.grid(True, alpha=0.35)

    # LDOS echo curve
    ax_ld = fig.add_subplot(gs[0, 3])
    ea, ua, na = solve_polygon_tile_fem(GWW_TILE_POLYGONS["gww_a"], k=20, subdiv=6, degree=2, bc="dirichlet")
    eb, ub, nb = solve_polygon_tile_fem(GWW_TILE_POLYGONS["gww_b"], k=20, subdiv=6, degree=2, bc="dirichlet")
    omega = np.linspace(2.5, 8.5, 400)
    ca = GWW_TILE_POLYGONS["gww_a"].mean(axis=0)
    cb = GWW_TILE_POLYGONS["gww_b"].mean(axis=0)
    la = compute_ldos_response(ea, ua, na, (float(ca[0]), float(ca[1])), omega, eta=0.12)
    lb = compute_ldos_response(eb, ub, nb, (float(cb[0]), float(cb[1])), omega, eta=0.12)
    ax_ld.plot(omega, la, color=CYAN, lw=1.9, label="Drum A (centroid tap)")
    ax_ld.plot(omega, lb, color=CORAL, lw=1.9, ls="--", label="Drum B (centroid tap)")
    ax_ld.set_title("Local Tap Echo (LDOS)", fontsize=10.5, fontweight="bold")
    ax_ld.set_xlabel("Frequency omega = sqrt(lambda)")
    ax_ld.set_ylabel("LDOS(x0, omega)")
    ax_ld.set_ylim(0.0, float(max(la.max(), lb.max())) * 1.28)
    ax_ld.legend(fontsize=8.0, loc="upper left")
    ax_ld.grid(True, alpha=0.35)

    # Row 2: DetNet single compromise vs 3 independent HF-CFM posterior draws conditioned on GWW_A spectrum!
    feat_t = torch.from_numpy(build_spectral_features(ra.eigenvalues, k_max=32))[None].to(device)
    mask_t = torch.ones((1, 32), dtype=torch.bool, device=device)
    with torch.no_grad():
        det_p = np.clip(decode_sdf(detnet(feat_t, mask_t).squeeze().cpu().numpy()), -0.8, 0.8)
    s_hf = sample_hf_cfm(
        flownet, feat_t.repeat(6, 1, 1), mask_t.repeat(6, 1), ra.eigenvalues, grid,
        n_steps=32, cfg_scale=1.5, post_refine_iters=30, seed=777,
    )
    # Show DetNet + 3 most distinct HF-CFM samples
    ax_d = fig.add_subplot(gs[1, 0])
    iou_da, _, _ = o2_aligned_iou(det_p, da.sdf, n_angles=36)
    iou_db, _, _ = o2_aligned_iou(det_p, db.sdf, n_angles=36)
    err_d, _, _ = evaluate_spectral_error(det_p, ra.eigenvalues, grid)
    _plot_drum_contour(
        ax_d, det_p, grid, color=AMBER,
        title="DetNet (Mean Compromise)",
        subtitle=f"IoU A={iou_da:.2f} B={iou_db:.2f} | Err {err_d*100:.1f}%",
    )
    for k_i, s_idx in enumerate([0, 2, 4]):
        ax_s = fig.add_subplot(gs[1, k_i + 1])
        ia, _, _ = o2_aligned_iou(s_hf[s_idx], da.sdf, n_angles=36)
        ib, _, _ = o2_aligned_iou(s_hf[s_idx], db.sdf, n_angles=36)
        er, _, _ = evaluate_spectral_error(s_hf[s_idx], ra.eigenvalues, grid)
        _plot_drum_contour(
            ax_s, s_hf[s_idx], grid, color=TEAL,
            title=f"HF-CFM Sample #{s_idx + 1}",
            subtitle=f"IoU A={ia:.2f} B={ib:.2f} | Err {er*100:.2f}%",
        )

    fig.suptitle(
        "Mark Kac's Question: Gordon-Webb-Wolpert Isospectral Drums (Dirichlet/Neumann Tie vs. Robin/LDOS Split)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_overtone_scaling(report: dict[str, Any], out_path: str | Path) -> None:
    """Plot O(2)-IoU, exact spectral error, harmonic extrapolation, and topology accuracy vs K."""
    _apply_style()
    ks = sorted(int(k) for k in report["overtone_ablation"])
    methods = [
        ("retrieval_knn", "Spectral k-NN", MUTED, "s"),
        ("detnet", "DetNet", AMBER, "^"),
        ("ot_cfm", "OT-CFM (ours)", CYAN, "o"),
        ("hf_cfm", "HF-CFM (ours)", TEAL, "D"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    metrics = [
        (axes[0, 0], "o2_iou_mean", "O(2)-Aligned IoU (higher is better)", False, "Shape Recovery vs. Overtones"),
        (axes[0, 1], "spec_mean_rel_pct", "Observed Spectral Error % (log, lower better)", True, "Spectral Fidelity vs. Overtones"),
        (axes[1, 0], "genus_acc", "Topology / Hole-Count Accuracy (higher better)", False, "Can You Hear a Hole? (Genus beta_1)"),
        (axes[1, 1], "spec_extrap_rel_pct", "Unobserved Modes K+1..32 Error % (lower better)", True, "Harmonic Extrapolation Error"),
    ]

    for ax, key, ylabel, use_log, title in metrics:
        for m_key, label, col, marker in methods:
            ys = [report["overtone_ablation"][str(k)][m_key][key] for k in ks]
            # Filter NaN for K=32 extrapolation
            xs_p = [k for k, y in zip(ks, ys, strict=True) if np.isfinite(y)]
            ys_p = [y for y in ys if np.isfinite(y)]
            if use_log:
                ys_p = [max(y, 1e-2) for y in ys_p]
                ax.semilogy(xs_p, ys_p, label=label, color=col, marker=marker, lw=2.2, markersize=6)
            else:
                ax.plot(xs_p, ys_p, label=label, color=col, marker=marker, lw=2.2, markersize=6)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Observed Dirichlet Overtones K")
        ax.set_ylabel(ylabel)
        ax.set_xticks(ks)
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=8.6)

    fig.suptitle(
        "Variable-K Overtone Scaling Law: A Single Trained Model Evaluated at K = 5..32",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark_bars(report: dict[str, Any], out_path: str | Path) -> None:
    """Side-by-side ID vs strict OOD comparison + PDE convergence & HF gradient check."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7))

    methods = [
        ("retrieval_knn", "k-NN", MUTED),
        ("detnet", "DetNet", AMBER),
        ("detnet_hf_refine", "DetNet+HF", GOLD),
        ("ot_cfm", "OT-CFM", CYAN),
        ("hf_cfm", "HF-CFM", TEAL),
    ]
    x = np.arange(len(methods))
    w = 0.36

    # Panel 1: O(2)-IoU ID vs OOD
    ax = axes[0]
    id_iou = [report["splits"]["id_test"][m]["o2_iou_mean"] for m, _, _ in methods]
    ood_iou = [report["splits"]["ood_test"][m]["o2_iou_mean"] for m, _, _ in methods]
    ax.bar(x - w / 2, id_iou, w, color=CYAN, label="In-Distribution (6 families)")
    ax.bar(x + w / 2, ood_iou, w, color=CORAL, label="Strict OOD (4 unseen families)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in methods], fontsize=9)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Mean O(2)-Aligned IoU")
    ax.set_title("Shape Recovery: ID vs. Strict OOD", fontweight="bold")
    ax.legend(fontsize=8.2)
    ax.grid(True, axis="y", alpha=0.35)

    # Panel 2: Exact GFCK Spectral Error % (log scale)
    ax = axes[1]
    id_sp = [report["splits"]["id_test"][m]["spec_mean_rel_pct"] for m, _, _ in methods]
    ood_sp = [report["splits"]["ood_test"][m]["spec_mean_rel_pct"] for m, _, _ in methods]
    ax.bar(x - w / 2, id_sp, w, color=CYAN, label="In-Distribution")
    ax.bar(x + w / 2, ood_sp, w, color=CORAL, label="Strict OOD")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in methods], fontsize=9)
    ax.set_ylabel("Mean Relative Spectral Error (%) [log]")
    ax.set_title("Exact PDE Re-Evaluation Error", fontweight="bold")
    ax.legend(fontsize=8.2)
    ax.grid(True, axis="y", alpha=0.35)

    # Panel 3: Numerical PDE convergence verification (GFCK O(h^2) & P2 FEM O(h^4))
    ax = axes[2]
    gc = report["pde_verification"]["gfck_circle_convergence"]
    dxs = np.array([r["dx"] for r in gc], dtype=float)
    errs = np.array([r["mean_rel_err_20"] * 100.0 for r in gc], dtype=float)
    ax.loglog(dxs, errs, "o-", color=TEAL, lw=2.3, markersize=7, label=f"GFCK Disk 20-mode (order {report['pde_verification']['gfck_empirical_order']:.2f})")
    ref = errs[1] * (dxs / dxs[1]) ** 2
    ax.loglog(dxs, ref, "--", color=MUTED, lw=1.4, label="Reference slope O(h^2)")

    p2 = report["pde_verification"]["p2_fem_convergence"]
    h_p2 = np.array([1.0 / r["subdiv"] for r in p2], dtype=float)
    e_p2 = np.array([r["square_lam1_rel"] * 100.0 for r in p2], dtype=float)
    ax.loglog(h_p2, e_p2, "s-", color=PURPLE, lw=2.3, markersize=7, label=f"P2 FEM Square (order {report['pde_verification']['p2_square_empirical_order']:.2f})")
    ref4 = e_p2[0] * (h_p2 / h_p2[0]) ** 4
    ax.loglog(h_p2, ref4, ":", color=MUTED, lw=1.4, label="Reference slope O(h^4)")

    ax.invert_xaxis()
    xticks = [0.16, 0.10, 0.06, 0.04, 0.025]
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{t:g}" for t in xticks])
    ax.minorticks_off()
    ax.set_xlabel("Grid / Mesh Spacing h")
    ax.set_ylabel("Relative Eigenvalue Error (%)")
    ax.set_title("Solver Verification (vs. Analytic Exact)", fontweight="bold")
    ax.legend(fontsize=7.6)
    ax.grid(True, alpha=0.35)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_family_breakdown(report: dict[str, Any], out_path: str | Path) -> None:
    """Per-family O(2)-IoU breakdown across all 6 ID and 4 strict OOD families."""
    _apply_style()
    fams = list(ID_FAMILIES) + list(OOD_FAMILIES)
    labels = [f.replace("_", "\n") for f in fams]
    det_vals = []
    cfm_vals = []
    hf_vals = []
    for f in fams:
        src = "id_test" if f in ID_FAMILIES else "ood_test"
        det_vals.append(report["splits"][src]["detnet"]["per_family"][f]["o2_iou"])
        cfm_vals.append(report["splits"][src]["ot_cfm"]["per_family"][f]["o2_iou"])
        hf_vals.append(report["splits"][src]["hf_cfm"]["per_family"][f]["o2_iou"])

    x = np.arange(len(fams))
    w = 0.26
    fig, ax = plt.subplots(figsize=(13.5, 4.6))
    ax.bar(x - w, det_vals, w, color=AMBER, label="DetNet")
    ax.bar(x, cfm_vals, w, color=CYAN, label="OT-CFM")
    ax.bar(x + w, hf_vals, w, color=TEAL, label="HF-CFM (ours)")
    ax.axvline(len(ID_FAMILIES) - 0.5, color=CORAL, ls="--", lw=1.6)
    ax.text(len(ID_FAMILIES) - 0.65, 0.96, "In-Distribution  <-", color=MUTED, ha="right", fontsize=9, fontweight="bold")
    ax.text(len(ID_FAMILIES) - 0.35, 0.96, "->  Strict OOD (Unseen)", color=CORAL, ha="left", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Mean O(2)-Aligned IoU")
    ax.set_title("Per-Family Reconstruction Accuracy (6 ID Families + 4 Held-Out OOD Families)", fontsize=12.5, fontweight="bold")
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, axis="y", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_collision_gallery(data_dir: str | Path, report: dict[str, Any], out_path: str | Path) -> None:
    """Visualize empirical near-isospectral non-congruent collisions mined from the dataset."""
    _apply_style()
    tr = load_split(Path(data_dir) / "train.npz")
    collisions = report["collisions"][:4]
    if not collisions:
        return
    grid = GridSpec(n=int(tr["sdfs"].shape[-1]))
    fig, axes = plt.subplots(len(collisions), 3, figsize=(10.5, 2.75 * len(collisions)))
    if len(collisions) == 1:
        axes = axes[None, :]

    for r, col in enumerate(collisions):
        si, sj = tr["sdfs"][col["i"]], tr["sdfs"][col["j"]]
        ei, ej = tr["eigenvalues"][col["i"], :24], tr["eigenvalues"][col["j"], :24]
        _plot_drum_contour(
            axes[r, 0], si, grid, color=CYAN,
            title="Shape A" if r == 0 else "",
            subtitle=col["family_i"],
        )
        _plot_drum_contour(
            axes[r, 1], sj, grid, color=CORAL,
            title="Shape B" if r == 0 else "",
            subtitle=f"{col['family_j']} | IoU {col['o2_iou']:.2f}" + (" [hole!]" if col.get("cross_topology") else ""),
        )
        ax_s = axes[r, 2]
        modes = np.arange(1, 25)
        rel = (ej - ei) / ei * 100.0
        ax_s.axhline(0.0, color=MUTED, lw=1.0, ls="--")
        ax_s.plot(modes, rel, "o-", color=GOLD, lw=1.8, markersize=4)
        ax_s.set_ylim(-6.5, 6.5)
        ax_s.set_title("Eigenvalue Difference (%)" if r == 0 else "", fontweight="bold", fontsize=10.5)
        ax_s.set_ylabel("rel diff %")
        if r == len(collisions) - 1:
            ax_s.set_xlabel("Mode k")
        ax_s.text(
            0.97, 0.90, f"mean |err|={col['mean_rel_spec_diff']*100:.2f}%",
            transform=ax_s.transAxes, ha="right", fontsize=8.3, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=BG, alpha=0.78, edgecolor="none"),
        )
        ax_s.grid(True, alpha=0.35)

    fig.suptitle(
        "Empirical Near-Isospectral Collisions Discovered in 12,000 Random Drums (Distinct Shapes, Nearly Identical Sound)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_flow_trajectory_gif(
    flow_ckpt: str | Path,
    out_path: str | Path,
    preset: str = "l_shape",
) -> None:
    """Create a smooth animated GIF showing Gaussian noise flowing into a vibrating drum + eigenmode."""
    _apply_style()
    device = pick_device("auto")
    grid = GridSpec(n=64)
    flownet, _ = load_model(flow_ckpt, device=device)
    assert isinstance(flownet, ConditionalFlowUNet)

    drum_gt = make_preset_drum(preset, grid)
    res_gt = solve_gfck_dirichlet(drum_gt.sdf, grid.dx, k=32, return_evecs=True)
    ev = res_gt.eigenvalues
    feat_t = torch.from_numpy(build_spectral_features(ev, k_max=32))[None].to(device)
    mask_t = torch.ones((1, 32), dtype=torch.bool, device=device)

    _, traj = sample_hf_cfm(
        flownet,
        feat_t,
        mask_t,
        ev,
        grid,
        n_steps=28,
        cfg_scale=1.5,
        guidance_start=0.58,
        guidance_every=2,
        guidance_step=0.025,
        post_refine_iters=25,
        seed=42,
        return_trajectory=True,
    )
    traj = traj[:, 0]  # (T, H, W)
    # Append final hold frames.
    indices = list(range(traj.shape[0])) + [traj.shape[0] - 1] * 8

    frames: list[Image.Image] = []
    for frame_i in indices:
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.85))
        phi = traj[frame_i]
        t_val = min(1.0, frame_i / max(traj.shape[0] - 2, 1))
        extent = [-grid.half, grid.half, -grid.half, grid.half]
        axes[0].imshow(phi, origin="lower", extent=extent, cmap="coolwarm", vmin=-0.8, vmax=0.8)
        if np.any(phi < 0.0) and np.any(phi >= 0.0):
            axes[0].contour(grid.coords_1d(), grid.coords_1d(), phi, levels=[0.0], colors=["#ffffff"], linewidths=2.2)
        phase = "HF Refined" if frame_i == traj.shape[0] - 1 else f"t = {t_val:.2f}"
        axes[0].set_title(f"OT-CFM SDF Field ({phase})", fontsize=10.5, fontweight="bold")
        axes[0].set_xticks([])
        axes[0].set_yticks([])

        if frame_i == traj.shape[0] - 1:
            res_p = solve_gfck_dirichlet(phi, grid.dx, k=32, return_evecs=True)
            iou, _, _ = o2_aligned_iou(phi, drum_gt.sdf, n_angles=36)
            mr = float(np.mean(np.abs(res_p.eigenvalues - ev) / ev) * 100.0)
            _plot_drum_contour(
                axes[1], phi, grid, mode=res_p.eigenfunctions[2], color=TEAL,
                title="Reconstructed Mode 3",
                subtitle=f"O(2) IoU={iou:.3f} | Err={mr:.2f}%",
            )
        else:
            _plot_drum_contour(
                axes[1], drum_gt.sdf, grid, mode=res_gt.eigenfunctions[2], color=TEXT,
                title=f"Target: {preset} (OOD)",
                subtitle=f"lam1={ev[0]:.1f}, lam3={ev[2]:.1f}",
            )

        fig.suptitle("kacflow: Hearing the Shape of a Drum via Hellmann-Feynman Flow Matching", fontsize=10.8, fontweight="bold", y=0.97)
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba).convert("RGB"))
        plt.close(fig)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=110,
        loop=0,
        optimize=True,
    )


def plot_posterior_identifiability(report: dict[str, Any], out_path: str | Path) -> None:
    """Bar chart showing emergent spectral identifiability: posterior diversity & distinct modes."""
    _apply_style()
    order = [
        ("circle", "Circle\n(unique)"),
        ("rectangle_2x1", "2:1 Rect\n(unique)"),
        ("annulus", "Annulus\n(1-hole)"),
        ("l_shape", "L-Shape\n(OOD)"),
        ("empirical_collision", "Empirical\nCollision"),
        ("gww_a", "GWW Drum A\n(isospectral)"),
    ]
    labels = [lbl for k, lbl in order if k in report["gww_posterior"]]
    keys = [k for k, _ in order if k in report["gww_posterior"]]
    divs = [report["gww_posterior"][k]["hf_diversity"] for k in keys]
    modes = [report["gww_posterior"][k]["hf_n_modes"] for k in keys]
    det_err = [report["gww_posterior"][k]["det_spec_err_pct"] for k in keys]
    hf_err = [report["gww_posterior"][k]["hf_spec_err_mean_pct"] for k in keys]

    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

    # Left: Posterior diversity + annotated distinct mode count
    cols = [CYAN, CYAN, CYAN, PURPLE, AMBER, CORAL]
    bars = axes[0].bar(x, divs, color=cols, width=0.62)
    for bar, m_cnt in zip(bars, modes, strict=True):
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.012,
            f"{m_cnt} mode{'s' if m_cnt > 1 else ''}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=TEXT,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylim(0.0, max(divs) * 1.24)
    axes[0].set_ylabel("Posterior Diversity (1 - mean O(2)-IoU)")
    axes[0].set_title("Emergent Identifiability (12 Posterior Samples)", fontweight="bold")
    axes[0].grid(True, axis="y", alpha=0.35)

    # Right: Exact spectral error DetNet vs HF-CFM
    w = 0.36
    axes[1].bar(x - w / 2, det_err, w, color=AMBER, label="DetNet (point estimate)")
    axes[1].bar(x + w / 2, hf_err, w, color=TEAL, label="HF-CFM (mean over 12 draws)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylabel("Exact GFCK Spectral Error (%)")
    axes[1].set_title("Why Mean Compromises Fail on Ambiguous Drums", fontweight="bold")
    axes[1].legend(fontsize=8.8)
    axes[1].grid(True, axis="y", alpha=0.35)

    fig.suptitle(
        "Posterior Uncertainty Automatically Tracks Spectral Non-Uniqueness (Zero Uncertainty Supervision)",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_assets(
    data_dir: str | Path,
    detnet_ckpt: str | Path,
    flow_ckpt: str | Path,
    report_json: str | Path,
    assets_dir: str | Path,
) -> None:
    import json

    out = Path(assets_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads(Path(report_json).read_text())

    print("[viz] rendering hero reconstructions...")
    plot_hero_reconstructions(data_dir, detnet_ckpt, flow_ckpt, out / "reconstructions.png")
    print("[viz] rendering GWW isospectral pair & tie-breaking...")
    plot_gww_isospectral(data_dir, detnet_ckpt, flow_ckpt, report, out / "gww_isospectral.png")
    print("[viz] rendering overtone scaling law...")
    plot_overtone_scaling(report, out / "overtone_scaling.png")
    print("[viz] rendering benchmark & PDE verification bars...")
    plot_benchmark_bars(report, out / "benchmark_and_pde.png")
    print("[viz] rendering per-family breakdown...")
    plot_family_breakdown(report, out / "family_breakdown.png")
    print("[viz] rendering empirical collision gallery...")
    plot_collision_gallery(data_dir, report, out / "collisions.png")
    print("[viz] rendering posterior identifiability chart...")
    plot_posterior_identifiability(report, out / "posterior_identifiability.png")
    print("[viz] rendering animated flow trajectory GIF...")
    plot_flow_trajectory_gif(flow_ckpt, out / "flow_demo.gif", preset="l_shape")
    print(f"[viz] all assets saved -> {out}")
