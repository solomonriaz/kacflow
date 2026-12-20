"""Comprehensive, honest evaluation suite for kacflow.

Every predicted drum SDF is re-solved from scratch with the exact GFCK Dirichlet eigensolver.
No proxy spectral losses are used for reporting.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from kacflow.data import load_split, mine_near_isospectral_collisions
from kacflow.geometry import (
    GWW_TILE_POLYGONS,
    ID_FAMILIES,
    OOD_FAMILIES,
    GridSpec,
    _estimate_sdf_area,
    _subpixel_perimeter,
    count_topology,
    make_preset_drum,
    o2_aligned_chamfer,
    o2_aligned_iou,
)
from kacflow.guidance import (
    analyze_posterior_modes,
    evaluate_spectral_error,
    refine_sdf_hellmann_feynman,
    sample_hf_cfm,
    sample_ot_cfm,
)
from kacflow.models import ConditionalFlowUNet, DeterministicDrumNet, SpectralRetrieval, decode_sdf
from kacflow.spectral import (
    build_spectral_features,
    circle_dirichlet_eigenvalues,
    compute_ldos_response,
    fit_weyl_law,
    hellmann_feynman_spectral_loss_and_grad,
    rectangle_dirichlet_eigenvalues,
    right_isosceles_triangle_dirichlet_eigenvalues,
    solve_gfck_dirichlet,
    solve_polygon_tile_fem,
)
from kacflow.train import load_model, pick_device


def _stratified_indices(families: np.ndarray, target_families: tuple[str, ...], per_fam: int) -> np.ndarray:
    idxs: list[int] = []
    for f in target_families:
        matches = np.nonzero(families == f)[0]
        idxs.extend(matches[:per_fam].tolist())
    return np.array(idxs, dtype=np.int64)


def _feats_batch(eigenvalues: np.ndarray, k_obs: int, k_max: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = eigenvalues.shape[0]
    feats = np.stack([build_spectral_features(ev[:k_obs], k_max=k_max) for ev in eigenvalues], axis=0)
    mask = np.zeros((bsz, k_max), dtype=bool)
    mask[:, :k_obs] = True
    return torch.from_numpy(feats).to(device), torch.from_numpy(mask).to(device)


def verify_pde_suite() -> dict[str, Any]:
    """Verify GFCK convergence, P2 FEM convergence, HF gradient accuracy, and GWW theorems."""
    # 1. GFCK convergence on unit-area disk vs exact Bessel zeros.
    circle_conv = []
    r_disk = 1.0 / np.sqrt(np.pi)
    exact_disk = circle_dirichlet_eigenvalues(r_disk, 20)
    for n in (48, 64, 96, 128):
        g = GridSpec(n=n)
        d = make_preset_drum("circle", g)
        t0 = time.perf_counter()
        res = solve_gfck_dirichlet(d.sdf, g.dx, k=20, return_evecs=False)
        ms = (time.perf_counter() - t0) * 1000.0
        rel = np.abs(res.eigenvalues - exact_disk) / exact_disk
        circle_conv.append(
            {
                "n": n,
                "dx": g.dx,
                "n_interior": res.n_interior,
                "time_ms": ms,
                "lam1_rel_err": float(rel[0]),
                "mean_rel_err_20": float(rel.mean()),
                "max_rel_err_20": float(rel.max()),
            }
        )
    # Empirical order between n=64 and n=128.
    order_gfck = float(
        np.log(circle_conv[1]["mean_rel_err_20"] / circle_conv[3]["mean_rel_err_20"])
        / np.log(circle_conv[1]["dx"] / circle_conv[3]["dx"])
    )

    # 2. P2 conforming FEM convergence on unit square & right isosceles triangle.
    sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    tri = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    sq_ex = rectangle_dirichlet_eigenvalues(1.0, 1.0, 8)
    tri_ex = right_isosceles_triangle_dirichlet_eigenvalues(1.0, 8)
    p2_conv = []
    for sd in (6, 10, 14):
        e_sq, _, _ = solve_polygon_tile_fem(sq, k=8, subdiv=sd, degree=2, bc="dirichlet")
        e_tr, _, _ = solve_polygon_tile_fem(tri, k=8, subdiv=sd, degree=2, bc="dirichlet")
        p2_conv.append(
            {
                "subdiv": sd,
                "square_lam1_rel": float(abs(e_sq[0] - sq_ex[0]) / sq_ex[0]),
                "square_max8_rel": float(np.max(np.abs(e_sq - sq_ex) / sq_ex)),
                "triangle_lam1_rel": float(abs(e_tr[0] - tri_ex[0]) / tri_ex[0]),
                "triangle_max8_rel": float(np.max(np.abs(e_tr - tri_ex) / tri_ex)),
            }
        )
    order_p2_sq = float(
        np.log(p2_conv[0]["square_lam1_rel"] / p2_conv[2]["square_lam1_rel"])
        / np.log(p2_conv[2]["subdiv"] / p2_conv[0]["subdiv"])
    )

    # 3. Exact discrete Hellmann-Feynman gradient vs central finite differences.
    g48 = GridSpec(n=48)
    d_src = make_preset_drum("rectangle_2x1", g48)
    x, y = g48.meshgrid()
    sdf_src = d_src.sdf.astype(np.float64) + 0.03 * np.sin(2.3 * x) * np.cos(1.7 * y)
    tgt_e = solve_gfck_dirichlet(make_preset_drum("l_shape", g48).sdf, g48.dx, k=8, return_evecs=False).eigenvalues
    _, grad, _ = hellmann_feynman_spectral_loss_and_grad(sdf_src, g48.dx, tgt_e, tol=1e-9)
    top_idx = np.argsort(np.abs(grad).ravel())[-6:]
    eps = 1e-5
    hf_errs = []
    for idx in top_idx:
        r, c = np.unravel_index(idx, grad.shape)
        sp = sdf_src.copy()
        sp[r, c] += eps
        sm = sdf_src.copy()
        sm[r, c] -= eps
        lp, _, _ = hellmann_feynman_spectral_loss_and_grad(sp, g48.dx, tgt_e, tol=1e-9)
        lm, _, _ = hellmann_feynman_spectral_loss_and_grad(sm, g48.dx, tgt_e, tol=1e-9)
        fd = (lp - lm) / (2.0 * eps)
        hf_errs.append(float(abs(grad[r, c] - fd) / max(abs(fd), 1e-12)))

    # 4. Exact Gordon-Webb-Wolpert (1992) verification & tie-breaking probes!
    gww_a_v = GWW_TILE_POLYGONS["gww_a"]
    gww_b_v = GWW_TILE_POLYGONS["gww_b"]
    ea_d, ua_d, na_d = solve_polygon_tile_fem(gww_a_v, k=20, subdiv=8, degree=2, bc="dirichlet")
    eb_d, ub_d, nb_d = solve_polygon_tile_fem(gww_b_v, k=20, subdiv=8, degree=2, bc="dirichlet")
    ea_n, _, _ = solve_polygon_tile_fem(gww_a_v, k=20, subdiv=8, degree=2, bc="neumann")
    eb_n, _, _ = solve_polygon_tile_fem(gww_b_v, k=20, subdiv=8, degree=2, bc="neumann")

    robin_sweep = []
    for beta in (0.05, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0):
        ea_r, _, _ = solve_polygon_tile_fem(gww_a_v, k=12, subdiv=6, degree=2, bc="robin", robin_beta=beta)
        eb_r, _, _ = solve_polygon_tile_fem(gww_b_v, k=12, subdiv=6, degree=2, bc="robin", robin_beta=beta)
        rel_r = np.abs(ea_r - eb_r) / ea_r
        robin_sweep.append(
            {
                "beta": beta,
                "max_rel_diff": float(rel_r.max()),
                "mean_rel_diff": float(rel_r.mean()),
                "lam1_a": float(ea_r[0]),
                "lam1_b": float(eb_r[0]),
            }
        )

    # Local Density of States (off-center tap echo) minimum L2 mismatch across all interior nodes.
    omega = np.linspace(2.0, 9.0, 400)
    c_a = gww_a_v.mean(axis=0)
    ldos_a = compute_ldos_response(ea_d, ua_d, na_d, (float(c_a[0]), float(c_a[1])), omega, eta=0.12)
    best_ldos_rel = float("inf")
    for idx in range(0, len(nb_d), 15):
        if np.abs(ub_d[idx]).max() < 1e-3:
            continue
        ldos_b = compute_ldos_response(eb_d, ub_d, nb_d, (float(nb_d[idx, 0]), float(nb_d[idx, 1])), omega, eta=0.12)
        rel_l = float(np.linalg.norm(ldos_a - ldos_b) / np.linalg.norm(ldos_a))
        if rel_l < best_ldos_rel:
            best_ldos_rel = rel_l

    g64 = GridSpec(n=64)
    da = make_preset_drum("gww_a", g64)
    db = make_preset_drum("gww_b", g64)
    gww_iou, _, _ = o2_aligned_iou(da.sdf, db.sdf, n_angles=72)

    return {
        "gfck_circle_convergence": circle_conv,
        "gfck_empirical_order": order_gfck,
        "p2_fem_convergence": p2_conv,
        "p2_square_empirical_order": order_p2_sq,
        "hf_gradient_max_rel_err": float(max(hf_errs)),
        "hf_gradient_mean_rel_err": float(np.mean(hf_errs)),
        "gww": {
            "dirichlet_max_rel_diff_20": float(np.max(np.abs(ea_d - eb_d) / ea_d)),
            "neumann_max_rel_diff_20": float(np.max(np.abs(ea_n[1:] - eb_n[1:]) / ea_n[1:])),
            "driscoll_lam1_estimate": float(ea_d[0] / 4.0),
            "dirichlet_first_8": ea_d[:8].tolist(),
            "o2_iou_unit_area": gww_iou,
            "robin_sweep": robin_sweep,
            "ldos_min_rel_mismatch": best_ldos_rel,
        },
    }


def _score_predictions(
    preds: np.ndarray,
    gt_sdfs: np.ndarray,
    gt_evals: np.ndarray,
    gt_genera: np.ndarray,
    gt_perims: np.ndarray,
    gt_isos: np.ndarray,
    grid: GridSpec,
    k_obs: int,
    families: np.ndarray,
) -> dict[str, Any]:
    """Compute exact PDE, geometric, and topological metrics for a batch of predicted SDFs."""
    n = preds.shape[0]
    k_max = gt_evals.shape[1]
    spec_obs_list = []
    spec_max_list = []
    spec_extrap_list = []
    iou_list = []
    chamfer_list = []
    perim_mae_list = []
    iso_mae_list = []
    genus_ok = []
    solve_ok = 0

    for i in range(n):
        pred = preds[i]
        iou, ang, flip = o2_aligned_iou(pred, gt_sdfs[i], n_angles=36)
        ch = o2_aligned_chamfer(pred, gt_sdfs[i], grid, ang, flip)
        iou_list.append(iou)
        chamfer_list.append(ch)

        area_p = _estimate_sdf_area(pred, grid.dx)
        perim_p = _subpixel_perimeter(pred, grid.dx)
        iso_p = float(np.clip(4.0 * np.pi * area_p / max(perim_p * perim_p, 1e-8), 0.0, 1.0))
        perim_mae_list.append(abs(perim_p - float(gt_perims[i])))
        iso_mae_list.append(abs(iso_p - float(gt_isos[i])))

        _, n_h = count_topology(pred)
        genus_ok.append(1.0 if n_h == int(gt_genera[i]) else 0.0)

        mr_all, mx_all, ev_pred = evaluate_spectral_error(pred, gt_evals[i, :k_max], grid)
        if ev_pred is not None and np.isfinite(mr_all):
            solve_ok += 1
            rel_all = np.abs(ev_pred - gt_evals[i, :k_max]) / np.maximum(gt_evals[i, :k_max], 1e-8)
            spec_obs_list.append(float(rel_all[:k_obs].mean()))
            spec_max_list.append(float(rel_all[:k_obs].max()))
            if k_obs < k_max:
                spec_extrap_list.append(float(rel_all[k_obs:].mean()))

    per_family: dict[str, dict[str, float]] = {}
    for fam in sorted(set(families.tolist())):
        idx = np.nonzero(families == fam)[0]
        per_family[fam] = {
            "o2_iou": float(np.mean([iou_list[j] for j in idx])),
            "genus_acc": float(np.mean([genus_ok[j] for j in idx])),
        }

    return {
        "n": n,
        "solve_rate": solve_ok / max(n, 1),
        "spec_mean_rel_pct": float(np.mean(spec_obs_list) * 100.0) if spec_obs_list else float("nan"),
        "spec_median_rel_pct": float(np.median(spec_obs_list) * 100.0) if spec_obs_list else float("nan"),
        "spec_max_rel_pct": float(np.mean(spec_max_list) * 100.0) if spec_max_list else float("nan"),
        "spec_extrap_rel_pct": float(np.mean(spec_extrap_list) * 100.0) if spec_extrap_list else float("nan"),
        "o2_iou_mean": float(np.mean(iou_list)),
        "o2_iou_median": float(np.median(iou_list)),
        "o2_chamfer_mean": float(np.mean(chamfer_list)),
        "perim_mae": float(np.mean(perim_mae_list)),
        "iso_mae": float(np.mean(iso_mae_list)),
        "genus_acc": float(np.mean(genus_ok)),
        "per_family": per_family,
    }


def _weyl_metrics(gt_evals: np.ndarray, gt_perims: np.ndarray, gt_isos: np.ndarray, gt_areas: np.ndarray, k_obs: int) -> dict[str, float]:
    perim_err = []
    iso_err = []
    area_err = []
    for i in range(gt_evals.shape[0]):
        w = fit_weyl_law(gt_evals[i, :k_obs], skip_first=2)
        area_err.append(abs(w.area - float(gt_areas[i])))
        perim_err.append(abs(w.perimeter - float(gt_perims[i])))
        iso_err.append(abs(w.isoperimetric - float(gt_isos[i])))
    return {
        "n": int(gt_evals.shape[0]),
        "area_mae": float(np.mean(area_err)),
        "perim_mae": float(np.mean(perim_err)),
        "iso_mae": float(np.mean(iso_err)),
    }


def run_full_benchmark(
    data_dir: str | Path,
    detnet_ckpt: str | Path,
    flow_ckpt: str | Path,
    out_json: str | Path,
    n_id_per_family: int = 24,
    n_ood_per_family: int = 20,
    cfg_scale: float = 1.5,
    n_steps: int = 32,
    post_refine_iters: int = 25,
    k_ablation: tuple[int, ...] = (5, 8, 12, 16, 24, 32),
) -> dict[str, Any]:
    """Run the complete reproducible benchmark and write JSON results."""
    device = pick_device("auto")
    tr = load_split(Path(data_dir) / "train.npz")
    id_te = load_split(Path(data_dir) / "id_test.npz")
    ood_te = load_split(Path(data_dir) / "ood_test.npz")
    grid = GridSpec(n=int(tr["sdfs"].shape[-1]))
    k_max = int(tr["eigenvalues"].shape[1])

    print("[eval] 1/6 verifying PDE solvers, HF gradients, and GWW theorems...")
    pde_report = verify_pde_suite()

    print("[eval] 2/6 mining empirical near-isospectral collisions in train set...")
    collisions = mine_near_isospectral_collisions(
        tr["eigenvalues"],
        tr["sdfs"],
        tr["families"],
        k_use=24,
        n_candidates=250,
        top_n=12,
        genera=tr["genera"],
        isoperimetric=tr["isoperimetric"],
    )

    print("[eval] 3/6 fitting retrieval baseline & loading neural models...")
    retriever = SpectralRetrieval(k_max=k_max)
    retriever.fit(tr["eigenvalues"], tr["sdfs"], tr["families"])
    detnet, det_meta = load_model(detnet_ckpt, device=device)
    flownet, flow_meta = load_model(flow_ckpt, device=device)
    assert isinstance(detnet, DeterministicDrumNet)
    assert isinstance(flownet, ConditionalFlowUNet)

    results: dict[str, Any] = {
        "meta": {
            "grid_n": grid.n,
            "k_max": k_max,
            "n_train": int(tr["sdfs"].shape[0]),
            "detnet_params": int(det_meta["n_params"]),
            "ot_cfm_params": int(flow_meta["n_params"]),
            "detnet_train_seconds": float(det_meta["train_seconds"]),
            "ot_cfm_train_seconds": float(flow_meta["train_seconds"]),
            "cfg_scale": cfg_scale,
            "n_steps": n_steps,
            "post_refine_iters": post_refine_iters,
            "device": str(device),
        },
        "pde_verification": pde_report,
        "collisions": collisions,
        "splits": {},
        "overtone_ablation": {},
        "gww_posterior": {},
        "guidance_ablation": {},
    }

    # 4. Main ID & strict OOD split comparisons at full K=k_max.
    print("[eval] 4/6 evaluating all methods on ID & strict OOD test splits...")
    split_specs = [
        ("id_test", id_te, ID_FAMILIES, n_id_per_family),
        ("ood_test", ood_te, OOD_FAMILIES, n_ood_per_family),
    ]
    for split_name, data, fams, per_fam in split_specs:
        idx = _stratified_indices(data["families"], fams, per_fam)
        gt_sdfs = data["sdfs"][idx]
        gt_evals = data["eigenvalues"][idx]
        gt_genera = data["genera"][idx]
        gt_perims = data["perimeters"][idx]
        gt_isos = data["isoperimetric"][idx]
        gt_areas = data["areas"][idx]
        fam_arr = data["families"][idx]

        split_out: dict[str, Any] = {
            "weyl": _weyl_metrics(gt_evals, gt_perims, gt_isos, gt_areas, k_obs=k_max)
        }

        # Retrieval k-NN
        t0 = time.perf_counter()
        ret_preds = retriever.predict_sdfs(gt_evals, k=k_max)
        ret_ms = (time.perf_counter() - t0) * 1000.0 / len(idx)
        m_ret = _score_predictions(ret_preds, gt_sdfs, gt_evals, gt_genera, gt_perims, gt_isos, grid, k_max, fam_arr)
        m_ret["infer_ms_per_drum"] = ret_ms
        split_out["retrieval_knn"] = m_ret

        # Deterministic DrumNet
        feats_t, mask_t = _feats_batch(gt_evals, k_max, k_max, device)
        t0 = time.perf_counter()
        with torch.no_grad():
            det_preds = np.clip(decode_sdf(detnet(feats_t, mask_t).squeeze(1).cpu().numpy()), -0.8, 0.8).astype(np.float32)
        det_ms = (time.perf_counter() - t0) * 1000.0 / len(idx)
        m_det = _score_predictions(det_preds, gt_sdfs, gt_evals, gt_genera, gt_perims, gt_isos, grid, k_max, fam_arr)
        m_det["infer_ms_per_drum"] = det_ms
        split_out["detnet"] = m_det

        # Honest ablation: DetNet + exact Hellmann-Feynman refinement!
        t0 = time.perf_counter()
        det_ref = np.stack(
            [
                refine_sdf_hellmann_feynman(det_preds[i], gt_evals[i], grid, n_iters=post_refine_iters, step_init=0.025)[0]
                for i in range(len(idx))
            ],
            axis=0,
        )
        det_ref_ms = det_ms + (time.perf_counter() - t0) * 1000.0 / len(idx)
        m_det_ref = _score_predictions(det_ref, gt_sdfs, gt_evals, gt_genera, gt_perims, gt_isos, grid, k_max, fam_arr)
        m_det_ref["infer_ms_per_drum"] = det_ref_ms
        split_out["detnet_hf_refine"] = m_det_ref

        # OT-CFM (unrefined, CFG=1.0 and CFG=cfg_scale)
        for tag, c_scale in [("ot_cfm_cfg1", 1.0), ("ot_cfm", cfg_scale)]:
            t0 = time.perf_counter()
            chunks = []
            for s in range(0, len(idx), 32):
                p = sample_ot_cfm(
                    flownet, feats_t[s : s + 32], mask_t[s : s + 32], n_steps=n_steps, cfg_scale=c_scale, seed=42 + s
                )
                chunks.append(p)
            fm_preds = np.concatenate(chunks, axis=0)
            fm_ms = (time.perf_counter() - t0) * 1000.0 / len(idx)
            m_fm = _score_predictions(fm_preds, gt_sdfs, gt_evals, gt_genera, gt_perims, gt_isos, grid, k_max, fam_arr)
            m_fm["infer_ms_per_drum"] = fm_ms
            split_out[tag] = m_fm

        # Flagship: Hellmann-Feynman Spectral-Guided OT-CFM (HF-CFM)
        t0 = time.perf_counter()
        chunks_hf = []
        for s in range(0, len(idx), 16):
            p = sample_hf_cfm(
                flownet,
                feats_t[s : s + 16],
                mask_t[s : s + 16],
                gt_evals[s : s + 16],
                grid,
                n_steps=n_steps,
                cfg_scale=cfg_scale,
                post_refine_iters=post_refine_iters,
                seed=42 + s,
            )
            chunks_hf.append(p)
        hf_preds = np.concatenate(chunks_hf, axis=0)
        hf_ms = (time.perf_counter() - t0) * 1000.0 / len(idx)
        m_hf = _score_predictions(hf_preds, gt_sdfs, gt_evals, gt_genera, gt_perims, gt_isos, grid, k_max, fam_arr)
        m_hf["infer_ms_per_drum"] = hf_ms
        split_out["hf_cfm"] = m_hf

        results["splits"][split_name] = split_out
        print(
            f"  [{split_name}] IoU: ret={m_ret['o2_iou_mean']:.3f} det={m_det['o2_iou_mean']:.3f} "
            f"cfm={split_out['ot_cfm']['o2_iou_mean']:.3f} hf={m_hf['o2_iou_mean']:.3f} | "
            f"Spec%: ret={m_ret['spec_mean_rel_pct']:.2f} det={m_det['spec_mean_rel_pct']:.2f} "
            f"det+hf={m_det_ref['spec_mean_rel_pct']:.2f} cfm={split_out['ot_cfm']['spec_mean_rel_pct']:.2f} "
            f"hf={m_hf['spec_mean_rel_pct']:.2f}"
        )

    # 5. Overtone truncation scaling law on ID subset (K = 5, 8, 12, 16, 24, 32).
    print("[eval] 5/6 running overtone truncation ablation (K = 5..32)...")
    ab_idx = _stratified_indices(id_te["families"], ID_FAMILIES, 12)  # 72 drums
    ab_sdfs = id_te["sdfs"][ab_idx]
    ab_evals = id_te["eigenvalues"][ab_idx]
    ab_genera = id_te["genera"][ab_idx]
    ab_perims = id_te["perimeters"][ab_idx]
    ab_isos = id_te["isoperimetric"][ab_idx]
    ab_fams = id_te["families"][ab_idx]

    for k_obs in k_ablation:
        f_t, m_t = _feats_batch(ab_evals, k_obs, k_max, device)
        ret_p = retriever.predict_sdfs(ab_evals, k=k_obs)
        with torch.no_grad():
            det_p = np.clip(decode_sdf(detnet(f_t, m_t).squeeze(1).cpu().numpy()), -0.8, 0.8).astype(np.float32)
        cfm_p = np.concatenate(
            [sample_ot_cfm(flownet, f_t[s : s + 32], m_t[s : s + 32], n_steps=n_steps, cfg_scale=cfg_scale, seed=99 + s) for s in range(0, len(ab_idx), 32)],
            axis=0,
        )
        hf_p = np.concatenate(
            [sample_hf_cfm(flownet, f_t[s : s + 16], m_t[s : s + 16], ab_evals[s : s + 16, :k_obs], grid, n_steps=n_steps, cfg_scale=cfg_scale, post_refine_iters=15, seed=99 + s) for s in range(0, len(ab_idx), 16)],
            axis=0,
        )
        results["overtone_ablation"][str(k_obs)] = {
            "weyl": _weyl_metrics(ab_evals, ab_perims, ab_isos, id_te["areas"][ab_idx], k_obs=k_obs),
            "retrieval_knn": _score_predictions(ret_p, ab_sdfs, ab_evals, ab_genera, ab_perims, ab_isos, grid, k_obs, ab_fams),
            "detnet": _score_predictions(det_p, ab_sdfs, ab_evals, ab_genera, ab_perims, ab_isos, grid, k_obs, ab_fams),
            "ot_cfm": _score_predictions(cfm_p, ab_sdfs, ab_evals, ab_genera, ab_perims, ab_isos, grid, k_obs, ab_fams),
            "hf_cfm": _score_predictions(hf_p, ab_sdfs, ab_evals, ab_genera, ab_perims, ab_isos, grid, k_obs, ab_fams),
        }

    # 6. Kac non-uniqueness & posterior diversity probe (GWW pair + unambiguous drums + top collision).
    print("[eval] 6/6 probing posterior multimodality on GWW isospectral pair & collisions...")
    da = make_preset_drum("gww_a", grid)
    db = make_preset_drum("gww_b", grid)
    probe_drums: list[tuple[str, np.ndarray, np.ndarray | None]] = [
        ("circle", make_preset_drum("circle", grid).sdf, None),
        ("rectangle_2x1", make_preset_drum("rectangle_2x1", grid).sdf, None),
        ("l_shape", make_preset_drum("l_shape", grid).sdf, None),
        ("annulus", make_preset_drum("annulus", grid).sdf, None),
        ("gww_a", da.sdf, db.sdf),
    ]
    if collisions:
        top_c = collisions[0]
        probe_drums.append(("empirical_collision", tr["sdfs"][top_c["i"]], tr["sdfs"][top_c["j"]]))

    for name, sdf_target, sdf_twin in probe_drums:
        ev_t = solve_gfck_dirichlet(sdf_target, grid.dx, k=k_max, return_evecs=False).eigenvalues
        n_post = 12
        f_rep, m_rep = _feats_batch(np.repeat(ev_t[None, :], n_post, axis=0), k_max, k_max, device)
        s_cfm = sample_ot_cfm(flownet, f_rep, m_rep, n_steps=n_steps, cfg_scale=cfg_scale, seed=777)
        s_hf = sample_hf_cfm(
            flownet, f_rep, m_rep, ev_t, grid, n_steps=n_steps, cfg_scale=cfg_scale, post_refine_iters=25, seed=777
        )
        with torch.no_grad():
            s_det = np.clip(decode_sdf(detnet(f_rep[:1], m_rep[:1]).squeeze(1).cpu().numpy()), -0.8, 0.8)[0]

        a_cfm = analyze_posterior_modes(s_cfm, ev_t, grid)
        a_hf = analyze_posterior_modes(s_hf, ev_t, grid)
        det_iou, _, _ = o2_aligned_iou(s_det, sdf_target, n_angles=36)
        det_err, _, _ = evaluate_spectral_error(s_det, ev_t, grid)
        cfm_ious = [o2_aligned_iou(s_cfm[j], sdf_target, n_angles=36)[0] for j in range(n_post)]
        hf_ious = [o2_aligned_iou(s_hf[j], sdf_target, n_angles=36)[0] for j in range(n_post)]

        entry: dict[str, Any] = {
            "det_iou_target": float(det_iou),
            "det_spec_err_pct": float(det_err * 100.0),
            "cfm_iou_mean": float(np.mean(cfm_ious)),
            "cfm_iou_best": float(np.max(cfm_ious)),
            "cfm_spec_err_mean_pct": float(np.mean(a_cfm["spec_errs"]) * 100.0),
            "cfm_diversity": a_cfm["diversity"],
            "cfm_n_modes": a_cfm["n_modes"],
            "hf_iou_mean": float(np.mean(hf_ious)),
            "hf_iou_best": float(np.max(hf_ious)),
            "hf_spec_err_mean_pct": float(np.mean(a_hf["spec_errs"]) * 100.0),
            "hf_diversity": a_hf["diversity"],
            "hf_n_modes": a_hf["n_modes"],
        }
        if sdf_twin is not None:
            det_twin, _, _ = o2_aligned_iou(s_det, sdf_twin, n_angles=36)
            cfm_twins = [o2_aligned_iou(s_cfm[j], sdf_twin, n_angles=36)[0] for j in range(n_post)]
            hf_twins = [o2_aligned_iou(s_hf[j], sdf_twin, n_angles=36)[0] for j in range(n_post)]
            entry["twin_o2_iou"] = float(o2_aligned_iou(sdf_target, sdf_twin, n_angles=36)[0])
            entry["det_iou_twin"] = float(det_twin)
            entry["cfm_iou_twin_best"] = float(np.max(cfm_twins))
            entry["hf_iou_twin_best"] = float(np.max(hf_twins))
        results["gww_posterior"][name] = entry

    # Compact CFG + guidance-iters ablation on 36 ID test drums.
    g_idx = _stratified_indices(id_te["families"], ID_FAMILIES, 6)
    g_f, g_m = _feats_batch(id_te["eigenvalues"][g_idx], k_max, k_max, device)
    for cfg_v in (1.0, 1.5, 2.5):
        p = sample_ot_cfm(flownet, g_f, g_m, n_steps=n_steps, cfg_scale=cfg_v, seed=321)
        results["guidance_ablation"][f"cfg_{cfg_v}"] = _score_predictions(
            p, id_te["sdfs"][g_idx], id_te["eigenvalues"][g_idx], id_te["genera"][g_idx],
            id_te["perimeters"][g_idx], id_te["isoperimetric"][g_idx], grid, k_max, id_te["families"][g_idx]
        )
    for r_it in (0, 15, 35):
        p = sample_hf_cfm(
            flownet, g_f, g_m, id_te["eigenvalues"][g_idx], grid,
            n_steps=n_steps, cfg_scale=cfg_scale, guidance_step=0.0 if r_it == 0 else 0.025,
            post_refine_iters=r_it, seed=321,
        )
        results["guidance_ablation"][f"hf_iters_{r_it}"] = _score_predictions(
            p, id_te["sdfs"][g_idx], id_te["eigenvalues"][g_idx], id_te["genera"][g_idx],
            id_te["perimeters"][g_idx], id_te["isoperimetric"][g_idx], grid, k_max, id_te["families"][g_idx]
        )

    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"[eval] wrote full benchmark report -> {out_p}")
    return results
