"""OT-CFM ODE samplers, discrete Hellmann-Feynman spectral guidance, and posterior analysis."""

from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage

from kacflow.geometry import GridSpec, count_topology, o2_aligned_iou
from kacflow.models import SDF_CLIP, SDF_SCALE, ConditionalFlowUNet, decode_sdf
from kacflow.spectral import hellmann_feynman_spectral_loss_and_grad, solve_gfck_eigenvalues


@torch.no_grad()
def sample_ot_cfm(
    model: ConditionalFlowUNet,
    feats: torch.Tensor,
    mask: torch.Tensor,
    n_steps: int = 32,
    cfg_scale: float = 1.0,
    method: str = "heun",
    seed: int | None = None,
    x0: torch.Tensor | None = None,
    return_trajectory: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Integrate the learned OT-CFM ODE dx/dt = v_theta(x, t, spectrum) from t=0 to t=1.

    Args:
        model: trained ConditionalFlowUNet (eval mode recommended)
        feats: (B, K_max, 5) spectral features
        mask:  (B, K_max) bool validity mask
        n_steps: number of ODE integration steps
        cfg_scale: classifier-free guidance weight (1.0 = standard conditional)
        method: "euler" or "heun" (RK2)
        seed: optional random seed for reproducible initial noise x0
        x0: optional explicit initial noise tensor (B, 1, H, W)
        return_trajectory: if True, also return array of intermediate decoded SDFs (T, B, H, W)

    Returns:
        Predicted SDFs of shape (B, H, W) in physical units, or (sdfs, trajectory).
    """
    model.eval()
    device = feats.device
    bsz = feats.shape[0]
    h = model.grid_size
    if x0 is None:
        if seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            x = torch.randn((bsz, 1, h, h), generator=gen).to(device)
        else:
            x = torch.randn((bsz, 1, h, h), device=device)
    else:
        x = x0.to(device).clone()

    enc_cond = model.encode_condition(feats, mask)
    use_cfg = abs(cfg_scale - 1.0) > 1e-4
    if use_cfg:
        drop_all = torch.ones(bsz, dtype=torch.bool, device=device)
        enc_uncond = model.encode_condition(feats, mask, drop_mask=drop_all)

    def velocity(x_cur: torch.Tensor, t_scalar: float) -> torch.Tensor:
        t_vec = torch.full((bsz,), t_scalar, dtype=x_cur.dtype, device=device)
        v_c = model(x_cur, t_vec, feats, mask, encoded=enc_cond)
        if not use_cfg:
            return v_c
        v_u = model(x_cur, t_vec, feats, mask, encoded=enc_uncond)
        return v_u + cfg_scale * (v_c - v_u)

    dt = 1.0 / n_steps
    traj = [decode_sdf(x.squeeze(1).cpu().numpy())] if return_trajectory else None

    for i in range(n_steps):
        t = i * dt
        v1 = velocity(x, t)
        if method == "heun" and i < n_steps - 1:
            x_euler = x + dt * v1
            v2 = velocity(x_euler, t + dt)
            x = x + 0.5 * dt * (v1 + v2)
        else:
            x = x + dt * v1
        if return_trajectory and traj is not None:
            traj.append(decode_sdf(x.squeeze(1).cpu().numpy()))

    sdfs = np.clip(decode_sdf(x.squeeze(1).cpu().numpy()), -SDF_CLIP, SDF_CLIP).astype(np.float32)
    if return_trajectory and traj is not None:
        return sdfs, np.stack(traj, axis=0).astype(np.float32)
    return sdfs


def _smooth_hf_step(
    grad: np.ndarray,
    sigma: float = 1.2,
    max_abs: float | None = None,
) -> np.ndarray:
    """Diffuse boundary-supported Hellmann-Feynman gradient smoothly into surrounding SDF."""
    if not np.all(np.isfinite(grad)):
        return np.zeros_like(grad)
    g = ndimage.gaussian_filter(grad.astype(np.float64), sigma=sigma, mode="nearest")
    peak = float(np.abs(g).max())
    if peak < 1e-12:
        return np.zeros_like(g)
    g = g / peak
    if max_abs is not None:
        g = g * max_abs
    return g


def refine_sdf_hellmann_feynman(
    sdf_init: np.ndarray,
    target_eigenvalues: np.ndarray,
    grid: GridSpec,
    n_iters: int = 35,
    step_init: float = 0.035,
    smooth_sigma: float = 1.15,
    scale_invariant: bool = False,
    min_step: float = 1e-4,
    tol: float = 1e-5,
) -> tuple[np.ndarray, dict[str, list[float] | float | int]]:
    """Directly refine an SDF to match target_eigenvalues via exact Hellmann-Feynman descent.

    Uses backtracking line search on the exact GFCK log-spectral MSE loss, preserving arbitrary
    topology (non-convex corners and interior holes) without remeshing.
    """
    sdf = sdf_init.astype(np.float64).copy()
    k = len(target_eigenvalues)
    step = step_init
    losses: list[float] = []

    try:
        cur_loss, grad, _ = hellmann_feynman_spectral_loss_and_grad(
            sdf, grid.dx, target_eigenvalues, scale_invariant=scale_invariant, tol=tol
        )
    except Exception:
        return sdf_init.astype(np.float32), {"losses": [], "initial_loss": float("nan"), "final_loss": float("nan"), "iters": 0}

    initial_loss = cur_loss
    losses.append(cur_loss)

    for _it in range(n_iters):
        if cur_loss < 1e-7 or step < min_step:
            break
        direction = _smooth_hf_step(grad, sigma=smooth_sigma)
        if np.abs(direction).max() < 1e-12:
            break

        accepted = False
        try_step = step
        for _ in range(6):
            cand = sdf - try_step * direction
            # Keep grid border strictly outside drum.
            cand[0, :] = np.maximum(cand[0, :], grid.dx)
            cand[-1, :] = np.maximum(cand[-1, :], grid.dx)
            cand[:, 0] = np.maximum(cand[:, 0], grid.dx)
            cand[:, -1] = np.maximum(cand[:, -1], grid.dx)
            n_in = int(np.sum(cand[1:-1, 1:-1] < 0.0))
            if n_in <= k + 8:
                try_step *= 0.5
                continue
            try:
                cand_loss, cand_grad, _ = hellmann_feynman_spectral_loss_and_grad(
                    cand, grid.dx, target_eigenvalues, scale_invariant=scale_invariant, tol=tol
                )
            except Exception:
                try_step *= 0.5
                continue
            if np.isfinite(cand_loss) and cand_loss < cur_loss:
                sdf = cand
                cur_loss = cand_loss
                grad = cand_grad
                step = min(step_init * 1.2, try_step * 1.25)
                accepted = True
                break
            try_step *= 0.5

        losses.append(cur_loss)
        if not accepted:
            step *= 0.5

    sdf_out = np.clip(sdf, -SDF_CLIP, SDF_CLIP).astype(np.float32)
    return sdf_out, {
        "losses": losses,
        "initial_loss": float(initial_loss),
        "final_loss": float(cur_loss),
        "iters": len(losses) - 1,
    }


@torch.no_grad()
def sample_hf_cfm(
    model: ConditionalFlowUNet,
    feats: torch.Tensor,
    mask: torch.Tensor,
    target_eigenvalues: np.ndarray,
    grid: GridSpec,
    n_steps: int = 32,
    cfg_scale: float = 1.0,
    guidance_start: float = 0.60,
    guidance_every: int = 2,
    guidance_step: float = 0.025,
    smooth_sigma: float = 1.2,
    post_refine_iters: int = 25,
    scale_invariant: bool = False,
    seed: int | None = None,
    x0: torch.Tensor | None = None,
    return_trajectory: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Hellmann-Feynman Spectral-Guided Flow Matching (HF-CFM).

    During the late high-signal phase t in [guidance_start, 1), computes the exact discrete
    Hellmann-Feynman spectral gradient on the predicted clean endpoint x1_hat = x_t + (1-t)*v,
    applies a smoothed trust-region step in SDF space, and bends the ODE trajectory accordingly.
    Optionally finishes with exact Hellmann-Feynman spectral post-refinement.
    """
    model.eval()
    device = feats.device
    bsz = feats.shape[0]
    h = model.grid_size
    if target_eigenvalues.ndim == 1:
        tgt_batch = np.broadcast_to(target_eigenvalues[None, :], (bsz, len(target_eigenvalues)))
    else:
        tgt_batch = target_eigenvalues

    if x0 is None:
        if seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            x = torch.randn((bsz, 1, h, h), generator=gen).to(device)
        else:
            x = torch.randn((bsz, 1, h, h), device=device)
    else:
        x = x0.to(device).clone()

    enc_cond = model.encode_condition(feats, mask)
    use_cfg = abs(cfg_scale - 1.0) > 1e-4
    if use_cfg:
        drop_all = torch.ones(bsz, dtype=torch.bool, device=device)
        enc_uncond = model.encode_condition(feats, mask, drop_mask=drop_all)

    def velocity(x_cur: torch.Tensor, t_scalar: float) -> torch.Tensor:
        t_vec = torch.full((bsz,), t_scalar, dtype=x_cur.dtype, device=device)
        v_c = model(x_cur, t_vec, feats, mask, encoded=enc_cond)
        if not use_cfg:
            return v_c
        v_u = model(x_cur, t_vec, feats, mask, encoded=enc_uncond)
        return v_u + cfg_scale * (v_c - v_u)

    dt = 1.0 / n_steps
    traj = [decode_sdf(x.squeeze(1).cpu().numpy())] if return_trajectory else None

    for i in range(n_steps):
        t = i * dt
        v = velocity(x, t)
        if t >= guidance_start and (i % guidance_every == 0) and guidance_step > 0.0:
            # Predict clean endpoint x1_hat = x_t + (1 - t) * v
            x1_hat = x + (1.0 - t) * v
            x1_np = decode_sdf(x1_hat.squeeze(1).cpu().numpy())
            delta_np = np.zeros_like(x1_np, dtype=np.float64)
            # Ramp step magnitude mildly as t approaches 1.
            amp = guidance_step * (0.6 + 0.4 * ((t - guidance_start) / max(1.0 - guidance_start, 1e-4)))
            for b in range(bsz):
                phi = np.clip(x1_np[b].astype(np.float64), -SDF_CLIP, SDF_CLIP)
                k_b = int(tgt_batch[b].shape[0])
                if int(np.sum(phi[1:-1, 1:-1] < 0.0)) <= k_b + 10:
                    continue
                try:
                    loss_b, g_b, _ = hellmann_feynman_spectral_loss_and_grad(
                        phi,
                        grid.dx,
                        tgt_batch[b],
                        scale_invariant=scale_invariant,
                        tol=1e-4,
                    )
                    if np.isfinite(loss_b) and loss_b > 1e-6:
                        direction = _smooth_hf_step(g_b, sigma=smooth_sigma, max_abs=amp)
                        delta_np[b] = -direction / SDF_SCALE
                except Exception:
                    continue
            delta_t = torch.from_numpy(delta_np.astype(np.float32)).unsqueeze(1).to(device)
            # Nudge x directly by weighted endpoint correction (equivalent to guided velocity step).
            x = x + dt * v + (dt / max(1.0 - t, dt)) * delta_t * 0.5
        else:
            x = x + dt * v

        if return_trajectory and traj is not None:
            traj.append(decode_sdf(x.squeeze(1).cpu().numpy()))

    sdfs = np.clip(decode_sdf(x.squeeze(1).cpu().numpy()), -SDF_CLIP, SDF_CLIP).astype(np.float32)

    if post_refine_iters > 0:
        refined = np.empty_like(sdfs)
        for b in range(bsz):
            r_b, _ = refine_sdf_hellmann_feynman(
                sdfs[b],
                tgt_batch[b],
                grid,
                n_iters=post_refine_iters,
                step_init=0.025,
                smooth_sigma=smooth_sigma,
                scale_invariant=scale_invariant,
            )
            refined[b] = r_b
        sdfs = refined
        if return_trajectory and traj is not None:
            traj.append(sdfs.copy())

    if return_trajectory and traj is not None:
        return sdfs, np.stack(traj, axis=0).astype(np.float32)
    return sdfs


def evaluate_spectral_error(
    sdf: np.ndarray,
    target_eigenvalues: np.ndarray,
    grid: GridSpec,
    scale_invariant: bool = False,
) -> tuple[float, float, np.ndarray | None]:
    """Re-solve the generated SDF with exact GFCK and measure spectral mismatch.

    Returns (mean_rel_error, max_rel_error, pred_eigenvalues_or_None).
    """
    k = len(target_eigenvalues)
    try:
        ev = solve_gfck_eigenvalues(sdf, grid.dx, k=k, tol=1e-5)
    except Exception:
        return float("nan"), float("nan"), None
    tgt = np.asarray(target_eigenvalues, dtype=np.float64)
    if scale_invariant:
        p = ev[1:] / max(ev[0], 1e-8)
        t = tgt[1:] / max(tgt[0], 1e-8)
    else:
        p = ev
        t = tgt
    rel = np.abs(p - t) / np.maximum(t, 1e-8)
    return float(rel.mean()), float(rel.max()), ev


def analyze_posterior_modes(
    sdfs: np.ndarray,
    target_eigenvalues: np.ndarray,
    grid: GridSpec,
    iou_cluster_thresh: float = 0.80,
) -> dict:
    """Measure diversity, spectral fidelity, and distinct geometric modes in posterior samples."""
    m = sdfs.shape[0]
    spec_errs = []
    genera = []
    for i in range(m):
        mr, _, _ = evaluate_spectral_error(sdfs[i], target_eigenvalues, grid)
        spec_errs.append(mr)
        _, n_h = count_topology(sdfs[i])
        genera.append(n_h)

    iou_mat = np.eye(m, dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            val, _, _ = o2_aligned_iou(sdfs[i], sdfs[j], n_angles=36)
            iou_mat[i, j] = val
            iou_mat[j, i] = val

    # Greedy mode clustering in O(2)-aligned IoU space.
    clusters: list[list[int]] = []
    for i in range(m):
        placed = False
        for cl in clusters:
            if iou_mat[i, cl[0]] >= iou_cluster_thresh:
                cl.append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])

    triu = iou_mat[np.triu_indices(m, k=1)]
    return {
        "n_samples": m,
        "n_modes": len(clusters),
        "clusters": clusters,
        "mean_pairwise_iou": float(triu.mean()) if triu.size else 1.0,
        "min_pairwise_iou": float(triu.min()) if triu.size else 1.0,
        "diversity": float(1.0 - triu.mean()) if triu.size else 0.0,
        "spec_errs": spec_errs,
        "genera": genera,
        "iou_matrix": iou_mat.tolist(),
    }
