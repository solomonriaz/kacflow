"""Training loops for DeterministicDrumNet and ConditionalFlowUNet (OT-CFM) with EMA & CFG."""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from kacflow.data import SpectralDrumDataset, load_split
from kacflow.models import ConditionalFlowUNet, DeterministicDrumNet, count_parameters


def pick_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def _ema_update(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters(), strict=True):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def _boundary_weight(x1: torch.Tensor, boost: float = 0.75, width: float = 0.30) -> torch.Tensor:
    """Emphasize accuracy near the zero level set phi = 0 (drum boundary)."""
    return 1.0 + boost * torch.exp(-((x1 / width) ** 2))


def train_deterministic(
    data_dir: str | Path,
    out_path: str | Path,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 3e-4,
    base_channels: int = 32,
    k_max: int = 32,
    device_name: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Train DeterministicDrumNet baseline with smooth-L1 + soft-IoU loss."""
    set_seed(seed)
    device = pick_device(device_name)
    tr = load_split(Path(data_dir) / "train.npz")
    va = load_split(Path(data_dir) / "val.npz")
    grid_size = int(tr["sdfs"].shape[-1])

    ds_tr = SpectralDrumDataset(tr["sdfs"], tr["eigenvalues"], k_max=k_max, variable_k=True)
    ds_va = SpectralDrumDataset(va["sdfs"], va["eigenvalues"], k_max=k_max, variable_k=False)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=0)

    model = DeterministicDrumNet(
        grid_size=grid_size, k_max=k_max, base_channels=base_channels
    ).to(device)
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = epochs * len(dl_tr)
    warmup_steps = max(50, total_steps // 20)

    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_state = None
    step = 0
    t0 = time.perf_counter()

    print(f"[detnet] training {n_params/1e6:.2f}M params on {device} for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for sdf, feats, mask in dl_tr:
            sdf, feats, mask = sdf.to(device), feats.to(device), mask.to(device)
            cur_lr = _cosine_lr(step, total_steps, lr, warmup_steps, lr * 0.05)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            pred = model(feats, mask)
            w = _boundary_weight(sdf, boost=0.75, width=0.35)
            l_sdf = (w * F.smooth_l1_loss(pred, sdf, beta=0.1, reduction="none")).mean()
            # Soft occupancy BCE/Dice around zero level set improves sharp contour alignment.
            p_in = torch.sigmoid(-pred * 6.0)
            t_in = torch.sigmoid(-sdf * 6.0)
            inter = (p_in * t_in).sum(dim=(1, 2, 3))
            denom = p_in.sum(dim=(1, 2, 3)) + t_in.sum(dim=(1, 2, 3)) + 1e-6
            l_dice = (1.0 - (2.0 * inter + 1e-6) / denom).mean()
            loss = l_sdf + 0.35 * l_dice

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            step += 1

        model.eval()
        va_loss_sum = 0.0
        va_iou_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for sdf, feats, mask in dl_va:
                sdf, feats, mask = sdf.to(device), feats.to(device), mask.to(device)
                pred = model(feats, mask)
                va_loss_sum += float(F.l1_loss(pred, sdf).item()) * sdf.shape[0]
                pm = pred < 0.0
                tm = sdf < 0.0
                inter = (pm & tm).float().sum(dim=(1, 2, 3))
                union = (pm | tm).float().sum(dim=(1, 2, 3)).clamp_min(1.0)
                va_iou_sum += float((inter / union).sum().item())
                va_n += sdf.shape[0]

        tr_loss = tr_loss_sum / len(dl_tr)
        va_loss = va_loss_sum / va_n
        va_iou = va_iou_sum / va_n
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_l1": va_loss, "val_iou": va_iou})
        if va_loss < best_val:
            best_val = va_loss
            best_state = copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            elapsed = time.perf_counter() - t0
            print(
                f"  [detnet] ep {epoch:3d}/{epochs} | tr={tr_loss:.4f} | "
                f"val_l1={va_loss:.4f} | val_iou={va_iou:.4f} | {elapsed:.1f}s"
            )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": "detnet",
            "config": {
                "grid_size": grid_size,
                "k_max": k_max,
                "base_channels": base_channels,
            },
            "state_dict": best_state or model.state_dict(),
            "history": history,
            "n_params": n_params,
            "best_val_l1": best_val,
            "train_seconds": time.perf_counter() - t0,
        },
        out_p,
    )
    return {"path": str(out_p), "best_val_l1": best_val, "n_params": n_params, "history": history}


def train_flow_matching(
    data_dir: str | Path,
    out_path: str | Path,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 3.5e-4,
    base_channels: int = 32,
    ch_mults: tuple[int, ...] = (1, 2, 3, 4),
    k_max: int = 32,
    cfg_drop_prob: float = 0.10,
    ema_decay: float = 0.995,
    boundary_boost: float = 0.35,
    device_name: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Train ConditionalFlowUNet using Optimal Transport Conditional Flow Matching (OT-CFM)."""
    set_seed(seed)
    device = pick_device(device_name)
    tr = load_split(Path(data_dir) / "train.npz")
    va = load_split(Path(data_dir) / "val.npz")
    grid_size = int(tr["sdfs"].shape[-1])

    ds_tr = SpectralDrumDataset(tr["sdfs"], tr["eigenvalues"], k_max=k_max, variable_k=True)
    ds_va = SpectralDrumDataset(va["sdfs"], va["eigenvalues"], k_max=k_max, variable_k=False)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=0)

    model = ConditionalFlowUNet(
        grid_size=grid_size,
        k_max=k_max,
        base_channels=base_channels,
        ch_mults=ch_mults,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.99))
    total_steps = epochs * len(dl_tr)
    warmup_steps = max(100, total_steps // 20)

    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_ema_state = None
    step = 0
    t0 = time.perf_counter()

    print(f"[ot-cfm] training {n_params/1e6:.2f}M params on {device} for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for x1, feats, mask in dl_tr:
            x1, feats, mask = x1.to(device), feats.to(device), mask.to(device)
            cur_lr = _cosine_lr(step, total_steps, lr, warmup_steps, lr * 0.03)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            bsz = x1.shape[0]
            x0 = torch.randn_like(x1)
            # Logit-normal / uniform mixture focuses slightly more capacity on mid-trajectory structure.
            t = torch.rand(bsz, device=device)
            t_view = t[:, None, None, None]
            x_t = (1.0 - t_view) * x0 + t_view * x1
            target_v = x1 - x0

            drop_mask = torch.rand(bsz, device=device) < cfg_drop_prob
            pred_v = model(x_t, t, feats, mask, drop_mask=drop_mask)

            if boundary_boost > 0.0:
                w = _boundary_weight(x1, boost=boundary_boost, width=0.40)
                loss = (w * (pred_v - target_v) ** 2).mean()
            else:
                loss = F.mse_loss(pred_v, target_v)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            # Ramp EMA decay early so EMA tracks quickly during warmup.
            eff_decay = min(ema_decay, (1.0 + step) / (10.0 + step))
            _ema_update(ema_model, model, eff_decay)
            tr_loss_sum += float(loss.item())
            step += 1

        # Deterministic validation CFM loss with fixed noise seed per epoch for low variance.
        ema_model.eval()
        va_gen = torch.Generator(device="cpu").manual_seed(12345)
        va_loss_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for x1, feats, mask in dl_va:
                bsz = x1.shape[0]
                x0 = torch.randn(x1.shape, generator=va_gen).to(device)
                t = torch.rand((bsz,), generator=va_gen).to(device)
                x1, feats, mask = x1.to(device), feats.to(device), mask.to(device)
                t_v = t[:, None, None, None]
                x_t = (1.0 - t_v) * x0 + t_v * x1
                target_v = x1 - x0
                pred_v = ema_model(x_t, t, feats, mask)
                va_loss_sum += float(F.mse_loss(pred_v, target_v).item()) * bsz
                va_n += bsz

        tr_loss = tr_loss_sum / len(dl_tr)
        va_loss = va_loss_sum / va_n
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_cfm_mse": va_loss})
        if va_loss < best_val:
            best_val = va_loss
            best_ema_state = copy.deepcopy(ema_model.state_dict())
        if epoch == 1 or epoch % 4 == 0 or epoch == epochs:
            elapsed = time.perf_counter() - t0
            print(
                f"  [ot-cfm] ep {epoch:3d}/{epochs} | tr={tr_loss:.4f} | "
                f"val_mse={va_loss:.4f} | lr={cur_lr:.2e} | {elapsed:.1f}s"
            )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": "ot_cfm",
            "config": {
                "grid_size": grid_size,
                "k_max": k_max,
                "base_channels": base_channels,
                "ch_mults": list(ch_mults),
            },
            "state_dict": best_ema_state or ema_model.state_dict(),
            "raw_state_dict": model.state_dict(),
            "history": history,
            "n_params": n_params,
            "best_val_mse": best_val,
            "train_seconds": time.perf_counter() - t0,
        },
        out_p,
    )
    meta_p = out_p.with_suffix(".json")
    meta_p.write_text(
        json.dumps(
            {
                "best_val_mse": best_val,
                "n_params": n_params,
                "epochs": epochs,
                "train_seconds": time.perf_counter() - t0,
                "history": history,
            },
            indent=2,
        )
    )
    return {"path": str(out_p), "best_val_mse": best_val, "n_params": n_params, "history": history}


def load_model(ckpt_path: str | Path, device: torch.device | None = None) -> tuple[nn.Module, dict[str, Any]]:
    dev = device or pick_device("auto")
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg = ckpt["config"]
    if ckpt["model_type"] == "detnet":
        model: nn.Module = DeterministicDrumNet(
            grid_size=cfg["grid_size"],
            k_max=cfg["k_max"],
            base_channels=cfg["base_channels"],
        ).to(dev)
    elif ckpt["model_type"] == "ot_cfm":
        model = ConditionalFlowUNet(
            grid_size=cfg["grid_size"],
            k_max=cfg["k_max"],
            base_channels=cfg["base_channels"],
            ch_mults=tuple(cfg.get("ch_mults", [1, 2, 3, 4])),
        ).to(dev)
    else:
        raise ValueError(f"Unknown model_type: {ckpt['model_type']!r}")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
