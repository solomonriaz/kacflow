"""Parallel synthetic drum dataset generator, PyTorch Dataset, and spectral-collision miner."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from kacflow.geometry import (
    ID_FAMILIES,
    OOD_FAMILIES,
    GridSpec,
    o2_aligned_iou,
    sample_drum,
)
from kacflow.models import encode_sdf
from kacflow.spectral import build_spectral_features, solve_gfck_eigenvalues


def _generate_one(args: tuple[str, int, int, int]) -> dict[str, Any] | None:
    """Worker generating a single drum SDF and solving its Dirichlet spectrum."""
    family, seed, grid_n, k_max = args
    rng = np.random.default_rng(seed)
    grid = GridSpec(n=grid_n)
    try:
        drum = sample_drum(family, rng, grid)
        evals = solve_gfck_eigenvalues(drum.sdf, grid.dx, k=k_max, tol=1e-6)
        if not np.all(np.isfinite(evals)) or np.any(evals <= 0.0):
            return None
        return {
            "sdf": drum.sdf.astype(np.float16),
            "eigenvalues": evals.astype(np.float32),
            "family": drum.family,
            "genus": np.int8(drum.genus),
            "area": np.float32(drum.area),
            "perimeter": np.float32(drum.perimeter),
            "isoperimetric": np.float32(drum.isoperimetric),
        }
    except Exception:
        return None


def generate_split(
    family_counts: dict[str, int],
    grid_n: int = 64,
    k_max: int = 32,
    seed: int = 42,
    max_workers: int | None = None,
) -> dict[str, np.ndarray]:
    """Generate a split of drums and exact GFCK eigenvalues in parallel."""
    rng = np.random.default_rng(seed)
    tasks: list[tuple[str, int, int, int]] = []
    for fam, count in family_counts.items():
        # Oversample by 4% to account for rare solver rejections; trim to exact count.
        n_try = int(np.ceil(count * 1.04)) + 2
        seeds = rng.integers(0, 2**31 - 1, size=n_try)
        for s in seeds:
            tasks.append((fam, int(s), grid_n, k_max))

    workers = max_workers or max(1, (os.cpu_count() or 4) - 1)
    by_fam: dict[str, list[dict[str, Any]]] = {f: [] for f in family_counts}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_generate_one, tasks, chunksize=16):
            if res is None:
                continue
            fam = res["family"]
            if len(by_fam[fam]) < family_counts[fam]:
                by_fam[fam].append(res)

    items: list[dict[str, Any]] = []
    for fam in family_counts:
        items.extend(by_fam[fam])
    rng.shuffle(items)

    return {
        "sdfs": np.stack([it["sdf"].astype(np.float32) for it in items], axis=0),
        "eigenvalues": np.stack([it["eigenvalues"] for it in items], axis=0),
        "families": np.array([it["family"] for it in items]),
        "genera": np.array([it["genus"] for it in items], dtype=np.int32),
        "areas": np.array([it["area"] for it in items], dtype=np.float32),
        "perimeters": np.array([it["perimeter"] for it in items], dtype=np.float32),
        "isoperimetric": np.array([it["isoperimetric"] for it in items], dtype=np.float32),
    }


def build_and_save_dataset(
    out_dir: str | Path,
    n_train_per_family: int = 2000,
    n_val_per_family: int = 120,
    n_test_per_family: int = 150,
    n_ood_per_family: int = 100,
    grid_n: int = 64,
    k_max: int = 32,
    seed: int = 42,
    max_workers: int | None = None,
) -> dict[str, Path]:
    """Generate and save train / val / id_test / ood_test splits as compressed .npz files."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    specs = {
        "train": ({f: n_train_per_family for f in ID_FAMILIES}, seed),
        "val": ({f: n_val_per_family for f in ID_FAMILIES}, seed + 10_000),
        "id_test": ({f: n_test_per_family for f in ID_FAMILIES}, seed + 20_000),
        "ood_test": ({f: n_ood_per_family for f in OOD_FAMILIES}, seed + 30_000),
    }
    for name, (counts, s) in specs.items():
        data = generate_split(counts, grid_n=grid_n, k_max=k_max, seed=s, max_workers=max_workers)
        p = out / f"{name}.npz"
        np.savez_compressed(p, **data)
        paths[name] = p
        print(
            f"[data] saved {name}: {data['sdfs'].shape[0]} drums "
            f"({p.stat().st_size / 1e6:.1f} MB)"
        )
    return paths


def load_split(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


@dataclass
class SpectralDrumDataset(Dataset):
    """PyTorch dataset returning scaled SDFs and variable-K masked spectral features."""

    sdfs: np.ndarray  # (N, H, W) float32
    eigenvalues: np.ndarray  # (N, K_max) float32
    k_max: int = 32
    variable_k: bool = True
    min_k: int = 5
    full_k_prob: float = 0.35
    # Precompute all full features for speed.
    _full_feats: np.ndarray | None = None

    def __post_init__(self) -> None:
        self._sdfs_scaled = encode_sdf(self.sdfs.astype(np.float32))
        self._full_feats = np.stack(
            [build_spectral_features(ev, k_max=self.k_max) for ev in self.eigenvalues],
            axis=0,
        )

    def __len__(self) -> int:
        return int(self.sdfs.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sdf = torch.from_numpy(self._sdfs_scaled[idx]).unsqueeze(0)  # (1, H, W)
        assert self._full_feats is not None
        if not self.variable_k:
            feats = torch.from_numpy(self._full_feats[idx])
            mask = torch.ones(self.k_max, dtype=torch.bool)
            return sdf, feats, mask

        # Sample overtone truncation K: with probability full_k_prob observe all K_max modes,
        # otherwise sample K uniformly in [min_k, K_max].
        if np.random.random() < self.full_k_prob:
            k_obs = self.k_max
        else:
            k_obs = int(np.random.randint(self.min_k, self.k_max + 1))

        feats_np = self._full_feats[idx].copy()
        if k_obs < self.k_max:
            feats_np[k_obs:, :] = 0.0
        mask_np = np.zeros(self.k_max, dtype=bool)
        mask_np[:k_obs] = True
        return sdf, torch.from_numpy(feats_np), torch.from_numpy(mask_np)


def mine_near_isospectral_collisions(
    eigenvalues: np.ndarray,
    sdfs: np.ndarray,
    families: np.ndarray,
    k_use: int = 24,
    n_candidates: int = 250,
    top_n: int = 12,
    same_family_only: bool = False,
    genera: np.ndarray | None = None,
    isoperimetric: np.ndarray | None = None,
    max_iso: float = 0.90,
) -> list[dict[str, Any]]:
    """Find empirical near-isospectral non-congruent drum pairs in a dataset.

    Excludes trivial near-circles (iso >= max_iso), searches both general non-circular
    neighbors and cross-topology (genus-1 vs genus-0) collisions, and ranks pairs by
    ambiguity score = (1 - O(2)_IoU) / max(mean_rel_spectral_diff, 1e-4).
    """
    from scipy.spatial import cKDTree

    lam = np.maximum(eigenvalues[:, :k_use].astype(np.float64), 1e-8)
    if isoperimetric is not None:
        pool = np.nonzero(isoperimetric < max_iso)[0]
    else:
        pool = np.arange(lam.shape[0])

    log_lam = np.log(lam[pool])
    tree = cKDTree(log_lam)
    _, nbrs = tree.query(log_lam, k=min(16, len(pool)))

    raw_pairs: list[tuple[float, int, int]] = []
    seen: set[tuple[int, int]] = set()
    for a in range(len(pool)):
        i = int(pool[a])
        for j_pos in range(1, nbrs.shape[1]):
            j = int(pool[nbrs[a, j_pos]])
            if j <= i:
                continue
            if same_family_only and families[i] != families[j]:
                continue
            key = (i, j)
            if key in seen:
                continue
            seen.add(key)
            rel_diff = float(np.mean(np.abs(lam[i] - lam[j]) / lam[i]))
            if rel_diff < 0.025:
                raw_pairs.append((rel_diff, i, j))

    raw_pairs.sort(key=lambda x: x[0])
    # Sample evenly across top-2000 close pairs so we don't only inspect near-identical twins.
    cap = min(len(raw_pairs), 2000)
    stride = max(1, cap // max(1, n_candidates))
    probe_pairs = raw_pairs[:cap:stride][:n_candidates]

    # Always add closest cross-topology (genus 1 vs genus 0) pairs!
    if genera is not None:
        g1 = np.nonzero(genera == 1)[0]
        g0 = np.nonzero(genera == 0)[0]
        if len(g1) > 0 and len(g0) > 0:
            t0 = cKDTree(np.log(lam[g0]))
            _, nb0 = t0.query(np.log(lam[g1]), k=1)
            rel_g = np.mean(np.abs(lam[g1] - lam[g0[nb0]]) / lam[g1], axis=1)
            for idx_g in np.argsort(rel_g)[:40]:
                i = int(g1[idx_g])
                j = int(g0[nb0[idx_g]])
                key = (min(i, j), max(i, j))
                if key not in seen:
                    seen.add(key)
                    probe_pairs.append((float(rel_g[idx_g]), key[0], key[1]))

    scored: list[dict[str, Any]] = []
    for rel_diff, i, j in probe_pairs:
        iou, ang, flip = o2_aligned_iou(sdfs[i], sdfs[j], n_angles=36)
        shape_gap = 1.0 - iou
        max_rel = float(np.max(np.abs(lam[i] - lam[j]) / lam[i]))
        if shape_gap < 0.18:
            continue
        score = shape_gap / max(rel_diff, 1e-4)
        scored.append(
            {
                "i": i,
                "j": j,
                "family_i": str(families[i]),
                "family_j": str(families[j]),
                "cross_topology": bool(genera is not None and int(genera[i]) != int(genera[j])),
                "mean_rel_spec_diff": rel_diff,
                "max_rel_spec_diff": max_rel,
                "o2_iou": iou,
                "shape_gap": shape_gap,
                "collision_score": score,
                "angle_deg": float(np.degrees(ang)),
                "flip": bool(flip),
            }
        )
    scored.sort(key=lambda d: d["collision_score"], reverse=True)
    # Return diverse mix: top general collisions plus best cross-topology collisions.
    cross_top = [d for d in scored if d["cross_topology"]]
    general = [d for d in scored if not d["cross_topology"]]
    selected = (cross_top[: top_n // 2] + general[: top_n - len(cross_top[: top_n // 2])])
    if len(selected) < top_n:
        rest = [d for d in scored if d not in selected]
        selected.extend(rest[: top_n - len(selected)])
    selected.sort(key=lambda d: d["collision_score"], reverse=True)
    return selected[:top_n]
