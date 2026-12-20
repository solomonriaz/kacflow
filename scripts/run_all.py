"""End-to-end reproducible experiment pipeline for kacflow."""

from __future__ import annotations

from pathlib import Path

import yaml

from kacflow.data import build_and_save_dataset
from kacflow.evaluate import run_full_benchmark
from kacflow.train import train_deterministic, train_flow_matching
from kacflow.viz import generate_all_assets


def main() -> None:
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text())
    data_dir = Path("data")
    art_dir = Path("artifacts")
    res_json = Path("results/benchmark.json")
    assets_dir = Path("assets")

    if not (data_dir / "train.npz").exists():
        build_and_save_dataset(
            data_dir,
            n_train_per_family=cfg["data"]["n_train_per_family"],
            n_val_per_family=cfg["data"]["n_val_per_family"],
            n_test_per_family=cfg["data"]["n_test_per_family"],
            n_ood_per_family=cfg["data"]["n_ood_per_family"],
            grid_n=cfg["grid_n"],
            k_max=cfg["k_max"],
            seed=cfg["seed"],
        )

    det_ckpt = art_dir / "detnet.pt"
    if not det_ckpt.exists():
        train_deterministic(
            data_dir,
            det_ckpt,
            epochs=cfg["detnet"]["epochs"],
            batch_size=cfg["detnet"]["batch_size"],
            lr=cfg["detnet"]["lr"],
            base_channels=cfg["detnet"]["base_channels"],
            k_max=cfg["k_max"],
            seed=cfg["seed"],
        )

    flow_ckpt = art_dir / "ot_cfm.pt"
    if not flow_ckpt.exists():
        train_flow_matching(
            data_dir,
            flow_ckpt,
            epochs=cfg["ot_cfm"]["epochs"],
            batch_size=cfg["ot_cfm"]["batch_size"],
            lr=cfg["ot_cfm"]["lr"],
            base_channels=cfg["ot_cfm"]["base_channels"],
            ch_mults=tuple(cfg["ot_cfm"]["ch_mults"]),
            k_max=cfg["k_max"],
            cfg_drop_prob=cfg["ot_cfm"]["cfg_drop_prob"],
            ema_decay=cfg["ot_cfm"]["ema_decay"],
            boundary_boost=cfg["ot_cfm"]["boundary_boost"],
            seed=cfg["seed"],
        )

    run_full_benchmark(
        data_dir,
        det_ckpt,
        flow_ckpt,
        res_json,
        cfg_scale=cfg["sampling"]["cfg_scale"],
        n_steps=cfg["sampling"]["n_steps"],
        post_refine_iters=cfg["sampling"]["post_refine_iters"],
    )
    generate_all_assets(data_dir, det_ckpt, flow_ckpt, res_json, assets_dir)


if __name__ == "__main__":
    main()
