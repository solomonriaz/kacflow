"""Command-line interface for kacflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from kacflow.data import build_and_save_dataset
from kacflow.evaluate import run_full_benchmark, verify_pde_suite
from kacflow.geometry import GridSpec, count_topology, make_preset_drum, o2_aligned_iou
from kacflow.guidance import analyze_posterior_modes, evaluate_spectral_error, sample_hf_cfm
from kacflow.models import ConditionalFlowUNet
from kacflow.spectral import build_spectral_features, fit_weyl_law, solve_gfck_dirichlet
from kacflow.train import load_model, pick_device, train_deterministic, train_flow_matching
from kacflow.viz import generate_all_assets


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="kacflow",
        description="Inverse spectral geometry ('hearing the shape of a drum') with OT-CFM and Hellmann-Feynman guidance.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify-pde", help="Verify GFCK, P2 FEM, Hellmann-Feynman gradients, and GWW theorems.")
    p_ver.add_argument("--out", type=str, default=None)

    p_gen = sub.add_parser("generate-data", help="Generate parallel synthetic drum dataset.")
    p_gen.add_argument("--out-dir", default="data")
    p_gen.add_argument("--train-per-family", type=int, default=2000)
    p_gen.add_argument("--val-per-family", type=int, default=120)
    p_gen.add_argument("--test-per-family", type=int, default=150)
    p_gen.add_argument("--ood-per-family", type=int, default=100)
    p_gen.add_argument("--grid-n", type=int, default=64)
    p_gen.add_argument("--k-max", type=int, default=32)
    p_gen.add_argument("--seed", type=int, default=42)

    p_tr = sub.add_parser("train", help="Train DeterministicDrumNet or ConditionalFlowUNet (OT-CFM).")
    p_tr.add_argument("--model", choices=["detnet", "ot_cfm", "both"], default="both")
    p_tr.add_argument("--data-dir", default="data")
    p_tr.add_argument("--artifacts-dir", default="artifacts")
    p_tr.add_argument("--detnet-epochs", type=int, default=30)
    p_tr.add_argument("--flow-epochs", type=int, default=40)
    p_tr.add_argument("--batch-size", type=int, default=64)
    p_tr.add_argument("--seed", type=int, default=42)

    p_bm = sub.add_parser("benchmark", help="Run full reproducible benchmark suite.")
    p_bm.add_argument("--data-dir", default="data")
    p_bm.add_argument("--detnet-ckpt", default="artifacts/detnet.pt")
    p_bm.add_argument("--flow-ckpt", default="artifacts/ot_cfm.pt")
    p_bm.add_argument("--out-json", default="results/benchmark.json")

    p_pl = sub.add_parser("plot", help="Render publication-grade figures and animated GIF.")
    p_pl.add_argument("--data-dir", default="data")
    p_pl.add_argument("--detnet-ckpt", default="artifacts/detnet.pt")
    p_pl.add_argument("--flow-ckpt", default="artifacts/ot_cfm.pt")
    p_pl.add_argument("--report-json", default="results/benchmark.json")
    p_pl.add_argument("--assets-dir", default="assets")

    p_rec = sub.add_parser("reconstruct", help="Reconstruct a preset drum from its Dirichlet spectrum.")
    p_rec.add_argument(
        "--preset",
        choices=["circle", "square", "rectangle_2x1", "right_isosceles_triangle", "annulus", "l_shape", "dumbbell", "gww_a", "gww_b"],
        default="gww_a",
    )
    p_rec.add_argument("--flow-ckpt", default="artifacts/ot_cfm.pt")
    p_rec.add_argument("--overtones", type=int, default=32)
    p_rec.add_argument("--samples", type=int, default=4)
    p_rec.add_argument("--refine-iters", type=int, default=30)
    p_rec.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)

    if args.cmd == "verify-pde":
        rep = verify_pde_suite()
        text = json.dumps(rep, indent=2)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text)
            print(f"Wrote {args.out}")
        else:
            print(text)
    elif args.cmd == "generate-data":
        build_and_save_dataset(
            args.out_dir,
            n_train_per_family=args.train_per_family,
            n_val_per_family=args.val_per_family,
            n_test_per_family=args.test_per_family,
            n_ood_per_family=args.ood_per_family,
            grid_n=args.grid_n,
            k_max=args.k_max,
            seed=args.seed,
        )
    elif args.cmd == "train":
        if args.model in ("detnet", "both"):
            train_deterministic(
                args.data_dir,
                Path(args.artifacts_dir) / "detnet.pt",
                epochs=args.detnet_epochs,
                batch_size=args.batch_size,
                seed=args.seed,
            )
        if args.model in ("ot_cfm", "both"):
            train_flow_matching(
                args.data_dir,
                Path(args.artifacts_dir) / "ot_cfm.pt",
                epochs=args.flow_epochs,
                batch_size=args.batch_size,
                seed=args.seed,
            )
    elif args.cmd == "benchmark":
        run_full_benchmark(
            args.data_dir,
            args.detnet_ckpt,
            args.flow_ckpt,
            args.out_json,
        )
    elif args.cmd == "plot":
        generate_all_assets(
            args.data_dir,
            args.detnet_ckpt,
            args.flow_ckpt,
            args.report_json,
            args.assets_dir,
        )
    elif args.cmd == "reconstruct":
        device = pick_device("auto")
        grid = GridSpec(n=64)
        drum = make_preset_drum(args.preset, grid)
        ev = solve_gfck_dirichlet(drum.sdf, grid.dx, k=args.overtones, return_evecs=False).eigenvalues
        weyl = fit_weyl_law(ev)
        print(
            f"Target={args.preset} | area={drum.area:.3f} (Weyl {weyl.area:.3f}) | "
            f"perim={drum.perimeter:.3f} (Weyl {weyl.perimeter:.3f}) | genus={drum.genus}"
        )
        flownet, ckpt = load_model(args.flow_ckpt, device=device)
        assert isinstance(flownet, ConditionalFlowUNet)
        k_max = int(ckpt["config"]["k_max"])
        feat = build_spectral_features(ev, k_max=k_max)
        feats_t = torch.from_numpy(np.repeat(feat[None], args.samples, axis=0)).to(device)
        mask_t = torch.zeros((args.samples, k_max), dtype=torch.bool, device=device)
        mask_t[:, : min(args.overtones, k_max)] = True
        preds = sample_hf_cfm(
            flownet,
            feats_t,
            mask_t,
            ev,
            grid,
            n_steps=32,
            cfg_scale=1.5,
            post_refine_iters=args.refine_iters,
            seed=args.seed,
        )
        for i in range(args.samples):
            iou, _, _ = o2_aligned_iou(preds[i], drum.sdf, n_angles=36)
            mr, mx, _ = evaluate_spectral_error(preds[i], ev, grid)
            _, holes = count_topology(preds[i])
            print(f"  sample #{i+1}: O(2)-IoU={iou:.3f} | mean_spec_err={mr*100:.2f}% | max={mx*100:.2f}% | holes={holes}")
        if args.samples > 1:
            mode_info = analyze_posterior_modes(preds, ev, grid)
            print(f"  posterior diversity={mode_info['diversity']:.3f} | distinct modes={mode_info['n_modes']}")


if __name__ == "__main__":
    main()
