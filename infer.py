#!/usr/bin/env python
"""Generate CodaBench test-results JSON."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cellseg.prediction import predict_test_folder
from cellseg.model import build_model


def _parse_scales(value: str) -> tuple[float, ...]:
    if not value:
        return (1.0,)
    return tuple(float(part) for part in value.split(",") if part)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/final.pt"))
    parser.add_argument("--test-dir", type=Path, default=Path("dataset/test_release"))
    parser.add_argument("--mapping", type=Path, default=Path("dataset/test_image_name_to_ids.json"))
    parser.add_argument("--output", type=Path, default=Path("submissions/test-results.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--backbone", choices=("resnet50", "resnet101"), default="resnet50")
    parser.add_argument("--model-score-thresh", type=float, default=0.02)
    parser.add_argument("--mask-head-layers", type=int, default=4)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--score-floor", type=float, default=0.02)
    parser.add_argument("--mask-thresh", type=float, default=0.65)
    parser.add_argument("--edge-margin", type=int, default=24)
    parser.add_argument("--edge-score-factor", type=float, default=0.60)
    parser.add_argument("--nms-thresh", type=float, default=0.45)
    parser.add_argument("--max-detections", type=int, default=1500)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--tta-scales", type=_parse_scales, default=(1.0,))
    parser.add_argument("--nms-method", choices=("hard", "soft"), default="hard")
    parser.add_argument("--soft-nms-sigma", type=float, default=0.50)
    parser.add_argument("--soft-nms-min-score", type=float, default=0.001)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_model(
        backbone_name=args.backbone,
        min_size=512,
        max_size=1024,
        score_thresh=args.model_score_thresh,
        mask_head_layers=args.mask_head_layers,
    ).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    results = predict_test_folder(
        model=model,
        test_dir=args.test_dir,
        mapping_path=args.mapping,
        output_path=args.output,
        device=device,
        tile_size=args.tile_size,
        overlap=args.overlap,
        score_floor=args.score_floor,
        mask_thresh=args.mask_thresh,
        edge_margin=args.edge_margin,
        edge_score_factor=args.edge_score_factor,
        nms_thresh=args.nms_thresh,
        max_detections=args.max_detections,
        use_tta=args.tta,
        tta_scales=args.tta_scales,
        nms_method=args.nms_method,
        soft_nms_sigma=args.soft_nms_sigma,
        soft_nms_min_score=args.soft_nms_min_score,
    )
    print(f"wrote {len(results)} predictions to {args.output}")


if __name__ == "__main__":
    main()
