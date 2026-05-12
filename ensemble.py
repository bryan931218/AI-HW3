#!/usr/bin/env python
"""Fuse multiple medical cell prediction JSON files into one submission."""

from __future__ import annotations

import argparse
from pathlib import Path

from cellseg.ensemble import fuse_results, load_results, save_results, write_submission_zip


def _parse_class_score_scale(value: str) -> tuple[tuple[int, int], float]:
    try:
        set_index, category_id, scale = value.split(":")
        return (int(set_index), int(category_id)), float(scale)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected format result_index:category_id:scale, e.g. 1:2:1.40"
        ) from exc


def _parse_category_nms(value: str) -> tuple[int, float]:
    try:
        category_id, threshold = value.split(":")
        return int(category_id), float(threshold)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected format category_id:threshold, e.g. 2:0.08"
        ) from exc


def _parse_category_float(value: str) -> tuple[int, float]:
    try:
        category_id, number = value.split(":")
        return int(category_id), float(number)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected format category_id:value, e.g. 4:0.80"
        ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("submissions/test-results.json"))
    parser.add_argument("--zip-output", type=Path, default=Path("submissions/test-results.zip"))
    parser.add_argument("--score-scales", type=float, nargs="+", default=None)
    parser.add_argument("--class-score-scales", type=_parse_class_score_scale, nargs="*", default=[])
    parser.add_argument("--category-nms", type=_parse_category_nms, nargs="*", default=[])
    parser.add_argument("--nms-thresh", type=float, default=0.20)
    parser.add_argument("--nms-kind", choices=("bbox", "mask"), default="bbox")
    parser.add_argument("--max-detections", type=int, default=1500)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--agreement-mode", choices=("none", "avg", "sum", "count"), default="none")
    parser.add_argument("--agreement-alpha", type=float, default=0.0)
    parser.add_argument("--agreement-iou", type=float, default=0.60)
    parser.add_argument("--category-agreement-alpha", type=_parse_category_float, nargs="*", default=[])
    parser.add_argument("--category-agreement-iou", type=_parse_category_float, nargs="*", default=[])
    parser.add_argument("--agreement-score-cap", type=float, default=None)
    parser.add_argument("--no-zip", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_sets = [load_results(path) for path in args.inputs]
    score_scales = args.score_scales or [1.0] * len(result_sets)
    class_score_scales = dict(args.class_score_scales)
    category_nms = dict(args.category_nms)
    fused = fuse_results(
        result_sets=result_sets,
        score_scales=score_scales,
        class_score_scales=class_score_scales,
        category_nms_thresholds=category_nms,
        nms_thresh=args.nms_thresh,
        nms_kind=args.nms_kind,
        max_detections_per_image=args.max_detections,
        min_score=args.min_score,
        agreement_mode=args.agreement_mode,
        agreement_alpha=args.agreement_alpha,
        agreement_iou=args.agreement_iou,
        category_agreement_alpha=dict(args.category_agreement_alpha),
        category_agreement_iou=dict(args.category_agreement_iou),
        agreement_score_cap=args.agreement_score_cap,
    )
    save_results(fused, args.output)
    if not args.no_zip:
        write_submission_zip(args.output, args.zip_output)
    print(f"wrote {len(fused)} fused predictions to {args.output}")


if __name__ == "__main__":
    main()
