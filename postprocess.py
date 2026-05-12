#!/usr/bin/env python
"""Post-process fused medical cell predictions with validation-tuned filters."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

from cellseg.ensemble import write_submission_zip


MIN_SIDE_BY_CLASS = {1: 15.0, 2: 10.0, 3: 12.0, 4: 18.0}
MIN_AREA_BY_CLASS = {3: 256.0}
MAX_AREA_BY_CLASS = {2: 600.0}
MAX_ASPECT_BY_CLASS = {3: 2.5, 4: 2.0}


def _prediction_key(item: dict) -> tuple[int, int, tuple[float, ...], str]:
    return (
        int(item["image_id"]),
        int(item["category_id"]),
        tuple(round(float(value), 3) for value in item["bbox"]),
        str(item["segmentation"]["counts"]),
    )


def _parse_source_scale(value: str) -> tuple[int, float]:
    try:
        source_index, scale = value.split(":")
        return int(source_index), float(scale)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected format source_index:scale, e.g. 1:1.6") from exc


def _load_source_index(source_paths: Iterable[Path]) -> dict[tuple[int, int, tuple[float, ...], str], int]:
    source_index: dict[tuple[int, int, tuple[float, ...], str], int] = {}
    for index, path in enumerate(source_paths):
        for item in json.loads(path.read_text(encoding="utf-8")):
            source_index.setdefault(_prediction_key(item), index)
    return source_index


def _passes_shape_filters(item: dict) -> bool:
    category_id = int(item["category_id"])
    _, _, width, height = [float(value) for value in item["bbox"]]
    if width <= 0.0 or height <= 0.0:
        return False

    area = width * height
    side = min(width, height)
    aspect = max(width / height, height / width)
    return (
        side >= MIN_SIDE_BY_CLASS.get(category_id, 0.0)
        and area >= MIN_AREA_BY_CLASS.get(category_id, 0.0)
        and area <= MAX_AREA_BY_CLASS.get(category_id, float("inf"))
        and aspect <= MAX_ASPECT_BY_CLASS.get(category_id, float("inf"))
    )


def postprocess_results(
    results: list[dict],
    source_index: dict[tuple[int, int, tuple[float, ...], str], int] | None,
    source_score_scales: dict[int, float],
    drop_source_indices: set[int],
) -> list[dict]:
    processed = []
    for item in results:
        if not _passes_shape_filters(item):
            continue

        source = source_index.get(_prediction_key(item)) if source_index is not None else None
        if source in drop_source_indices:
            continue

        output_item = dict(item)
        if source is not None:
            output_item["score"] = float(output_item["score"]) * source_score_scales.get(source, 1.0)
        processed.append(output_item)
    return processed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--zip-output", type=Path, default=None)
    parser.add_argument("--sources", type=Path, nargs="*", default=[])
    parser.add_argument("--source-score-scales", type=_parse_source_scale, nargs="*", default=[])
    parser.add_argument("--drop-source-indices", type=int, nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = json.loads(args.input.read_text(encoding="utf-8"))
    source_index = _load_source_index(args.sources) if args.sources else None
    processed = postprocess_results(
        results=results,
        source_index=source_index,
        source_score_scales=dict(args.source_score_scales),
        drop_source_indices=set(args.drop_source_indices),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(processed), encoding="utf-8")
    if args.zip_output is not None:
        write_submission_zip(args.output, args.zip_output)
    print(f"wrote {len(processed)} post-processed predictions to {args.output}")


if __name__ == "__main__":
    main()
