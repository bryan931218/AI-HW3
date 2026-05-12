"""Utilities for fusing multiple COCO-style prediction files."""

from __future__ import annotations

import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import torch
from pycocotools import mask as mask_utils
from torchvision.ops import box_iou, nms as bbox_nms


def load_results(path: Path) -> list[dict]:
    """Load one COCO result JSON file."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_results(results: list[dict], output_path: Path) -> None:
    """Write fused predictions as compact JSON."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results), encoding="utf-8")


def write_submission_zip(json_path: Path, zip_path: Path) -> None:
    """Create the CodaBench zip with the required inner file name."""

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(json_path, arcname="test-results.json")


def _bbox_xyxy(item: dict) -> list[float]:
    x, y, width, height = item["bbox"]
    return [float(x), float(y), float(x + width), float(y + height)]


def _mask_nms(items: list[dict], threshold: float) -> list[int]:
    scores = torch.tensor([float(item["score"]) for item in items], dtype=torch.float32)
    order = torch.argsort(scores, descending=True).tolist()
    rles = [item["segmentation"] for item in items]
    suppressed = [False] * len(items)
    keep: list[int] = []
    for index in order:
        if suppressed[index]:
            continue
        keep.append(index)
        rest = [idx for idx in order if not suppressed[idx] and idx != index]
        if not rest:
            continue
        ious = mask_utils.iou(
            [rles[index]],
            [rles[idx] for idx in rest],
            [0] * len(rest),
        )[0]
        for rest_index, iou in zip(rest, ious):
            if float(iou) > threshold:
                suppressed[rest_index] = True
    return keep


def _nms_indices(items: list[dict], threshold: float, nms_kind: str) -> list[int]:
    if nms_kind == "bbox":
        boxes = torch.tensor([_bbox_xyxy(item) for item in items], dtype=torch.float32)
        scores = torch.tensor([float(item["score"]) for item in items], dtype=torch.float32)
        return bbox_nms(boxes, scores, threshold).tolist()
    if nms_kind == "mask":
        return _mask_nms(items, threshold)
    raise ValueError(f"Unsupported nms_kind: {nms_kind}")


def _agreement_score(
    items: list[dict],
    keep_index: int,
    boxes: torch.Tensor,
    scores: torch.Tensor,
    agreement_iou: float,
    agreement_alpha: float,
    agreement_mode: str,
    score_cap: float | None,
) -> float:
    base_score = float(items[keep_index]["score"])
    if agreement_mode == "none" or agreement_alpha <= 0.0 or len(items) <= 1:
        return base_score

    overlaps = box_iou(boxes[keep_index].unsqueeze(0), boxes).squeeze(0)
    agreement_scores = scores[overlaps >= agreement_iou]
    if agreement_scores.numel() == 0:
        return base_score

    if agreement_mode == "avg":
        new_score = (1.0 - agreement_alpha) * base_score
        new_score += agreement_alpha * float(agreement_scores.mean())
    elif agreement_mode == "sum":
        extra_score = max(0.0, float(agreement_scores.sum()) - base_score)
        new_score = base_score + agreement_alpha * extra_score
    elif agreement_mode == "count":
        extra_count = max(0, int(agreement_scores.numel()) - 1)
        new_score = base_score * (1.0 + agreement_alpha * extra_count)
    else:
        raise ValueError(f"Unsupported agreement_mode: {agreement_mode}")

    if score_cap is not None and score_cap > 0:
        new_score = min(new_score, base_score * score_cap)
    return float(new_score)


def fuse_results(
    result_sets: Iterable[list[dict]],
    score_scales: list[float],
    class_score_scales: dict[tuple[int, int], float] | None = None,
    category_nms_thresholds: dict[int, float] | None = None,
    nms_thresh: float = 0.20,
    nms_kind: str = "bbox",
    max_detections_per_image: int = 1500,
    min_score: float = 0.0,
    agreement_mode: str = "none",
    agreement_alpha: float = 0.0,
    agreement_iou: float = 0.60,
    category_agreement_alpha: dict[int, float] | None = None,
    category_agreement_iou: dict[int, float] | None = None,
    agreement_score_cap: float | None = None,
) -> list[dict]:
    """Fuse result files with score scaling and per-image/category NMS.

    ``class_score_scales`` keys are ``(result_set_index, category_id)``.
    This makes it possible to trust one model more for specific classes.
    """

    class_score_scales = class_score_scales or {}
    category_nms_thresholds = category_nms_thresholds or {}
    category_agreement_alpha = category_agreement_alpha or {}
    category_agreement_iou = category_agreement_iou or {}
    grouped: dict[tuple[int, int], list[dict]] = defaultdict(list)
    result_sets = list(result_sets)
    if len(score_scales) != len(result_sets):
        raise ValueError("score_scales must have the same length as result_sets.")

    for set_index, (results, global_scale) in enumerate(zip(result_sets, score_scales)):
        for item in results:
            fused_item = dict(item)
            category_id = int(fused_item["category_id"])
            image_id = int(fused_item["image_id"])
            fused_item["category_id"] = category_id
            fused_item["image_id"] = image_id
            scale = global_scale * class_score_scales.get((set_index, category_id), 1.0)
            fused_item["score"] = float(fused_item["score"]) * scale
            if fused_item["score"] <= min_score:
                continue
            grouped[(image_id, category_id)].append(fused_item)

    by_image: dict[int, list[dict]] = defaultdict(list)
    for (image_id, category_id), items in grouped.items():
        if not items:
            continue
        threshold = category_nms_thresholds.get(category_id, nms_thresh)
        boxes = torch.tensor([_bbox_xyxy(item) for item in items], dtype=torch.float32)
        scores = torch.tensor([float(item["score"]) for item in items], dtype=torch.float32)
        for index in _nms_indices(items, threshold, nms_kind=nms_kind):
            item = dict(items[index])
            item["score"] = _agreement_score(
                items=items,
                keep_index=index,
                boxes=boxes,
                scores=scores,
                agreement_iou=category_agreement_iou.get(category_id, agreement_iou),
                agreement_alpha=category_agreement_alpha.get(category_id, agreement_alpha),
                agreement_mode=agreement_mode,
                score_cap=agreement_score_cap,
            )
            by_image[image_id].append(item)

    fused_results: list[dict] = []
    for image_id, items in by_image.items():
        kept = sorted(items, key=lambda item: float(item["score"]), reverse=True)
        fused_results.extend(kept[:max_detections_per_image])
    return fused_results
