"""Sliding-window inference and COCO JSON helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as mask_utils
from torchvision.ops import box_iou, nms

from cellseg.data import image_to_tensor, read_tiff_image


def _tile_origins(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    step = tile_size - overlap
    starts = list(range(0, max(1, length - tile_size + 1), step))
    final = length - tile_size
    if starts[-1] != final:
        starts.append(final)
    return starts


def _mask_bbox(mask: np.ndarray, x_offset: int, y_offset: int) -> list[float] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [
        float(xs.min() + x_offset),
        float(ys.min() + y_offset),
        float(xs.max() + x_offset + 1),
        float(ys.max() + y_offset + 1),
    ]


def _touches_internal_edge(
    bbox: list[float],
    tile_box: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    margin: int,
) -> bool:
    x1, y1, x2, y2 = bbox
    tx1, ty1, tx2, ty2 = tile_box
    height, width = image_shape
    return (
        (tx1 > 0 and x1 - tx1 < margin)
        or (ty1 > 0 and y1 - ty1 < margin)
        or (tx2 < width and tx2 - x2 < margin)
        or (ty2 < height and ty2 - y2 < margin)
    )


def _encode_full_mask(
    mask_crop: np.ndarray,
    bbox: list[float],
    image_shape: tuple[int, int],
) -> dict:
    height, width = image_shape
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1 = max(0, min(width, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height, y1))
    y2 = max(0, min(height, y2))
    full_mask = np.zeros((height, width), dtype=np.uint8)
    if x2 > x1 and y2 > y1:
        crop = mask_crop[: y2 - y1, : x2 - x1]
        full_mask[y1:y2, x1:x2] = crop.astype(np.uint8)
    rle = mask_utils.encode(np.asfortranarray(full_mask))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def _prediction_to_records(
    prediction: dict[str, torch.Tensor],
    tile_box: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    mask_thresh: float,
    edge_margin: int,
    edge_score_factor: float,
    score_floor: float,
) -> list[dict]:
    tx1, ty1, tx2, ty2 = tile_box
    masks = prediction["masks"].detach().cpu().numpy()
    boxes = prediction["boxes"].detach().cpu().numpy()
    labels = prediction["labels"].detach().cpu().numpy()
    scores = prediction["scores"].detach().cpu().numpy()
    records = []
    for mask_prob, box, label, score in zip(masks[:, 0], boxes, labels, scores):
        if float(score) < score_floor:
            continue
        mask = mask_prob >= mask_thresh
        bbox = _mask_bbox(mask, tx1, ty1)
        if bbox is None:
            continue
        tile_bbox = [
            float(box[0] + tx1),
            float(box[1] + ty1),
            float(box[2] + tx1),
            float(box[3] + ty1),
        ]
        # Prefer mask geometry, but keep the detector box if the mask is tiny.
        final_bbox = bbox if (bbox[2] > bbox[0] and bbox[3] > bbox[1]) else tile_bbox
        if (
            edge_margin > 0
            and edge_score_factor != 1.0
            and _touches_internal_edge(final_bbox, tile_box, image_shape, edge_margin)
        ):
            score = float(score) * edge_score_factor
        x1, y1, x2, y2 = [int(round(v)) for v in final_bbox]
        local_x1, local_y1 = max(0, x1 - tx1), max(0, y1 - ty1)
        local_x2, local_y2 = min(mask.shape[1], x2 - tx1), min(mask.shape[0], y2 - ty1)
        if local_x2 <= local_x1 or local_y2 <= local_y1:
            continue
        records.append(
            {
                "bbox_xyxy": final_bbox,
                "mask_crop": mask[local_y1:local_y2, local_x1:local_x2].copy(),
                "label": int(label),
                "score": float(score),
            }
        )
    return records


def _resize_image(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    tensor = torch.as_tensor(image.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)
    resized = F.interpolate(tensor, size=size, mode="bilinear", align_corners=False)
    return np.ascontiguousarray(resized.squeeze(0).byte().permute(1, 2, 0).numpy())


def _normalise_scale_factors(scale_factors: tuple[float, ...]) -> tuple[float, ...]:
    values = [1.0]
    for factor in scale_factors:
        if factor > 0 and all(abs(factor - existing) > 1e-6 for existing in values):
            values.append(float(factor))
    return tuple(values)


def _predict_tile_variants(
    model: torch.nn.Module,
    tile: np.ndarray,
    device: torch.device,
    use_tta: bool,
    scale_factors: tuple[float, ...] = (1.0,),
) -> list[dict[str, torch.Tensor]]:
    flip_variants = [(False, False, tile)]
    if use_tta:
        flip_variants.extend(
            [
                (True, False, np.ascontiguousarray(tile[:, ::-1])),
                (False, True, np.ascontiguousarray(tile[::-1, :])),
                (True, True, np.ascontiguousarray(tile[::-1, ::-1])),
            ]
        )
    predictions = []
    tile_h, tile_w = tile.shape[:2]
    for flip_x, flip_y, variant in flip_variants:
        for scale_factor in _normalise_scale_factors(scale_factors):
            if abs(scale_factor - 1.0) > 1e-6:
                scaled_h = max(1, int(round(tile_h * scale_factor)))
                scaled_w = max(1, int(round(tile_w * scale_factor)))
                model_input = _resize_image(variant, (scaled_h, scaled_w))
            else:
                scaled_h, scaled_w = tile_h, tile_w
                model_input = variant
            tensor = image_to_tensor(model_input).to(device)
            prediction = model([tensor])[0]
            boxes = prediction["boxes"].clone()
            masks = prediction["masks"]
            if abs(scale_factor - 1.0) > 1e-6:
                boxes = boxes / float(scale_factor)
                masks = F.interpolate(
                    masks,
                    size=(tile_h, tile_w),
                    mode="bilinear",
                    align_corners=False,
                )
            if flip_x or flip_y:
                if flip_x:
                    old_x1 = boxes[:, 0].clone()
                    old_x2 = boxes[:, 2].clone()
                    boxes[:, 0] = tile_w - old_x2
                    boxes[:, 2] = tile_w - old_x1
                    masks = torch.flip(masks, dims=(-1,))
                if flip_y:
                    old_y1 = boxes[:, 1].clone()
                    old_y2 = boxes[:, 3].clone()
                    boxes[:, 1] = tile_h - old_y2
                    boxes[:, 3] = tile_h - old_y1
                    masks = torch.flip(masks, dims=(-2,))
            boxes[:, 0::2].clamp_(min=0, max=tile_w)
            boxes[:, 1::2].clamp_(min=0, max=tile_h)
            prediction = dict(prediction)
            prediction["boxes"] = boxes
            prediction["masks"] = masks
            predictions.append(prediction)
    return predictions


def _soft_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    sigma: float,
    min_score: float,
) -> tuple[list[int], list[float]]:
    """Gaussian soft-NMS returning original indices and decayed scores."""

    remaining = torch.arange(boxes.shape[0], dtype=torch.long)
    working_scores = scores.clone()
    keep: list[int] = []
    keep_scores: list[float] = []
    while remaining.numel() > 0:
        best_position = int(torch.argmax(working_scores).item())
        best_index = int(remaining[best_position].item())
        best_score = float(working_scores[best_position].item())
        if best_score < min_score:
            break
        keep.append(best_index)
        keep_scores.append(best_score)
        if remaining.numel() == 1:
            break
        best_box = boxes[best_index].unsqueeze(0)
        other_positions = torch.arange(remaining.numel()) != best_position
        other_indices = remaining[other_positions]
        other_scores = working_scores[other_positions]
        overlaps = box_iou(best_box, boxes[other_indices]).squeeze(0)
        decayed_scores = other_scores * torch.exp(-((overlaps * overlaps) / sigma))
        score_keep = decayed_scores >= min_score
        remaining = other_indices[score_keep]
        working_scores = decayed_scores[score_keep]
    return keep, keep_scores


@torch.inference_mode()
def predict_image(
    model: torch.nn.Module,
    image: np.ndarray,
    device: torch.device,
    tile_size: int = 512,
    overlap: int = 64,
    score_floor: float = 0.02,
    mask_thresh: float = 0.65,
    edge_margin: int = 24,
    edge_score_factor: float = 0.60,
    nms_thresh: float = 0.45,
    max_detections: int = 1500,
    use_tta: bool = False,
    tta_scales: tuple[float, ...] = (1.0,),
    nms_method: str = "hard",
    soft_nms_sigma: float = 0.50,
    soft_nms_min_score: float = 0.001,
) -> list[dict]:
    """Predict one full image with overlapping tiles and per-class NMS."""

    model.eval()
    height, width = image.shape[:2]
    records: list[dict] = []
    x_starts = _tile_origins(width, tile_size, overlap)
    y_starts = _tile_origins(height, tile_size, overlap)
    for y1 in y_starts:
        for x1 in x_starts:
            x2 = min(width, x1 + tile_size)
            y2 = min(height, y1 + tile_size)
            tile = image[y1:y2, x1:x2]
            predictions = _predict_tile_variants(model, tile, device, use_tta, tta_scales)
            for prediction in predictions:
                records.extend(
                    _prediction_to_records(
                        prediction=prediction,
                        tile_box=(x1, y1, x2, y2),
                        image_shape=(height, width),
                        mask_thresh=mask_thresh,
                        edge_margin=edge_margin,
                        edge_score_factor=edge_score_factor,
                        score_floor=score_floor,
                    )
                )
    if not records:
        return []
    keep_indices = []
    for class_id in sorted({record["label"] for record in records}):
        indices = [i for i, record in enumerate(records) if record["label"] == class_id]
        boxes = torch.tensor([records[i]["bbox_xyxy"] for i in indices], dtype=torch.float32)
        scores = torch.tensor([records[i]["score"] for i in indices], dtype=torch.float32)
        if nms_method == "hard":
            kept = nms(boxes, scores, nms_thresh).tolist()
            keep_indices.extend(indices[i] for i in kept)
        elif nms_method == "soft":
            kept, decayed_scores = _soft_nms(
                boxes=boxes,
                scores=scores,
                sigma=soft_nms_sigma,
                min_score=soft_nms_min_score,
            )
            for local_index, decayed_score in zip(kept, decayed_scores):
                records[indices[local_index]]["score"] = decayed_score
                keep_indices.append(indices[local_index])
        else:
            raise ValueError(f"Unsupported nms_method: {nms_method}")
    keep_indices.sort(key=lambda i: records[i]["score"], reverse=True)
    return [records[i] for i in keep_indices[:max_detections]]


def records_to_coco_results(
    records: list[dict],
    image_id: int,
    image_shape: tuple[int, int],
) -> list[dict]:
    """Convert internal prediction records to CodaBench COCO result items."""

    results = []
    for record in records:
        x1, y1, x2, y2 = record["bbox_xyxy"]
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        if width <= 0 or height <= 0:
            continue
        segmentation = _encode_full_mask(record["mask_crop"], record["bbox_xyxy"], image_shape)
        results.append(
            {
                "image_id": int(image_id),
                "bbox": [float(x1), float(y1), float(width), float(height)],
                "score": float(record["score"]),
                "category_id": int(record["label"]),
                "segmentation": segmentation,
            }
        )
    return results


def load_test_mapping(mapping_path: Path) -> list[dict]:
    return json.loads(Path(mapping_path).read_text(encoding="utf-8"))


@torch.inference_mode()
def predict_test_folder(
    model: torch.nn.Module,
    test_dir: Path,
    mapping_path: Path,
    output_path: Path,
    device: torch.device,
    tile_size: int = 512,
    overlap: int = 64,
    score_floor: float = 0.02,
    mask_thresh: float = 0.65,
    edge_margin: int = 24,
    edge_score_factor: float = 0.60,
    nms_thresh: float = 0.45,
    max_detections: int = 1500,
    use_tta: bool = False,
    tta_scales: tuple[float, ...] = (1.0,),
    nms_method: str = "hard",
    soft_nms_sigma: float = 0.50,
    soft_nms_min_score: float = 0.001,
) -> list[dict]:
    """Run inference for all test images and write the required JSON file."""

    results: list[dict] = []
    mapping = load_test_mapping(mapping_path)
    for item in mapping:
        image_path = Path(test_dir) / item["file_name"]
        image = read_tiff_image(image_path)
        predictions = predict_image(
            model=model,
            image=image,
            device=device,
            tile_size=tile_size,
            overlap=overlap,
            score_floor=score_floor,
            mask_thresh=mask_thresh,
            edge_margin=edge_margin,
            edge_score_factor=edge_score_factor,
            nms_thresh=nms_thresh,
            max_detections=max_detections,
            use_tta=use_tta,
            tta_scales=tta_scales,
            nms_method=nms_method,
            soft_nms_sigma=soft_nms_sigma,
            soft_nms_min_score=soft_nms_min_score,
        )
        results.extend(
            records_to_coco_results(
                records=predictions,
                image_id=int(item["id"]),
                image_shape=(int(item["height"]), int(item["width"])),
            )
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results), encoding="utf-8")
    return results
