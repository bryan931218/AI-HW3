"""COCO AP50 evaluation for the medical cell validation split."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from cellseg.data import CLASS_IDS, load_class_masks, read_tiff_image
from cellseg.prediction import predict_image, records_to_coco_results


def _encode_mask(mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def build_coco_gt(records: list[dict], image_ids: list[str]) -> dict:
    """Build COCO ground truth for selected training records."""

    id_set = set(image_ids)
    images = []
    annotations = []
    ann_id = 1
    for image_index, record in enumerate(r for r in records if r["id"] in id_set):
        image_id = image_index + 1
        height, width = int(record["height"]), int(record["width"])
        images.append(
            {
                "id": image_id,
                "file_name": f"{record['id']}.tif",
                "height": height,
                "width": width,
                "record_id": record["id"],
            }
        )
        class_masks = load_class_masks(Path(record["image_dir"]), (height, width))
        for obj in record["objects"]:
            class_mask = class_masks.get(obj["class_id"])
            if class_mask is None:
                continue
            mask = class_mask == obj["instance_id"]
            if not mask.any():
                continue
            x1, y1, x2, y2 = obj["bbox"]
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": int(obj["class_id"]),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "area": float(mask.sum()),
                    "iscrowd": 0,
                    "segmentation": _encode_mask(mask),
                }
            )
            ann_id += 1
    return {
        "info": {"description": "medical cell validation"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": cid, "name": f"class{cid}"} for cid in CLASS_IDS],
    }


def evaluate_coco_dict(gt_dict: dict, results: list[dict]) -> dict[str, float]:
    """Run COCOeval and return headline metrics."""

    if not results:
        return {"segm_ap50": 0.0}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        gt_path = tmp / "gt.json"
        pred_path = tmp / "pred.json"
        gt_path.write_text(json.dumps(gt_dict), encoding="utf-8")
        pred_path.write_text(json.dumps(results), encoding="utf-8")
        coco_gt = COCO(str(gt_path))
        coco_dt = coco_gt.loadRes(str(pred_path))
        evaluator = COCOeval(coco_gt, coco_dt, iouType="segm")
        evaluator.params.iouThrs = np.array([0.50])
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        ap50 = float(evaluator.stats[0])
        return {"segm_ap50": ap50}


@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    records: list[dict],
    val_ids: list[str],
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
    output_json: Path | None = None,
) -> dict[str, float]:
    """Predict validation images and compute COCO segmentation AP50."""

    gt_dict = build_coco_gt(records, val_ids)
    record_by_id = {record["id"]: record for record in records}
    results: list[dict] = []
    for image_info in gt_dict["images"]:
        record = record_by_id[image_info["record_id"]]
        image = read_tiff_image(Path(record["image_dir"]) / "image.tif")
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
                image_id=int(image_info["id"]),
                image_shape=(int(image_info["height"]), int(image_info["width"])),
            )
        )
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(results), encoding="utf-8")
    return evaluate_coco_dict(gt_dict, results)
