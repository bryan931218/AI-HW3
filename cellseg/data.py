"""Dataset and TIFF/mask utilities for medical cell segmentation."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import tifffile
import torch
from scipy import ndimage
from torch.utils.data import Dataset


CLASS_IDS = (1, 2, 3, 4)
IMAGE_EXT = ".tif"


@dataclass(frozen=True)
class Crop:
    """Pixel crop box in xyxy format."""

    x1: int
    y1: int
    x2: int
    y2: int


def read_tiff_image(path: Path) -> np.ndarray:
    """Read an RGB image from TIFF, dropping alpha or extra channels."""

    image = tifffile.imread(path)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    if image.shape[-1] > 3:
        image = image[..., :3]
    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        max_value = float(np.nanmax(image)) if image.size else 1.0
        if max_value <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def read_instance_mask(path: Path) -> np.ndarray:
    """Read a class mask where non-zero integer values are instance ids."""

    mask = tifffile.imread(path)
    if mask.ndim > 2:
        mask = mask[..., 0]
    if np.issubdtype(mask.dtype, np.floating):
        mask = np.nan_to_num(mask, nan=0.0)
        mask = np.rint(mask)
    return np.ascontiguousarray(mask.astype(np.int32))


def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert HWC uint8 image to CHW float tensor in [0, 1]."""

    return torch.as_tensor(image.transpose(2, 0, 1), dtype=torch.float32) / 255.0


def collate_fn(batch):
    """Torchvision detection models expect lists of images and targets."""

    return tuple(zip(*batch))


def build_metadata(train_dir: Path, cache_path: Path | None = None) -> list[dict]:
    """Build metadata with image size and per-instance boxes.

    The cache contains no pixel data, only labels, instance ids, boxes, and
    areas. It is enough for crop sampling and COCO ground-truth generation.
    """

    train_dir = Path(train_dir)
    records: list[dict] = []
    for image_dir in sorted(p for p in train_dir.iterdir() if p.is_dir()):
        image = read_tiff_image(image_dir / "image.tif")
        height, width = image.shape[:2]
        objects: list[dict] = []
        for class_id in CLASS_IDS:
            mask_path = image_dir / f"class{class_id}.tif"
            if not mask_path.exists():
                continue
            mask = read_instance_mask(mask_path)
            if mask.shape[:2] != (height, width):
                raise ValueError(f"Mask size mismatch: {mask_path}")
            labels, counts = np.unique(mask, return_counts=True)
            keep = labels != 0
            labels = labels[keep]
            counts = counts[keep]
            if len(labels) == 0:
                continue
            slices = ndimage.find_objects(mask)
            for instance_id, area in zip(labels.tolist(), counts.tolist()):
                if instance_id <= 0 or instance_id > len(slices):
                    continue
                obj_slice = slices[instance_id - 1]
                if obj_slice is None:
                    continue
                y_slice, x_slice = obj_slice
                x1, x2 = int(x_slice.start), int(x_slice.stop)
                y1, y2 = int(y_slice.start), int(y_slice.stop)
                if x2 <= x1 or y2 <= y1:
                    continue
                objects.append(
                    {
                        "class_id": int(class_id),
                        "instance_id": int(instance_id),
                        "bbox": [x1, y1, x2, y2],
                        "area": int(area),
                    }
                )
        records.append(
            {
                "id": image_dir.name,
                "image_dir": str(image_dir),
                "width": int(width),
                "height": int(height),
                "objects": objects,
            }
        )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def load_or_build_metadata(train_dir: Path, cache_path: Path) -> list[dict]:
    """Load metadata cache when present, otherwise rebuild it."""

    cache_path = Path(cache_path)
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    return build_metadata(train_dir, cache_path)


def make_split(
    records: list[dict],
    split_path: Path,
    val_fraction: float,
    seed: int,
) -> dict[str, list[str]]:
    """Create or load a deterministic train/val split."""

    split_path = Path(split_path)
    if split_path.exists():
        return json.loads(split_path.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    ids = [record["id"] for record in records]
    rng.shuffle(ids)
    val_count = max(1, round(len(ids) * val_fraction))
    split = {"train": sorted(ids[val_count:]), "val": sorted(ids[:val_count])}
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(split, indent=2), encoding="utf-8")
    return split


def load_class_masks(image_dir: Path, shape: tuple[int, int]) -> dict[int, np.ndarray]:
    """Load all available class masks for one image."""

    masks: dict[int, np.ndarray] = {}
    for class_id in CLASS_IDS:
        mask_path = image_dir / f"class{class_id}.tif"
        if not mask_path.exists():
            continue
        mask = read_instance_mask(mask_path)
        if mask.shape[:2] != shape:
            raise ValueError(f"Mask size mismatch: {mask_path}")
        masks[class_id] = mask
    return masks


def boxes_from_masks(masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return xyxy boxes and areas for a stack of binary masks."""

    boxes = []
    areas = []
    for mask in masks:
        ys, xs = np.where(mask)
        if len(xs) == 0:
            boxes.append([0.0, 0.0, 1.0, 1.0])
            areas.append(0.0)
            continue
        boxes.append(
            [
                float(xs.min()),
                float(ys.min()),
                float(xs.max() + 1),
                float(ys.max() + 1),
            ]
        )
        areas.append(float(mask.sum()))
    return np.asarray(boxes, dtype=np.float32), np.asarray(areas, dtype=np.float32)


def _intersects(box: list[int], crop: Crop) -> bool:
    x1, y1, x2, y2 = box
    return x2 > crop.x1 and x1 < crop.x2 and y2 > crop.y1 and y1 < crop.y2


def _random_crop(
    width: int,
    height: int,
    crop_size: int,
    rng: random.Random,
    object_box: list[int] | None,
) -> Crop:
    crop_w = min(crop_size, width)
    crop_h = min(crop_size, height)
    if object_box is None:
        center_x = rng.uniform(0, width)
        center_y = rng.uniform(0, height)
    else:
        x1, y1, x2, y2 = object_box
        center_x = rng.uniform(x1, x2)
        center_y = rng.uniform(y1, y2)
        center_x += rng.uniform(-0.15, 0.15) * crop_w
        center_y += rng.uniform(-0.15, 0.15) * crop_h
    max_x = max(0, width - crop_w)
    max_y = max(0, height - crop_h)
    x1 = int(round(center_x - crop_w / 2))
    y1 = int(round(center_y - crop_h / 2))
    x1 = min(max(x1, 0), max_x)
    y1 = min(max(y1, 0), max_y)
    return Crop(x1=x1, y1=y1, x2=x1 + crop_w, y2=y1 + crop_h)


def _apply_color_jitter(image: np.ndarray, rng: random.Random) -> np.ndarray:
    image_f = image.astype(np.float32)
    if rng.random() < 0.8:
        image_f *= rng.uniform(0.82, 1.18)
    if rng.random() < 0.8:
        mean = image_f.mean(axis=(0, 1), keepdims=True)
        image_f = (image_f - mean) * rng.uniform(0.80, 1.25) + mean
    if rng.random() < 0.5:
        gray = image_f.mean(axis=2, keepdims=True)
        image_f = gray + (image_f - gray) * rng.uniform(0.75, 1.30)
    if rng.random() < 0.35:
        image_f += rng.uniform(-10.0, 10.0)
    return np.clip(image_f, 0, 255).astype(np.uint8)


def _apply_hed_shift(image: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply a lightweight HED-like stain perturbation in optical-density space."""

    if rng.random() >= 0.35:
        return image

    rgb_from_hed = np.asarray(
        [
            [0.65, 0.70, 0.29],
            [0.07, 0.99, 0.11],
            [0.27, 0.57, 0.78],
        ],
        dtype=np.float32,
    )
    hed_from_rgb = np.linalg.inv(rgb_from_hed)
    image_f = np.clip(image.astype(np.float32) / 255.0, 1.0 / 255.0, 1.0)
    optical_density = -np.log(image_f)
    hed = optical_density @ hed_from_rgb.T
    scales = np.asarray([rng.uniform(0.88, 1.12), rng.uniform(0.88, 1.12), rng.uniform(0.95, 1.05)])
    offsets = np.asarray([rng.uniform(-0.025, 0.025), rng.uniform(-0.025, 0.025), rng.uniform(-0.01, 0.01)])
    hed = np.maximum(0.0, hed * scales + offsets)
    shifted_od = hed @ rgb_from_hed.T
    shifted = np.exp(-shifted_od)
    return np.clip(shifted * 255.0, 0, 255).astype(np.uint8)


def _apply_geometric_aug(
    image: np.ndarray,
    masks: np.ndarray,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    if rng.random() < 0.5:
        image = np.flip(image, axis=1)
        masks = np.flip(masks, axis=2)
    if rng.random() < 0.5:
        image = np.flip(image, axis=0)
        masks = np.flip(masks, axis=1)
    if rng.random() < 0.75:
        k = rng.randint(0, 3)
        if k:
            image = np.rot90(image, k=k, axes=(0, 1))
            masks = np.rot90(masks, k=k, axes=(1, 2))
    return np.ascontiguousarray(image), np.ascontiguousarray(masks)


class RandomCropCellDataset(Dataset):
    """Class-aware random crop dataset for training Mask R-CNN."""

    def __init__(
        self,
        records: list[dict],
        image_ids: Iterable[str],
        samples_per_epoch: int = 1600,
        crop_size: int = 512,
        min_area: int = 12,
        seed: int = 2026,
    ) -> None:
        self.records = [r for r in records if r["id"] in set(image_ids)]
        self.samples_per_epoch = int(samples_per_epoch)
        self.crop_size = int(crop_size)
        self.min_area = int(min_area)
        self.rng = random.Random(seed)
        self.by_class: dict[int, list[tuple[int, int]]] = {c: [] for c in CLASS_IDS}
        self.record_indices = []
        for record_index, record in enumerate(self.records):
            objects = record["objects"]
            has_rare = any(obj["class_id"] in (3, 4) for obj in objects)
            repeat = 1 + int(len(objects) > 80) + int(has_rare)
            self.record_indices.extend([record_index] * repeat)
            for object_index, obj in enumerate(objects):
                self.by_class[obj["class_id"]].append((record_index, object_index))
        if not self.record_indices:
            raise ValueError("Training dataset has no images.")

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, index: int):
        rng = random.Random(self.rng.randint(0, 2**31 - 1) + index)
        for attempt in range(12):
            record, focus_obj = self._sample_record_and_object(rng, attempt)
            image, target = self._make_sample(record, focus_obj, rng)
            if len(target["labels"]) > 0:
                return image, target
        record = self.records[self.record_indices[index % len(self.record_indices)]]
        image, target = self._make_sample(record, None, rng)
        return image, target

    def _sample_record_and_object(
        self,
        rng: random.Random,
        attempt: int,
    ) -> tuple[dict, dict | None]:
        if attempt < 8 and rng.random() < 0.75:
            class_id = rng.choices(CLASS_IDS, weights=(1.0, 1.2, 4.5, 5.0), k=1)[0]
            choices = self.by_class[class_id]
            if choices:
                record_index, object_index = rng.choice(choices)
                record = self.records[record_index]
                return record, record["objects"][object_index]
        record = self.records[rng.choice(self.record_indices)]
        focus_obj = rng.choice(record["objects"]) if record["objects"] else None
        return record, focus_obj

    def _make_sample(self, record: dict, focus_obj: dict | None, rng: random.Random):
        image_dir = Path(record["image_dir"])
        image = read_tiff_image(image_dir / "image.tif")
        height, width = image.shape[:2]
        crop = _random_crop(
            width=width,
            height=height,
            crop_size=self.crop_size,
            rng=rng,
            object_box=focus_obj["bbox"] if focus_obj else None,
        )
        image_crop = image[crop.y1 : crop.y2, crop.x1 : crop.x2].copy()
        class_masks = load_class_masks(image_dir, (height, width))
        masks = []
        labels = []
        for obj in record["objects"]:
            if not _intersects(obj["bbox"], crop):
                continue
            class_mask = class_masks.get(obj["class_id"])
            if class_mask is None:
                continue
            mask_crop = (
                class_mask[crop.y1 : crop.y2, crop.x1 : crop.x2]
                == obj["instance_id"]
            )
            area = int(mask_crop.sum())
            if area < self.min_area:
                continue
            masks.append(mask_crop.astype(np.uint8))
            labels.append(obj["class_id"])
        if masks:
            mask_stack = np.stack(masks, axis=0)
            image_crop, mask_stack = _apply_geometric_aug(image_crop, mask_stack, rng)
            image_crop = _apply_hed_shift(image_crop, rng)
            image_crop = _apply_color_jitter(image_crop, rng)
            boxes, areas = boxes_from_masks(mask_stack)
            keep = areas >= self.min_area
            mask_stack = mask_stack[keep]
            boxes = boxes[keep]
            areas = areas[keep]
            labels_array = np.asarray(labels, dtype=np.int64)[keep]
        else:
            mask_stack = np.zeros((0, image_crop.shape[0], image_crop.shape[1]), dtype=np.uint8)
            boxes = np.zeros((0, 4), dtype=np.float32)
            areas = np.zeros((0,), dtype=np.float32)
            labels_array = np.zeros((0,), dtype=np.int64)

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels_array, dtype=torch.int64),
            "masks": torch.as_tensor(mask_stack, dtype=torch.uint8),
            "image_id": torch.tensor([index_from_id(record["id"])], dtype=torch.int64),
            "area": torch.as_tensor(areas, dtype=torch.float32),
            "iscrowd": torch.zeros((len(labels_array),), dtype=torch.int64),
        }
        return image_to_tensor(np.ascontiguousarray(image_crop)), target


class ImageOnlyDataset(Dataset):
    """Dataset for full test/validation images."""

    def __init__(self, image_paths: Iterable[Path]) -> None:
        self.image_paths = list(image_paths)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        path = self.image_paths[index]
        image = read_tiff_image(path)
        return image_to_tensor(image), {"path": str(path), "height": image.shape[0], "width": image.shape[1]}


def index_from_id(text_id: str) -> int:
    """Stable positive int id derived from a UUID-like directory name."""

    value = 0
    for char in text_id:
        if char == "-":
            continue
        value = (value * 33 + ord(char)) % 2_147_483_647
    return max(1, value)
