"""Model factory for medical cell Mask R-CNN experiments."""

from __future__ import annotations

import torch
from torchvision.models import ResNet50_Weights, ResNet101_Weights
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNHeads, MaskRCNNPredictor


def build_model(
    num_classes: int = 5,
    backbone_name: str = "resnet50",
    trainable_backbone_layers: int = 5,
    min_size: int = 512,
    max_size: int = 1024,
    detections_per_img: int = 1200,
    score_thresh: float = 0.02,
    mask_head_layers: int = 4,
) -> MaskRCNN:
    """Build Mask R-CNN with ImageNet ResNet-FPN and small-cell anchors."""

    weights_by_backbone = {
        "resnet50": ResNet50_Weights.IMAGENET1K_V2,
        "resnet101": ResNet101_Weights.IMAGENET1K_V2,
    }
    if backbone_name not in weights_by_backbone:
        raise ValueError(f"Unsupported backbone: {backbone_name}")
    if mask_head_layers < 1:
        raise ValueError("mask_head_layers must be at least 1.")

    backbone = resnet_fpn_backbone(
        backbone_name=backbone_name,
        weights=weights_by_backbone[backbone_name],
        trainable_layers=trainable_backbone_layers,
    )
    anchor_generator = AnchorGenerator(
        sizes=((8,), (16,), (32,), (64,), (128,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    )
    model = MaskRCNN(
        backbone,
        num_classes=num_classes,
        min_size=min_size,
        max_size=max_size,
        image_mean=(0.485, 0.456, 0.406),
        image_std=(0.229, 0.224, 0.225),
        rpn_anchor_generator=anchor_generator,
        rpn_pre_nms_top_n_train=3000,
        rpn_pre_nms_top_n_test=5000,
        rpn_post_nms_top_n_train=2000,
        rpn_post_nms_top_n_test=2000,
        rpn_nms_thresh=0.7,
        box_score_thresh=score_thresh,
        box_nms_thresh=0.45,
        box_detections_per_img=detections_per_img,
        box_batch_size_per_image=512,
        box_positive_fraction=0.35,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    if mask_head_layers != 4:
        model.roi_heads.mask_head = MaskRCNNHeads(256, [256] * mask_head_layers, 1)
    in_channels = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_channels,
        hidden_layer,
        num_classes,
    )
    return model


def count_trainable_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters for the 200M requirement."""

    return sum(p.numel() for p in model.parameters() if p.requires_grad)
