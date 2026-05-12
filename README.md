# Visual Recognition HW3
- Student ID: 112550103
- Name: 游翔宇
## Introduction
This homework studies instance segmentation on colored medical cell images. Each test image must be converted into a list of detected cell instances, where every instance contains a category label, a confidence score, a bounding box, and a COCO-style run-length encoded binary mask. The official metric is AP50, i.e. average precision at mask IoU 0.50, over four foreground cell categories.

## Environment Setup

```bash
python -m pip install -r requirements.txt
```

The code was written for Python 3.9+ and tested in the provided environment with PyTorch/CUDA.

## Usage

Train with a local validation split:

```bash
python train.py --epochs 30 --batch-size 2 --samples-per-epoch 1600
```

Evaluate a checkpoint:

```bash
python evaluate.py
```

Train on all 209 training images before final submission:

```bash
python train.py --train-all --epochs 15 --batch-size 2 --samples-per-epoch 1800 --artifacts-dir runs/final
```

Generate the CodaBench result file:

```bash
python infer.py
cd submissions && zip -q test-results.zip test-results.json
```

Generate the stronger two-model ensemble submission:

```bash
python infer.py --checkpoint checkpoints/final.pt --backbone resnet50 --output runs/final_r50_tuned/test-results.json
python infer.py --checkpoint checkpoints/r101_final.pt --backbone resnet101 --output runs/final_r101_tuned/test-results.json
python ensemble.py \
  --inputs runs/final_r50_tuned/test-results.json runs/final_r101_tuned/test-results.json \
  --output submissions/test-results.json \
  --zip-output submissions/test-results.zip \
  --score-scales 1.0 1.0 \
  --class-score-scales 1:1:1.03 1:2:1.40 1:3:0.80 1:4:0.75 \
  --category-nms 1:0.15 2:0.08 3:0.16 4:0.18
```

## Performance Snapshot
![alt text](image.png)
