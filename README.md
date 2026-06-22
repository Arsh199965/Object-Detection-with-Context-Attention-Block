# Object-Detection-with-Context-Attention-Block

This repository contains a compact, YOLO-like object detector built around a Context Attention Block (CAB). It includes:

- A small convolutional backbone
- A CAB module that mixes local and dilated context with channel and spatial attention
- A decoupled detection head for bounding boxes, class scores, and objectness
- A minimal training pipeline that consumes YOLO-format labels
- A minimal inference pipeline that decodes predictions and draws boxes
- A dataset filtering script for removing samples with large objects

The code is intentionally simple and fully self-contained so you can read, modify, and extend it easily.

---

## Repository Layout

```
.
├─ mvp_detector.py          # Model architecture (backbone + CAB + head)
├─ train_mvp.py             # Training pipeline
├─ infer_mvp.py             # Inference pipeline
├─ filter_small_objects.py  # Dataset filtering helper
├─ Pascal-VOC-2012-1/        # Example dataset (YOLO format)
├─ checkpoints/             # Saved model checkpoints
└─ images_testing/           # Example images for inference
```

---

## Installation

Required packages:

- Python 3.8+ (recommended)
- torch
- pillow
- numpy

Optional packages:

- torchvision (for NMS during inference; inference still works without it)
- roboflow (only if you want to download datasets inside the filter script)

Example install:

```bash
pip install torch pillow numpy torchvision
```

---

## Dataset Format

The training script expects a YOLO-style dataset layout:

```
DATA_ROOT/
├─ train/
│  ├─ images/
│  └─ labels/
├─ valid/
│  ├─ images/
│  └─ labels/
└─ data.yaml
```

Each label file is a `.txt` file with one object per line:

```
class_id x_center y_center width height
```

All values are normalized to `[0, 1]` relative to the image size.

`data.yaml` must contain at least:

```
nc: <num_classes>
names:
	- class0
	- class1
	...
```

The training and inference scripts try to infer `nc` and `names` from `data.yaml` if you do not pass `--num-classes`.

---

## Model Architecture (mvp_detector.py)

The model is a single-shot, grid-based detector. It predicts one set of outputs per spatial cell in a fixed grid.

### 1) Backbone

The backbone is a 5-stage CNN with 3x3 convolutions and max pooling:

- Input: `(B, 3, H, W)`
- Each stage: `ConvBNReLU` + `MaxPool2d(stride=2)`
- Total downsampling: `2^5 = 32`

For an input of `640 x 640`, the feature map becomes `20 x 20`. This is why the default grid size is `20`.

The backbone output shape is:

```
(B, 256, H/32, W/32)
```

### 2) Context Attention Block (CAB)

The CAB mixes features using two parallel paths and applies both channel and spatial attention.

**Parallel paths:**

- Path 1: 3x3 conv (local context)
- Path 2: 3x3 conv with dilation=2 (wider context)

These produce `u1` and `u2` and are summed to produce `u`.

**Channel attention:**

- Global average pooling over `u` -> `s` with shape `(B, C, 1, 1)`
- A reduction 1x1 conv reduces channels to `C / reduction` (min 1)
- A 1x1 conv expands to `2C`, reshaped into two channel weights `(B, 2, C, 1, 1)`
- Softmax over the two paths gives weights `a` and `b`
- Weighted combination: `v = a * u1 + b * u2`

**Spatial attention:**

- Compute per-pixel channel-wise average and max of `v` -> two maps
- Concatenate them into a 2-channel tensor
- Apply a 7x7 conv + sigmoid -> spatial mask `m_s`
- Multiply: `y = v * m_s`

**Residual connection:**

```
output = y + x
```

This allows the CAB to refine features without destroying the original backbone signal.

### 3) Decoupled Head

The head uses three independent branches:

- **BBox head:** predicts 4 numbers per grid cell `(x, y, w, h)`
- **Class head:** predicts `num_classes` scores per grid cell
- **Objectness head:** predicts a single confidence per grid cell

Each head is a small stack of convolutional layers. The bbox and class heads use a 3x3 conv + BN + ReLU, then a 1x1 conv. The objectness head is a single 1x1 conv.

### Output Shapes

For a batch size `B`, class count `C`, and grid size `G`:

- `bbox_pred`: `(B, 4, G, G)`
- `cls_pred`: `(B, C, G, G)`
- `obj_pred`: `(B, 1, G, G)`

---

## Training Flow (train_mvp.py)

### 1) Dataset and Targets

The `YoloGridDataset` reads images and their YOLO labels and builds per-grid targets:

- Images are resized to `img_size x img_size` and normalized to `[0, 1]`.
- The grid is `grid_size x grid_size`.
- For each label:
	- It computes the responsible grid cell:
		- `cell_x = int(x * grid_size)`
		- `cell_y = int(y * grid_size)`
	- Only the **largest** object (by area `w*h`) is kept for each cell.
	- It writes:
		- `target_bbox[:, cell_y, cell_x] = [x, y, w, h]`
		- `target_cls[cls, cell_y, cell_x] = 1`
		- `pos_mask[0, cell_y, cell_x] = 1`

This makes the model behave like a single-object-per-cell detector, similar to early YOLO versions.

### 2) Loss Computation

The training loop uses three losses:

1) **BBox loss**
	 - `bbox_pred` is passed through `sigmoid()` so output is in `[0, 1]`.
	 - Mean-squared-error against the target bbox.
	 - **Only computed on positive cells** (`pos_mask`).

2) **Class loss**
	 - Binary cross-entropy with logits for each class.
	 - Weighted by `cls_pos_weight` and `cls_neg_weight`.
	 - **Only computed on positive cells** (the mask zeros out negatives).

3) **Objectness loss**
	 - Binary cross-entropy with logits for every grid cell.
	 - Weighted by `obj_pos_weight` and `obj_neg_weight` depending on `pos_mask`.
	 - **Computed on all cells**.

Total loss:

```
total = bbox_weight * bbox_loss + cls_loss + obj_weight * obj_loss
```

### 3) Training Loop

Each epoch performs:

1) Train pass (`model.train()`)
2) Validation pass (`model.eval()`)
3) Optional checkpoint saving to `checkpoints/`:
	 - `last.pt` after every epoch
	 - `best.pt` when validation loss improves

The checkpoint dictionary contains:

```
{
	"model": <state_dict>,
	"epoch": <int>,
	"num_classes": <int>,
	"img_size": <int>,
	"grid_size": <int>,
	"metrics": { ... }
}
```

### 4) Important Alignment Note

The model output grid size is determined by the backbone stride (32). For an `img_size` of 640, the output grid is 20. The `grid_size` argument **must match** this output size or the targets and outputs will not align. A good rule:

```
grid_size = img_size / 32
```

---

## Inference Flow (infer_mvp.py)

### 1) Load Checkpoint and Model

- Loads a checkpoint from `--weights`.
- If the checkpoint is a dict, it uses stored `img_size`, `grid_size`, and `num_classes` when available.
- Builds `MVP_Detector` and loads the weights.

### 2) Image Preprocessing

- Input image is resized to `img_size x img_size`.
- Pixel values are normalized to `[0, 1]`.
- Tensor shape is `(1, 3, img_size, img_size)`.

### 3) Prediction Decoding

The model outputs are transformed into boxes and scores:

- `bbox_pred`, `cls_pred`, `obj_pred` are passed through `sigmoid()`.
- `cls_scores` is the max class probability per cell.
- `scores = cls_scores * obj_prob`.
- Bbox predictions are interpreted as **normalized** `(x, y, w, h)` in `[0, 1]`.

Boxes are converted to pixel-space `(x1, y1, x2, y2)`:

```
x1 = (x - w/2) * img_size
y1 = (y - h/2) * img_size
x2 = (x + w/2) * img_size
y2 = (y + h/2) * img_size
```

### 4) Filtering

Two options:

- **Confidence threshold**: keep boxes where `score > conf_thres`
- **Top-K**: if `--topk` is provided, it ignores `--conf` and keeps only the top-K scores

### 5) NMS (Optional)

If `torchvision.ops.nms` is available and `--iou` > 0, NMS is applied to reduce duplicate boxes.

### 6) Drawing Output

The script draws red rectangles and labels on the resized image and saves it to `--output`.

---

## Dataset Filtering (filter_small_objects.py)

Despite the filename, this script **removes images that contain large objects**.

How it works:

- It scans label files for any box with area `(w * h) > area_threshold`.
- If a label file contains at least one large object, it deletes:
	- The label file
	- The matching image file (same stem)

This can be used to curate datasets that focus on small-object detection.

It can also optionally download a dataset via Roboflow if you provide `--download` and a valid API key.

---

## Usage Examples

### Train

```bash
python train_mvp.py --data-root Pascal-VOC-2012-1 --epochs 20 --batch-size 8 --img-size 640 --grid-size 20
```

### Inference

```bash
python infer_mvp.py --image images_testing/image.png --weights checkpoints/best.pt --output pred.jpg
```

### Filter Dataset

```bash
python filter_small_objects.py Pascal-VOC-2012-1 --area-threshold 0.2
```

---

## Practical Notes and Limitations

- The detector is intentionally lightweight and does not use anchors, multi-scale heads, or feature pyramids.
- Each grid cell can represent only a single object (largest object wins for that cell).
- Classification loss is applied only to positive cells; negative cells do not contribute to class loss.
- Objectness is the only loss applied to negative cells.
- The model assumes `grid_size` matches the output spatial size; mismatches will degrade training.
- Inference NMS requires torchvision; if it is not installed, the script silently skips NMS.
