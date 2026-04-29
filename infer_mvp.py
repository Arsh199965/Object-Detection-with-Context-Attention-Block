import argparse
from pathlib import Path

import torch

from mvp_detector import MVP_Detector

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:
    raise SystemExit("Pillow is required. Install it with: pip install pillow") from exc

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit("NumPy is required. Install it with: pip install numpy") from exc


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_nc_from_yaml(data_yaml: Path):
    if not data_yaml.exists():
        return None
    for line in data_yaml.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("nc:"):
            return int(line.split(":", 1)[1].strip())
    return None


def parse_names_from_yaml(data_yaml: Path):
    if not data_yaml.exists():
        return None
    names = []
    in_names = False
    for line in data_yaml.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("names:"):
            in_names = True
            continue
        if in_names:
            if stripped.startswith("-"):
                names.append(stripped[1:].strip())
            elif stripped == "" or stripped.startswith("#"):
                continue
            else:
                break
    return names if names else None


def load_image(path: Path, size: int):
    image = Image.open(path).convert("RGB")
    resized = image.resize((size, size), resample=Image.BILINEAR)
    arr = np.asarray(resized, dtype="float32") / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    return resized, tensor


def decode_predictions(
    bbox_pred,
    cls_pred,
    obj_pred,
    img_size,
    conf_thres,
    iou_thres,
    max_dets,
    topk,
):
    bbox_pred = torch.sigmoid(bbox_pred)[0]
    cls_prob = torch.sigmoid(cls_pred)[0]
    obj_prob = torch.sigmoid(obj_pred)[0, 0]

    cls_scores, labels = cls_prob.max(dim=0)
    scores = cls_scores * obj_prob
    scores_flat = scores.reshape(-1)
    labels_flat = labels.reshape(-1)
    bbox_flat = bbox_pred.permute(1, 2, 0).reshape(-1, 4)

    if topk and topk > 0:
        topk = min(topk, scores_flat.numel())
        scores, idx = torch.topk(scores_flat, k=topk)
        boxes = bbox_flat[idx]
        labels = labels_flat[idx]
    else:
        keep = scores_flat > conf_thres
        if keep.sum() == 0:
            return (
                torch.empty((0, 4)),
                torch.empty((0,), dtype=torch.long),
                torch.empty((0,)),
            )
        boxes = bbox_flat[keep]
        scores = scores_flat[keep]
        labels = labels_flat[keep]

    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2]
    h = boxes[:, 3]
    x1 = (x - w / 2.0) * img_size
    y1 = (y - h / 2.0) * img_size
    x2 = (x + w / 2.0) * img_size
    y2 = (y + h / 2.0) * img_size
    boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=1).clamp(0, img_size - 1)

    if iou_thres > 0:
        try:
            from torchvision.ops import nms

            keep_idx = nms(boxes_xyxy, scores, iou_thres)
            boxes_xyxy = boxes_xyxy[keep_idx]
            scores = scores[keep_idx]
            labels = labels[keep_idx]
        except Exception:
            pass

    if boxes_xyxy.shape[0] > max_dets:
        scores, idx = torch.topk(scores, k=max_dets)
        boxes_xyxy = boxes_xyxy[idx]
        labels = labels[idx]

    return boxes_xyxy, labels, scores


def draw_boxes(image, boxes, labels, scores, names, thickness):
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for i in range(boxes.shape[0]):
        x1, y1, x2, y2 = boxes[i].tolist()
        label_id = int(labels[i])
        score = float(scores[i])
        name = names[label_id] if names and label_id < len(names) else str(label_id)
        text = f"{name} {score:.2f}"

        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=thickness)
        draw.text((x1 + 2, y1 + 2), text, fill=(255, 0, 0), font=font)

    return image


def main():
    parser = argparse.ArgumentParser(description="Run inference with the MVP detector.")
    parser.add_argument("--image", required=True, help="Path to an input image.")
    parser.add_argument(
        "--weights",
        default="checkpoints/best.pt",
        help="Path to a trained checkpoint.",
    )
    parser.add_argument(
        "--output",
        default="pred.jpg",
        help="Output image path with drawn boxes.",
    )
    parser.add_argument("--data-root", default="Pascal-VOC-2012-1")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--grid-size", type=int, default=20)
    parser.add_argument("--num-classes", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max-dets", type=int, default=20)
    parser.add_argument(
        "--topk",
        type=int,
        default=0,
        help="Force top-K boxes by class score (ignores --conf).",
    )
    parser.add_argument(
        "--show-top",
        type=int,
        default=0,
        help="Print the top-N class scores for debugging.",
    )
    parser.add_argument("--thickness", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")

    data_yaml = Path(args.data_root) / "data.yaml"
    names = parse_names_from_yaml(data_yaml)

    checkpoint = torch.load(args.weights, map_location=args.device)
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint

    img_size = checkpoint.get("img_size", args.img_size) if isinstance(checkpoint, dict) else args.img_size
    grid_size = checkpoint.get("grid_size", args.grid_size) if isinstance(checkpoint, dict) else args.grid_size

    if args.num_classes > 0:
        num_classes = args.num_classes
    else:
        num_classes = None
        if isinstance(checkpoint, dict):
            num_classes = checkpoint.get("num_classes")
        if num_classes is None:
            num_classes = parse_nc_from_yaml(data_yaml)
        if num_classes is None:
            raise SystemExit("num_classes not provided and not found in checkpoint/data.yaml")

    model = MVP_Detector(num_classes=num_classes).to(args.device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    resized, tensor = load_image(image_path, img_size)
    tensor = tensor.unsqueeze(0).to(args.device)

    with torch.no_grad():
        bbox_pred, cls_pred, obj_pred = model(tensor)

    if args.show_top and args.show_top > 0:
        cls_prob = torch.sigmoid(cls_pred)[0]
        obj_prob = torch.sigmoid(obj_pred)[0, 0]
        cls_scores, labels_dbg = cls_prob.max(dim=0)
        scores_dbg = cls_scores * obj_prob
        scores_flat = scores_dbg.reshape(-1)
        labels_flat = labels_dbg.reshape(-1)
        topn = min(args.show_top, scores_flat.numel())
        top_scores, top_idx = torch.topk(scores_flat, k=topn)
        top_labels = labels_flat[top_idx]
        print("Top scores:")
        for i in range(topn):
            label_id = int(top_labels[i])
            name = names[label_id] if names and label_id < len(names) else str(label_id)
            print(f"  {i + 1}: {top_scores[i]:.4f} ({name})")

    boxes, labels, scores = decode_predictions(
        bbox_pred,
        cls_pred,
        obj_pred,
        img_size=img_size,
        conf_thres=args.conf,
        iou_thres=args.iou,
        max_dets=args.max_dets,
        topk=args.topk,
    )

    output = draw_boxes(resized, boxes.cpu(), labels.cpu(), scores.cpu(), names, args.thickness)
    output_path = Path(args.output)
    output.save(output_path)

    print(f"Saved: {output_path}")
    print(f"Detections: {boxes.shape[0]}")


if __name__ == "__main__":
    main()
