import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torch.backends.cudnn as cudnn

from mvp_detector import MVP_Detector

try:
    from PIL import Image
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


def load_image(path: Path, size: int):
    img = Image.open(path).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), resample=Image.BILINEAR)
    arr = np.asarray(img, dtype="float32") / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


class YoloGridDataset(Dataset):
    def __init__(self, root, split, img_size, grid_size, num_classes):
        self.root = Path(root)
        self.split = split
        self.img_size = img_size
        self.grid_size = grid_size
        self.num_classes = num_classes

        self.images_dir = self.root / split / "images"
        self.labels_dir = self.root / split / "labels"
        if not self.images_dir.exists() or not self.labels_dir.exists():
            raise FileNotFoundError(
                f"Missing images/labels folders for split '{split}' at {self.root}"
            )

        self.image_paths = sorted(
            [p for p in self.images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label_path = self.labels_dir / f"{img_path.stem}.txt"

        image = load_image(img_path, self.img_size)

        target_bbox = torch.zeros(4, self.grid_size, self.grid_size)
        target_cls = torch.zeros(self.num_classes, self.grid_size, self.grid_size)
        pos_mask = torch.zeros(1, self.grid_size, self.grid_size)
        best_area = torch.zeros(self.grid_size, self.grid_size)

        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                try:
                    cls = int(float(parts[0]))
                    x = float(parts[1])
                    y = float(parts[2])
                    w = float(parts[3])
                    h = float(parts[4])
                except ValueError:
                    continue
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
                    continue
                if not (0 <= cls < self.num_classes):
                    continue

                cell_x = min(int(x * self.grid_size), self.grid_size - 1)
                cell_y = min(int(y * self.grid_size), self.grid_size - 1)
                area = w * h
                if area <= best_area[cell_y, cell_x]:
                    continue

                best_area[cell_y, cell_x] = area
                target_bbox[:, cell_y, cell_x] = torch.tensor([x, y, w, h])
                target_cls[:, cell_y, cell_x] = 0.0
                target_cls[cls, cell_y, cell_x] = 1.0
                pos_mask[0, cell_y, cell_x] = 1.0

        return image, target_bbox, target_cls, pos_mask


def compute_loss(
    bbox_pred,
    cls_pred,
    obj_pred,
    target_bbox,
    target_cls,
    pos_mask,
    bbox_weight,
    cls_pos_weight,
    cls_neg_weight,
    obj_weight,
    obj_pos_weight,
    obj_neg_weight,
):
    bbox_pred = torch.sigmoid(bbox_pred)
    bbox_loss = F.mse_loss(bbox_pred, target_bbox, reduction="none")
    bbox_loss = (bbox_loss * pos_mask).sum() / pos_mask.sum().clamp_min(1.0)

    bce = F.binary_cross_entropy_with_logits(cls_pred, target_cls, reduction="none")
    weight = torch.full_like(bce, cls_neg_weight)
    weight = weight + (cls_pos_weight - cls_neg_weight) * pos_mask
    cls_loss = (bce * weight * pos_mask).sum() / pos_mask.sum().clamp_min(1.0)

    obj_bce = F.binary_cross_entropy_with_logits(obj_pred, pos_mask, reduction="none")
    obj_weight_map = torch.full_like(obj_bce, obj_neg_weight)
    obj_weight_map = obj_weight_map + (obj_pos_weight - obj_neg_weight) * pos_mask
    obj_loss = (obj_bce * obj_weight_map).mean()

    total = bbox_weight * bbox_loss + cls_loss + obj_weight * obj_loss
    return total, bbox_loss.detach(), cls_loss.detach(), obj_loss.detach()


def save_checkpoint(path, model, args, epoch, metrics):
    payload = {
        "model": model.state_dict(),
        "epoch": epoch,
        "num_classes": args.num_classes,
        "img_size": args.img_size,
        "grid_size": args.grid_size,
        "metrics": metrics,
    }
    torch.save(payload, path)


def run_epoch(model, loader, optimizer, device, args, scaler=None, train=True):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_bbox = 0.0
    total_cls = 0.0
    total_obj = 0.0
    steps = 0

    total_steps = len(loader)
    for batch in loader:
        images, target_bbox, target_cls, pos_mask = batch
        # Use non_blocking=True for faster data transfers to GPU
        images = images.to(device, non_blocking=True)
        target_bbox = target_bbox.to(device, non_blocking=True)
        target_cls = target_cls.to(device, non_blocking=True)
        pos_mask = pos_mask.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    bbox_pred, cls_pred, obj_pred = model(images)
                    loss, bbox_loss, cls_loss, obj_loss = compute_loss(
                        bbox_pred, cls_pred, obj_pred, target_bbox, target_cls, pos_mask,
                        args.bbox_weight, args.cls_pos_weight, args.cls_neg_weight,
                        args.obj_weight, args.obj_pos_weight, args.obj_neg_weight,
                    )
            else:
                bbox_pred, cls_pred, obj_pred = model(images)
                loss, bbox_loss, cls_loss, obj_loss = compute_loss(
                    bbox_pred, cls_pred, obj_pred, target_bbox, target_cls, pos_mask,
                    args.bbox_weight, args.cls_pos_weight, args.cls_neg_weight,
                    args.obj_weight, args.obj_pos_weight, args.obj_neg_weight,
                )
            
            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        loss_value = float(loss)
        bbox_value = float(bbox_loss)
        cls_value = float(cls_loss)
        obj_value = float(obj_loss)
        total_loss += loss_value
        total_bbox += bbox_value
        total_cls += cls_value
        total_obj += obj_value
        steps += 1

        if train and args.log_every and steps % args.log_every == 0:
            print(
                "Step {}/{} | loss {:.4f} (bbox {:.4f}, cls {:.4f}, obj {:.4f})".format(
                    steps,
                    total_steps,
                    loss_value,
                    bbox_value,
                    cls_value,
                    obj_value,
                )
            )

        if args.max_steps and steps >= args.max_steps:
            break

    if steps == 0:
        return 0.0, 0.0, 0.0, 0.0
    return (
        total_loss / steps,
        total_bbox / steps,
        total_cls / steps,
        total_obj / steps,
    )


def main():
    parser = argparse.ArgumentParser(description="Train the MVP detector on YOLO labels.")
    parser.add_argument(
        "--data-root",
        default="Pascal-VOC-2012-1",
        help="Dataset root containing train/valid folders.",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--grid-size", type=int, default=20)
    parser.add_argument("--num-classes", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bbox-weight", type=float, default=1.0)
    parser.add_argument("--cls-pos-weight", type=float, default=5.0)
    parser.add_argument("--cls-neg-weight", type=float, default=1.0)
    parser.add_argument("--obj-weight", type=float, default=1.0)
    parser.add_argument("--obj-pos-weight", type=float, default=5.0)
    parser.add_argument("--obj-neg-weight", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument(
        "--log-every",
        type=int,
        default=50,
        help="Print training loss every N steps (0 disables).",
    )
    parser.add_argument(
        "--save-dir",
        default="checkpoints",
        help="Directory to save checkpoints (empty disables).",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    if not data_root.exists():
        raise SystemExit(f"Dataset root not found: {data_root}")

    if args.num_classes <= 0:
        inferred = parse_nc_from_yaml(data_root / "data.yaml")
        if inferred is None:
            raise SystemExit("num_classes not provided and nc not found in data.yaml")
        args.num_classes = inferred

    if args.device.startswith("cuda"):
        cudnn.benchmark = True  # Speeds up training if input size is constant

    model = MVP_Detector(num_classes=args.num_classes).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    scaler = torch.amp.GradScaler('cuda') if args.device.startswith("cuda") else None

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    best_val = None

    train_ds = YoloGridDataset(
        data_root, "train", args.img_size, args.grid_size, args.num_classes
    )
    valid_ds = YoloGridDataset(
        data_root, "valid", args.img_size, args.grid_size, args.num_classes
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )

    print(
        f"Train samples: {len(train_ds)} | Valid samples: {len(valid_ds)} | "
        f"Classes: {args.num_classes}"
    )

    for epoch in range(1, args.epochs + 1):
        train_loss, train_bbox, train_cls, train_obj = run_epoch(
            model, train_loader, optimizer, args.device, args, scaler=scaler, train=True
        )
        val_loss, val_bbox, val_cls, val_obj = run_epoch(
            model, valid_loader, optimizer, args.device, args, scaler=scaler, train=False
        )
        if save_dir is not None:
            metrics = {
                "train_loss": train_loss,
                "train_bbox": train_bbox,
                "train_cls": train_cls,
                "train_obj": train_obj,
                "val_loss": val_loss,
                "val_bbox": val_bbox,
                "val_cls": val_cls,
                "val_obj": val_obj,
            }
            save_checkpoint(save_dir / "last.pt", model, args, epoch, metrics)
            if best_val is None or val_loss < best_val:
                best_val = val_loss
                save_checkpoint(save_dir / "best.pt", model, args, epoch, metrics)
        print(
            "Epoch {}/{} | train: {:.4f} (bbox {:.4f}, cls {:.4f}, obj {:.4f}) | "
            "val: {:.4f} (bbox {:.4f}, cls {:.4f}, obj {:.4f})".format(
                epoch,
                args.epochs,
                train_loss,
                train_bbox,
                train_cls,
                train_obj,
                val_loss,
                val_bbox,
                val_cls,
                val_obj,
            )
        )


if __name__ == "__main__":
    main()
