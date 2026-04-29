import argparse
import os
from pathlib import Path


def find_images_dir(labels_dir):
    candidates = [
        labels_dir.parent / "images",
        labels_dir.parent / "Images",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def delete_matching_image(images_dir, stem):
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"):
        img_path = images_dir / f"{stem}{ext}"
        if img_path.exists():
            img_path.unlink()
            return True
    return False


def should_delete_label(label_path, area_threshold):
    try:
        content = label_path.read_text(encoding="utf-8").strip().splitlines()
    except OSError:
        return False

    for line in content:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            w = float(parts[3])
            h = float(parts[4])
        except ValueError:
            continue
        if (w * h) > area_threshold:
            return True
    return False


def process_labels_dir(labels_dir, area_threshold):
    images_dir = find_images_dir(labels_dir)
    if images_dir is None:
        return 0

    deleted = 0
    for label_path in labels_dir.glob("*.txt"):
        if should_delete_label(label_path, area_threshold):
            stem = label_path.stem
            label_path.unlink(missing_ok=True)
            delete_matching_image(images_dir, stem)
            deleted += 1
    return deleted


def download_dataset(api_key, workspace, project_name, version, export_format):
    try:
        from roboflow import Roboflow
    except ImportError as exc:
        raise SystemExit(
            "roboflow is not installed. Install it with: pip install roboflow"
        ) from exc

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_name)
    dataset = project.version(version).download(export_format)
    location = getattr(dataset, "location", None) or getattr(dataset, "path", None)
    return Path(location) if location else Path.cwd()


def main():
    parser = argparse.ArgumentParser(
        description="Download a Roboflow dataset and delete labels/images with large objects."
    )
    parser.add_argument(
        "root",
        nargs="?",
        help="Root dataset folder (contains train/valid/test or labels/images).",
    )
    parser.add_argument(
        "--area-threshold",
        type=float,
        default=0.2,
        help="Delete if any bbox area is greater than this threshold.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download dataset via Roboflow before filtering.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("ROBOFLOW_API_KEY"),
        help="Roboflow API key (or set ROBOFLOW_API_KEY env var).",
    )
    parser.add_argument("--workspace", default="personal-f1vzv")
    parser.add_argument("--project", default="pascal-voc-2012-rnbtx")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--format", default="yolov8")
    args = parser.parse_args()

    root = Path(args.root) if args.root else None
    if args.download:
        if not args.api_key:
            raise SystemExit(
                "Missing Roboflow API key. Use --api-key or set ROBOFLOW_API_KEY."
            )
        download_root = download_dataset(
            api_key=args.api_key,
            workspace=args.workspace,
            project_name=args.project,
            version=args.version,
            export_format=args.format,
        )
        if root is None:
            root = download_root

    if root is None:
        raise SystemExit("Root path not provided and no download performed.")
    if not root.exists():
        raise SystemExit(f"Root path not found: {root}")

    deleted_total = 0

    # Case 1: root is a labels dir.
    if root.name.lower() == "labels" and root.is_dir():
        deleted_total += process_labels_dir(root, args.area_threshold)
    else:
        # Case 2: search for labels dirs (train/valid/test or nested).
        for labels_dir in root.rglob("labels"):
            if labels_dir.is_dir():
                deleted_total += process_labels_dir(labels_dir, args.area_threshold)

    print(f"Deleted {deleted_total} label files (and matching images when found).")


if __name__ == "__main__":
    main()
