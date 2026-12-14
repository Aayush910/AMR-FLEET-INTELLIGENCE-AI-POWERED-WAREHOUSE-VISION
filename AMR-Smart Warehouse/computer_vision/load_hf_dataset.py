import os
import random
import shutil
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "datasets" / "warehouse_yolo"
HF_HOME_DIR = PROJECT_DIR / "datasets" / "huggingface"
HF_DATASETS_CACHE_DIR = HF_HOME_DIR / "datasets"
HF_HUB_CACHE_DIR = HF_HOME_DIR / "hub"
DATASET_ID = "Mact0/warehouse-object-detection"
VAL_RATIO = 0.2
SEED = 42

# Redirect Hugging Face caches into the project before loading the libraries.
# This prevents stale files in the user's global cache from being reused.
os.environ["HF_HOME"] = str(HF_HOME_DIR)
os.environ["HF_DATASETS_CACHE"] = str(HF_DATASETS_CACHE_DIR)
os.environ["HF_HUB_CACHE"] = str(HF_HUB_CACHE_DIR)

from datasets import DownloadConfig, load_dataset
import yaml  # installed with ultralytics


def clear_project_hf_caches():
    """Remove only the project-local Hugging Face cache directories."""
    for cache_dir in (HF_DATASETS_CACHE_DIR, HF_HUB_CACHE_DIR, HF_HOME_DIR):
        if cache_dir == HF_HOME_DIR:
            continue
        if cache_dir.exists():
            shutil.rmtree(cache_dir)


def load_dataset_with_retry():
    download_config = DownloadConfig(
        cache_dir=HF_HUB_CACHE_DIR,
        max_retries=5,
    )
    load_args = {
        "cache_dir": str(HF_DATASETS_CACHE_DIR),
        "download_config": download_config,
    }

    try:
        return load_dataset(DATASET_ID, **load_args)
    except (FileNotFoundError, OSError) as error:
        if "No such file or directory" not in str(error) and "FileNotFoundError" not in str(error):
            raise
        print("\nDetected a corrupted Hugging Face cache. Clearing project-local cache and retrying...")
        clear_project_hf_caches()
        return load_dataset(DATASET_ID, **load_args)


def find_columns(dataset_split):
    """Detect image and object annotation columns from dataset features."""
    features = dataset_split.features
    image_col = "image" if "image" in features else next(
        col for col, feat in features.items() if feat.__class__.__name__ == "Image"
    )
    objects_col = "objects" if "objects" in features else next(
        col for col in features if isinstance(dataset_split[0][col], dict)
    )
    obj_sample = dataset_split[0][objects_col]
    bbox_key = "bbox" if "bbox" in obj_sample else "bboxes"
    cat_key = next(
        k for k in ("category", "categories", "category_id", "label", "labels")
        if k in obj_sample
    )
    return image_col, objects_col, bbox_key, cat_key


def get_class_names(dataset_split, objects_col, cat_key):
    """Extract ordered class names from ClassLabel metadata or fallback IDs."""
    cat_feature = dataset_split.features[objects_col].feature[cat_key]
    if hasattr(cat_feature, "names") and cat_feature.names:
        return list(cat_feature.names)

    unique_ids = sorted({
        cid for row in dataset_split for cid in row[objects_col][cat_key]
    })
    return [str(cid) for cid in unique_ids]


def to_yolo_box(bbox, img_w, img_h):
    """Convert [x, y, w, h] (COCO) or [x1, y1, x2, y2] / normalized box to YOLO xywh."""
    x, y, a, b = [float(v) for v in bbox]

    # Heuristic: if all values <= 1.0, treat as normalized [cx, cy, w, h] or [x1, y1, x2, y2]
    # Standard HF object-detection datasets (COCO) use pixel [x_min, y_min, width, height].
    if max(x, y, a, b) <= 1.0:
        x1, y1, w, h = x * img_w, y * img_h, a * img_w, b * img_h
    elif x + a <= img_w * 1.05 and y + b <= img_h * 1.05 and a > 0 and b > 0:
        # COCO [x_min, y_min, width, height]
        x1, y1, w, h = x, y, a, b
    else:
        # Pascal VOC [x_min, y_min, x_max, y_max]
        x1, y1, w, h = x, y, a - x, b - y

    x1 = max(0.0, min(x1, img_w))
    y1 = max(0.0, min(y1, img_h))
    w = max(0.0, min(w, img_w - x1))
    h = max(0.0, min(h, img_h - y1))
    if w <= 0 or h <= 0:
        return None

    cx = (x1 + w / 2.0) / img_w
    cy = (y1 + h / 2.0) / img_h
    return cx, cy, w / img_w, h / img_h


def export_split(rows, split_name, image_col, objects_col, bbox_key, cat_key, out_dir):
    img_dir = out_dir / "images" / split_name
    lbl_dir = out_dir / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(rows):
        img = row[image_col].convert("RGB")
        img_w, img_h = img.size
        stem = f"{split_name}_{idx:06d}"

        img.save(img_dir / f"{stem}.jpg", quality=95)

        lines = []
        objs = row[objects_col]
        for bbox, cls_id in zip(objs[bbox_key], objs[cat_key]):
            yolo_box = to_yolo_box(bbox, img_w, img_h)
            if yolo_box is not None:
                cx, cy, nw, nh = yolo_box
                lines.append(f"{int(cls_id)} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        # Always write a .txt file (even if empty) so image/label counts match
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")


def main(output_dir: Path = OUTPUT_DIR):
    print(f"Loading {DATASET_ID} from Hugging Face...")
    ds = load_dataset_with_retry()
    print("Available splits:", list(ds.keys()))

    base_split = ds["train"] if "train" in ds else ds[next(iter(ds.keys()))]
    image_col, objects_col, bbox_key, cat_key = find_columns(base_split)
    class_names = get_class_names(base_split, objects_col, cat_key)
    print(f"Detected columns: image={image_col}, objects={objects_col} ({bbox_key}, {cat_key})")
    print(f"Classes ({len(class_names)}): {class_names}")

    if "validation" in ds or "val" in ds:
        train_rows = ds["train"]
        val_rows = ds["validation"] if "validation" in ds else ds["val"]
    else:
        split = base_split.train_test_split(test_size=VAL_RATIO, seed=SEED)
        train_rows, val_rows = split["train"], split["test"]

    print(f"Exporting {len(train_rows)} train and {len(val_rows)} val samples to {output_dir}...")
    export_split(train_rows, "train", image_col, objects_col, bbox_key, cat_key, output_dir)
    export_split(val_rows, "val", image_col, objects_col, bbox_key, cat_key, output_dir)

    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_names),
        "names": class_names,
    }
    with open(output_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    print("Done! You can now run: python -m computer_vision.train_custom_model")


if __name__ == "__main__":
    main()