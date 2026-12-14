import json
import shutil
from pathlib import Path

import cv2
import numpy as np


# ==========================================================
# PATHS
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_DIR / "datasets" / "raw"
OUTPUT_DIR = PROJECT_DIR / "datasets" / "warehouse_yolo"

SPLITS = ["train", "val", "test"]

IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg"]


# ==========================================================
# LOAD CLASS MAPPING
# ==========================================================

def normalize_class_name(name):
    name = name.strip().lower()
    return "barrel" if name == "barel" else name


def load_class_names():
    class_names = set()

    for split in SPLITS:
        annotation_dir = RAW_DIR / split / "annotations"
        for json_path in annotation_dir.glob("*_labels.json"):
            with open(json_path, "r", encoding="utf-8") as file:
                annotation_data = json.load(file)

            for details in annotation_data.values():
                for name in details.get("class", "").split(","):
                    name = normalize_class_name(name)
                    if name and name != "data":
                        class_names.add(name)

    class_names = sorted(class_names)
    if not class_names:
        raise ValueError(f"No object classes found in {RAW_DIR}")

    class_to_id = {
        name: index
        for index, name in enumerate(class_names)
    }

    print("\nLoaded classes:", len(class_names))

    for index, name in enumerate(class_names):
        print(f"{index}: {name}")

    return class_names, class_to_id


# ==========================================================
# MAP SEMANTIC IDs TO CLASS IDs
# ==========================================================

def load_semantic_mapping(json_path, class_to_id):

    with open(json_path, "r", encoding="utf-8") as file:
        annotation_data = json.load(file)

    semantic_to_class = {}

    aliases = {
        "barel": "barrel"
    }

    for semantic_id, details in annotation_data.items():

        class_string = details.get("class", "")

        tokens = [
            token.strip().lower()
            for token in class_string.split(",")
        ]

        matched_class = None

        for token in tokens:
            token = normalize_class_name(aliases.get(token, token))

            if token in class_to_id:
                matched_class = token
                break

        if matched_class is not None:

            semantic_to_class[int(semantic_id)] = (
                class_to_id[matched_class]
            )

    return semantic_to_class


# ==========================================================
# CONVERT BOUNDING BOX TO YOLO FORMAT
# ==========================================================

def convert_box_to_yolo(x1, y1, x2, y2, image_width, image_height):

    # Clip coordinates to image boundaries.

    x1 = max(0, min(float(x1), image_width))
    x2 = max(0, min(float(x2), image_width))

    y1 = max(0, min(float(y1), image_height))
    y2 = max(0, min(float(y2), image_height))

    box_width = x2 - x1
    box_height = y2 - y1

    if box_width <= 0 or box_height <= 0:
        return None

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    # Normalize coordinates.

    center_x /= image_width
    center_y /= image_height

    box_width /= image_width
    box_height /= image_height

    return (
        center_x,
        center_y,
        box_width,
        box_height
    )


# ==========================================================
# CONVERT ONE IMAGE
# ==========================================================

def convert_one_image(
    image_path,
    json_path,
    npy_path,
    output_image_path,
    output_label_path,
    class_to_id
):

    image = cv2.imread(str(image_path))

    if image is None:
        return False, "Could not read image"

    image_height, image_width = image.shape[:2]

    # Load semantic ID to class ID mapping.

    semantic_mapping = load_semantic_mapping(
        json_path,
        class_to_id
    )

    # Load bounding box array.

    boxes = np.load(npy_path, allow_pickle=False)

    required_fields = {
        "semanticId",
        "x_min",
        "y_min",
        "x_max",
        "y_max"
    }

    if boxes.dtype.names is None:
        return False, "Unexpected NPY format"

    if not required_fields.issubset(set(boxes.dtype.names)):
        return False, "Missing bounding box fields"

    yolo_lines = []

    for box in boxes:

        semantic_id = int(box["semanticId"])

        # Ignore semantic IDs without a known class.

        if semantic_id not in semantic_mapping:
            continue

        class_id = semantic_mapping[semantic_id]

        x1 = box["x_min"]
        y1 = box["y_min"]
        x2 = box["x_max"]
        y2 = box["y_max"]

        yolo_box = convert_box_to_yolo(
            x1,
            y1,
            x2,
            y2,
            image_width,
            image_height
        )

        if yolo_box is None:
            continue

        cx, cy, width, height = yolo_box

        yolo_lines.append(
            f"{class_id} "
            f"{cx:.6f} "
            f"{cy:.6f} "
            f"{width:.6f} "
            f"{height:.6f}"
        )

    # Save image.

    shutil.copy2(
        image_path,
        output_image_path
    )

    # Save YOLO annotation.

    with open(output_label_path, "w", encoding="utf-8") as file:

        file.write("\n".join(yolo_lines))

    return True, len(yolo_lines)


# ==========================================================
# CONVERT COMPLETE DATASET
# ==========================================================

def convert_dataset(class_names, class_to_id):

    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {RAW_DIR}"
        )

    # Rebuild only the generated YOLO output directory.

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    total_converted = 0
    total_skipped = 0

    for split in SPLITS:

        print("\n" + "=" * 60)
        print("PROCESSING:", split.upper())
        print("=" * 60)

        source_images = RAW_DIR / split / "images"
        source_annotations = RAW_DIR / split / "annotations"

        destination_images = OUTPUT_DIR / "images" / split
        destination_labels = OUTPUT_DIR / "labels" / split

        destination_images.mkdir(
            parents=True,
            exist_ok=True
        )

        destination_labels.mkdir(
            parents=True,
            exist_ok=True
        )

        if not source_images.exists():
            print("Image directory missing:", source_images)
            continue

        image_files = sorted([
            path
            for path in source_images.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        ])

        converted = 0
        skipped = 0
        total_boxes = 0

        for image_path in image_files:

            stem = image_path.stem

            json_path = (
                source_annotations
                / f"{stem}_labels.json"
            )

            npy_path = (
                source_annotations
                / f"{stem}_bbox.npy"
            )

            # Both annotation files are required.

            if not json_path.exists() or not npy_path.exists():
                skipped += 1
                continue

            output_image_path = (
                destination_images
                / image_path.name
            )

            output_label_path = (
                destination_labels
                / f"{stem}.txt"
            )

            try:

                success, result = convert_one_image(
                    image_path,
                    json_path,
                    npy_path,
                    output_image_path,
                    output_label_path,
                    class_to_id
                )

                if success:
                    converted += 1
                    total_boxes += result
                else:
                    skipped += 1
                    print(f"Skipped {stem}: {result}")

            except Exception as error:

                skipped += 1

                print(
                    f"Error processing {stem}: {error}"
                )

        total_converted += converted
        total_skipped += skipped

        print("\nSplit results:")
        print("Images found:", len(image_files))
        print("Successfully converted:", converted)
        print("Skipped:", skipped)
        print("YOLO bounding boxes:", total_boxes)

    return total_converted, total_skipped


# ==========================================================
# CREATE YOLO DATA CONFIGURATION
# ==========================================================

def create_data_yaml(class_names):

    yaml_path = OUTPUT_DIR / "data.yaml"

    absolute_path = str(
        OUTPUT_DIR.resolve()
    ).replace("\\", "/")

    lines = [
        f"path: '{absolute_path}'",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"nc: {len(class_names)}",
        "names:"
    ]

    for index, name in enumerate(class_names):

        lines.append(
            f"  {index}: {name}"
        )

    with open(yaml_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print("\nCreated YOLO configuration:")
    print(yaml_path)


# ==========================================================
# VERIFY CONVERSION
# ==========================================================

def verify_dataset():

    print("\n" + "=" * 60)
    print("DATASET VERIFICATION")
    print("=" * 60)

    for split in SPLITS:

        image_dir = OUTPUT_DIR / "images" / split
        label_dir = OUTPUT_DIR / "labels" / split

        images = list(image_dir.glob("*"))
        labels = list(label_dir.glob("*.txt"))

        print(f"\n{split.upper()}")
        print("Images:", len(images))
        print("Labels:", len(labels))

        if labels:

            sample_label = labels[0]

            print("Sample label:", sample_label.name)

            with open(sample_label, "r") as file:
                print("Sample contents:")
                print(file.read()[:1000])


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    print("\nWAREHOUSE DATASET CONVERTER")
    print("=" * 60)

    class_names, class_to_id = load_class_names()

    converted, skipped = convert_dataset(
        class_names,
        class_to_id
    )

    create_data_yaml(class_names)

    verify_dataset()

    print("\n" + "=" * 60)
    print("CONVERSION FINISHED")
    print("=" * 60)

    print("Total converted images:", converted)
    print("Total skipped images:", skipped)

    print("\nYOLO dataset location:")
    print(OUTPUT_DIR)