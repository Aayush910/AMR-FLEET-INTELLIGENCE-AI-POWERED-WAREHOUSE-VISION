import os
import yaml
from pathlib import Path
from collections import Counter

DATASET_DIR = Path("datasets/kaggle_warehouse")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def validate_dataset():

    print("\n======================================")
    print("AMR WAREHOUSE DATASET VALIDATION")
    print("======================================")

    yaml_path = DATASET_DIR / "data.yaml"

    if not yaml_path.exists():
        print("ERROR: data.yaml not found!")
        return

    with open(yaml_path, "r") as file:
        config = yaml.safe_load(file)

    print("\nDataset configuration loaded.")

    names = config.get("names", {})
    nc = config.get("nc", len(names))

    print("Number of classes:", nc)
    print("\nAvailable classes:")

    if isinstance(names, dict):
        for class_id, name in names.items():
            print(class_id, ":", name)
    else:
        for class_id, name in enumerate(names):
            print(class_id, ":", name)

    print("\nChecking dataset folders...")

    for split in ["train", "val", "test"]:

        image_dir = DATASET_DIR / "yolo" / "images" / split
        label_dir = DATASET_DIR / "yolo" / "labels" / split

        if not image_dir.exists():
            print(f"\nERROR: Missing image folder: {image_dir}")
            continue

        if not label_dir.exists():
            print(f"\nERROR: Missing label folder: {label_dir}")
            continue

        images = [
            f for f in image_dir.iterdir()
            if f.suffix.lower() in IMAGE_EXTENSIONS
        ]

        labels = list(label_dir.glob("*.txt"))

        print(f"\n{split.upper()} SET")
        print("Images:", len(images))
        print("Label files:", len(labels))

        if len(images) == 0:
            print("WARNING: No images found.")

        if len(labels) == 0:
            print("WARNING: No labels found.")

        label_counts = Counter()
        invalid_labels = 0

        for label_file in labels:

            with open(label_file, "r") as file:

                for line in file:

                    values = line.strip().split()

                    if len(values) != 5:
                        invalid_labels += 1
                        continue

                    try:
                        class_id = int(float(values[0]))
                        coordinates = [float(x) for x in values[1:]]

                        if not 0 <= class_id < nc:
                            invalid_labels += 1
                            continue

                        if not all(0 <= x <= 1 for x in coordinates):
                            invalid_labels += 1
                            continue

                        label_counts[class_id] += 1

                    except ValueError:
                        invalid_labels += 1

        print("Annotated objects:", sum(label_counts.values()))
        print("Invalid annotations:", invalid_labels)

        if images:
            missing_labels = sum(
                1 for image in images
                if not (label_dir / f"{image.stem}.txt").exists()
            )

            print("Images without label files:", missing_labels)

    print("\n======================================")
    print("DATASET VALIDATION FINISHED")
    print("======================================")


if __name__ == "__main__":
    validate_dataset()