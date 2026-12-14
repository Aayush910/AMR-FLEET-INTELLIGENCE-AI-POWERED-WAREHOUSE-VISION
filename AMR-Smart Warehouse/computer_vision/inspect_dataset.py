import os
from pathlib import Path

DATASET_DIR = Path("datasets/kaggle_warehouse")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def inspect_dataset():

    print("\n======================================")
    print("WAREHOUSE DATASET STRUCTURE INSPECTOR")
    print("======================================")

    if not DATASET_DIR.exists():
        print("Dataset directory does not exist!")
        return

    print("\nDataset location:", DATASET_DIR.resolve())

    print("\nSearching directories and files...\n")

    image_directories = []
    label_directories = []

    total_images = 0
    total_labels = 0

    for root, dirs, files in os.walk(DATASET_DIR):

        current_path = Path(root)

        relative_path = current_path.relative_to(DATASET_DIR)

        depth = len(relative_path.parts)

        if depth > 5:
            dirs[:] = []
            continue

        indent = "    " * depth

        print(f"{indent}[DIR] {current_path.name}/")

        images = [
            f for f in files
            if Path(f).suffix.lower() in IMAGE_EXTENSIONS
        ]

        labels = [
            f for f in files
            if f.lower().endswith(".txt")
        ]

        if images:
            image_directories.append(current_path)
            total_images += len(images)

            print(
                f"{indent}    Images found: {len(images)}"
            )

        if labels:
            label_directories.append(current_path)
            total_labels += len(labels)

            print(
                f"{indent}    Label files found: {len(labels)}"
            )

        for filename in files[:5]:

            print(f"{indent}    {filename}")

        if len(files) > 5:
            print(f"{indent}    ... and {len(files) - 5} more files")

    print("\n======================================")
    print("DATASET SUMMARY")
    print("======================================")

    print("Total images:", total_images)
    print("Total label files:", total_labels)

    print("\nImage directories:")

    for directory in image_directories:
        print(directory)

    print("\nLabel directories:")

    for directory in label_directories:
        print(directory)

    print("\n======================================")


if __name__ == "__main__":

    inspect_dataset()