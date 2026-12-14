import json
import numpy as np
from pathlib import Path

BASE_DIR = Path("datasets/kaggle_warehouse/raw")

def inspect_split(split):

    annotation_dir = BASE_DIR / split / "annotations"

    print("\n" + "=" * 55)
    print("INSPECTING:", split.upper())
    print("=" * 55)

    if not annotation_dir.exists():
        print("Annotation directory not found.")
        return

    json_files = sorted(annotation_dir.glob("*_labels.json"))
    npy_files = sorted(annotation_dir.glob("*_bbox.npy"))

    print("JSON annotation files:", len(json_files))
    print("Bounding box NPY files:", len(npy_files))

    # Inspect JSON annotation
    if json_files:

        json_path = json_files[0]

        print("\nSample JSON file:", json_path.name)

        with open(json_path, "r") as file:
            data = json.load(file)

        print("\nJSON structure:")

        if isinstance(data, dict):

            print("Top-level keys:", list(data.keys()))

            for key, value in data.items():

                print("\nKey:", key)
                print("Type:", type(value).__name__)

                if isinstance(value, list):
                    print("Number of entries:", len(value))
                    print("First entries:", value[:3])

                elif isinstance(value, dict):
                    print("Sample:", dict(list(value.items())[:3]))

                else:
                    print("Value:", value)

        elif isinstance(data, list):

            print("Number of entries:", len(data))
            print("First entries:", data[:5])

    # Inspect NumPy bounding boxes
    if npy_files:

        npy_path = npy_files[0]

        print("\nSample NPY file:", npy_path.name)

        boxes = np.load(npy_path, allow_pickle=True)

        print("Array shape:", boxes.shape)
        print("Array dtype:", boxes.dtype)

        print("Sample bounding boxes:")

        print(boxes[:5] if boxes.ndim > 0 else boxes.item())


def inspect_class_mapping():

    mapping_path = Path("datasets/kaggle_warehouse/class_mapping.json")

    print("\n" + "=" * 55)
    print("CLASS MAPPING")
    print("=" * 55)

    if not mapping_path.exists():
        print("class_mapping.json not found.")
        return

    with open(mapping_path, "r") as file:
        mapping = json.load(file)

    print(json.dumps(mapping, indent=4))


if __name__ == "__main__":

    inspect_class_mapping()

    inspect_split("train")

    inspect_split("val")

    inspect_split("test")