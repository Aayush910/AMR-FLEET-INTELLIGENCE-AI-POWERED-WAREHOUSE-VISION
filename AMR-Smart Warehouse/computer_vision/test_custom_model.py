import cv2
import sys
import os
from ultralytics import YOLO


MODEL_PATH = (
    "experiments/warehouse_training/"
    "amr_warehouse_model/weights/best.pt"
)


def test_model(image_path):

    if not os.path.exists(MODEL_PATH):

        print("Custom model not found.")

        print("Train the model first.")

        return

    if not os.path.exists(image_path):

        print("Image not found:", image_path)

        return

    print("\nLoading custom warehouse model...")

    model = YOLO(MODEL_PATH)

    image = cv2.imread(image_path)

    results = model.predict(
        source=image,
        conf=0.25,
        imgsz=640,
        verbose=False
    )

    annotated = results[0].plot()

    print("\nCUSTOM MODEL DETECTIONS")

    print("Total objects:", len(results[0].boxes))

    for box in results[0].boxes:

        class_id = int(box.cls[0])

        class_name = model.names[class_id]

        confidence = float(box.conf[0])

        print(
            "Object:",
            class_name,
            "| Confidence:",
            round(confidence, 3)
        )

    cv2.imshow(
        "AMR Custom Warehouse Detection",
        annotated
    )

    cv2.waitKey(0)

    cv2.destroyAllWindows()


if __name__ == "__main__":

    image_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "datasets/test_images/image.png"
    )

    test_model(image_path)