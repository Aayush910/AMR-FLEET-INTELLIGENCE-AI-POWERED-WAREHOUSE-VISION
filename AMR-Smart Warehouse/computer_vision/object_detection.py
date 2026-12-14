import cv2
import sys
import json
import os
from datetime import datetime
from ultralytics import YOLOWorld


class WarehouseObjectDetector:

    def __init__(self, model_path="yolov8s-worldv2.pt"):

        print("\nLoading YOLO-World model...")

        self.model = YOLOWorld(model_path)

        # Objects relevant to our warehouse
        self.object_classes = [
            "person",
            "bottle",
            "fan",
            "table",
            "chair",
            "suitcase",
            "backpack",
            "handbag",
            "box",
            "cardboard box",
            "pallet",
            "forklift",
            "warehouse cart",
            "shopping cart",
            "bicycle",
            "car",
            "truck",
            "motorcycle",
            "bench",
            "AMR robot"
        ]

        self.model.set_classes(self.object_classes)

        self.confidence_threshold = 0.10
        self.iou_threshold = 0.45

        os.makedirs("experiments/detections", exist_ok=True)

        print("YOLO-World loaded successfully!")
        print("Custom object categories configured.")

    def detect(self, frame):

        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            imgsz=640,
            verbose=False
        )

        detections = []

        for result in results:

            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                confidence = float(box.conf[0])

                class_id = int(box.cls[0])

                class_name = result.names[class_id]

                detection = {
                    "class": class_name,
                    "confidence": round(confidence, 4),
                    "bbox": [x1, y1, x2, y2],
                    "center": [
                        (x1 + x2) // 2,
                        (y1 + y2) // 2
                    ]
                }

                detections.append(detection)

        annotated_frame = results[0].plot()

        return annotated_frame, detections

    def save_results(self, frame, annotated_frame, detections):

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        image_path = (
            f"experiments/detections/result_{timestamp}.jpg"
        )

        json_path = (
            f"experiments/detections/result_{timestamp}.json"
        )

        cv2.imwrite(image_path, annotated_frame)

        data = {
            "timestamp": timestamp,
            "total_objects": len(detections),
            "detections": detections
        }

        with open(json_path, "w") as file:

            json.dump(data, file, indent=4)

        print("\nDetection results saved:")
        print(image_path)
        print(json_path)

    def run_camera(self, camera_index=0):

        cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():

            print("Could not open camera.")

            return

        print("\nYOLO-World camera detection started.")
        print("Press Q to exit.")

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            annotated, detections = self.detect(frame)

            cv2.putText(
                annotated,
                f"Objects detected: {len(detections)}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "AMR Warehouse - YOLO World",
                annotated
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


def run_detection(source):

    detector = WarehouseObjectDetector()

    if isinstance(source, str):

        frame = cv2.imread(source)

        if frame is None:

            print("Could not load image:", source)

            return

        annotated, detections = detector.detect(frame)

        print("\n========== DETECTION RESULTS ==========")

        print("Total objects:", len(detections))

        for detection in detections:

            print(detection)

        detector.save_results(
            frame,
            annotated,
            detections
        )

        cv2.imshow(
            "YOLO-World Object Detection",
            annotated
        )

        cv2.waitKey(0)

        cv2.destroyAllWindows()

    else:

        detector.run_camera(source)


if __name__ == "__main__":

    source = sys.argv[1] if len(sys.argv) > 1 else 0

    run_detection(source)