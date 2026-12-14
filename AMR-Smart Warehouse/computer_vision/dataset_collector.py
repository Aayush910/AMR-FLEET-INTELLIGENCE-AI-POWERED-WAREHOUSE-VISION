import cv2
import os
from datetime import datetime


class WarehouseDatasetCollector:

    def __init__(self, output_dir="datasets/warehouse_custom/raw"):

        self.output_dir = output_dir

        os.makedirs(self.output_dir, exist_ok=True)

        self.image_count = len([
            f for f in os.listdir(self.output_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

        print("Warehouse Dataset Collector initialized.")
        print("Existing images:", self.image_count)

    def collect(self, camera_index=0):

        camera = cv2.VideoCapture(camera_index)

        if not camera.isOpened():
            print("ERROR: Camera could not be opened.")
            return

        print("\nWAREHOUSE DATASET COLLECTION")
        print("-----------------------------")
        print("SPACE = Capture image")
        print("Q = Exit")

        while True:

            success, frame = camera.read()

            if not success:
                print("Could not read camera frame.")
                break

            display = frame.copy()

            cv2.putText(
                display,
                f"Images collected: {self.image_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

            cv2.putText(
                display,
                "SPACE: Capture | Q: Exit",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow("Warehouse Dataset Collector", display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):

                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                filename = f"warehouse_{timestamp}.jpg"

                filepath = os.path.join(
                    self.output_dir,
                    filename
                )

                cv2.imwrite(filepath, frame)

                self.image_count += 1

                print("Saved:", filepath)

            elif key == ord("q"):
                break

        camera.release()
        cv2.destroyAllWindows()

        print("\nCollection completed.")
        print("Total images:", self.image_count)


if __name__ == "__main__":

    collector = WarehouseDatasetCollector()

    collector.collect()