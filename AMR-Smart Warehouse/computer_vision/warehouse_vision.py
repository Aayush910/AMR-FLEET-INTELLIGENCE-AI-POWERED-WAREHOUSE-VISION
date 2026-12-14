import cv2
import os

from computer_vision.object_detection import WarehouseObjectDetector
from computer_vision.obstacle_mapper import ObstacleMapper


class WarehouseVisionSystem:

    def __init__(self):

        print("\nInitializing Warehouse Vision System...")

        self.detector = WarehouseObjectDetector()

        self.mapper = ObstacleMapper(
            confidence_threshold=0.15
        )

        os.makedirs("experiments/detections", exist_ok=True)

        print("Warehouse Vision System Ready!")

    def process_frame(self, frame):

        # 1. Detect objects using YOLO
        annotated_frame, detections = self.detector.detect(frame)

        # 2. Filter relevant warehouse obstacles
        obstacles = self.mapper.process_detections(detections)

        # 3. Save obstacle information
        output_path = self.mapper.save_obstacles()

        # 4. Display detection information
        print("\n========== WAREHOUSE VISION ==========")

        print("Objects detected:", len(detections))
        print("Relevant obstacles:", len(obstacles))

        for obstacle in obstacles:

            print(
                obstacle["type"],
                "| Confidence:",
                obstacle["confidence"],
                "| Position:",
                obstacle["center"]
            )

        print("Saved:", output_path)

        return annotated_frame, detections, obstacles

    def run_camera(self, camera_index=0):

        cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():

            print("ERROR: Could not access camera.")

            return

        print("\nLive Warehouse Vision Started")
        print("Press Q to exit.")

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Camera frame unavailable.")
                break

            annotated_frame, detections, obstacles = self.process_frame(frame)

            # Display object count
            cv2.putText(
                annotated_frame,
                f"Detected Objects: {len(detections)}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            # Display obstacle count
            cv2.putText(
                annotated_frame,
                f"Warehouse Obstacles: {len(obstacles)}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

            cv2.imshow(
                "AMR Warehouse - Computer Vision",
                annotated_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

        print("\nWarehouse Vision Stopped.")


if __name__ == "__main__":

    vision = WarehouseVisionSystem()

    vision.run_camera()