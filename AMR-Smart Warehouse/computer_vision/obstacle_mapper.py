import json
import os
from datetime import datetime


class ObstacleMapper:

    def __init__(self, confidence_threshold=0.15):

        self.confidence_threshold = confidence_threshold

        # Objects relevant to warehouse safety
        self.obstacle_classes = {
            "person",
            "suitcase",
            "backpack",
            "handbag",
            "chair",
            "bicycle",
            "car",
            "truck",
            "motorcycle",
            "bench"
        }

        self.obstacles = []

        os.makedirs("experiments/detections", exist_ok=True)

    def process_detections(self, detections):

        self.obstacles = []

        for detection in detections:

            class_name = detection["class"]
            confidence = detection["confidence"]

            # Ignore low-confidence detections
            if confidence < self.confidence_threshold:
                continue

            # Ignore irrelevant objects
            if class_name not in self.obstacle_classes:
                continue

            x1, y1, x2, y2 = detection["bbox"]

            obstacle = {
                "type": class_name,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
                "center": detection["center"],
                "width": x2 - x1,
                "height": y2 - y1,
                "timestamp": datetime.now().isoformat()
            }

            self.obstacles.append(obstacle)

        return self.obstacles

    def save_obstacles(self):

        output_path = "experiments/detections/latest_obstacles.json"

        data = {
            "timestamp": datetime.now().isoformat(),
            "total_obstacles": len(self.obstacles),
            "obstacles": self.obstacles
        }

        with open(output_path, "w") as file:

            json.dump(data, file, indent=4)

        return output_path