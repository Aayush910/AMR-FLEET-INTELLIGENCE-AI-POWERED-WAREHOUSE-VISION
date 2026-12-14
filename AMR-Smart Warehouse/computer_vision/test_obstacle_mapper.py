import json

from computer_vision.obstacle_mapper import ObstacleMapper


# Sample YOLO detections
sample_detections = [

    {
        "class": "person",
        "confidence": 0.91,
        "bbox": [100, 150, 250, 400],
        "center": [175, 275]
    },

    {
        "class": "suitcase",
        "confidence": 0.21,
        "bbox": [967, 880, 1173, 1079],
        "center": [1070, 979]
    },

    {
        "class": "chair",
        "confidence": 0.76,
        "bbox": [400, 300, 550, 500],
        "center": [475, 400]
    },

    {
        "class": "dog",
        "confidence": 0.95,
        "bbox": [600, 200, 800, 450],
        "center": [700, 325]
    }
]


mapper = ObstacleMapper(confidence_threshold=0.15)

obstacles = mapper.process_detections(sample_detections)

print("\n========== OBSTACLE MAPPER TEST ==========")

for obstacle in obstacles:

    print("\nObstacle:", obstacle["type"])

    print("Confidence:", obstacle["confidence"])

    print("Bounding Box:", obstacle["bbox"])

    print("Center:", obstacle["center"])


print("\nTotal input detections:", len(sample_detections))

print("Total accepted obstacles:", len(obstacles))

output_path = mapper.save_obstacles()

print("\nSaved obstacle information:", output_path)