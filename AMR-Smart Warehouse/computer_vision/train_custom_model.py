import torch
from pathlib import Path
from ultralytics import YOLO


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_CONFIG = (
    PROJECT_DIR / "datasets" / "warehouse_yolo" / "data.yaml"
)

MODEL_NAME = "yolo11n.pt"

EPOCHS = 50
IMAGE_SIZE = 640
BATCH_SIZE = 8

PROJECT_NAME = "experiments/warehouse_training"
RUN_NAME = "warehouse_yolo11"

# ==========================================================
# ENVIRONMENT CHECK
# ==========================================================

def check_environment():

    print("\nWAREHOUSE MODEL TRAINING")
    print("=" * 55)

    print("PyTorch version:", torch.__version__)

    cuda_available = torch.cuda.is_available()

    if cuda_available:
        device = 0
        print("GPU available:", torch.cuda.get_device_name(0))
        print("Training device: CUDA GPU")
    else:
        device = "cpu"
        print("GPU available: No")
        print("Training device: CPU")

    return device


# ==========================================================
# DATASET VALIDATION
# ==========================================================

def validate_dataset():

    if not DATASET_CONFIG.exists():
        raise FileNotFoundError(
            f"Dataset configuration missing: {DATASET_CONFIG}\n"
            "Run python -m computer_vision.convert_dataset first."
        )

    required_directories = [
        PROJECT_DIR / "datasets/warehouse_yolo/images/train",
        PROJECT_DIR / "datasets/warehouse_yolo/images/val",
        PROJECT_DIR / "datasets/warehouse_yolo/labels/train",
        PROJECT_DIR / "datasets/warehouse_yolo/labels/val",
    ]

    for directory in required_directories:

        if not directory.exists():
            raise FileNotFoundError(
                f"Required directory missing: {directory}"
            )

    train_images = list(
        (PROJECT_DIR / "datasets/warehouse_yolo/images/train").glob("*")
    )

    val_images = list(
        (PROJECT_DIR / "datasets/warehouse_yolo/images/val").glob("*")
    )

    train_labels = list(
        (PROJECT_DIR / "datasets/warehouse_yolo/labels/train").glob("*.txt")
    )

    val_labels = list(
        (PROJECT_DIR / "datasets/warehouse_yolo/labels/val").glob("*.txt")
    )

    print("\nDataset verification:")
    print("Training images:", len(train_images))
    print("Validation images:", len(val_images))
    print("Training labels:", len(train_labels))
    print("Validation labels:", len(val_labels))

    if not train_images or not val_images:
        raise RuntimeError("Training or validation images are missing.")

    if len(train_images) != len(train_labels):
        raise RuntimeError(
            "Training image/label counts do not match."
        )

    if len(val_images) != len(val_labels):
        raise RuntimeError(
            "Validation image/label counts do not match."
        )

    print("\nDataset validation successful.")


# ==========================================================
# TRAIN MODEL
# ==========================================================

def train_model(device):

    print("\nLoading YOLO11 model...")

    model = YOLO(MODEL_NAME)

    print("Model loaded successfully.")

    print("\nStarting training...")
    print("Epochs:", EPOCHS)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Device:", device)

    results = model.train(

        data=str(DATASET_CONFIG),

        epochs=EPOCHS,

        imgsz=IMAGE_SIZE,

        batch=BATCH_SIZE,

        device=device,

        workers=0,

        project=str(PROJECT_DIR / PROJECT_NAME),

        name=RUN_NAME,

        exist_ok=True,

        pretrained=True,

        optimizer="auto",

        patience=12,

        save=True,

        plots=True,

        verbose=True,

        seed=42

    )

    print("\nTraining completed!")

    best_model = (
        PROJECT_DIR
        / PROJECT_NAME
        / RUN_NAME
        / "weights"
        / "best.pt"
    )

    last_model = (
        PROJECT_DIR
        / PROJECT_NAME
        / RUN_NAME
        / "weights"
        / "last.pt"
    )

    print("\nBest model:", best_model)
    print("Last model:", last_model)

    if best_model.exists():
        print("\nBEST MODEL CREATED SUCCESSFULLY!")
    else:
        print("\nWARNING: Best model file was not found.")

    return best_model


# ==========================================================
# EVALUATE MODEL
# ==========================================================

def evaluate_model(best_model, device):

    if not best_model.exists():
        print("Evaluation skipped: trained model not found.")
        return

    print("\nEvaluating model on validation dataset...")

    model = YOLO(str(best_model))

    metrics = model.val(
        data=str(DATASET_CONFIG),
        split="val",
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=device,
        workers=0,
        plots=True
    )

    print("\nVALIDATION RESULTS")
    print("=" * 55)

    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)
    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)

    test_images = PROJECT_DIR / "datasets/warehouse_yolo/images/test"
    test_labels = PROJECT_DIR / "datasets/warehouse_yolo/labels/test"

    if test_images.exists() and test_labels.exists():
        print("\nEvaluating model on test dataset...")

        test_metrics = model.val(
            data=str(DATASET_CONFIG),
            split="test",
            imgsz=IMAGE_SIZE,
            batch=BATCH_SIZE,
            device=device,
            workers=0,
            plots=True
        )

        print("\nTEST RESULTS")
        print("=" * 55)

        print("Test mAP50:", test_metrics.box.map50)
        print("Test mAP50-95:", test_metrics.box.map)
        print("Test Precision:", test_metrics.box.mp)
        print("Test Recall:", test_metrics.box.mr)
    else:
        print("\nTest split not found: test evaluation skipped.")


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    try:

        device = check_environment()

        validate_dataset()

        best_model = train_model(device)

        evaluate_model(best_model, device)

        print("\n" + "=" * 55)
        print("WAREHOUSE MODEL PIPELINE FINISHED")
        print("=" * 55)

    except Exception as error:

        print("\nTRAINING ERROR:")
        print(error)

        raise