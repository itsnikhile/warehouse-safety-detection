"""
YOLOv8 Fine-tuning Script for Warehouse Safety Dataset
Author: Nikhil E
"""

from ultralytics import YOLO
import yaml
import os

# Dataset config — expects Roboflow-style YOLO format
DATASET_YAML = "dataset/data.yaml"
BASE_MODEL = "yolov8m.pt"          # Start from pretrained medium model
EPOCHS = 50
IMG_SIZE = 640
BATCH_SIZE = 16
PROJECT_NAME = "warehouse-safety"
RUN_NAME = "yolov8m-finetune-v1"


def create_dataset_yaml():
    """Create dataset config file if it doesn't exist."""
    config = {
        "path": os.path.abspath("dataset"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 5,
        "names": ["worker", "forklift", "hard-hat", "safety-vest", "danger-zone"]
    }
    os.makedirs("dataset", exist_ok=True)
    with open(DATASET_YAML, "w") as f:
        yaml.dump(config, f)
    print(f"Dataset YAML written to {DATASET_YAML}")


def train():
    """Fine-tune YOLOv8 on the warehouse safety dataset."""
    create_dataset_yaml()
    model = YOLO(BASE_MODEL)

    results = model.train(
        data=DATASET_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        project=PROJECT_NAME,
        name=RUN_NAME,
        # Augmentations
        mosaic=1.0,
        mixup=0.1,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        flipud=0.0,
        fliplr=0.5,
        # Class weights to handle imbalance (forklifts are rare)
        cls=1.5,
        # Early stopping
        patience=10,
        device="cuda",
        workers=8,
        amp=True,           # Mixed precision training
        verbose=True
    )
    print(f"\nTraining complete. Best mAP@0.5: {results.results_dict['metrics/mAP50(B)']:.4f}")
    return results


def export_tensorrt():
    """Export best weights to TensorRT FP16 for edge deployment."""
    best_weights = f"{PROJECT_NAME}/{RUN_NAME}/weights/best.pt"
    model = YOLO(best_weights)
    model.export(format="engine", half=True, device=0)
    print(f"TensorRT engine exported: {best_weights.replace('.pt', '.engine')}")


if __name__ == "__main__":
    train()
    export_tensorrt()
