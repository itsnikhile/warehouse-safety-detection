"""
Real-Time Warehouse Safety Object Detection using YOLOv8
Author: Nikhil E
"""

from ultralytics import YOLO
import cv2
import numpy as np
import json
import time

# --- Config ---
MODEL_PATH = "warehouse_yolov8m.engine"   # TensorRT engine for edge
CONF_THRESHOLD = 0.50
IOU_THRESHOLD = 0.45
PROXIMITY_THRESHOLD_PX = 150             # ~2 metres at calibrated camera

CLASS_NAMES = {0: "worker", 1: "forklift", 2: "hard-hat", 3: "safety-vest", 4: "danger-zone"}
WORKER_CLASS = 0
FORKLIFT_CLASS = 1

# Polygon danger zones per camera (pixel coordinates)
DANGER_ZONES = {
    "cam_01": np.array([[100, 200], [400, 200], [400, 500], [100, 500]]),
    "cam_02": np.array([[50, 300], [350, 300], [350, 600], [50, 600]]),
}


def load_model(model_path: str) -> YOLO:
    """Load YOLOv8 model (TensorRT engine or .pt weights)."""
    model = YOLO(model_path)
    print(f"Model loaded: {model_path}")
    return model


def is_in_danger_zone(cx: float, cy: float, zone_polygon: np.ndarray) -> bool:
    """Check if a point (cx, cy) is inside a polygon danger zone."""
    point = (int(cx), int(cy))
    result = cv2.pointPolygonTest(zone_polygon, point, measureDist=False)
    return result >= 0


def check_proximity(workers: list, forklifts: list) -> list:
    """Return pairs of (worker, forklift) that are dangerously close."""
    alerts = []
    for w in workers:
        wx, wy = w["cx"], w["cy"]
        for f in forklifts:
            fx, fy = f["cx"], f["cy"]
            dist = ((wx - fx) ** 2 + (wy - fy) ** 2) ** 0.5
            if dist < PROXIMITY_THRESHOLD_PX:
                alerts.append({
                    "type": "proximity_alert",
                    "worker_box": w["box"],
                    "forklift_box": f["box"],
                    "distance_px": round(dist, 1),
                    "estimated_metres": round(dist / 75, 2)  # calibration factor
                })
    return alerts


def process_frame(frame: np.ndarray, model: YOLO, camera_id: str = "cam_01") -> dict:
    """
    Run detection on a single frame and return safety alerts.

    Returns:
        dict with 'annotated_frame' and 'alerts' list
    """
    results = model.predict(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, device="cuda")[0]

    workers, forklifts = [], []
    for box in results.boxes:
        cls = int(box.cls[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        obj = {"cls": cls, "cx": cx, "cy": cy, "box": [x1, y1, x2, y2], "conf": float(box.conf[0])}
        if cls == WORKER_CLASS:
            workers.append(obj)
        elif cls == FORKLIFT_CLASS:
            forklifts.append(obj)

    alerts = check_proximity(workers, forklifts)

    # Check workers inside danger zones
    zone = DANGER_ZONES.get(camera_id)
    if zone is not None:
        for w in workers:
            if is_in_danger_zone(w["cx"], w["cy"], zone):
                alerts.append({"type": "zone_violation", "worker_box": w["box"]})

    annotated = results.plot()
    return {"annotated_frame": annotated, "alerts": alerts}


def run_stream(source: str, model: YOLO, camera_id: str = "cam_01"):
    """Process a live video stream and display annotated output."""
    cap = cv2.VideoCapture(source)
    fps_times = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.time()
        output = process_frame(frame, model, camera_id)
        fps_times.append(time.time() - t0)

        # Log alerts
        for alert in output["alerts"]:
            print(f"[ALERT] {json.dumps(alert)}")

        # Show FPS overlay
        avg_fps = 1.0 / (sum(fps_times[-30:]) / len(fps_times[-30:]))
        cv2.putText(output["annotated_frame"], f"FPS: {avg_fps:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Warehouse Safety Detection", output["annotated_frame"])
        if cv2.waitKey(1) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    model = load_model(MODEL_PATH)
    run_stream(source=0, model=model)  # 0 = webcam, or pass RTSP URL
