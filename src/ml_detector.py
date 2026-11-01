import cv2
import numpy as np
from ultralytics import YOLO

class MLDetector:
    def __init__(self, model_name="yolov8n.pt", conf_thresh=0.35):
        """
        Lightweight deep learning object detector using YOLOv8-Nano.
        """
        self.model = YOLO(model_name)
        self.conf = conf_thresh
        self.selected_index = None

        # Common tabletop object classes in COCO dataset
        self.target_classes = {
            39: "bottle", 41: "cup", 42: "fork", 43: "knife", 44: "spoon",
            45: "bowl", 63: "laptop", 64: "mouse", 66: "keyboard",
            67: "cell phone", 73: "book", 74: "clock", 75: "vase"
        }

    def detect_obstacles(self, frame, aruco_corners=None):
        """
        Runs YOLO inference and formats detections into obstacle structures.
        """
        results = self.model(frame, verbose=False, conf=self.conf)
        valid_obstacles = []

        if not results or len(results[0].boxes) == 0:
            return valid_obstacles, None

        boxes = results[0].boxes
        for box in boxes:
            cls_id = int(box.cls[0].item())
            # Accept target tabletop objects or anything with confidence > 0.5
            conf = float(box.conf[0].item())
            label = self.model.names[cls_id]

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            bw, bh = x2 - x1, y2 - y1
            cx, cy = x1 + bw // 2, y1 + bh // 2

            # Check if this box overlaps the ArUco marker
            is_aruco = False
            if aruco_corners is not None and len(aruco_corners) > 0:
                for marker in aruco_corners:
                    pts = marker.reshape((4, 2))
                    mx, my = np.mean(pts[:, 0]), np.mean(pts[:, 1])
                    if x1 <= mx <= x2 and y1 <= my <= y2:
                        is_aruco = True
                        break

            if is_aruco:
                continue

            # Synthesize a rectangular contour for collision compatibility
            contour = np.array([
                [[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]
            ], dtype=np.int32)

            valid_obstacles.append({
                "contour": contour,
                "centroid": (cx, cy),
                "bbox": (x1, y1, bw, bh),
                "area": bw * bh,
                "label": f"{label} {conf:.2f}"
            })

        return valid_obstacles, None

    def select_obstacle_at(self, click_x, click_y, obstacles):
        for i, obs in enumerate(obstacles):
            bx, by, bw, bh = obs["bbox"]
            if bx <= click_x <= bx + bw and by <= click_y <= by + bh:
                self.selected_index = i
                return i
        self.selected_index = None
        return None