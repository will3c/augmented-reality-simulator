import cv2
import numpy as np
from ultralytics import YOLO

class MLDetector:
    def __init__(self, model_name="yolov8n-seg.pt", conf_thresh=0.35):
        self.model = YOLO(model_name)
        self.conf = conf_thresh

    def detect_obstacles(self, frame, aruco_corners=None):
        h_frame, w_frame = frame.shape[:2]
        results = self.model(frame, verbose=False, conf=self.conf)
        valid_obstacles = []

        if not results or len(results) == 0:
            return valid_obstacles, None

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return valid_obstacles, None

        boxes = result.boxes
        masks = result.masks if (hasattr(result, 'masks') and result.masks is not None) else None

        for idx, box in enumerate(boxes):
            conf = float(box.conf[0].item())
            cls_id = int(box.cls[0].item())
            label = self.model.names[cls_id]

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_frame, x2), min(h_frame, y2)
            bw, bh = x2 - x1, y2 - y1

            if bw < 20 or bh < 20:
                continue

            if aruco_corners is not None and len(aruco_corners) > 0:
                pts = aruco_corners[0].reshape((4, 2))
                mx, my = np.mean(pts[:, 0]), np.mean(pts[:, 1])
                if x1 <= mx <= x2 and y1 <= my <= y2:
                    continue

            if masks is not None and len(masks.xy) > idx:
                poly = masks.xy[idx]
                if len(poly) > 2:
                    cnt = poly.reshape((-1, 1, 2)).astype(np.int32)
                else:
                    cnt = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.int32)
            else:
                cnt = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.int32)

            bx, by, bw_tight, bh_tight = cv2.boundingRect(cnt)
            M = cv2.moments(cnt)
            cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else (bx + bw_tight // 2)
            cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else (by + bh_tight // 2)

            valid_obstacles.append({
                "contour": cnt,
                "centroid": (cx, cy),
                "bbox": (bx, by, bw_tight, bh_tight),
                "area": cv2.contourArea(cnt),
                "label": f"{label} {conf:.2f}"
            })

        return valid_obstacles, None