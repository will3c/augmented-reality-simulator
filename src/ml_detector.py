import cv2
import numpy as np
from ultralytics import YOLO

class MLDetector:
    def __init__(self, model_name="yolov8n-seg.pt", conf_thresh=0.35):
        """
        Detector supporting both instance segmentation masks (Mode 3)
        and bounding-box based local Otsu segmentation (Mode 2).
        """
        self.model = YOLO(model_name)
        self.conf = conf_thresh
        self.selected_index = None
        self.morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def detect_obstacles(self, frame, aruco_corners=None, mode="YOLO_SEG"):
        """
        :param mode: 'YOLO_SEG' (AI polygon masks) or 'YOLO_OTSU' (Local Otsu inside bounding boxes)
        """
        h_frame, w_frame = frame.shape[:2]
        results = self.model(frame, verbose=False, conf=self.conf)
        valid_obstacles = []
        preview = np.zeros((h_frame, w_frame), dtype=np.uint8)

        if not results or len(results) == 0:
            return valid_obstacles, preview

        # Acceder al resultado del fotograma actual
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return valid_obstacles, preview

        boxes = result.boxes
        masks = result.masks if (hasattr(result, 'masks') and result.masks is not None) else None

        for idx, box in enumerate(boxes):
            conf = float(box.conf.item())
            cls_id = int(box.cls.item())
            label = self.model.names[cls_id]

            x1, y1, x2, y2 = map(int, box.xyxy.tolist()[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_frame, x2), min(h_frame, y2)
            bw, bh = x2 - x1, y2 - y1

            if bw < 20 or bh < 20:
                continue

            # Exclude overlapping ArUco marker
            if aruco_corners is not None and len(aruco_corners) > 0:
                pts = aruco_corners[0].reshape((4, 2))
                mx, my = np.mean(pts[:, 0]), np.mean(pts[:, 1])
                if x1 <= mx <= x2 and y1 <= my <= y2:
                    continue

            # --- MODE 3: YOLO NATIVE INSTANCE SEGMENTATION ---
            if mode == "YOLO_SEG" and masks is not None and len(masks.xy) > idx:
                poly = masks.xy[idx]
                if len(poly) > 2:
                    cnt = poly.reshape((-1, 1, 2)).astype(np.int32)
                else:
                    cnt = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.int32)
                cv2.drawContours(preview, [cnt], -1, 255, cv2.FILLED)

            # --- MODE 2: HYBRID (LOCAL OTSU INSIDE YOLO ROI) ---
            else:
                roi = frame[y1:y2, x1:x2]
                roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                roi_blur = cv2.GaussianBlur(roi_gray, (5, 5), 0)

                # Local Otsu within the isolated object box
                _, roi_thresh = cv2.threshold(roi_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                roi_thresh = cv2.morphologyEx(roi_thresh, cv2.MORPH_OPEN, self.morph_kernel)
                roi_thresh = cv2.morphologyEx(roi_thresh, cv2.MORPH_CLOSE, self.morph_kernel)
                preview_roi = preview[y1:y2, x1:x2]
                cv2.bitwise_or(preview_roi, roi_thresh, dst=preview_roi)

                local_cnts, _ = cv2.findContours(roi_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if local_cnts:
                    largest_cnt = max(local_cnts, key=cv2.contourArea)
                    cnt = largest_cnt + np.array([x1, y1])
                else:
                    cnt = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.int32)

            # Centroid calculation
            M = cv2.moments(cnt)
            cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else (x1 + bw // 2)
            cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else (y1 + bh // 2)

            valid_obstacles.append({
                "contour": cnt,
                "centroid": (cx, cy),
                "bbox": (x1, y1, bw, bh),
                "area": cv2.contourArea(cnt),
                "label": f"{label} {conf:.2f}"
            })

        return valid_obstacles, preview