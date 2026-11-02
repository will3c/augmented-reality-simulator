import cv2
import numpy as np

class ObstacleDetector:
    def __init__(self, min_area=800, max_area_ratio=0.85):
        self.min_area = min_area
        self.max_area_ratio = max_area_ratio
        self.selected_index = None
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    def detect_obstacles(self, frame, aruco_corners=None):
        h, w = frame.shape[:2]
        total_frame_area = h * w
        max_area = total_frame_area * self.max_area_ratio

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Otsu thresholding
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Morphological filtering to remove pepper noise and fill small holes
        thresh_clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, self.kernel)
        thresh_clean = cv2.morphologyEx(thresh_clean, cv2.MORPH_CLOSE, self.kernel)

        contours, _ = cv2.findContours(thresh_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_obstacles = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if self.min_area < area < max_area:
                x, y, bw, bh = cv2.boundingRect(cnt)

                # Ignore the region if it overlaps the ArUco marker
                if aruco_corners is not None and len(aruco_corners) > 0:
                    pts = aruco_corners[0].reshape((4, 2))
                    mx, my = np.mean(pts[:, 0]), np.mean(pts[:, 1])
                    if x <= mx <= x + bw and y <= my <= y + bh:
                        continue

                M = cv2.moments(cnt)
                cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else (x + bw // 2)
                cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else (y + bh // 2)

                valid_obstacles.append({
                    "contour": cnt,
                    "centroid": (cx, cy),
                    "bbox": (x, y, bw, bh),
                    "area": area,
                    "label": f"Contour {len(valid_obstacles) + 1}"
                })

        return valid_obstacles, thresh_clean