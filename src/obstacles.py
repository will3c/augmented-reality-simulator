import cv2
import numpy as np

class ObstacleDetector:
    def __init__(self, min_area_px=1200, max_area_ratio=0.6):
        self.min_area = min_area_px
        self.max_area_ratio = max_area_ratio
        self.selected_index = None

        # 5x5 structuring element for binary morphological cleaning
        self.morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect_obstacles(self, frame, aruco_corners=None):
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 1. Bilateral filter: smooths textures while preserving sharp edges
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)

        # 2. Otsu binarization
        _, thresh = cv2.threshold(
            filtered, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # 3. Mask out the ArUco marker (with small dilation margin)
        if aruco_corners is not None and len(aruco_corners) > 0:
            for marker in aruco_corners:
                pts = marker.reshape((-1, 1, 2)).astype(np.int32)
                cv2.fillPoly(thresh, [pts], 0)

        # 4. Morphological operations: Open (remove speckles) then Close (seal holes)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, self.morph_kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, self.morph_kernel, iterations=2)

        # 5. Extract contours
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS
        )

        valid_obstacles = []
        max_allowed_area = (w * h) * self.max_area_ratio

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if self.min_area < area < max_allowed_area:
                # 6. Douglas-Peucker polygon smoothing
                epsilon = 0.012 * cv2.arcLength(cnt, True)
                smooth_cnt = cv2.approxPolyDP(cnt, epsilon, True)

                M = cv2.moments(smooth_cnt)
                cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
                cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0
                rect = cv2.boundingRect(smooth_cnt)

                valid_obstacles.append({
                    "contour": smooth_cnt,
                    "centroid": (cx, cy),
                    "bbox": rect,
                    "area": area
                })

        return valid_obstacles, thresh

    def select_obstacle_at(self, click_x, click_y, obstacles):
        for i, obs in enumerate(obstacles):
            dist = cv2.pointPolygonTest(obs["contour"], (float(click_x), float(click_y)), False)
            if dist >= 0:
                self.selected_index = i
                return i
            bx, by, bw, bh = obs["bbox"]
            if bx <= click_x <= bx + bw and by <= click_y <= by + bh:
                self.selected_index = i
                return i

        self.selected_index = None
        return None