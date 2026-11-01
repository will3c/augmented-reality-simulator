import cv2
import numpy as np

class ObstacleDetector:
    def __init__(self, min_area_px=1000, max_area_ratio=0.7):
        """
        Detects physical tabletop obstacles using Otsu's thresholding.
        """
        self.min_area = min_area_px
        self.max_area_ratio = max_area_ratio
        self.selected_index = None

    def detect_obstacles(self, frame, aruco_corners=None):
        """
        Applies Otsu binarization and extracts physical obstacle contours.
        """
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Otsu thresholding
        _, thresh = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # Exclude ArUco marker region from obstacle mask
        if aruco_corners is not None and len(aruco_corners) > 0:
            for marker in aruco_corners:
                pts = marker.reshape((-1, 1, 2)).astype(np.int32)
                # Expand slightly to avoid border noise
                cv2.fillPoly(thresh, [pts], 0)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        valid_obstacles = []
        max_allowed_area = (w * h) * self.max_area_ratio

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if self.min_area < area < max_allowed_area:
                M = cv2.moments(cnt)
                cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
                cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0
                rect = cv2.boundingRect(cnt)  # (x, y, w, h)

                valid_obstacles.append({
                    "contour": cnt,
                    "centroid": (cx, cy),
                    "bbox": rect,
                    "area": area
                })

        return valid_obstacles, thresh

    def select_obstacle_at(self, click_x, click_y, obstacles):
        """
        Finds the obstacle contour that contains the clicked point (x, y).
        """
        for i, obs in enumerate(obstacles):
            # pointPolygonTest returns >= 0 if inside or on contour
            dist = cv2.pointPolygonTest(obs["contour"], (float(click_x), float(click_y)), False)
            if dist >= 0:
                self.selected_index = i
                return i
            # Fallback: check bounding box with margin
            bx, by, bw, bh = obs["bbox"]
            if bx <= click_x <= bx + bw and by <= click_y <= by + bh:
                self.selected_index = i
                return i

        self.selected_index = None
        return None