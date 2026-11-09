import cv2
import numpy as np

from src.geometry import MetricGeometry
from src.physics import VirtualSphere

class FrameRenderer:
    @staticmethod
    def generate_virtual_sphere_points(radius=0.08, center=(0.0, 0.0, 0.18), lat_divisions=8, lon_divisions=12):
        sphere = VirtualSphere(
            radius=radius,
            center=center,
            lat_divisions=lat_divisions,
            lon_divisions=lon_divisions,
        )
        return sphere.points

    @staticmethod
    def draw_virtual_sphere(frame, rvec, tvec, camera_matrix, dist_coeffs, radius=0.08, center=(0.0, 0.0, 0.18), color=(255, 180, 80)):
        if rvec is None or tvec is None or camera_matrix is None:
            return

        sphere = VirtualSphere(
            radius=radius,
            center=center,
            lat_divisions=8,
            lon_divisions=12,
        )
        projected = sphere.project(rvec, tvec, camera_matrix, dist_coeffs)
        if projected.size == 0:
            return

        h, w = frame.shape[:2]
        valid = (
            np.isfinite(projected).all(axis=1)
            & (projected[:, 0] >= 0)
            & (projected[:, 0] < w)
            & (projected[:, 1] >= 0)
            & (projected[:, 1] < h)
        )

        if not valid.any():
            return

        points = projected[valid]
        for x, y in points:
            cv2.circle(frame, (int(round(x)), int(round(y))), 2, color, -1)

        for lat_idx in range(sphere.lat_divisions):
            start = lat_idx * sphere.lon_divisions
            end = start + sphere.lon_divisions
            ring = projected[start:end]
            ring_valid = valid[start:end]
            if ring_valid.sum() >= 2:
                ring_pts = np.int32(ring[ring_valid])
                if ring_pts.shape[0] >= 2:
                    cv2.polylines(frame, [ring_pts], False, color, 1)

        for lon_idx in range(sphere.lon_divisions):
            ring = projected[lon_idx::sphere.lon_divisions]
            ring_valid = valid[lon_idx::sphere.lon_divisions]
            if ring_valid.sum() >= 2:
                ring_pts = np.int32(ring[ring_valid])
                if ring_pts.shape[0] >= 2:
                    cv2.polylines(frame, [ring_pts], False, color, 1)

    @staticmethod
    def draw_obstacles(frame, obstacles, locked_target, depth_z, focal_len, aruco_center):
        # 1. Background detected contours
        for obs in obstacles:
            cnt = obs["contour"]
            bx, by, bw, bh = obs["bbox"]

            if locked_target is not None:
                lbx, lby, lbw, lbh = locked_target["bbox"]
                if abs(bx - lbx) < 30 and abs(by - lby) < 30:
                    continue

            # Draw green silhouette contours and bounding box
            cv2.drawContours(frame, [cnt], -1, (0, 200, 100), 2)
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 160, 60), 1)

        # 2. Locked Target (Fixed and Stable)
        if locked_target is not None:
            bx, by, bw, bh = locked_target["bbox"]
            cx, cy = locked_target["centroid"]
            cnt = locked_target["contour"]
            name = locked_target["name"]

            # Bright yellow/cyan locked outline
            cv2.drawContours(frame, [cnt], -1, (0, 255, 255), 3)
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 200, 255), 1)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            w_cm = locked_target["w_cm"]
            width_label = f"{w_cm:.1f}cm" if w_cm is not None else "N/A"
            badge = f"[LOCKED] {name} | W: {width_label}"
            (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
            cv2.rectangle(frame, (bx, max(0, by - 24)), (bx + tw + 10, max(24, by)), (25, 25, 25), -1)
            cv2.putText(frame, badge, (bx + 5, max(18, by - 6)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 2)

            # Vector line to ArUco origin
            if depth_z is not None and aruco_center is not None:
                cv2.line(frame, aruco_center, (cx, cy), (0, 255, 255), 2)
                dist_cm = MetricGeometry.distance_between_pixels((cx, cy), aruco_center, depth_z, focal_len)
                mid_x = (cx + aruco_center[0]) // 2
                mid_y = (cy + aruco_center[1]) // 2
                mid_pt = (mid_x, mid_y)
                cv2.putText(frame, f"{dist_cm:.1f} cm", mid_pt,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                locked_target["dist_cm"] = dist_cm

    @staticmethod
    def draw_status_header(frame, success, depth_z, last_z, mode):
        h, w = frame.shape[:2]
        if success and depth_z is not None:
            text = f"Plane Z = {depth_z:.3f} m ({depth_z * 100:.1f} cm) [CALIBRATED]"
            cv2.putText(frame, text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        elif last_z is not None:
            status = f"Plane Z (Cached) = {last_z:.3f} m ({last_z * 100:.1f} cm)"
            cv2.putText(frame, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 200), 2)
        else:
            cv2.putText(frame, "Select an object with ArUco visible to estimate Z", (20, 35), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 140, 255), 2)

        cv2.putText(frame, f"Active Mode: {mode}", (20, int(h - 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2)