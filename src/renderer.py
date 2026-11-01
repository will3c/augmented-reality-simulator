import cv2
from src.geometry import MetricGeometry

class FrameRenderer:
    @staticmethod
    def draw_obstacles(frame, obstacles, selected_idx, detection_mode, depth_z, focal_len, aruco_center):
        """
        Renders bounding boxes/contours, badges, and metric distance vectors.
        Returns the updated telemetry dictionary for the selected object (if any).
        """
        selected_telemetry = None

        for i, obs in enumerate(obstacles):
            cnt = obs["contour"]
            cx, cy = obs["centroid"]
            bx, by, bw, bh = obs["bbox"]
            is_selected = (selected_idx == i)

            color = (0, 255, 255) if is_selected else (0, 220, 100)
            thickness = 3 if is_selected else 1

            # Determine Object Name
            if detection_mode == "YOLO":
                name = obs.get("label", "Object").split()
            else:
                name = f"Otsu Contour #{i+1}"

            # Compute metric width and height using pinhole model
            w_cm = MetricGeometry.pixel_to_metric_width(bw, depth_z, focal_len)
            h_cm = MetricGeometry.pixel_to_metric_width(bh, depth_z, focal_len)

            # Draw visual boundary
            if detection_mode == "YOLO":
                cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), color, thickness)
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
            else:
                cv2.drawContours(frame, [cnt], -1, color, thickness)
                cv2.circle(frame, (cx, cy), 4, color, -1)

            # Badge display
            if depth_z is not None and depth_z > 0:
                badge = f"{name} | Z: {depth_z * 100:.0f}cm | W: {w_cm:.1f}cm"
            else:
                badge = f"{name} (Show ArUco)"

            (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(frame, (bx, max(0, by - 20)), (bx + tw + 6, max(20, by)), (25, 25, 25), -1)
            cv2.putText(frame, badge, (bx + 3, max(14, by - 5)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

            # If selected, calculate relative distance vector and capture telemetry
            if is_selected:
                dist_cm = None
                if depth_z is not None and aruco_center is not None:
                    cv2.line(frame, aruco_center, (cx, cy), (0, 255, 255), 2)
                    dist_cm = MetricGeometry.distance_between_pixels((cx, cy), aruco_center, depth_z, focal_len)
                    mid_pt = ((cx + aruco_center) // 2, (cy + aruco_center) // 2)
                    cv2.putText(frame, f"{dist_cm:.1f} cm", mid_pt,
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

                selected_telemetry = {
                    "name": name,
                    "w_cm": w_cm,
                    "h_cm": h_cm,
                    "dist_cm": dist_cm,
                    "z_plane_cm": (depth_z * 100.0) if depth_z is not None else None,
                    "marker_size_cm": 0.0  # Will be populated by main.py
                }

        return selected_telemetry

    @staticmethod
    def draw_status_header(frame, success, depth_z, last_z, mode):
        h = frame.shape  # Extract integer height
        if success and depth_z is not None:
            text = f"Plane Z = {depth_z:.3f} m ({depth_z * 100:.1f} cm) [LOCKED]"
            cv2.putText(frame, text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        elif last_z is not None:
            status = f"Plane Z (Mem) = {last_z:.3f} m ({last_z * 100:.1f} cm)"
            cv2.putText(frame, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 200), 2)
        else:
            cv2.putText(frame, "Show ArUco marker to calibrate Z depth!", (20, 35), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 140, 255), 2)

        cv2.putText(frame, f"Model: {mode}", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2)