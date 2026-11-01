import cv2
import numpy as np
from src.vision import PoseEstimator
from src.ui_overlay import SettingsPanel
from src.obstacles import ObstacleDetector

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        return

    window_name = "SYS840 - Interactive Obstacle Selection"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    estimator = PoseEstimator()
    panel = SettingsPanel()
    detector_obstacles = ObstacleDetector()

    # Cached state to maintain depth measurement even if marker is briefly obscured
    last_valid_depth_z = None
    last_aruco_center = None
    current_obstacles = []

    def on_mouse(event, x, y, flags, param):
        nonlocal current_obstacles
        if event == cv2.EVENT_LBUTTONDOWN:
            frame_w = param["frame_width"]
            if x >= frame_w:
                # Click on settings panel
                panel.handle_mouse_click(x, y, frame_w)
            else:
                # Click on camera view: select target obstacle
                detector_obstacles.select_obstacle_at(x, y, current_obstacles)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        cv2.setMouseCallback(window_name, on_mouse, {"frame_width": w})

        # Sync calibration with UI text inputs
        estimator.update_calibration(panel.focal_str, panel.size_str)

        # 1. Pose estimation with ArUco
        success, rvec, tvec, depth_z, corners, ids, camera_matrix = estimator.estimate_pose(frame)
        
        if success and depth_z is not None:
            last_valid_depth_z = depth_z
            # Marker center in image coordinates
            pts = corners[0].reshape((4, 2))
            last_aruco_center = (int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1])))

        # 2. Obstacle detection via Otsu
        current_obstacles, thresh_mask = detector_obstacles.detect_obstacles(frame, corners)

        # 3. Draw obstacles and metric information
        for i, obs in enumerate(current_obstacles):
            cnt = obs["contour"]
            cx, cy = obs["centroid"]
            bx, by, bw, bh = obs["bbox"]
            is_selected = (detector_obstacles.selected_index == i)

            # Colors: Cyan for selected obstacle, thin green for unselected
            color = (255, 255, 0) if is_selected else (0, 200, 80)
            thickness = 3 if is_selected else 1
            cv2.drawContours(frame, [cnt], -1, color, thickness)
            cv2.circle(frame, (cx, cy), 4, color, -1)

            # Compute metric measurements if depth is known
            if last_valid_depth_z is not None:
                # Metric width using pinhole model: X = (x_px * Z) / f
                metric_w_cm = (bw * last_valid_depth_z / estimator.focal_length) * 100.0

                if is_selected:
                    # Draw connection line between ArUco center and selected obstacle
                    if last_aruco_center is not None:
                        cv2.line(frame, last_aruco_center, (cx, cy), (0, 255, 255), 2)
                        dx_px = cx - last_aruco_center[0]
                        dy_px = cy - last_aruco_center[1]
                        dist_2d_px = np.sqrt(dx_px**2 + dy_px**2)
                        dist_2d_cm = (dist_2d_px * last_valid_depth_z / estimator.focal_length) * 100.0
                        
                        mid_pt = ((cx + last_aruco_center[0]) // 2, (cy + last_aruco_center[1]) // 2)
                        cv2.putText(frame, f"Dist to ArUco: {dist_2d_cm:.1f} cm", mid_pt,
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

                    # Highlight box and metric label for selected target
                    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (255, 255, 0), 2)
                    label = f"TARGET: W = {metric_w_cm:.1f} cm"
                    cv2.putText(frame, label, (bx, max(25, by - 10)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                else:
                    # Generic label for unselected contours
                    cv2.putText(frame, f"{metric_w_cm:.0f} cm", (bx, max(15, by - 5)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 80), 1)

        # 4. Render ArUco coordinate axes
        if ids is not None and success:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            axis_len = estimator.marker_size * 0.75
            cv2.drawFrameAxes(frame, camera_matrix, estimator.dist_coeffs, rvec, tvec, axis_len)
            status_text = f"Plane Z = {depth_z:.3f} m ({depth_z * 100:.1f} cm)"
            cv2.putText(frame, status_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            status = f"Plane Z (Cached) = {last_valid_depth_z:.2f} m" if last_valid_depth_z else "Searching ArUco..."
            cv2.putText(frame, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        # 5. Instructions overlay
        cv2.putText(frame, "Click an obstacle to select as TARGET", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

        # 6. Render side panel with Otsu mask preview
        sidebar = panel.render(h)
        thumb_h, thumb_w = 110, 180
        mask_rgb = cv2.cvtColor(thresh_mask, cv2.COLOR_GRAY2BGR)
        thumb = cv2.resize(mask_rgb, (thumb_w, thumb_h))
        sidebar[h - 180:h - 180 + thumb_h, 30:30 + thumb_w] = thumb
        cv2.putText(sidebar, "Otsu Binarization Mask", (30, h - 185), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # Combine video stream and side panel
        display = np.hstack((frame, sidebar))
        cv2.imshow(window_name, display)

        # Keyboard handling
        key = cv2.waitKey(20) & 0xFF
        if key == ord('q'):
            break
        panel.handle_key_press(key)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()