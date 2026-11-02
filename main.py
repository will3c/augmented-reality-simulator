import cv2
import numpy as np
from src.vision import PoseEstimator
from src.ui_overlay import SettingsPanel
from src.obstacles import ObstacleDetector
from src.ml_detector import MLDetector
from src.renderer import FrameRenderer
from src.geometry import MetricGeometry

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        return

    window_name = "SYS840 - AR Inspector & Simulator"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    estimator = PoseEstimator()
    panel = SettingsPanel()
    otsu_detector = ObstacleDetector()
    ml_detector = MLDetector()

    last_valid_depth_z = None
    last_aruco_center = None
    current_obstacles = []
    locked_target = None

    def on_mouse(event, x, y, flags, param):
        nonlocal current_obstacles, locked_target
        if event == cv2.EVENT_LBUTTONDOWN:
            w_frame = param["frame_width"]
            if x >= w_frame:
                # Click in sidebar: if mode changed, reset locked target
                mode_changed = panel.handle_mouse_click(x, y, w_frame)
                if mode_changed:
                    locked_target = None
                    panel.selected_info = None
            else:
                # Click in camera view: select/lock obstacle
                clicked_obs = None
                for obs in current_obstacles:
                    bx, by, bw, bh = obs["bbox"]
                    if bx <= x <= bx + bw and by <= y <= by + bh:
                        clicked_obs = obs
                        break

                if clicked_obs is not None:
                    bw, bh = clicked_obs["bbox"][2], clicked_obs["bbox"][3]
                    cx, cy = clicked_obs["centroid"]
                    w_cm = MetricGeometry.pixel_to_metric_width(bw, last_valid_depth_z, estimator.focal_length)
                    h_cm = MetricGeometry.pixel_to_metric_width(bh, last_valid_depth_z, estimator.focal_length)

                    if panel.detection_mode == "OTSU_GLOBAL":
                        name = clicked_obs.get("label", "Otsu Object")
                    else:
                        name = clicked_obs.get("label", "Object").split()[0]

                    locked_target = {
                        "name": name,
                        "bbox": clicked_obs["bbox"],
                        "contour": clicked_obs["contour"],
                        "centroid": (cx, cy),
                        "w_cm": w_cm,
                        "h_cm": h_cm,
                        "dist_cm": None,
                        "z_plane_cm": (last_valid_depth_z * 100.0) if last_valid_depth_z is not None else None,
                        "marker_size_cm": estimator.marker_size * 100.0
                    }
                    panel.selected_info = locked_target
                else:
                    # Clicking on background clears lock
                    locked_target = None
                    panel.selected_info = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        cv2.setMouseCallback(window_name, on_mouse, {"frame_width": w})
        estimator.update_calibration(panel.focal_str, panel.size_str)

        # 1. Pose estimation (ArUco tracking)
        success, rvec, tvec, depth_z, corners, ids, cam_mat = estimator.estimate_pose(frame)
        if success and depth_z is not None and corners is not None and len(corners) > 0:
            last_valid_depth_z = depth_z
            pts = corners[0].reshape((4, 2))
            last_aruco_center = (int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1])))
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            cv2.drawFrameAxes(frame, cam_mat, estimator.dist_coeffs, rvec, tvec, estimator.marker_size * 0.75)

        # 2. Obstacle detection (3 selectable modes)
        thresh_mask = None
        if panel.detection_mode == "OTSU_GLOBAL":
            current_obstacles, thresh_mask = otsu_detector.detect_obstacles(frame, corners)
        elif panel.detection_mode == "YOLO_OTSU":
            current_obstacles, _ = ml_detector.detect_obstacles(frame, corners, mode="YOLO_OTSU")
        else:  # YOLO_SEG
            current_obstacles, _ = ml_detector.detect_obstacles(frame, corners, mode="YOLO_SEG")

        # 3. Render overlays & locked target
        FrameRenderer.draw_obstacles(
            frame, current_obstacles, locked_target,
            last_valid_depth_z, estimator.focal_length, last_aruco_center
        )
        FrameRenderer.draw_status_header(frame, success, depth_z, last_valid_depth_z, panel.detection_mode)

        # 4. Assemble side panel
        sidebar = panel.render(h)
        if panel.detection_mode == "OTSU_GLOBAL" and thresh_mask is not None:
            # Show live Otsu binary thumbnail in the sidebar
            thumb = cv2.resize(cv2.cvtColor(thresh_mask, cv2.COLOR_GRAY2BGR), (180, 95))
            sidebar[h - 135:h - 40, 50:230] = thumb

        cv2.imshow(window_name, np.hstack((frame, sidebar)))

        # 5. Keyboard input
        key = cv2.waitKey(20) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            locked_target = None
            panel.selected_info = None
        panel.handle_key_press(key)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()