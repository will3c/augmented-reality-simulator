import cv2
import numpy as np
from src.vision import PoseEstimator
from src.ui_overlay import SettingsPanel
from src.obstacles import ObstacleDetector
from src.ml_detector import MLDetector
from src.renderer import FrameRenderer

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
    yolo_detector = MLDetector()

    last_valid_depth_z = None
    last_aruco_center = None
    current_obstacles = []

    def on_mouse(event, x, y, flags, param):
        nonlocal current_obstacles
        if event == cv2.EVENT_LBUTTONDOWN:
            w_frame = param["frame_width"]
            if x >= w_frame:
                panel.handle_mouse_click(x, y, w_frame)
            else:
                active_det = yolo_detector if panel.detection_mode == "YOLO" else otsu_detector
                active_det.select_obstacle_at(x, y, current_obstacles)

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
            pts = corners.reshape((4, 2))
            last_aruco_center = (int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1])))
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            cv2.drawFrameAxes(frame, cam_mat, estimator.dist_coeffs, rvec, tvec, estimator.marker_size * 0.75)

        # 2. Obstacle detection
        thresh_mask = None
        if panel.detection_mode == "YOLO":
            current_obstacles, _ = yolo_detector.detect_obstacles(frame, corners)
            sel_idx = yolo_detector.selected_index
        else:
            current_obstacles, thresh_mask = otsu_detector.detect_obstacles(frame, corners)
            sel_idx = otsu_detector.selected_index

        # 3. Render overlays & obtain selected target telemetry
        telemetry = FrameRenderer.draw_obstacles(
            frame, current_obstacles, sel_idx, panel.detection_mode,
            last_valid_depth_z, estimator.focal_length, last_aruco_center
        )

        # Update panel's persistent target card
        if telemetry is not None:
            telemetry["marker_size_cm"] = estimator.marker_size * 100.0
            panel.selected_info = telemetry

        FrameRenderer.draw_status_header(frame, success, depth_z, last_valid_depth_z, panel.detection_mode)

        # 4. Assemble side panel
        sidebar = panel.render(h)
        if panel.detection_mode == "OTSU" and thresh_mask is not None:
            thumb = cv2.resize(cv2.cvtColor(thresh_mask, cv2.COLOR_GRAY2BGR), (180, 100))
            sidebar[h - 140:h - 40, 50:230] = thumb

        cv2.imshow(window_name, np.hstack((frame, sidebar)))

        # 5. Handle keyboard input
        key = cv2.waitKey(20) & 0xFF
        if key == ord('q'):
            break
        panel.handle_key_press(key)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()