import cv2
import numpy as np

# Global input state for interactive text boxes
active_field = None  # 'focal' or 'size'
focal_str = "1000"
size_str = "12"

def mouse_callback(event, x, y, flags, param):
    """Detect mouse clicks on text input fields."""
    global active_field
    if event == cv2.EVENT_LBUTTONDOWN:
        # Check if click is inside the right panel (x >= 640 for a 640x480 frame)
        panel_x = param['panel_x']
        if x >= panel_x:
            # Field 1: Focal Length box area
            if 50 <= y <= 85 and panel_x + 20 <= x <= panel_x + 220:
                active_field = 'focal'
            # Field 2: Marker Size box area
            elif 130 <= y <= 165 and panel_x + 20 <= x <= panel_x + 220:
                active_field = 'size'
            else:
                active_field = None
        else:
            active_field = None

def main():
    global active_field, focal_str, size_str

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        return

    window_name = "SYS840 - AR Camera Calibration (Numerical Input)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    # Configure ArUco detector (4x4 dictionary, 50 markers)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    dist_coeffs = np.zeros((4, 1), dtype=np.float32)

    print("Camera initialized.")
    print("- Click on a numeric field to type new values.")
    print("- Press 'Backspace' to delete, digits (0-9) to write, and 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        h, w = frame.shape[:2]
        panel_width = 240
        total_w = w + panel_width

        # Set mouse callback with the dynamic panel position
        cv2.setMouseCallback(window_name, mouse_callback, {'panel_x': w})

        # Parse numerical values safely from input strings
        try:
            focal_length = max(float(focal_str), 50.0) if focal_str else 600.0
        except ValueError:
            focal_length = 600.0

        try:
            marker_size = max(float(size_str) / 100.0, 0.005) if size_str else 0.05
        except ValueError:
            marker_size = 0.05

        # Update intrinsic camera matrix
        cx, cy = w / 2.0, h / 2.0
        camera_matrix = np.array([
            [focal_length, 0.0, cx],
            [0.0, focal_length, cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

        # Update 3D marker coordinates in local frame
        half_s = marker_size / 2.0
        obj_points = np.array([
            [-half_s,  half_s, 0.0],
            [ half_s,  half_s, 0.0],
            [ half_s, -half_s, 0.0],
            [-half_s, -half_s, 0.0]
        ], dtype=np.float32)

        # Detect ArUco markers in current camera frame
        corners, ids, _ = detector.detectMarkers(frame)

        depth_display = "No Marker Detected"
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            for i in range(len(ids)):
                img_points = corners[i].reshape((4, 2))
                success, rvec, tvec = cv2.solvePnP(
                    obj_points, img_points, camera_matrix, dist_coeffs
                )
                if success:
                    cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, half_s * 1.5)
                    # Safe index extraction for NumPy arrays
                    depth_z = float(tvec[2, 0])
                    depth_display = f"Depth Z: {depth_z:.3f} m ({depth_z * 100:.1f} cm)"

        # Display depth overlay on camera stream
        cv2.putText(frame, depth_display, (20, 35), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # ----------------- SIDE CONTROL PANEL -----------------
        panel = np.zeros((h, panel_width, 3), dtype=np.uint8)
        panel[:] = (35, 35, 35)  # Dark gray background

        cv2.putText(panel, "Camera Settings", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # Field 1: Focal Length
        cv2.putText(panel, "Focal Length (px):", (20, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        focal_box_color = (0, 200, 0) if active_field == 'focal' else (90, 90, 90)
        cv2.rectangle(panel, (20, 65), (220, 95), focal_box_color, 2)
        cursor_focal = "|" if (active_field == 'focal') else ""
        cv2.putText(panel, f"{focal_str}{cursor_focal}", (30, 87), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Field 2: Marker Size
        cv2.putText(panel, "Marker Width (cm):", (20, 130), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        size_box_color = (0, 200, 0) if active_field == 'size' else (90, 90, 90)
        cv2.rectangle(panel, (20, 135), (220, 165), size_box_color, 2)
        cursor_size = "|" if (active_field == 'size') else ""
        cv2.putText(panel, f"{size_str}{cursor_size}", (30, 157), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Instructions footer
        cv2.putText(panel, "Click to focus", (20, h - 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
        cv2.putText(panel, "Press 'q' to quit", (20, h - 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)

        # Combine video feed and sidebar horizontally
        combined = np.hstack((frame, panel))
        cv2.imshow(window_name, combined)

        # Handle keyboard input for typing numbers
        key = cv2.waitKey(20) & 0xFF
        if key == ord('q'):
            break
        elif key == 8:  # Backspace
            if active_field == 'focal' and len(focal_str) > 0:
                focal_str = focal_str[:-1]
            elif active_field == 'size' and len(size_str) > 0:
                size_str = size_str[:-1]
        elif key in (10, 13):  # Enter key
            active_field = None
        elif ord('0') <= key <= ord('9') or key == ord('.'):
            char = chr(key)
            if active_field == 'focal' and len(focal_str) < 6:
                if char != '.':  # Focal is integer px
                    focal_str += char
            elif active_field == 'size' and len(size_str) < 5:
                # Allow decimal point for centimeters (e.g., 12.5)
                if char != '.' or '.' not in size_str:
                    size_str += char

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()