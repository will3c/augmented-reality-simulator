import cv2
import numpy as np

def main():
    # 1. Initialize video capture (0 is typically the built-in webcam or primary USB camera)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        return

    # 2. Configure ArUco detector (4x4 dictionary, 50 markers)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    # 3. Approximate camera intrinsic matrix (standard resolution: 640x480)
    focal_length = 600.0
    cx, cy = 320.0, 240.0
    camera_matrix = np.array([
        [focal_length, 0.0, cx],
        [0.0, focal_length, cy],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)
    dist_coeffs = np.zeros((4, 1), dtype=np.float32)

    # Physical marker size in meters (e.g., 5 cm = 0.05 m)
    marker_size = 0.05
    obj_points = np.array([
        [-marker_size / 2,  marker_size / 2, 0.0],
        [ marker_size / 2,  marker_size / 2, 0.0],
        [ marker_size / 2, -marker_size / 2, 0.0],
        [-marker_size / 2, -marker_size / 2, 0.0]
    ], dtype=np.float32)

    print("Camera initialized. Show an ArUco marker (DICT_4X4_50, ID 0).")
    print("Press 'q' in the video window to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        # Detect ArUco markers in the current frame
        corners, ids, _ = detector.detectMarkers(frame)

        if ids is not None:
            # Draw detected marker outlines
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)

            for i in range(len(ids)):
                img_points = corners[i].reshape((4, 2))
                
                # Solve Perspective-n-Point (PnP) pose problem
                success, rvec, tvec = cv2.solvePnP(
                    obj_points, img_points, camera_matrix, dist_coeffs
                )

                if success:
                    # Draw 3D coordinate frame axes on the marker
                    cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, 0.03)

                    # tvec represents Tz (metric depth along optical axis in meters)
                    depth_z = float(tvec[2][0])
                    overlay_text = f"Depth Z = {depth_z:.3f} m ({depth_z * 100:.1f} cm)"
                    cv2.putText(
                        frame, overlay_text, (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                    )

        cv2.imshow("SYS840 - ArUco Pose Estimation Test", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()