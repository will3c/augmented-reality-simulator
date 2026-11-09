import cv2
import numpy as np

class PoseEstimator:
    def __init__(self, marker_size_m=0.12, focal_length_px=1000.0):
        self.marker_size = marker_size_m
        self.focal_length = focal_length_px
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float32)

        # Configure ArUco detector (DICT_4X4_50)
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    def update_calibration(self, focal_length_px, marker_size_cm):
        """Update intrinsic focal length and physical marker scale."""
        self.focal_length = max(float(focal_length_px), 50.0)
        self.marker_size = max(float(marker_size_cm) / 100.0, 0.005)

    def get_camera_matrix(self, width, height):
        cx, cy = width / 2.0, height / 2.0
        return np.array([
            [self.focal_length, 0.0, cx],
            [0.0, self.focal_length, cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

    def get_object_points(self):
        half_s = self.marker_size / 2.0
        return np.array([
            [-half_s,  half_s, 0.0],
            [ half_s,  half_s, 0.0],
            [ half_s, -half_s, 0.0],
            [-half_s, -half_s, 0.0]
        ], dtype=np.float32)

    def estimate_pose(self, frame, calculate_depth=True):
        """
        Detect the marker pose and optionally return its camera-relative Z distance.
        """
        h, w = frame.shape[:2]
        camera_matrix = self.get_camera_matrix(w, h)
        obj_points = self.get_object_points()

        corners, ids, _ = self.detector.detectMarkers(frame)
        if ids is not None and len(ids) > 0:
            img_points = corners[0].reshape((4, 2))
            success, rvec, tvec = cv2.solvePnP(
                obj_points, img_points, camera_matrix, self.dist_coeffs
            )
            if success:
                depth_z = float(abs(tvec[2, 0])) if calculate_depth else None
                return True, rvec, tvec, depth_z, corners, ids, camera_matrix

        return False, None, None, None, corners, ids, camera_matrix