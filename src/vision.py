import cv2
import numpy as np

class PoseEstimator:
    def __init__(self, marker_size=0.12, focal_length=800.0):
        self.marker_size = float(marker_size)
        self.focal_length = float(focal_length)
        
        # Parámetros intrínsecos iniciales
        self.cam_matrix = np.array([
            [self.focal_length, 0.0, 320.0],
            [0.0, self.focal_length, 240.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # Diccionarios ArUco más comunes (para que detecte cualquier versión que tengas)
        self.dictionaries = [
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250),
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100),
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
        ]
        
        self.parameters = cv2.aruco.DetectorParameters()

        # 1. Permitir polígonos más deformados por la perspectiva
        self.parameters.polygonalApproxAccuracyRate = 0.08  # (Por defecto ~0.05; subirlo a 0.08 - 0.10)

        # 2. Reducir el tamaño/perímetro mínimo necesario para detectarlo
        self.parameters.minMarkerPerimeterRate = 0.015      # (Por defecto ~0.03; bajarlo a 0.015 - 0.02)

        # 3. Hacer la umbralización adaptativa más tolerante a cambios de luz y reflejos
        self.parameters.adaptiveThreshWinSizeMin = 3
        self.parameters.adaptiveThreshWinSizeMax = 25
        self.parameters.adaptiveThreshWinSizeStep = 10
        self.parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

    def update_calibration(self, focal, size):
        try:
            self.focal_length = float(focal)
            self.marker_size = float(size) / 100.0 if float(size) > 1.0 else float(size)
            self.cam_matrix[0, 0] = self.focal_length
            self.cam_matrix[1, 1] = self.focal_length
        except Exception:
            pass

    def estimate_pose(self, frame):
        h, w = frame.shape[:2]
        self.cam_matrix[0, 2] = w / 2.0
        self.cam_matrix[1, 2] = h / 2.0

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Probar en los diccionarios disponibles
        for dictionary in self.dictionaries:
            detector = cv2.aruco.ArucoDetector(dictionary, self.parameters)
            corners, ids, rejected = detector.detectMarkers(gray)

            if ids is not None and len(ids) > 0:
                # Estimar pose
                half_size = self.marker_size / 2.0
                obj_points = np.array([
                    [-half_size,  half_size, 0.0],
                    [ half_size,  half_size, 0.0],
                    [ half_size, -half_size, 0.0],
                    [-half_size, -half_size, 0.0]
                ], dtype=np.float64)

                c0 = corners[0].reshape((4, 2)).astype(np.float64)
                success, rvec, tvec = cv2.solvePnP(
                    obj_points, c0, self.cam_matrix, self.dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE
                )

                if success:
                    depth_z = float(tvec[2, 0])
                    return True, rvec, tvec, depth_z, corners, ids, self.cam_matrix

        return False, None, None, None, None, None, self.cam_matrix