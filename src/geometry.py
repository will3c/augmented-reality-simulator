import cv2
import numpy as np

class MetricGeometry:
    @staticmethod
    def compute_tilt_angle(rvec):
        """Calcula el ángulo de inclinación θ (en grados) entre el eje óptico de la cámara y la mesa."""
        if rvec is None:
            return 0.0
        try:
            R, _ = cv2.Rodrigues(rvec)
            # Elemento R[2, 2] correspondiente al coseno del ángulo con la normal
            cos_theta = abs(float(R[2, 2]))
            cos_theta = min(1.0, max(0.0, cos_theta))
            theta_rad = np.arccos(cos_theta)
            theta_deg = np.degrees(theta_rad)
            return round(float(theta_deg), 1)
        except Exception:
            return 0.0

    @staticmethod
    def compute_ground_homography(rvec, tvec, cam_matrix):
        if rvec is None or tvec is None or cam_matrix is None:
            return None
        try:
            R, _ = cv2.Rodrigues(rvec)
            r1 = R[:, 0].reshape((3, 1))
            r2 = R[:, 1].reshape((3, 1))
            t = tvec.reshape((3, 1))

            M = np.hstack((r1, r2, t))
            H = np.dot(cam_matrix, M)
            return H
        except Exception:
            return None

    @staticmethod
    def unproject_contour_to_plane(contour, H):
        if H is None or contour is None or len(contour) == 0:
            return None
        try:
            H_inv = np.linalg.inv(H)
            pts = np.asarray(contour, dtype=np.float32).reshape((-1, 1, 2))
            pts_transformed = cv2.perspectiveTransform(pts, H_inv)
            return pts_transformed
        except Exception:
            return None

    @staticmethod
    def measure_object_on_plane(contour, rvec, tvec, cam_matrix, object_height_cm=0.0):
        """Calcula ancho y largo métrico en cm compensando el paralaje por la altura del objeto (h)."""
        if contour is None or len(contour) < 3 or rvec is None or tvec is None:
            return 0.0, 0.0

        H = MetricGeometry.compute_ground_homography(rvec, tvec, cam_matrix)
        if H is None:
            return 0.0, 0.0

        pts_plane = MetricGeometry.unproject_contour_to_plane(contour, H)
        if pts_plane is None or len(pts_plane) < 3:
            return 0.0, 0.0

        try:
            pts_2d = pts_plane.reshape((-1, 2))
            rect = cv2.minAreaRect(pts_2d)
            (cx, cy), (w_m, h_m), angle = rect
            
            w_cm = max(w_m, h_m) * 100.0
            h_cm = min(w_m, h_m) * 100.0

            # Compensación por paralaje de altura: Δ = h * tan(θ)
            if object_height_cm > 0.0:
                theta_deg = MetricGeometry.compute_tilt_angle(rvec)
                theta_rad = np.radians(theta_deg)
                parallax_shift_cm = float(object_height_cm) * np.tan(theta_rad)
                
                # Descontar la proyección fantasma debida al grosor h
                w_cm = max(0.1, w_cm - parallax_shift_cm)
                h_cm = max(0.1, h_cm - (parallax_shift_cm * 0.4))

            if np.isnan(w_cm) or np.isinf(w_cm) or w_cm > 500.0:
                w_cm = 0.0
            if np.isnan(h_cm) or np.isinf(h_cm) or h_cm > 500.0:
                h_cm = 0.0

            return round(w_cm, 1), round(h_cm, 1)
        except Exception:
            return 0.0, 0.0

    @staticmethod
    def compute_camera_pose_3d(rvec, tvec):
        if rvec is None or tvec is None:
            return None
        try:
            R, _ = cv2.Rodrigues(rvec)
            t = tvec.reshape((3, 1))
            C_cam = -np.dot(R.T, t).flatten()
            return {
                "x_cm": round(float(C_cam[0]) * 100.0, 1),
                "y_cm": round(float(C_cam[1]) * 100.0, 1),
                "z_cm": round(float(C_cam[2]) * 100.0, 1)
            }
        except Exception:
            return None