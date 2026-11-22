import cv2
import numpy as np

class MetricGeometry:
    @staticmethod
    def detect_camera_side_auto(rvec):
        """
        Determina automáticamente la orientación de la cámara (TOP, FRONTAL, RIGHT, LEFT)
        a partir del vector normal de la matriz de rotación del ArUco.
        """
        if rvec is None:
            return "FRONTAL"
        try:
            R, _ = cv2.Rodrigues(rvec)
            nx = float(R[0, 2])
            ny = float(R[1, 2])
            nz = float(R[2, 2])

            # Si la componente Z domina (|nz| >= 0.80), la cámara apunta verticalmente desde arriba
            if abs(nz) >= 0.80:
                return "TOP"

            # Si no es cénital, comparamos la inclinación vertical vs horizontal
            if abs(ny) >= abs(nx):
                return "FRONTAL"
            else:
                return "RIGHT" if nx > 0 else "LEFT"
        except Exception:
            return "FRONTAL"

    @staticmethod
    def compute_tilt_angle(rvec):
        if rvec is None:
            return 0.0
        try:
            R, _ = cv2.Rodrigues(rvec)
            cos_theta = abs(float(R[2, 2]))
            cos_theta = min(1.0, max(0.0, cos_theta))
            return round(float(np.degrees(np.arccos(cos_theta))), 1)
        except Exception:
            return 0.0

    @staticmethod
    def camera_vertical_reference(camera_side):
        if str(camera_side).upper() in ["TOP", "BOTTOM"]:
            return np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)

    @staticmethod
    def compute_camera_tilt_from_table(rvec, camera_side=None):
        if rvec is None:
            return 0.0
        try:
            rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
            if camera_side is None:
                camera_side = MetricGeometry.detect_camera_side_auto(rvec)
            camera_vertical = MetricGeometry.camera_vertical_reference(camera_side)
            plane_normal = rotation[:, 2]
            cos_angle = abs(float(np.dot(plane_normal, camera_vertical)))
            cos_angle = min(1.0, max(0.0, cos_angle))
            return round(float(np.degrees(np.arccos(cos_angle))), 1)
        except (cv2.error, TypeError, ValueError):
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
            return np.dot(cam_matrix, M)
        except Exception:
            return None

    @staticmethod
    def unproject_contour_to_plane(contour, H):
        if H is None or contour is None or len(contour) == 0:
            return None
        try:
            H_inv = np.linalg.inv(H)
            pts = np.asarray(contour, dtype=np.float32).reshape((-1, 1, 2))
            return cv2.perspectiveTransform(pts, H_inv)
        except Exception:
            return None

    @staticmethod
    def project_pixels_to_plane_cm(points, rvec, tvec, cam_matrix):
        if points is None or rvec is None or tvec is None:
            return None
        homography = MetricGeometry.compute_ground_homography(rvec, tvec, cam_matrix)
        if homography is None:
            return None
        plane_points = MetricGeometry.unproject_contour_to_plane(
            np.asarray(points, dtype=np.float32).reshape((-1, 1, 2)),
            homography,
        )
        if plane_points is None:
            return None
        plane_points_cm = plane_points.reshape((-1, 2)) * 100.0
        if not np.isfinite(plane_points_cm).all():
            return None
        return plane_points_cm.astype(np.float32)

    @staticmethod
    def plane_points_to_camera_cm(points_cm, rvec, tvec):
        if points_cm is None or rvec is None or tvec is None:
            return None
        rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
        translation_m = np.asarray(tvec, dtype=np.float64).reshape(3)
        points_cm = np.asarray(points_cm, dtype=np.float64).reshape(-1, 2)
        points_m = np.column_stack((points_cm / 100.0, np.zeros(len(points_cm))))
        points_camera_cm = (points_m @ rotation.T + translation_m) * 100.0
        if not np.isfinite(points_camera_cm).all():
            return None
        return points_camera_cm.astype(np.float32)

    @staticmethod
    def measure_object_on_plane(contour, rvec, tvec, cam_matrix):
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