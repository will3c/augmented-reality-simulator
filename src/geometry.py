import cv2
import numpy as np

class MetricGeometry:
    @staticmethod
    def compute_ground_homography(rvec, tvec, cam_matrix):
        """
        Calcula la matriz de homografía H = K * [r1 r2 t].
        Relaciona coordenadas métricas del plano de la mesa (Z=0) con píxeles (u, v).
        """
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
        except Exception as e:
            print(f"[Homography Error]: {e}")
            return None

    @staticmethod
    def unproject_contour_to_plane(contour, H):
        """
        Aplica H^(-1) a los puntos de un contorno para obtener metros (X, Y) sobre la mesa.
        """
        if H is None or contour is None or len(contour) == 0:
            return None

        try:
            H_inv = np.linalg.inv(H)
            pts = np.asarray(contour, dtype=np.float32).reshape((-1, 1, 2))
            pts_transformed = cv2.perspectiveTransform(pts, H_inv)
            return pts_transformed
        except Exception as e:
            return None

    @staticmethod
    def measure_object_on_plane(contour, rvec, tvec, cam_matrix):
        """
        Calcula ancho y largo métrico en cm sobre el plano físico de forma segura.
        """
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
            # minAreaRect devuelve una tupla de exactamente 3 elementos: ((cx, cy), (width, height), angle)
            rect = cv2.minAreaRect(pts_2d)
            dims = rect[1]  # dims = (w_m, h_m)
            w_m = float(dims[0])
            h_m = float(dims[1])

            w_cm = max(w_m, h_m) * 100.0
            h_cm = min(w_m, h_m) * 100.0

            # Filtrar valores espurios o infinitos por ángulos rasantes
            if np.isnan(w_cm) or np.isinf(w_cm) or w_cm > 500.0:
                w_cm = 0.0
            if np.isnan(h_cm) or np.isinf(h_cm) or h_cm > 500.0:
                h_cm = 0.0

            return round(w_cm, 1), round(h_cm, 1)

        except Exception as err:
            return 0.0, 0.0