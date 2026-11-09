import cv2
import numpy as np


class VirtualSphere:
    """Represents a 3D sphere primitive anchored to the ArUco marker frame."""

    def __init__(
        self,
        radius=0.08,
        center=(0.0, 0.0, 0.18),
        lat_divisions=8,
        lon_divisions=12,
    ):
        self.radius = float(radius)
        self.center = np.asarray(center, dtype=np.float32)
        self.lat_divisions = max(3, int(lat_divisions))
        self.lon_divisions = max(4, int(lon_divisions))
        self.points = self._generate_points()

    def _generate_points(self):
        latitudes = np.linspace(-np.pi / 2.0, np.pi / 2.0, self.lat_divisions)
        longitudes = np.linspace(0.0, 2.0 * np.pi, self.lon_divisions, endpoint=False)

        points = []
        for latitude in latitudes:
            for longitude in longitudes:
                x = self.radius * np.cos(latitude) * np.cos(longitude)
                y = self.radius * np.cos(latitude) * np.sin(longitude)
                z = self.radius * np.sin(latitude)
                points.append(np.array([x, y, z], dtype=np.float32) + self.center)

        return np.asarray(points, dtype=np.float32)

    def project(self, rvec, tvec, camera_matrix, dist_coeffs):
        if rvec is None or tvec is None or camera_matrix is None:
            return np.empty((0, 2), dtype=np.float32)

        object_points = self.points.reshape(-1, 1, 3).astype(np.float32)
        projected, _ = cv2.projectPoints(
            object_points,
            rvec,
            tvec,
            camera_matrix,
            dist_coeffs,
        )
        return projected.reshape(-1, 2)
