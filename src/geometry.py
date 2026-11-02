import numpy as np

class MetricGeometry:
    @staticmethod
    def pixel_to_metric_width(pixel_w, depth_z, focal_length):
        if depth_z is None or focal_length <= 0:
            return 0.0
        # W = (p * Z) / f
        return (pixel_w * depth_z * 100.0) / focal_length

    @staticmethod
    def distance_between_pixels(p1, p2, depth_z, focal_length):
        if depth_z is None or focal_length <= 0:
            return 0.0
        dx_px = p1[0] - p2[0]
        dy_px = p1[1] - p2[1]
        dist_px = np.sqrt(dx_px**2 + dy_px**2)
        return (dist_px * depth_z * 100.0) / focal_length