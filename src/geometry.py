import numpy as np

class MetricGeometry:
    @staticmethod
    def pixel_to_metric_width(bw_px, depth_z, focal_length):
        """Computes physical width in cm: X = (x_px * Z) / f"""
        if depth_z is None or focal_length <= 0:
            return 0.0
        return (bw_px * depth_z / focal_length) * 100.0

    @staticmethod
    def distance_between_pixels(pt1, pt2, depth_z, focal_length):
        """Computes 2D planar Euclidean distance in cm between two pixel coordinates."""
        if depth_z is None or focal_length <= 0 or pt1 is None or pt2 is None:
            return 0.0
        dx = pt1[0] - pt2[0]
        dy = pt1[1] - pt2[1]
        dist_px = np.hypot(dx, dy)
        return (dist_px * depth_z / focal_length) * 100.0