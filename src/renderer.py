import cv2
import numpy as np

def unpack_pt(pt, default=(0, 0)):
    """Extrae de forma segura dos enteros (x, y) desde una tupla, lista o ndarray."""
    if pt is None:
        return default
    try:
        arr = np.asarray(pt).flatten()
        if len(arr) >= 2:
            return int(arr[0]), int(arr[1])
    except Exception:
        pass
    return default

class FrameRenderer:
    @staticmethod
    def draw_obstacles(frame, obstacles, locked_target=None, depth_z=None, focal_length=800.0, aruco_center=None):
        """
        Dibuja los obstáculos:
        - Si existe locked_target: Dibuja ÚNICAMENTE el objeto congelado en ROJO.
        - Si NO existe: Dibuja todos los contornos verdes detectados.
        """
        if locked_target is not None and isinstance(locked_target, dict) and "contour" in locked_target:
            cnt = np.ascontiguousarray(locked_target["contour"], dtype=np.int32)
            cx, cy = unpack_pt(locked_target.get("centroid"), (0, 0))

            label = str(locked_target.get("name", "Target"))
            color = (0, 0, 255) # Rojo
            thickness = 3

            cv2.drawContours(frame, [cnt], -1, color, thickness)
            cv2.circle(frame, (cx, cy), 5, color, -1)

            bbox = locked_target.get("bbox", (0, 0, 0, 0))
            if len(bbox) >= 4:
                bx, by, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            else:
                bx, by, bw, bh = 0, 0, 0, 0

            tag = f"LOCKED: {label}"
            cv2.putText(frame, tag, (bx, max(18, by - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

            if aruco_center is not None and depth_z is not None:
                ac_x, ac_y = unpack_pt(aruco_center, (0, 0))
                cv2.line(frame, (cx, cy), (ac_x, ac_y), (0, 255, 255), 1, cv2.LINE_AA)

        else:
            for obs in obstacles:
                if not isinstance(obs, dict) or "contour" not in obs:
                    continue

                cnt = np.ascontiguousarray(obs["contour"], dtype=np.int32)
                cx, cy = unpack_pt(obs.get("centroid"), (0, 0))

                raw_label = str(obs.get("label", "Obstacle"))
                label_parts = raw_label.split()
                label = label_parts[0] if len(label_parts) > 0 else "Obstacle"

                color = (0, 255, 0) # Verde
                thickness = 2

                cv2.drawContours(frame, [cnt], -1, color, thickness)
                cv2.circle(frame, (cx, cy), 4, color, -1)

                bbox = obs.get("bbox", (0, 0, 0, 0))
                if len(bbox) >= 4:
                    bx, by, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                else:
                    bx, by, bw, bh = 0, 0, 0, 0

                cv2.putText(frame, label, (bx, max(18, by - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    @staticmethod
    def draw_status_header(frame, success, depth_z, last_valid_z, seg_mode, is_locked=False):
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 28), (15, 20, 28), -1)

        if is_locked:
            aruco_txt = "ArUco: FROZEN (LOCKED)"
            aruco_color = (0, 200, 255) # Cian
        else:
            aruco_txt = f"ArUco: {'LOCKED' if success else 'SEARCHING'}"
            aruco_color = (0, 255, 0) if success else (0, 0, 255)

        cv2.putText(frame, aruco_txt, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, aruco_color, 1)

        z_val = depth_z if depth_z is not None else last_valid_z
        if z_val is not None:
            z_num = float(np.squeeze(z_val))
            z_display = f"{z_num * 100.0:.1f} cm"
        else:
            z_display = "--"

        cv2.putText(frame, f"Plane Z: {z_display}", (190, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
        cv2.putText(frame, f"Seg: {str(seg_mode)}", (350, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)