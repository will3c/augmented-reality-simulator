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

def draw_dashed_line(img, pt1, pt2, color, thickness=1, dash_len=6):
    """Dibuja una línea punteada entre dos puntos geométricos."""
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])
    dist = np.hypot(x2 - x1, y2 - y1)
    if dist < 1e-3:
        return
    dashes = max(1, int(dist / dash_len))
    for i in range(dashes):
        if i % 2 == 0:
            sp = (int(x1 + (x2 - x1) * (i / dashes)), int(y1 + (y2 - y1) * (i / dashes)))
            ep = (int(x1 + (x2 - x1) * ((i + 1) / dashes)), int(y1 + (y2 - y1) * ((i + 1) / dashes)))
            cv2.line(img, sp, ep, color, thickness, cv2.LINE_AA)

class FrameRenderer:
    @staticmethod
    def draw_obstacles(frame, obstacles, locked_target=None, depth_z=None, focal_length=800.0, aruco_center=None):
        """
        Dibuja los obstáculos:
        - Si existe locked_target: Dibuja el contorno en ROJO y sobrepone ambas líneas de cota punteadas
          etiquetadas únicamente con la letra 'W' (Ancho) y 'H' (Alto). Los valores numéricos
          se muestran en el panel lateral.
        - Si NO existe: Dibuja los contornos verdes detectados.
        """
        h_frame, w_frame = frame.shape[:2]

        if locked_target is not None and isinstance(locked_target, dict) and "contour" in locked_target:
            cnt = np.ascontiguousarray(locked_target["contour"], dtype=np.int32)
            cx, cy = unpack_pt(locked_target.get("centroid"), (0, 0))

            label = str(locked_target.get("name", "Target"))
            color_cnt = (0, 0, 255)       # Rojo para contorno principal
            color_dim = (0, 255, 255)     # Amarillo para líneas de cota y texto
            color_tick = (255, 255, 0)    # Cian para marcas de extremo

            # 1. Dibujar contorno principal y centroide
            cv2.drawContours(frame, [cnt], -1, color_cnt, 3)
            cv2.circle(frame, (cx, cy), 5, color_cnt, -1)

            # 2. Desempaquetado seguro del Bounding Box
            bbox = locked_target.get("bbox", (0, 0, 0, 0))
            if len(bbox) >= 4:
                bx, by, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            else:
                bx, by, bw, bh = 0, 0, 0, 0

            # Offset de separación para las cotas
            offset = 20

            # --- COTA HORIZONTAL (ANCHO / W) ---
            y_dim = max(12, by - offset)
            # Líneas de extensión punteadas
            draw_dashed_line(frame, (bx, by), (bx, y_dim - 4), (180, 180, 180), 1, 4)
            draw_dashed_line(frame, (bx + bw, by), (bx + bw, y_dim - 4), (180, 180, 180), 1, 4)
            # Línea de cota punteada principal
            draw_dashed_line(frame, (bx, y_dim), (bx + bw, y_dim), color_dim, 2, 6)
            # Ticks de límite
            cv2.line(frame, (bx, y_dim - 4), (bx, y_dim + 4), color_tick, 2, cv2.LINE_AA)
            cv2.line(frame, (bx + bw, y_dim - 4), (bx + bw, y_dim + 4), color_tick, 2, cv2.LINE_AA)
            # Etiqueta W
            w_text = "W"
            (tw_w, _), _ = cv2.getTextSize(w_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            tx_w = bx + (bw - tw_w) // 2
            cv2.putText(frame, w_text, (tx_w + 1, y_dim - 5 + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, w_text, (tx_w, y_dim - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_dim, 1, cv2.LINE_AA)

            # --- COTA VERTICAL (ALTO / H) ---
            x_dim = min(w_frame - 10, bx + bw + offset)
            # Líneas de extensión punteadas
            draw_dashed_line(frame, (bx + bw, by), (x_dim + 4, by), (180, 180, 180), 1, 4)
            draw_dashed_line(frame, (bx + bw, by + bh), (x_dim + 4, by + bh), (180, 180, 180), 1, 4)
            # Línea de cota punteada principal
            draw_dashed_line(frame, (x_dim, by), (x_dim, by + bh), color_dim, 2, 6)
            # Ticks de límite
            cv2.line(frame, (x_dim - 4, by), (x_dim + 4, by), color_tick, 2, cv2.LINE_AA)
            cv2.line(frame, (x_dim - 4, by + bh), (x_dim + 4, by + bh), color_tick, 2, cv2.LINE_AA)
            # Etiqueta H
            h_text = "H"
            ty_h = by + bh // 2 + 4
            cv2.putText(frame, h_text, (x_dim + 8 + 1, ty_h + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, h_text, (x_dim + 8, ty_h), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_dim, 1, cv2.LINE_AA)

            # --- ETIQUETA TITULAR DEL OBJETO ---
            header_txt = f"LOCKED: {label}"
            cv2.putText(frame, header_txt, (bx + 1, max(18, y_dim - 22) + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, header_txt, (bx, max(18, y_dim - 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 165, 255), 1, cv2.LINE_AA)

            # Enlace punteado hacia el centro de ArUco
            if aruco_center is not None and depth_z is not None:
                ac_x, ac_y = unpack_pt(aruco_center, (0, 0))
                draw_dashed_line(frame, (cx, cy), (ac_x, ac_y), (0, 255, 255), 1, 5)

        else:
            for obs in obstacles:
                if not isinstance(obs, dict) or "contour" not in obs:
                    continue

                cnt = np.ascontiguousarray(obs["contour"], dtype=np.int32)
                cx, cy = unpack_pt(obs.get("centroid"), (0, 0))

                raw_label = str(obs.get("label", "Obstacle"))
                label_parts = raw_label.split()
                label = label_parts if len(label_parts) > 0 else "Obstacle"

                color = (0, 255, 0) # Verde
                cv2.drawContours(frame, [cnt], -1, color, 2)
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