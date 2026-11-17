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
        - Si existe locked_target: Dibuja el contorno en ROJO y sobrepone las líneas de cota punteadas
          con las letras 'W' y 'H' (sin números).
        - Si NO existe: Dibuja los contornos verdes detectados.
        """
        h_frame, w_frame = frame.shape[:2]

        if locked_target is not None and isinstance(locked_target, dict) and "contour" in locked_target:
            cnt = np.ascontiguousarray(locked_target["contour"], dtype=np.int32)
            cx, cy = unpack_pt(locked_target.get("centroid"), (0, 0))

            label = str(locked_target.get("name", "Target"))
            color_cnt = (0, 0, 255)       # Rojo
            color_dim = (0, 255, 255)     # Amarillo
            color_tick = (255, 255, 0)    # Cian

            # 1. Dibujar contorno principal y centroide
            cv2.drawContours(frame, [cnt], -1, color_cnt, 3)
            cv2.circle(frame, (cx, cy), 5, color_cnt, -1)

            # 2. Extraer Bounding Box con índices explícitos
            bbox = locked_target.get("bbox", (0, 0, 0, 0))
            if len(bbox) >= 4:
                bx, by, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            else:
                bx, by, bw, bh = 0, 0, 0, 0

            offset = 20

            # --- COTA HORIZONTAL (ANCHO / W) ---
            y_dim = max(12, by - offset)
            draw_dashed_line(frame, (bx, by), (bx, y_dim - 4), (180, 180, 180), 1, 4)
            draw_dashed_line(frame, (bx + bw, by), (bx + bw, y_dim - 4), (180, 180, 180), 1, 4)
            draw_dashed_line(frame, (bx, y_dim), (bx + bw, y_dim), color_dim, 2, 6)
            cv2.line(frame, (bx, y_dim - 4), (bx, y_dim + 4), color_tick, 2, cv2.LINE_AA)
            cv2.line(frame, (bx + bw, y_dim - 4), (bx + bw, y_dim + 4), color_tick, 2, cv2.LINE_AA)

            w_text = "W"
            (tw_w, _), _ = cv2.getTextSize(w_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            tx_w = bx + (bw - tw_w) // 2
            cv2.putText(frame, w_text, (tx_w + 1, y_dim - 5 + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, w_text, (tx_w, y_dim - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_dim, 1, cv2.LINE_AA)

            # --- COTA VERTICAL (ALTO / H) ---
            x_dim = min(w_frame - 10, bx + bw + offset)
            draw_dashed_line(frame, (bx + bw, by), (x_dim + 4, by), (180, 180, 180), 1, 4)
            draw_dashed_line(frame, (bx + bw, by + bh), (x_dim + 4, by + bh), (180, 180, 180), 1, 4)
            draw_dashed_line(frame, (x_dim, by), (x_dim, by + bh), color_dim, 2, 6)
            cv2.line(frame, (x_dim - 4, by), (x_dim + 4, by), color_tick, 2, cv2.LINE_AA)
            cv2.line(frame, (x_dim - 4, by + bh), (x_dim + 4, by + bh), color_tick, 2, cv2.LINE_AA)

            h_text = "H"
            ty_h = by + bh // 2 + 4
            cv2.putText(frame, h_text, (x_dim + 8 + 1, ty_h + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, h_text, (x_dim + 8, ty_h), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_dim, 1, cv2.LINE_AA)

            # ETIQUETA TITULAR DEL OBJETO
            header_txt = f"LOCKED: {label}"
            cv2.putText(frame, header_txt, (bx + 1, max(18, y_dim - 22) + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, header_txt, (bx, max(18, y_dim - 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 165, 255), 1, cv2.LINE_AA)

            # Enlace hacia el centro de ArUco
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
                label = label_parts[0] if len(label_parts) > 0 else "Obstacle"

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
    def draw_physics_ball(frame, physics, state=None):
        """Renderiza la pelota física interactiva adaptando coordenadas para 2D y 3D."""
        if not physics:
            return

        h, w = frame.shape[:2]
        px, py, r = None, None, None

        # 🟢 1. CÁLCULO PARA MODO 3D
        if getattr(physics, "mode_3d", False):
            engine_3d = getattr(physics, "engine_3d", None)
            if engine_3d and getattr(engine_3d, "active", False):
                # Obtener focal desde state (o usar 800.0 como fallback)
                focal_px = float(getattr(state, "focal_length_px", getattr(state, "focal_length", 800.0))) if state else 800.0
                
                # Proyectar coordenadas métricas (X, Y, Z) cm -> (u, v) px
                pos_2d = engine_3d.get_screen_position(focal_px, (h, w))
                if pos_2d is not None:
                    u, v, depth_z = pos_2d
                    px = int(u)
                    py = int(v)
                    # Radio dinámico: empequeñece la pelota a mayor profundidad Z
                    r = int(max(4, (2.5 * focal_px) / max(1.0, depth_z)))

        # 🟡 2. CÁLCULO PARA MODO 2D
        else:
            engine_2d = getattr(physics, "engine_2d", physics)
            if getattr(engine_2d, "active", False):
                pos = getattr(engine_2d, "pos", [0, 0])
                px = int(pos[0])
                py = int(pos[1])
                r = int(getattr(engine_2d, "radius_px", 15))

        # 🎨 3. RENDERIZADO VISUAL (TU ESTILO ESTÉTICO)
        if px is not None and py is not None and r is not None:
            # Dibujar solo si está dentro de los límites del frame
            if 0 <= px < w and 0 <= py < h:
                # Sombra proyectada
                cv2.circle(frame, (px + 4, py + 4), r, (20, 20, 20), -1)
                # Cuerpo principal naranja (BGR: 0, 140, 255)
                cv2.circle(frame, (px, py), r, (0, 140, 255), -1)
                # Borde blanco suavizado
                cv2.circle(frame, (px, py), r, (255, 255, 255), 2, cv2.LINE_AA)
                # Reflejo / Brillo especular
                cv2.circle(frame, (px - r // 3, py - r // 3), max(2, r // 4), (255, 255, 255), -1, cv2.LINE_AA)

    @staticmethod
    def draw_status_header(frame, success, depth_z, last_valid_z, seg_mode, is_locked=False, active_tool="DETECT", camera_side="FRONTAL"):
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 28), (15, 20, 28), -1)

        if is_locked:
            aruco_txt = "ArUco: FROZEN"
            aruco_color = (0, 200, 255)
        else:
            aruco_txt = f"ArUco: {'LOCKED' if success else 'SEARCHING'}"
            aruco_color = (0, 255, 0) if success else (0, 0, 255)

        cv2.putText(frame, aruco_txt, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, aruco_color, 1)

        z_val = depth_z if depth_z is not None else last_valid_z
        z_display = f"{float(np.squeeze(z_val)) * 100.0:.1f} cm" if z_val is not None else "--"
        cv2.putText(frame, f"Plane Z: {z_display}", (150, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

        cv2.putText(frame, f"Orient: {camera_side}", (300, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        tool_txt = "Tool: PHYSICS" if active_tool == "PHYSICS" else f"Seg: {str(seg_mode)}"
        tool_color = (0, 140, 255) if active_tool == "PHYSICS" else (0, 200, 255)
        cv2.putText(frame, tool_txt, (450, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, tool_color, 1)