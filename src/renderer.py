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
    def draw_obstacles(
        frame,
        obstacles,
        locked_target=None,
        depth_z=None,
        focal_length=800.0,
        aruco_center=None,
        show_locked_overlay=True,
    ):
        """
        Dibuja los obstáculos:
        - Si existe locked_target: Dibuja el contorno en ROJO y sobrepone las líneas de cota punteadas
          con las letras 'W' y 'H' (sin números).
        - Si NO existe: Dibuja los contornos verdes detectados.
        """
        h_frame, w_frame = frame.shape[:2]

        if locked_target is not None and isinstance(locked_target, dict) and "contour" in locked_target:
            if not show_locked_overlay:
                return

            cnt = np.ascontiguousarray(locked_target["contour"], dtype=np.int32)
            cx, cy = unpack_pt(locked_target.get("centroid"), (0, 0))

            label = str(locked_target.get("name", "Objet"))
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

            w_text = "L"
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
            header_txt = f"VERROUILLÉ : {label}"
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

                label = str(obs.get("label", "Obstacle"))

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
    def draw_camera_axes(frame, rvec, tvec, camera_matrix, dist_coeffs, marker_size):
        rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        axis_length = max(float(marker_size) * 0.5, 0.01)
        cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, axis_length, 2)

    @staticmethod
    def draw_table_reference_axes(
        frame,
        rvec,
        tvec,
        camera_matrix,
        dist_coeffs,
        marker_size,
        camera_vertical_reference,
        tilt_angle_deg,
    ):
        rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
        origin_camera = rotation @ np.zeros(3) + np.asarray(tvec, dtype=np.float64).reshape(3)
        if origin_camera[2] <= 1e-6:
            return

        axis_length = max(float(marker_size) * 2.0, 0.12)
        vertical_marker = rotation.T @ np.asarray(
            camera_vertical_reference, dtype=np.float64
        ).reshape(3)
        points = np.array(
            [
                [0.0, 0.0, 0.0],
                [axis_length, 0.0, 0.0],
                [0.0, axis_length, 0.0],
                [0.0, 0.0, axis_length],
                vertical_marker * axis_length,
            ],
            dtype=np.float64,
        )
        image_points, _ = cv2.projectPoints(
            points,
            np.asarray(rvec, dtype=np.float64).reshape(3, 1),
            np.asarray(tvec, dtype=np.float64).reshape(3, 1),
            camera_matrix,
            dist_coeffs,
        )
        projected = image_points.reshape(-1, 2)
        origin = projected[0]
        height, width = frame.shape[:2]
        if not np.isfinite(projected).all():
            return
        if not (0 <= origin[0] < width and 0 <= origin[1] < height):
            return

        origin_point = tuple(np.rint(origin).astype(int))
        axes = (
            (1, (0, 0, 255), "X"),
            (2, (0, 220, 0), "Y"),
            (3, (255, 120, 0), "N"),
            (4, (0, 255, 255), "V"),
        )
        for endpoint_index, color, label in axes:
            endpoint = projected[endpoint_index]
            if np.max(np.abs(endpoint)) > 4 * max(width, height):
                continue
            endpoint_point = tuple(np.rint(endpoint).astype(int))
            draw_dashed_line(frame, origin_point, endpoint_point, color, 2, 8)
            cv2.putText(
                frame,
                label,
                endpoint_point,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

        label_origin = (origin_point[0] + 8, max(18, origin_point[1] - 12))
        tilt_display = f"{tilt_angle_deg:.1f}".replace(".", ",")
        cv2.putText(
            frame,
            f"Inclinaison de la caméra : {tilt_display} deg",
            label_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def draw_physics_ball(frame, physics, state=None):
        """Renderiza la pelota ajustando su radio proyectado según la profundidad Z real."""
        if not physics:
            return

        h, w = frame.shape[:2]
        px, py, r = None, None, None

        # 🟢 MODO 3D
        if getattr(physics, "mode_3d", False):
            engine_3d = getattr(physics, "engine_3d", None)
            if engine_3d and getattr(engine_3d, "table_mode", False):
                if state is None:
                    raise ValueError(
                        "L’état de l’application est nécessaire pour effectuer le rendu avec PyVTK."
                    )
                if getattr(state, "projection_method", "2D") == "3D":
                    target = getattr(state, "locked_target", None)
                    if getattr(engine_3d, "active", False) or isinstance(target, dict):
                        with state.vtk_renderer_lock:
                            vtk_renderer = state.vtk_renderer
                            if vtk_renderer is None:
                                from src.vtk_renderer import PyVTKRenderer

                                vtk_renderer = PyVTKRenderer(w, h)
                                state.vtk_renderer = vtk_renderer
                        occluder_contour = (
                            target.get("contour")
                            if isinstance(target, dict)
                            else None
                        )
                        occluder_depth_cm = (
                            target.get("depth_cm")
                            if isinstance(target, dict)
                            else None
                        )
                        prism_contour_cm = (
                            target.get("collision_contour_plane_cm")
                            if isinstance(target, dict)
                            else None
                        )
                        prism_height_cm = (
                            target.get("height_cm", target.get("h_cm", 0.0))
                            if isinstance(target, dict)
                            else 0.0
                        )
                        vtk_renderer.render_frame(
                            frame,
                            engine_3d,
                            occluder_contour,
                            occluder_depth_cm,
                            prism_contour_cm,
                            prism_height_cm,
                        )
                        if (
                            isinstance(target, dict)
                            and getattr(engine_3d, "show_prism", True)
                        ):
                            FrameRenderer.draw_prism_dimensions(frame, target)
                    return

            if engine_3d and getattr(engine_3d, "active", False):

                focal_px = float(getattr(state, "focal_length_px", getattr(state, "focal_length", 800.0))) if state else 800.0
                
                # Obtener proyección (u, v, depth_z)
                pos_2d = engine_3d.get_screen_position(focal_px, (h, w))
                if pos_2d is not None:
                    u, v, depth_z = pos_2d
                    px = int(u)
                    py = int(v)
                    
                    # 🟢 CALCULO DE PERSPECTIVA: A mayor depth_z, menor radio proyectado en píxeles
                    radius_cm = getattr(engine_3d, "radius_cm", 2.5)
                    r = int(max(3, (radius_cm * focal_px) / max(1.0, depth_z)))

        # 🟡 MODO 2D
        else:
            engine_2d = getattr(physics, "engine_2d", physics)
            if getattr(engine_2d, "active", False):
                pos = getattr(engine_2d, "pos", [0, 0])
                px = int(pos[0])
                py = int(pos[1])
                r = int(getattr(engine_2d, "radius_px", 15))

        # DIBUJAR EN PANTALLA
        if px is not None and py is not None and r is not None:
            if 0 <= px < w and 0 <= py < h:
                cv2.circle(frame, (px + 3, py + 3), r, (20, 20, 20), -1)              # Sombra
                cv2.circle(frame, (px, py), r, (0, 140, 255), -1)                    # Cuerpo
                cv2.circle(frame, (px, py), r, (255, 255, 255), 2, cv2.LINE_AA)      # Borde
                cv2.circle(frame, (px - r // 3, py - r // 3), max(1, r // 4), (255, 255, 255), -1) # Brillo

    @staticmethod
    def draw_prism_dimensions(frame, target):
        width_cm = target.get("base_width_cm", target.get("w_cm"))
        depth_cm = target.get("base_depth_cm", target.get("h_cm"))
        height_cm = target.get("height_cm", target.get("h_cm"))
        if width_cm is None or depth_cm is None or height_cm is None:
            return

        dimensions = np.asarray(
            [width_cm, depth_cm, height_cm], dtype=np.float64
        )
        if not np.isfinite(dimensions).all() or np.any(dimensions < 0.0):
            return

        dimension_values = [
            f"{value:.1f}".replace(".", ",") for value in dimensions
        ]
        text = (
            f"Prisme : L {dimension_values[0]} x P {dimension_values[1]} "
            f"x H {dimension_values[2]} cm"
        )
        (text_width, text_height), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
        )
        x = 8
        y = min(frame.shape[0] - baseline - 4, 48)
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (x, y - text_height - 5),
            (x + text_width + 10, y + baseline + 3),
            (105, 72, 48),
            -1,
        )
        cv2.addWeighted(overlay, 0.36, frame, 0.64, 0.0, frame)
        cv2.putText(
            frame,
            text,
            (x + 5, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (215, 245, 255),
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def draw_status_header(frame, success, depth_z, last_valid_z, seg_mode, is_locked=False, active_tool="DETECT", camera_side="FRONTAL"):
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 28), (15, 20, 28), -1)

        if is_locked:
            aruco_txt = "ArUco : FIGÉ"
            aruco_color = (0, 200, 255)
        else:
            aruco_txt = f"ArUco : {'DÉTECTÉ' if success else 'RECHERCHE'}"
            aruco_color = (0, 255, 0) if success else (0, 0, 255)

        cv2.putText(frame, aruco_txt, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, aruco_color, 1)

        z_val = depth_z if depth_z is not None else last_valid_z
        z_display = f"{float(np.squeeze(z_val)) * 100.0:.1f} cm" if z_val is not None else "--"
        cv2.putText(frame, f"Plan Z : {z_display}", (150, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

        camera_side_labels = {
            "FRONTAL": "DE FACE",
            "TOP": "DU DESSUS",
            "RIGHT": "À DROITE",
            "LEFT": "À GAUCHE",
        }
        side_label = camera_side_labels.get(str(camera_side).upper(), camera_side)
        cv2.putText(frame, f"Vue : {side_label}", (300, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        tool_txt = "Outil : PHYSIQUE" if active_tool == "PHYSICS" else f"Segmentation : {str(seg_mode)}"
        tool_color = (0, 140, 255) if active_tool == "PHYSICS" else (0, 200, 255)
        cv2.putText(frame, tool_txt, (450, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, tool_color, 1)