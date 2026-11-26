import cv2
import numpy as np

class PhysicsEngine2D:
    def __init__(self):
        self.reset()

    def reset(self):
        self.plane_z_cm = 80.0
        self.radius_px = 15.0
        self.active = False
        self.pos = np.array([320.0, 40.0], dtype=np.float32)   # Coordenadas (u, v) en px
        self.vel = np.array([0.0, 0.0], dtype=np.float32)     # Velocidad en pantalla (vu, vv)
        
        # Parámetros para vistas cénitales (TOP/BOTTOM)
        self.depth_z = 0.0          # Profundidad virtual Z (0 = nivel cámara)
        self.vel_z = 0.0            # Velocidad en profundidad
        self.base_radius = 20.0     # Radio base al lanzarse
        self.current_radius = 20.0  # Radio dinámico según la escala de profundidad

        self.gravity = 980.0        # Gravedad
        self.pixels_per_cm = 1.0
        self.restitution = 0.88     # Coeficiente de rebote (0.0 a 1.0)
        self.friction = 0.96

    def spawn_ball(
        self,
        u,
        v,
        state,
        initial_speed_cm_s=0.0,
        launch_angle_deg=0.0,
    ):
        """Inicializa la pelota guardando también la profundidad del plano calibrado."""
        self.pos = np.array([float(u), float(v)], dtype=np.float32)
        camera_side = getattr(state, "camera_side", "FRONTAL") if state is not None else "FRONTAL"

        # 🟢 Extraer la profundidad calibrada si se pasa el objeto state
        if state is not None:
            is_calibrated = getattr(state, "is_calibrated", False)
            if is_calibrated:
                self.plane_z_cm = getattr(state, "saved_plane_z", 80.0)
            else:
                self.plane_z_cm = getattr(state, "last_valid_depth_z", 80.0)

        speed = max(0.0, float(initial_speed_cm_s))
        angle = np.deg2rad(float(launch_angle_deg))
        horizontal_speed_px = (
            speed * np.sin(angle) * float(self.pixels_per_cm)
        )
        falling_speed_cm = speed * np.cos(angle)
        side = str(camera_side).upper()
        if side in ["TOP", "BOTTOM"]:
            self.depth_z = 0.0
            self.vel_z = falling_speed_cm
            self.vel = np.array([horizontal_speed_px, 0.0], dtype=np.float32)
        else:
            self.vel = np.array(
                [
                    horizontal_speed_px,
                    falling_speed_cm * float(self.pixels_per_cm),
                ],
                dtype=np.float32,
            )
            self.depth_z = 0.0
            self.vel_z = 0.0

        self.active = True

    def update(self, dt, camera_side="FRONTAL", locked_target=None, frame_shape=(480, 640)):
        if not self.active:
            return

        dt = min(0.04, dt)

        if camera_side in ["TOP", "BOTTOM"]:
            self._update_top_down_view(dt, locked_target, frame_shape)
        else:
            self._update_side_view(dt, locked_target, frame_shape)

    def _update_side_view(self, dt, locked_target, frame_shape):
        # 1. Aplicar Gravedad vertical (Y) e integrar movimiento
        g_y = self.gravity
        self.vel[1] += g_y * dt
        self.pos += self.vel * dt

        h_frame, w_frame = frame_shape if len(frame_shape) == 2 else (480, 640)

        # 2. Rebote contra el suelo del frame (borde inferior)
        if self.pos[1] >= h_frame - self.radius_px:
            self.pos[1] = h_frame - self.radius_px
            self.vel[1] *= -self.restitution
            self.vel[0] *= 0.9   # Fricción lateral

        # 3. 🟢 COLISIÓN CON EL CONTORNO REAL DEL OBJETO (LOCKED_TARGET)
        if locked_target is not None and "contour" in locked_target:
            contour = locked_target["contour"]
            if contour is not None and len(contour) > 0:
                u, v = float(self.pos[0]), float(self.pos[1])
                
                # Distancia firmada al contorno (> 0 adentro, < 0 afuera)
                dist = cv2.pointPolygonTest(contour, (u, v), measureDist=True)
                
                # Si el borde toca el radio de la pelota
                if dist >= -self.radius_px:
                    normal = self._get_contour_normal(contour, u, v, is_inside=dist > 0)
                    
                    # Desplazar fuera del objeto para evitar que se enganche
                    overlap = self.radius_px + dist
                    self.pos += normal * max(1.0, overlap)
                    
                    # Reflejar velocidad (Ecuación de rebote elástico)
                    dot = np.dot(self.vel, normal)
                    if dot < 0:  # Solo si se mueve hacia el objeto
                        self.vel = self.vel - (1.0 + self.restitution) * dot * normal

    def _update_top_down_view(self, dt, locked_target, frame_shape):
        """Simulación para vistas cénitales (gravedad hacia el plano Z)."""
        # La gravedad incrementa la velocidad de profundidad Z
        self.vel_z += (self.gravity * 0.5) * dt
        self.depth_z += self.vel_z * dt

        max_depth = 250.0  # Límite virtual del plano de la mesa
        target_z_surface = max_depth

        # Determinar si la posición (u,v) coincide con el objeto para hacerla rebotar más arriba
        if locked_target and "bbox" in locked_target:
            bbox = locked_target["bbox"]
            if len(bbox) >= 4:
                bx, by, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                u, v = self.pos[0], self.pos[1]
                if bx <= u <= (bx + bw) and by <= v <= (by + bh):
                    target_z_surface = max_depth * 0.5  # La pelota choca con la cara superior

        # Rebote contra el plano o la superficie del objeto
        if self.depth_z >= target_z_surface:
            self.depth_z = target_z_surface
            self.vel_z = -self.vel_z * self.restitution
            if abs(self.vel_z) < 10.0:
                self.vel_z = 0.0

        # Simulación del efecto de perspectiva disminuyendo el radio visual
        scale = max(0.35, 1.0 - (self.depth_z / (max_depth * 1.4)))
        self.current_radius = self.base_radius * scale

    def _check_bbox_collision(self, bbox):
        if len(bbox) < 4:
            return
        bx, by, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        left, right = bx, bx + bw
        top, bottom = by, by + bh

        r = self.current_radius
        rx, ry = self.pos[0], self.pos[1]

        if (left - r <= rx <= right + r) and (top - r <= ry <= bottom + r):
            dist_top = abs(ry - top)
            dist_bottom = abs(ry - bottom)
            dist_left = abs(rx - left)
            dist_right = abs(rx - right)

            min_d = min(dist_top, dist_bottom, dist_left, dist_right)

            if min_d == dist_top:
                self.pos[1] = top - r
                self.vel[1] = -abs(self.vel[1]) * self.restitution
                self.vel[0] *= self.friction
            elif min_d == dist_bottom:
                self.pos[1] = bottom + r
                self.vel[1] = abs(self.vel[1]) * self.restitution
            elif min_d == dist_left:
                self.pos[0] = left - r
                self.vel[0] = -abs(self.vel[0]) * self.restitution
            elif min_d == dist_right:
                self.pos[0] = right + r
                self.vel[0] = abs(self.vel[0]) * self.restitution

    def _get_contour_normal(self, contour, u, v, is_inside=False):
        """Return the outward unit normal at the nearest point on the contour."""
        points = np.asarray(contour, dtype=np.float32).reshape(-1, 2)
        if len(points) < 2:
            return np.array([0.0, -1.0], dtype=np.float32)

        point = np.array([u, v], dtype=np.float32)
        min_d = float("inf")
        closest_pt = None
        closest_edge = None

        for start, end in zip(points, np.roll(points, -1, axis=0)):
            edge = end - start
            edge_length_sq = float(np.dot(edge, edge))
            if edge_length_sq <= 1e-12:
                continue

            projection = np.clip(np.dot(point - start, edge) / edge_length_sq, 0.0, 1.0)
            candidate = start + projection * edge
            d_sq = float(np.dot(point - candidate, point - candidate))
            if d_sq < min_d:
                min_d = d_sq
                closest_pt = candidate
                closest_edge = edge

        if closest_pt is None:
            return np.array([0.0, -1.0], dtype=np.float32)

        normal = point - closest_pt
        norm = float(np.linalg.norm(normal))
        if norm > 1e-6:
            if is_inside:
                normal = -normal
            return normal / norm

        normal = np.array([-closest_edge[1], closest_edge[0]], dtype=np.float32)
        normal_length = float(np.linalg.norm(normal))
        if normal_length > 1e-6:
            normal /= normal_length
            point_plus = point + normal
            point_minus = point - normal
            plus_inside = cv2.pointPolygonTest(
                contour, (float(point_plus[0]), float(point_plus[1])), False
            ) >= 0
            minus_inside = cv2.pointPolygonTest(
                contour, (float(point_minus[0]), float(point_minus[1])), False
            ) >= 0
            if plus_inside != minus_inside:
                return -normal if plus_inside else normal

        speed = float(np.linalg.norm(self.vel))
        if speed > 1e-6:
            return -self.vel / speed
        return np.array([0.0, -1.0], dtype=np.float32)