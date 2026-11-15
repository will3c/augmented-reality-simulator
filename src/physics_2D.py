import numpy as np

class PhysicsEngine2D:
    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.pos = np.array([320.0, 40.0], dtype=np.float32)   # Coordenadas (u, v) en px
        self.vel = np.array([0.0, 30.0], dtype=np.float32)     # Velocidad en pantalla (vu, vv)
        
        # Parámetros para vistas cénitales (TOP/BOTTOM)
        self.depth_z = 0.0          # Profundidad virtual Z (0 = nivel cámara)
        self.vel_z = 0.0            # Velocidad en profundidad
        self.base_radius = 20.0     # Radio base al lanzarse
        self.current_radius = 20.0  # Radio dinámico según la escala de profundidad

        self.gravity = 980.0        # Gravedad
        self.restitution = 0.75     # Coeficiente de rebote (0.0 a 1.0)
        self.friction = 0.96

    def spawn_ball(self, u, v, camera_side="FRONTAL"):
        """Inicializa la pelota en las coordenadas (u, v) ajustadas según la vista."""
        self.pos = np.array([float(u), float(v)], dtype=np.float32)
        
        if camera_side in ["TOP", "BOTTOM"]:
            # Vista superior: cae hacia el fondo de la pantalla (Z)
            self.depth_z = 0.0
            self.vel_z = 60.0
            self.vel = np.array([0.0, 0.0], dtype=np.float32)
        else:
            # Vista lateral/frontal: cae verticalmente en la pantalla (V)
            self.vel = np.array([0.0, 30.0], dtype=np.float32)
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
        """Simulación para vistas donde la cámara está nivelada con la mesa."""
        h_img, w_img = frame_shape
        self.current_radius = self.base_radius

        # Integración de gravedad sobre el eje V (pantalla)
        self.vel[1] += self.gravity * dt
        self.pos += self.vel * dt

        r = self.current_radius

        # Rebote en el suelo del vídeo
        floor_y = h_img - r - 4
        if self.pos[1] >= floor_y:
            self.pos[1] = floor_y
            self.vel[1] = -self.vel[1] * self.restitution
            self.vel[0] *= self.friction
            if abs(self.vel[1]) < 12.0:
                self.vel[1] = 0.0

        # Rebote en las paredes laterales del vídeo
        if self.pos[0] <= r:
            self.pos[0] = r
            self.vel[0] = -self.vel[0] * self.restitution
        elif self.pos[0] >= w_img - r:
            self.pos[0] = w_img - r
            self.vel[0] = -self.vel[0] * self.restitution

        # Colisión con la superficie del Objeto Bloqueado
        if locked_target and "bbox" in locked_target:
            self._check_bbox_collision(locked_target["bbox"])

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