import cv2
import numpy as np

class PhysicsEngine3D:
    def __init__(self):
        self.pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # [X, Y, Z] cm
        self.vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # [Vx, Vy, Vz] cm/s
        self.gravity = np.array([0.0, 280.0, 0.0], dtype=np.float32)  # 🟢 Gravedad ajustada a escala visual (~280 cm/s²)
        self.active = False
        self.plane_z_cm = 80.0
        self.radius_cm = 2.5

    def spawn_ball(self, u, v, camera_side, depth_z_cm, rvec, tvec, focal_px, frame_size):
        h, w = frame_size if isinstance(frame_size, (tuple, list)) else (480, 640)
        cx, cy = w / 2.0, h / 2.0

        self.plane_z_cm = float(depth_z_cm) if (depth_z_cm and depth_z_cm > 0) else 80.0

        # Posición inicial (X, Y, Z) en cm
        x_3d = (float(u) - cx) * self.plane_z_cm / float(focal_px)
        y_3d = (float(v) - cy) * self.plane_z_cm / float(focal_px)

        self.pos = np.array([x_3d, y_3d, self.plane_z_cm], dtype=np.float32)

        # 🟢 Gravedad calibrada para sincronizar la velocidad visual 3D con la 2D (evita aceleración de 9800 px/s²)
        g_magnitude = 280.0  # cm/s²

        if str(camera_side).upper() in ["TOP", "BOTTOM"]:
            self.gravity = np.array([0.0, 0.0, g_magnitude], dtype=np.float32)
            self.pos[2] -= 15.0  # Nacer antes en Z
        else:
            self.gravity = np.array([0.0, g_magnitude, 0.0], dtype=np.float32)

        self.vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.active = True

    def update(self, dt, camera_side="FRONTAL", locked_target=None, frame_shape=(480, 640), focal_px=800.0):
        if not self.active:
            return None

        dt = min(0.04, dt)

        # 1. Pasos de integración física
        self.vel += self.gravity * dt
        self.pos += self.vel * dt

        h, w = frame_shape if isinstance(frame_shape, (tuple, list)) else (480, 640)
        cx, cy = w / 2.0, h / 2.0

        # 🟢 2. CÁLCULO DE LÍMITES DEL FRUSTUM DE LA CÁMARA (Bordes de la imagen en cm según Z)
        z_curr = max(10.0, self.pos[2])
        x_min = -cx * z_curr / float(focal_px)
        x_max = (w - cx) * z_curr / float(focal_px)
        y_max = (h - cy) * z_curr / float(focal_px)

        # 🟢 3. REBOTE EN BORDES LATERALES IZQUIERDO Y DERECHO (X_min, X_max)
        if self.pos[0] <= x_min + self.radius_cm:
            self.pos[0] = x_min + self.radius_cm
            self.vel[0] *= -0.7
        elif self.pos[0] >= x_max - self.radius_cm:
            self.pos[0] = x_max - self.radius_cm
            self.vel[0] *= -0.7

        # 🟢 4. REBOTE EN BORDE INFERIOR O PLANO DEL OBJETO/MESA
        if str(camera_side).upper() not in ["TOP", "BOTTOM"]:
            # Límite por defecto: el borde inferior visible del video
            limit_y = y_max - self.radius_cm

            # Si hay un objeto seleccionado, comprobar si la pelota cae sobre su silueta
            pos_2d = self.get_screen_position(focal_px, (h, w))
            if locked_target is not None and "contour" in locked_target and pos_2d is not None:
                contour = locked_target["contour"]
                u, v, _ = pos_2d
                if contour is not None and len(contour) > 0:
                    is_inside = cv2.pointPolygonTest(contour, (float(u), float(v)), measureDist=False) >= 0
                    if is_inside:
                        obj_h_cm = float(locked_target.get("height_cm", 15.0))
                        limit_y = min(limit_y, limit_y - obj_h_cm)

            # Detener / rebotar la pelota en el límite Y
            if self.pos[1] >= limit_y:
                self.pos[1] = limit_y
                self.vel[1] *= -0.65  # Rebote elástico
                if abs(self.vel[1]) < 8.0:
                    self.vel[1] = 0.0
        else:
            # En vista TOP (cae hacia el fondo en Z)
            plane_z = getattr(self, "plane_z_cm", 80.0)
            if self.pos[2] >= plane_z:
                self.pos[2] = plane_z
                self.vel[2] *= -0.65
                if abs(self.vel[2]) < 8.0:
                    self.vel[2] = 0.0

        return self.pos

    def get_screen_position(self, focal_px, frame_size):
        h, w = frame_size
        cx, cy = w / 2.0, h / 2.0
        
        if self.pos[2] <= 0:
            return None

        u = (self.pos[0] * float(focal_px) / self.pos[2]) + cx
        v = (self.pos[1] * float(focal_px) / self.pos[2]) + cy
        
        return float(u), float(v), float(self.pos[2])