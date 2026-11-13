import numpy as np
import cv2

class PhysicsEngine:
    """
    Motor cinemático dual para Realidad Aumentada:
    - Modo 3D: Integra la gravedad sobre la mesa (Z=0) o la cara superior del obstáculo.
    - Modo 2D: Integra la gravedad vertical en píxeles de pantalla (eje V).
    """
    def __init__(self, gravity=9.81, restitution=0.65, sphere_radius=0.03):
        self.gravity = float(gravity)
        self.g = self.gravity
        self.restitution = float(restitution)
        self.radius = float(sphere_radius)

        self.obstacle_thickness = 0.025
        self.pos = np.array([0.0, 0.0, 0.35], dtype=np.float64)
        self.vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)

        # Atributos para el modo 2D (coordenadas en píxeles)
        self.pos_2d = np.array([320.0, 80.0], dtype=np.float64)
        self.vel_2d = np.array([0.0, 0.0], dtype=np.float64)
        self.radius_px = 18.0

        self.is_active = False
        self.is_falling = False
        self.is_colliding = False

    def spawn_3d(self, x, y, z=0.35):
        self.pos = np.array([float(x), float(y), float(z)], dtype=np.float64)
        self.vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.is_active = True
        self.is_falling = False
        self.is_colliding = False

    def spawn_2d(self, u, v):
        self.pos_2d = np.array([float(u), float(v)], dtype=np.float64)
        self.vel_2d = np.array([0.0, 0.0], dtype=np.float64)
        self.is_active = True
        self.is_falling = False
        self.is_colliding = False

    def start_drop_3d(self, x, y, z=0.35):
        # Asegurar altura inicial mínima de 20 cm sobre el suelo
        drop_z = max(float(z), 0.20)
        self.pos = np.array([float(x), float(y), drop_z], dtype=np.float64)
        self.vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.is_active = True
        self.is_falling = True
        self.is_colliding = False

    def start_drop_2d(self, u, v):
        # Asegurar posición superior en pantalla
        drop_v = min(float(v), 120.0)
        self.pos_2d = np.array([float(u), drop_v], dtype=np.float64)
        self.vel_2d = np.array([0.0, 0.0], dtype=np.float64)
        self.is_active = True
        self.is_falling = True
        self.is_colliding = False

    def reset(self):
        self.is_active = False
        self.is_falling = False
        self.is_colliding = False
        self.pos = np.array([0.0, 0.0, 0.35], dtype=np.float64)
        self.vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.pos_2d = np.array([320.0, 80.0], dtype=np.float64)
        self.vel_2d = np.array([0.0, 0.0], dtype=np.float64)

    def update(self, dt, method="3D", obstacles_2d=None, locked_target=None, rvec=None, tvec=None, cam_mat=None, dist_coeffs=None, frame_h=480):
        if not self.is_active or not self.is_falling:
            return

        if method == "3D":
            # --- MODO 3D (Mesa / Rodrigues) ---
            floor_limit_z = self.radius
            is_over_obstacle = False

            if locked_target is not None and rvec is not None and tvec is not None and cam_mat is not None:
                pts_3d = np.array([[self.pos[0], self.pos[1], 0.0]], dtype=np.float64)
                proj_2d, _ = cv2.projectPoints(pts_3d, rvec, tvec, cam_mat, dist_coeffs)
                proj_pt = proj_2d.flatten()
                px, py = int(proj_pt[0]), int(proj_pt[1])

                cnt = np.ascontiguousarray(locked_target["contour"], dtype=np.int32)
                if cv2.pointPolygonTest(cnt, (px, py), False) >= -10:
                    is_over_obstacle = True
                    floor_limit_z = self.obstacle_thickness + self.radius

            # Integración Euler de la gravedad
            self.vel[2] -= self.g * dt
            self.pos[2] += self.vel[2] * dt

            # Colisión con el suelo o el obstáculo
            if self.pos[2] <= floor_limit_z:
                self.pos[2] = floor_limit_z
                self.vel[2] = -self.vel[2] * self.restitution
                self.is_colliding = is_over_obstacle

                # Si el rebote residual es muy pequeño, detenerlo
                if abs(self.vel[2]) < 0.08:
                    self.vel[2] = 0.0
                    self.pos[2] = floor_limit_z

        else:
            # --- MODO 2D (Caída vertical en pantalla) ---
            g_px = self.g * 140.0  # Escala de gravedad en píxeles/s²
            floor_y = float(frame_h) - self.radius_px
            is_over_obstacle = False

            if locked_target is not None:
                bx, by, bw, bh = locked_target["bbox"]
                if (bx - 15) <= self.pos_2d[0] <= (bx + bw + 15):
                    is_over_obstacle = True
                    floor_y = float(by) - self.radius_px

            # Integración vertical
            self.vel_2d[1] += g_px * dt
            self.pos_2d[1] += self.vel_2d[1] * dt

            # Colisión con el borde superior del objeto o el suelo del marco
            if self.pos_2d[1] >= floor_y:
                self.pos_2d[1] = floor_y
                self.vel_2d[1] = -self.vel_2d[1] * self.restitution
                self.is_colliding = is_over_obstacle

                if abs(self.vel_2d[1]) < 15.0:
                    self.vel_2d[1] = 0.0
                    self.pos_2d[1] = floor_y