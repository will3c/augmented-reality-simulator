# src/physics_3D.py

import cv2
import numpy as np
from src.geometry import MetricGeometry

BALL_MATERIALS = {
    "rubber": {
        "label": "Balle en caoutchouc",
        "color": (1.0, 0.4, 0.0),
        "roughness": 0.62,
        "restitution": 0.88,
    },
    "billiard": {
        "label": "Boule de billard",
        "color": (0.95, 0.02, 0.04),
        "roughness": 0.08,
        "restitution": 0.92,
    },
    "putty": {
        "label": "Pâte amortissante",
        "color": (0.48, 0.7, 0.86),
        "roughness": 0.9,
        "restitution": 0.15,
    },
    "striped": {
        "label": "Balle texturée à rayures",
        "color": (1.0, 1.0, 1.0),
        "roughness": 0.4,
        "restitution": 0.88,
    },
    "dotted": {
        "label": "Balle texturée à pois",
        "color": (1.0, 1.0, 1.0),
        "roughness": 0.4,
        "restitution": 0.88,
    },
}


class PhysicsEngine3D:
    def __init__(self):
        self.pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.gravity_magnitude = 980.0
        self.restitution = 0.88
        self.gravity = np.array(
            [0.0, self.gravity_magnitude, 0.0], dtype=np.float32
        )
        self.active = False
        self.plane_z_cm = 80.0
        self.radius_cm = 2.5
        self.table_mode = False
        self.table_rotation = None
        self.camera_translation_m = None
        self.camera_matrix = None
        self.height_axis_sign = 1.0
        self.object_height_cm = 0.0
        self.launch_height_cm = 15.0
        self.material = "rubber"
        self.roughness = BALL_MATERIALS[self.material]["roughness"]
        self.show_prism = True

    def reset(self):
        self.pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.active = False
        self.table_mode = False
        self.table_rotation = None
        self.camera_translation_m = None
        self.camera_matrix = None
        self.height_axis_sign = 1.0
        self.object_height_cm = 0.0
        self.launch_height_cm = 15.0

    def configure_table_view(self, camera_side, rvec, tvec, camera_matrix):
        self.table_rotation, _ = cv2.Rodrigues(
            np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        )
        self.camera_translation_m = np.asarray(
            tvec, dtype=np.float64
        ).reshape(3)
        self.camera_matrix = np.asarray(camera_matrix, dtype=np.float64)
        camera_position_table = -self.table_rotation.T @ self.camera_translation_m
        camera_side_distance = float(camera_position_table[2])
        if abs(camera_side_distance) > 1e-6:
            self.height_axis_sign = 1.0 if camera_side_distance > 0.0 else -1.0
        else:
            plane_normal = self.table_rotation[:, 2]
            camera_vertical = MetricGeometry.camera_vertical_reference(camera_side)
            self.height_axis_sign = (
                -1.0
                if float(np.dot(plane_normal, camera_vertical)) >= 0.0
                else 1.0
            )
        self.gravity = np.array(
            [0.0, 0.0, -self.gravity_magnitude], dtype=np.float32
        )
        self.table_mode = True

    def spawn_ball(
        self,
        u,
        v,
        camera_side,
        depth_z_cm,
        rvec,
        tvec,
        focal_px,
        frame_size,
        locked_target=None,
        camera_matrix=None,
        camera_depth_cm=None,
        initial_speed_cm_s=0.0,
        launch_angle_deg=0.0,
    ):
        self.active = False
        selected_height = None
        if locked_target is not None:
            selected_height = locked_target.get("height_cm")
            if selected_height is None and locked_target.get("unit") == "cm":
                selected_height = locked_target.get("h_cm")
        self.object_height_cm = max(
            0.0,
            float(selected_height) if selected_height is not None else 15.0,
        )
        self.launch_height_cm = max(self.radius_cm, self.object_height_cm)

        if rvec is not None and tvec is not None and camera_matrix is not None:
            depth_cm = (
                float(camera_depth_cm)
                if camera_depth_cm is not None
                else float(depth_z_cm)
            )
            if not np.isfinite(depth_cm) or depth_cm <= 0.0:
                raise ValueError("La profondeur par rapport à la caméra doit être supérieure à zéro.")

            self.configure_table_view(
                camera_side, rvec, tvec, camera_matrix
            )
            table_position = MetricGeometry.project_pixels_to_table_cm(
                [[u, v]], depth_cm, rvec, tvec, camera_matrix
            )
            if table_position is None:
                raise ValueError(
                    "Impossible de convertir le clic en coordonnées 3D avec la pose ArUco."
                )

            click_height_cm = float(table_position[0, 2]) * self.height_axis_sign
            self.launch_height_cm = max(self.radius_cm, click_height_cm)
            self.pos = np.array(
                [
                    table_position[0, 0],
                    table_position[0, 1],
                    self.launch_height_cm,
                ],
                dtype=np.float32,
            )
            self.vel = np.zeros(3, dtype=np.float32)
            self.vel = self._launch_velocity(
                initial_speed_cm_s, launch_angle_deg
            )
            self.plane_z_cm = depth_cm
            self.active = True
            return

        h, w = frame_size if isinstance(frame_size, (tuple, list)) else (480, 640)
        cx, cy = w / 2.0, h / 2.0
        self.table_mode = False
        # 🟢 1. Obtener Z real del objeto seleccionado (o fallback al plano ArUco)
        target_z = None
        print(f"[Physics3D] Spawn ball at (u={u}, v={v}) | Camera Side: {camera_side} | Depth Z: {depth_z_cm} cm")
        if locked_target is not None:
            target_z = (
                locked_target.get("depth_cm")
                or locked_target.get("z_cm")
                or locked_target.get("depth_z")
                or locked_target.get("z_plane_cm")
            )
        print(f"[Physics3D] Locked target depth Z: {target_z} cm | Plane Z: {depth_z_cm} cm :: Compare to ArUco plane Z: {self.plane_z_cm} cm")
        if target_z is not None and float(target_z) > 0:
            self.plane_z_cm = float(target_z)
        else:
            self.plane_z_cm = float(depth_z_cm) if (depth_z_cm and depth_z_cm > 0) else 80.0

        # 🟢 2. Nacer exactamente a la profundidad Z del objeto
        x_3d = (float(u) - cx) * self.plane_z_cm / float(focal_px)
        y_3d = (float(v) - cy) * self.plane_z_cm / float(focal_px)

        self.pos = np.array([x_3d, y_3d, self.plane_z_cm], dtype=np.float32)

        if str(camera_side).upper() in ["TOP", "BOTTOM"]:
            self.gravity = np.array(
                [0.0, 0.0, self.gravity_magnitude], dtype=np.float32
            )
            self.pos[2] -= self.launch_height_cm
        else:
            self.gravity = np.array(
                [0.0, self.gravity_magnitude, 0.0], dtype=np.float32
            )
            self.pos[1] -= self.launch_height_cm

        self.vel = self._launch_velocity(
            initial_speed_cm_s, launch_angle_deg
        )
        self.active = True
        print(f"[Physics3D] Balle créée à Z={self.plane_z_cm:.1f} cm | Position 3D={self.pos}")

    def _launch_velocity(self, speed_cm_s, angle_deg):
        speed = max(0.0, float(speed_cm_s))
        angle = np.deg2rad(float(angle_deg))
        gravity_magnitude = float(np.linalg.norm(self.gravity))
        if gravity_magnitude <= 1e-12:
            gravity_direction = np.array([0.0, 0.0, -1.0])
        else:
            gravity_direction = self.gravity.astype(np.float64) / gravity_magnitude

        horizontal_direction = np.array([1.0, 0.0, 0.0])
        if self.table_mode and self.table_rotation is not None:
            horizontal_direction = self.table_rotation.T @ np.array(
                [1.0, 0.0, 0.0]
            )
        horizontal_direction -= (
            np.dot(horizontal_direction, gravity_direction) * gravity_direction
        )
        horizontal_magnitude = float(np.linalg.norm(horizontal_direction))
        if horizontal_magnitude <= 1e-12:
            horizontal_direction = np.cross(
                gravity_direction, np.array([0.0, 1.0, 0.0])
            )
            horizontal_magnitude = float(np.linalg.norm(horizontal_direction))
        horizontal_direction /= horizontal_magnitude

        velocity = speed * (
            np.cos(angle) * gravity_direction
            + np.sin(angle) * horizontal_direction
        )
        return velocity.astype(np.float32)

    def update(self, dt, camera_side="FRONTAL", locked_target=None, frame_shape=(480, 640), focal_px=800.0):
        if not self.active:
            return None

        dt = max(0.0, min(0.04, dt))

        if self.table_mode:
            self.vel += self.gravity * dt
            self.pos += self.vel * dt
            if locked_target is not None:
                contour = locked_target.get("collision_contour_plane_cm")
                if contour is None:
                    contour = locked_target.get("contour_plane_cm")
                if contour is not None:
                    object_height = locked_target.get("height_cm")
                    if object_height is None:
                        object_height = self.object_height_cm
                    self._resolve_target_collision(
                        contour,
                        float(object_height),
                    )
            if self.pos[2] <= self.radius_cm:
                self.pos[2] = self.radius_cm
                if self.vel[2] < 0:
                    self.vel[2] = -self.vel[2] * self.restitution
                    if abs(self.vel[2]) < 8.0:
                        self.vel[2] = 0.0
            return self.pos

        # 1. Integración física
        self.vel += self.gravity * dt
        self.pos += self.vel * dt

        h, w = frame_shape if isinstance(frame_shape, (tuple, list)) else (480, 640)
        cx, cy = w / 2.0, h / 2.0

        # 🟢 2. Calcular límites visuales dinámicos según el Z actual de la pelota
        z_curr = max(10.0, self.pos[2])
        x_min = -cx * z_curr / float(focal_px)
        x_max = (w - cx) * z_curr / float(focal_px)
        y_max = (h - cy) * z_curr / float(focal_px)

        # Rebotes laterales en los límites de pantalla
        if self.pos[0] <= x_min + self.radius_cm:
            self.pos[0] = x_min + self.radius_cm
            self.vel[0] *= -self.restitution
        elif self.pos[0] >= x_max - self.radius_cm:
            self.pos[0] = x_max - self.radius_cm
            self.vel[0] *= -self.restitution

        # 🟢 3. Rebote en el objeto o en el suelo según el plano del Z actual
        if str(camera_side).upper() not in ["TOP", "BOTTOM"]:
            limit_y = y_max - self.radius_cm

            if locked_target is not None and "contour" in locked_target:
                contour = locked_target["contour"]
                pos_2d = self.get_screen_position(focal_px, (h, w))
                if contour is not None and len(contour) > 0 and pos_2d is not None:
                    u, v, _ = pos_2d
                    is_inside = cv2.pointPolygonTest(contour, (float(u), float(v)), measureDist=False) >= 0
                    if is_inside:
                        obj_h_cm = float(locked_target.get("height_cm", 15.0))
                        limit_y = limit_y - obj_h_cm

            if self.pos[1] >= limit_y:
                self.pos[1] = limit_y
                self.vel[1] *= -self.restitution
                if abs(self.vel[1]) < 8.0:
                    self.vel[1] = 0.0
        else:
            plane_z = self.plane_z_cm
            if self.pos[2] >= plane_z:
                self.pos[2] = plane_z
                self.vel[2] *= -self.restitution
                if abs(self.vel[2]) < 8.0:
                    self.vel[2] = 0.0

        return self.pos

    def _resolve_target_collision(self, contour, height_cm):
        polygon = np.asarray(contour, dtype=np.float32).reshape(-1, 2)
        if len(polygon) < 3:
            return

        point = self.pos[:2].astype(np.float32)
        signed_distance = cv2.pointPolygonTest(
            polygon.reshape(-1, 1, 2),
            (float(point[0]), float(point[1])),
            True,
        )
        object_height = max(0.0, float(height_cm))
        if signed_distance >= 0:
            if self.pos[2] <= object_height + self.radius_cm:
                self.pos[2] = object_height + self.radius_cm
                if self.vel[2] < 0:
                    self.vel[2] = -self.vel[2] * self.restitution
            return
        if signed_distance < -self.radius_cm or self.pos[2] > object_height + self.radius_cm:
            return

        closest_point = None
        closest_edge = None
        min_distance_sq = float("inf")
        for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
            edge = end - start
            edge_length_sq = float(np.dot(edge, edge))
            if edge_length_sq <= 1e-12:
                continue
            fraction = np.clip(np.dot(point - start, edge) / edge_length_sq, 0.0, 1.0)
            candidate = start + fraction * edge
            distance_sq = float(np.dot(point - candidate, point - candidate))
            if distance_sq < min_distance_sq:
                min_distance_sq = distance_sq
                closest_point = candidate
                closest_edge = edge

        if closest_point is None:
            return

        if min_distance_sq > 1e-12:
            normal = point - closest_point
            normal /= np.linalg.norm(normal)
        else:
            normal = np.array([-closest_edge[1], closest_edge[0]], dtype=np.float32)
            normal /= np.linalg.norm(normal)
            point_plus = point + normal
            plus_inside = cv2.pointPolygonTest(
                polygon.reshape(-1, 1, 2),
                (float(point_plus[0]), float(point_plus[1])),
                False,
            ) >= 0
            if plus_inside:
                normal = -normal

        self.pos[:2] = closest_point + normal * (self.radius_cm + 1e-3)
        velocity_normal = float(np.dot(self.vel[:2], normal))
        if velocity_normal < 0:
            self.vel[:2] -= (
                1.0 + self.restitution
            ) * velocity_normal * normal

    def get_screen_position(self, focal_px, frame_size):
        if self.table_mode:
            point_table_m = self.pos.astype(np.float64) / 100.0
            point_table_m[2] *= self.height_axis_sign
            point_camera_m = (
                self.table_rotation @ point_table_m + self.camera_translation_m
            )
            if point_camera_m[2] <= 1e-6:
                return None
            projected = self.camera_matrix @ point_camera_m
            return (
                float(projected[0] / projected[2]),
                float(projected[1] / projected[2]),
                float(point_camera_m[2] * 100.0),
            )

        h, w = frame_size
        cx, cy = w / 2.0, h / 2.0
        
        if self.pos[2] <= 0:
            return None

        u = (self.pos[0] * float(focal_px) / self.pos[2]) + cx
        v = (self.pos[1] * float(focal_px) / self.pos[2]) + cy
        
        return float(u), float(v), float(self.pos[2])