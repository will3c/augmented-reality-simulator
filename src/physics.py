import numpy as np

from src.physics_2D import PhysicsEngine2D
from src.physics_3D import BALL_MATERIALS, PhysicsEngine3D

class PhysicsEngine:
    def __init__(self):
        self.engine_2d = PhysicsEngine2D()
        self.engine_3d = PhysicsEngine3D()
        self.mode_3d = False
        self._gravity = 980.0
        self._restitution = 0.88
        self.initial_speed_cm_s = 0.0
        self.launch_angle_deg = 0.0
        self.engine_2d.gravity = self._gravity
        self.engine_2d.restitution = self._restitution
        self.engine_3d.gravity_magnitude = self._gravity
        self.engine_3d.restitution = self._restitution

    @property
    def active(self):
        return self.engine_3d.active if self.mode_3d else self.engine_2d.active

    @property
    def pos(self):
        return self.engine_2d.pos

    @property
    def radius_px(self):
        return getattr(self.engine_2d, "current_radius", self.engine_2d.base_radius)

    @property
    def gravity(self):
        return self._gravity

    @gravity.setter
    def gravity(self, val):
        self._gravity = float(val)
        self.engine_2d.gravity = self._gravity
        self.engine_3d.gravity_magnitude = self._gravity
        gravity = self.engine_3d.gravity
        magnitude = float(np.linalg.norm(gravity))
        if magnitude > 1e-12:
            self.engine_3d.gravity = gravity * (self._gravity / magnitude)

    @property
    def restitution(self):
        return self._restitution

    @restitution.setter
    def restitution(self, val):
        self._restitution = float(val)
        self.engine_2d.restitution = self._restitution
        self.engine_3d.restitution = self._restitution

    @property
    def roughness(self):
        return self.engine_3d.roughness

    @roughness.setter
    def roughness(self, val):
        self.engine_3d.roughness = float(val)

    def set_material(self, material_id):
        material = BALL_MATERIALS[material_id]
        self.engine_3d.material = material_id
        self.roughness = material["roughness"]
        self.restitution = material["restitution"]
        return material

    def reset(self):
        self.engine_2d.reset()
        self.engine_3d.reset()
        self.engine_2d.gravity = self._gravity
        self.engine_2d.restitution = self._restitution
        self.engine_3d.gravity_magnitude = self._gravity
        self.engine_3d.restitution = self._restitution

    def spawn_ball(self, u: float, v: float, state, camera_depth_cm=None):
        self.mode_3d = getattr(state, "projection_method", "2D") == "3D"
        locked_target = getattr(state, "locked_target", None)  # 🟢 Extraer objeto seleccionado

        if self.mode_3d:
            is_calibrated = getattr(state, "is_calibrated", False)
            raw_depth = (
                getattr(state, "saved_plane_z", None)
                if is_calibrated
                else getattr(state, "last_valid_depth_z", None)
            )
            aruco_depth_cm = None
            if raw_depth is not None:
                raw_depth = float(raw_depth)
                aruco_depth_cm = raw_depth * 100.0 if raw_depth < 10.0 else raw_depth
            depth_z = (
                float(camera_depth_cm)
                if camera_depth_cm is not None
                else aruco_depth_cm
            )
            if depth_z is None or depth_z <= 0.0:
                raise ValueError(
                    "Aucune profondeur ArUco n’est disponible. Détectez ou étalonnez le marqueur, ou saisissez une profondeur."
                )
            rvec = getattr(state, "saved_rvec", None) if is_calibrated else getattr(state, "last_rvec", None)
            tvec = getattr(state, "saved_tvec", None) if is_calibrated else getattr(state, "last_tvec", None)
            if rvec is None or tvec is None:
                raise ValueError(
                    "Une pose ArUco valide est nécessaire pour calculer la hauteur du clic par rapport à la table."
                )
            frame_shape = getattr(state, "last_frame_shape", (480, 640))
            camera_matrix = (
                getattr(state, "saved_camera_matrix", None)
                if is_calibrated
                else None
            )
            if camera_matrix is None:
                camera_matrix = getattr(
                    getattr(state, "estimator", None),
                    "cam_matrix",
                    None,
                )
            if camera_matrix is None:
                raise ValueError(
                    "Aucune matrice de caméra valide n’est disponible pour calculer la hauteur du clic."
                )
            focal_px = float(camera_matrix[0, 0])
            camera_side = (
                getattr(state, "saved_camera_side", state.camera_side)
                if is_calibrated
                else state.camera_side
            )

            # 🟢 Pasar `locked_target` al motor 3D
            self.engine_3d.spawn_ball(
                u=u,
                v=v,
                camera_side=camera_side,
                depth_z_cm=depth_z,
                rvec=rvec,
                tvec=tvec,
                focal_px=focal_px,
                frame_size=frame_shape,
                locked_target=locked_target,
                camera_matrix=camera_matrix,
                camera_depth_cm=depth_z,
                initial_speed_cm_s=self.initial_speed_cm_s,
                launch_angle_deg=self.launch_angle_deg,
            )
        else:
            is_calibrated = getattr(state, "is_calibrated", False)
            raw_depth = (
                getattr(state, "saved_plane_z", None)
                if is_calibrated
                else getattr(state, "last_valid_depth_z", None)
            )
            depth_cm = None if raw_depth is None else float(raw_depth)
            if depth_cm is not None and depth_cm < 10.0:
                depth_cm *= 100.0
            camera_matrix = (
                getattr(state, "saved_camera_matrix", None)
                if is_calibrated
                else None
            )
            if camera_matrix is None:
                camera_matrix = getattr(
                    getattr(state, "estimator", None),
                    "cam_matrix",
                    None,
                )
            focal_px = (
                float(camera_matrix[0, 0])
                if camera_matrix is not None
                else float(getattr(state, "focal_length_px", 800.0))
            )
            self.engine_2d.pixels_per_cm = (
                focal_px / depth_cm
                if depth_cm is not None and depth_cm > 0.0
                else 1.0
            )
            self.engine_2d.spawn_ball(
                u,
                v,
                state=state,
                initial_speed_cm_s=self.initial_speed_cm_s,
                launch_angle_deg=self.launch_angle_deg,
            )

    def update(self, dt, camera_side="FRONTAL", locked_target=None, frame_shape=(480, 640)):        
        if self.mode_3d:
            self.engine_3d.update(
                dt,
                camera_side=camera_side,
                locked_target=locked_target,
                frame_shape=frame_shape,
            )
        else:
            self.engine_2d.update(dt, camera_side=camera_side, locked_target=locked_target, frame_shape=frame_shape)