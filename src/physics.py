from src.physics_2D import PhysicsEngine2D
from src.physics_3D import PhysicsEngine3D

class PhysicsEngine:
    def __init__(self):
        self.engine_2d = PhysicsEngine2D()
        self.engine_3d = PhysicsEngine3D()
        self.mode_3d = False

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
        return self.engine_2d.gravity

    @gravity.setter
    def gravity(self, val):
        self.engine_2d.gravity = val

    @property
    def restitution(self):
        return self.engine_2d.restitution

    @restitution.setter
    def restitution(self, val):
        self.engine_2d.restitution = val

    def reset(self):
        self.engine_2d.reset()
        self.engine_3d.reset()

    def spawn_ball(self, u: float, v: float, state, ball_height_cm=None):
        self.mode_3d = getattr(state, "projection_method", "2D") == "3D"
        locked_target = getattr(state, "locked_target", None)  # 🟢 Extraer objeto seleccionado

        if self.mode_3d:
            is_calibrated = getattr(state, "is_calibrated", False)
            depth_z = getattr(state, "saved_plane_z", getattr(state, "depth_z_cm", 80.0)) if is_calibrated else 80.0
            rvec = getattr(state, "saved_rvec", None) if is_calibrated else getattr(state, "last_rvec", None)
            tvec = getattr(state, "saved_tvec", None) if is_calibrated else getattr(state, "last_tvec", None)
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
            focal_px = (
                float(camera_matrix[0, 0])
                if camera_matrix is not None
                else float(getattr(state, "focal_length_px", getattr(state, "focal_length", 800.0)))
            )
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
                ball_height_cm=ball_height_cm,
            )
        else:
            self.engine_2d.spawn_ball(u, v, state=state)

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