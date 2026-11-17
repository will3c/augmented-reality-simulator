from src.physics_2D import PhysicsEngine2D
from src.physics_3D import PhysicsEngine3D

class PhysicsEngine:
    def __init__(self):
        self.engine_2d = PhysicsEngine2D()
        self.engine_3d = PhysicsEngine3D()
        self.mode_3d = False

    @property
    def active(self):
        return self.engine_2d.active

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

    def spawn_ball(self, u, v, state):
        self.mode_3d = getattr(state, "projection_method", "2D") == "3D"
        if self.mode_3d:
            # 🟢 MODO 3D: Delegar al motor tridimensional pasando la geometría
            self.engine_3d.spawn_ball(
                u=u,
                v=v,
                camera_side=state.camera_side,
                depth_z_cm=state.saved_plane_z,
                rvec=state.saved_rvec,
                tvec=state.saved_tvec,
                focal_px=state.focal_length_px,
                frame_size=state.last_frame_shape
            )
        else:
            self.engine_2d.spawn_ball(u, v, state=state)

    def update(self, dt, camera_side="FRONTAL", locked_target=None, frame_shape=(480, 640)):        
        if self.mode_3d:
            self.engine_3d.update(dt, camera_side=camera_side, locked_target=locked_target, frame_shape=frame_shape)
        else:
            self.engine_2d.update(dt, camera_side=camera_side, locked_target=locked_target, frame_shape=frame_shape)