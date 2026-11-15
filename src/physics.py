from src.physics_2D import PhysicsEngine2D
# Cuando implementemos 3D: from src.physics_3d import PhysicsEngine3D

class PhysicsEngine:
    def __init__(self):
        self.engine_2d = PhysicsEngine2D()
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

    def spawn_ball(self, u, v, camera_side="FRONTAL"):
        if self.mode_3d:
            pass
        else:
            self.engine_2d.spawn_ball(u, v, camera_side=camera_side)

    def update(self, dt, camera_side="FRONTAL", locked_target=None, frame_shape=(480, 640)):
        if self.mode_3d:
            pass
        else:
            self.engine_2d.update(dt, camera_side=camera_side, locked_target=locked_target, frame_shape=frame_shape)