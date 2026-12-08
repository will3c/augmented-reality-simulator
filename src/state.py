import threading
import time
import cv2
import numpy as np
from pydantic import BaseModel
from src.vision import PoseEstimator
from src.obstacles import ObstacleDetector
from src.ml_detector import MLDetector
from src.physics import PhysicsEngine

# --- Pydantic models ---
class ConfigUpdate(BaseModel):
    focal: str
    size: str
    mode: str

class ToolUpdate(BaseModel):
    tool: str

class MethodUpdate(BaseModel):
    method: str  # "3D" o "2D"

class PhysicsParams(BaseModel):
    gravity: float
    restitution: float

class ClickTarget(BaseModel):
    x_ratio: float
    y_ratio: float


# --- Global application state ---
class AppState:
    def __init__(self):
        # =====================================================================
        # 1. CAMERA AND PNP POSE STRUCTURE.
        # =====================================================================
        self.camera = {
            "status": "SEARCHING",          # PnP state: "SEARCHING", "ACTIVE", or "LOST".
            "valid": False,                 # Extrinsic pose validity.
            "fx": 800.0,                    # Focal length in pixels (X axis).
            "fy": 800.0,                    # Focal length in pixels (Y axis).
            "cx": 320.0,                    # Optical center u0 (pixels).
            "cy": 240.0,                    # Optical center v0 (pixels).
            "marker_size": 5.0,             # ArUco marker size (cm).
            "focal_length_px": 800.0,
            "marker_size_cm": 12.0,
            "is_calibrated": False,
            "calibration_running": False,
            "aruco_detected": False,
            "tilt_angle_deg": 0.0,
            "camera_side": "FRONTAL",
            "plane_z_cm": None,
            "cam_pos_3d": None,
            "z_depth": 45.20,               # Reference metric depth Tz (cm).
            "tvec": [1.2, 3.4, 45.2],       # Translation vector T = [Tx, Ty, Tz].
            "rvec": [0.02, -0.15, 0.01],    # Rodrigues rotation vector.
            "R_matrix": np.eye(3).tolist()  # 3 × 3 rotation matrix.
        }

        # =====================================================================
        # 2. OBSTACLE AND BINARIZATION STRUCTURE.
        # =====================================================================
        self.obstacle = {
            "detection_mode": "OTSU",       # Mode: "OTSU" (statistical) or "YOLO_SEG".
            "selected_id": 1,               # Unique ID of the selected contour.
            "center_uv": [320, 240],        # 2D centroid (pixels).
            "area_px": 1450.0,              # Contour area in pixels².
            "normal_vec": [-0.707, 0.707]   # Unit surface normal vector n.
        }

        # =====================================================================
        # 3. RIGID-BODY SIMULATION STRUCTURE.
        # =====================================================================
        self.ball = {
            "is_moving": False,             # Ball motion indicator.
            "pos_3d": [0.0, -12.5, 42.1],   # 3D coordinates P(x, y, z) in cm.
            "vel_3d": [12.4, -45.0, 3.2],   # Velocity vector v(vx, vy, vz) in cm/s.
            "material": "Balle en caoutchouc",
            "material_id": "rubber",
            "roughness": 0.62,
            "e_restitution": 0.88,         # Coefficient of restitution e.
            "mu_friction": 0.10,           # Tangential friction coefficient μ.
            "gravity_y": 981.0              # Gravitational acceleration g (cm/s²).
        }

        # ==========================================
        # 1. CLIENT VIDEO FRAME BUFFER.
        # ==========================================
        self.client_frame_condition = threading.Condition()
        self.latest_client_frame = None
        self.client_frame_id = 0
        self.client_camera_active = False
        self.last_frame_shape = (480, 640)
        self.last_time = time.time()

        # ==========================================
        # 2. ENGINES AND DETECTORS (instances).
        # ==========================================
        self.estimator = PoseEstimator()
        self.otsu_detector = ObstacleDetector()
        self.ml_detector = MLDetector()
        self.physics = PhysicsEngine()
        self.vtk_renderer = None
        self.vtk_renderer_lock = threading.Lock()

        # ==========================================
        # 3. PERSISTENT CONFIGURATION AND CALIBRATION (fixed values).
        # ==========================================
        self.focal_length_px: float = 800.0
        self.marker_size_cm: float = 12.0
        self.is_calibrated: bool = False
        self.calibration_running: bool = False
        
        # Vectors and plane saved during the last successful calibration.
        self.saved_rvec = None
        self.saved_tvec = None
        self.saved_camera_matrix = None
        self.saved_dist_coeffs = None
        self.saved_marker_size: float = None
        self.saved_plane_z: float = None
        self.saved_tilt: float = 0.0
        self.saved_camera_side: str = "FRONTAL"

        # ==========================================
        # 4. REAL-TIME ARUCO STATE (updated per frame).
        # ==========================================
        self.aruco_detected: bool = False
        self.last_rvec = None
        self.last_tvec = None
        self.last_valid_depth_z: float = None
        self.last_aruco_center = None

        # Metrics derived from the current live pose.
        self.tilt_angle_deg: float = 0.0
        self.camera_side: str = "FRONTAL"

        # ==========================================
        # 5. MODE AND USER INTERFACE CONTROL.
        # ==========================================
        self.detection_mode: str = "YOLO"       # "YOLO" | "OTSU".
        self.active_tool: str = "DETECT"         # "DETECT" | "SPAWN" | etc.
        self.projection_method: str = "2D"       # "3D" (table / Rodrigues) | "2D" (side view).

        # ==========================================
        # 6. SEGMENTATION AND LOCKED TARGETS.
        # ==========================================
        self.latest_otsu_frame = None
        self.current_obstacles: list = []
        self.locked_target: dict = None
        self.saved_spawn_point = None
        self.last_spawn_coords = None
        self.show_selected_object_overlay: bool = True
        self.show_aruco_axes: bool = True

        # ==========================================
        # 7. TELEMETRY DICTIONARY (for the API and JavaScript).
        # ==========================================
        self.telemetry: dict = {
            "mode": self.detection_mode,
            "tool": self.active_tool,
            "method": self.projection_method,
            "plane_z_cm": None,
            "locked": False,
            "target": None,
            "physics_active": False,
            "ball_height_cm": 0.0,
            "spawn_coords": None
        }

        # ==========================================
        # 8. PHYSICS SIMULATION COMPONENTS.
        # ==========================================
        self.physics_engine = PhysicsEngine()

    def submit_client_frame(self, frame):
        with self.client_frame_condition:
            self.latest_client_frame = frame.copy()
            self.client_frame_id += 1
            self.client_camera_active = True
            self.client_frame_condition.notify_all()

    def wait_for_client_frame(self, last_frame_id, timeout=1.0):
        with self.client_frame_condition:
            self.client_frame_condition.wait_for(
                lambda: (
                    self.client_camera_active
                    and self.client_frame_id > last_frame_id
                ),
                timeout=timeout,
            )
            if (
                not self.client_camera_active
                or self.client_frame_id <= last_frame_id
                or self.latest_client_frame is None
            ):
                return last_frame_id, None
            return self.client_frame_id, self.latest_client_frame.copy()

    def stop_client_camera(self):
        with self.client_frame_condition:
            self.client_camera_active = False
            self.latest_client_frame = None
            self.client_frame_condition.notify_all()

    def sync_camera_state(self):
        raw_depth = self.saved_plane_z if self.is_calibrated else self.last_valid_depth_z
        plane_z_cm = None
        if raw_depth is not None:
            raw_depth = float(raw_depth)
            plane_z_cm = raw_depth * 100.0 if raw_depth < 10.0 else raw_depth

        camera_matrix = (
            self.saved_camera_matrix
            if self.is_calibrated and self.saved_camera_matrix is not None
            else self.estimator.cam_matrix
        )
        marker_size_cm = (
            self.saved_marker_size * 100.0
            if self.is_calibrated and self.saved_marker_size is not None
            else self.marker_size_cm
        )
        self.camera.update({
            "focal_length_px": float(camera_matrix[0, 0]),
            "marker_size_cm": float(marker_size_cm),
            "fx": float(camera_matrix[0, 0]),
            "fy": float(camera_matrix[1, 1]),
            "cx": float(camera_matrix[0, 2]),
            "cy": float(camera_matrix[1, 2]),
            "marker_size": float(marker_size_cm),
            "is_calibrated": bool(self.is_calibrated),
            "calibration_running": bool(self.calibration_running),
            "aruco_detected": bool(self.aruco_detected),
            "tilt_angle_deg": float(self.saved_tilt if self.is_calibrated else self.tilt_angle_deg),
            "camera_side": self.saved_camera_side if self.is_calibrated else self.camera_side,
            "plane_z_cm": plane_z_cm
        })

        if self.is_calibrated:
            return

        pose_rvec = self.saved_rvec if self.is_calibrated and self.saved_rvec is not None else self.last_rvec
        pose_tvec = self.saved_tvec if self.is_calibrated and self.saved_tvec is not None else self.last_tvec

        self.camera.update({
            "status": (
                "ACTIVE" if self.aruco_detected
                else "LOST" if self.is_calibrated or self.last_rvec is not None
                else "SEARCHING"
            ),
            "valid": bool(self.aruco_detected or self.is_calibrated),
            "fx": float(camera_matrix[0, 0]),
            "fy": float(camera_matrix[1, 1]),
            "cx": float(camera_matrix[0, 2]),
            "cy": float(camera_matrix[1, 2]),
            "marker_size": float(self.marker_size_cm)
        })

        if pose_rvec is None or pose_tvec is None:
            self.camera.update({
                "z_depth": 0.0,
                "tvec": [0.0, 0.0, 0.0],
                "rvec": [0.0, 0.0, 0.0],
                "R_matrix": np.eye(3).tolist()
            })
            return

        rvec = np.asarray(pose_rvec, dtype=np.float64).reshape(3)
        tvec = np.asarray(pose_tvec, dtype=np.float64).reshape(3)
        raw_depth = self.saved_plane_z if self.is_calibrated else self.last_valid_depth_z
        if raw_depth is None:
            raw_depth = tvec[2]
        depth = float(raw_depth)

        rotation_matrix, _ = cv2.Rodrigues(rvec.reshape(3, 1))
        self.camera.update({
            "z_depth": depth * 100.0 if depth < 10.0 else depth,
            "tvec": (tvec * 100.0).tolist(),
            "rvec": rvec.tolist(),
            "R_matrix": rotation_matrix.tolist()
        })

    @property
    def camera_matrix(self) -> np.ndarray:
        """Rebuild the intrinsic 3 × 3 matrix K from the camera vector."""
        return np.array([
            [self.camera["fx"],                 0.0, self.camera["cx"]],
            [              0.0, self.camera["fy"], self.camera["cy"]],
            [              0.0,               0.0,                1.0]
        ], dtype=np.float64)

state = AppState()