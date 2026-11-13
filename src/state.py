import time
import cv2
from pydantic import BaseModel
from src.vision import PoseEstimator
from src.obstacles import ObstacleDetector
from src.ml_detector import MLDetector
from src.physics import PhysicsEngine

# --- Modelos Pydantic ---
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


# --- Estado Global de la Aplicación ---
class AppState:
    def __init__(self):
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)

        self.estimator = PoseEstimator()
        self.otsu_detector = ObstacleDetector()
        self.ml_detector = MLDetector()
        self.physics = PhysicsEngine()
        
        self.detection_mode = "YOLO"
        self.active_tool = "DETECT"
        self.projection_method = "3D"  # "3D" (Mesa / Rodrigues) o "2D" (Lateral / Pantalla)

        self.last_valid_depth_z = None
        self.last_aruco_center = None
        self.last_rvec = None
        self.last_tvec = None
        self.last_frame_shape = (480, 640)
        self.last_time = time.time()

        self.current_obstacles = []
        self.locked_target = None
        
        self.saved_spawn_point = None
        self.last_spawn_coords = None
        
        self.telemetry = {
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

state = AppState()