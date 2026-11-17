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
        # ==========================================
        # 1. DISPOSITIVO Y CAPTURA DE VIDEO
        # ==========================================
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)
            
        self.last_frame_shape = (480, 640)
        self.last_time = time.time()

        # ==========================================
        # 2. MOTORES Y DETECTORES (Instancias)
        # ==========================================
        self.estimator = PoseEstimator()
        self.otsu_detector = ObstacleDetector()
        self.ml_detector = MLDetector()
        self.physics = PhysicsEngine()

        # ==========================================
        # 3. CONFIGURACIÓN Y CALIBRACIÓN PERSISTENTE (Fijos)
        # ==========================================
        self.focal_length_px: float = 800.0
        self.marker_size_cm: float = 12.0
        self.is_calibrated: bool = False
        
        # Vectores y plano congelados en la última calibración exitosa
        self.saved_rvec = None
        self.saved_tvec = None
        self.saved_plane_z: float = None

        # ==========================================
        # 4. ESTADO ARUCO EN TIEMPO REAL (Dinámicos por frame)
        # ==========================================
        self.aruco_detected: bool = False
        self.last_rvec = None
        self.last_tvec = None
        self.last_valid_depth_z: float = None
        self.last_aruco_center = None

        # Métricas derivadas de la pose actual en vivo
        self.tilt_angle_deg: float = 0.0
        self.camera_side: str = "FRONTAL"
        self.cam_pos_3d: dict = {"x_cm": 0.0, "y_cm": 0.0, "z_cm": 0.0}

        # ==========================================
        # 5. CONTROL DE MODOS E INTERFAZ (UI)
        # ==========================================
        self.detection_mode: str = "YOLO"       # "YOLO" | "OTSU"
        self.active_tool: str = "DETECT"         # "DETECT" | "SPAWN" | etc.
        self.projection_method: str = "2D"       # "3D" (Mesa / Rodrigues) | "2D" (Lateral)

        # ==========================================
        # 6. SEGMENTACIÓN Y OBJETIVOS BLOQUEADOS
        # ==========================================
        self.current_obstacles: list = []
        self.locked_target: dict = None
        self.saved_spawn_point = None
        self.last_spawn_coords = None

        # ==========================================
        # 7. DICCIONARIO DE TELEMETRÍA (Para la API / JS)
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
        # 8. ELEMENTOS FISICOS PARA LA SIMULACION (Motor de física)
        # ==========================================
        self.physics_engine = PhysicsEngine()

state = AppState()