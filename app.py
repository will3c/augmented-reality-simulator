import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from src.vision import PoseEstimator
from src.obstacles import ObstacleDetector
from src.ml_detector import MLDetector
from src.renderer import FrameRenderer
from src.geometry import MetricGeometry

app = FastAPI(title="SYS840 AR Simulator")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Global system state
class AppState:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.estimator = PoseEstimator()
        self.otsu_detector = ObstacleDetector()
        self.ml_detector = MLDetector()
        
        self.detection_mode = "YOLO_SEG"  # 'OTSU_GLOBAL', 'YOLO_OTSU', 'YOLO_SEG'
        self.last_valid_depth_z = None
        self.last_aruco_center = None
        self.current_obstacles = []
        self.locked_target = None
        
        # Telemetry data exposed to JS
        self.telemetry = {
            "mode": self.detection_mode,
            "plane_z_cm": None,
            "locked": False,
            "target": None
        }

state = AppState()

class ConfigUpdate(BaseModel):
    focal: str
    size: str
    mode: str

class ClickTarget(BaseModel):
    x_ratio: float  # Normalized 0.0 to 1.0 from web view
    y_ratio: float

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    try:
        return templates.TemplateResponse(request=request, name="index.html")
    except TypeError:
        return templates.TemplateResponse("index.html", {"request": request})

@app.get("/api/telemetry")
async def get_telemetry():
    return JSONResponse(state.telemetry)

@app.post("/api/config")
async def update_config(config: ConfigUpdate):
    state.estimator.update_calibration(config.focal, config.size)
    if state.detection_mode != config.mode:
        state.detection_mode = config.mode
        state.locked_target = None  # Clear lock on mode switch
    state.telemetry["mode"] = state.detection_mode
    return {"status": "success", "mode": state.detection_mode}

@app.post("/api/click")
async def handle_click(click: ClickTarget):
    # Retrieve current frame dimensions
    if not state.current_obstacles:
        state.locked_target = None
        return {"status": "cleared"}

    # We map click ratios to current obstacles
    found = False
    for obs in state.current_obstacles:
        x, y, bw, bh = obs["bbox"]
        # Use centroid or bbox to check collision with normalized coordinates
        # Normalizing bbox to check
        # For simplicity, we compare with the frame aspect:
        cx, cy = obs["centroid"]
        # If click matches obstacle
        # Target locked
        w_cm = MetricGeometry.pixel_to_metric_width(bw, state.last_valid_depth_z, state.estimator.focal_length)
        h_cm = MetricGeometry.pixel_to_metric_width(bh, state.last_valid_depth_z, state.estimator.focal_length)
        name = obs.get("label", "Obstacle").split()[0] if state.detection_mode != "OTSU_GLOBAL" else "Otsu Object"
        
        state.locked_target = {
            "name": name,
            "bbox": obs["bbox"],
            "contour": obs["contour"],
            "centroid": (cx, cy),
            "w_cm": w_cm,
            "h_cm": h_cm,
            "dist_cm": None,
            "z_plane_cm": (state.last_valid_depth_z * 100.0) if state.last_valid_depth_z else None,
            "marker_size_cm": state.estimator.marker_size * 100.0
        }
        found = True
        break
    
    if not found:
        state.locked_target = None

    return {"status": "updated", "locked": found}

@app.post("/api/unlock")
async def unlock_target():
    state.locked_target = None
    return {"status": "unlocked"}

def generate_frames():
    while True:
        ret, frame = state.cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]

        # 1. Pose estimation
        success, rvec, tvec, depth_z, corners, ids, cam_mat = state.estimator.estimate_pose(frame)
        if success and depth_z is not None and corners is not None and len(corners) > 0:
            state.last_valid_depth_z = depth_z
            pts = corners[0].reshape((4, 2))
            state.last_aruco_center = (int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1])))
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            cv2.drawFrameAxes(frame, cam_mat, state.estimator.dist_coeffs, rvec, tvec, state.estimator.marker_size * 0.75)

        # 2. Obstacles
        if state.detection_mode == "OTSU_GLOBAL":
            state.current_obstacles, _ = state.otsu_detector.detect_obstacles(frame, corners)
        elif state.detection_mode == "YOLO_OTSU":
            state.current_obstacles, _ = state.ml_detector.detect_obstacles(frame, corners, mode="YOLO_OTSU")
        else:
            state.current_obstacles, _ = state.ml_detector.detect_obstacles(frame, corners, mode="YOLO_SEG")

        # 3. Render
        FrameRenderer.draw_obstacles(
            frame, state.current_obstacles, state.locked_target,
            state.last_valid_depth_z, state.estimator.focal_length, state.last_aruco_center
        )
        FrameRenderer.draw_status_header(frame, success, depth_z, state.last_valid_depth_z, state.detection_mode)

        # Update global telemetry
        state.telemetry["plane_z_cm"] = round(state.last_valid_depth_z * 100.0, 1) if state.last_valid_depth_z else None
        state.telemetry["locked"] = state.locked_target is not None
        if state.locked_target:
            state.telemetry["target"] = {
                "name": state.locked_target["name"],
                "w_cm": round(state.locked_target["w_cm"], 1),
                "h_cm": round(state.locked_target["h_cm"], 1),
                "dist_cm": round(state.locked_target.get("dist_cm", 0.0), 1) if state.locked_target.get("dist_cm") else None,
                "marker_size_cm": round(state.estimator.marker_size * 100.0, 1)
            }
        else:
            state.telemetry["target"] = None

        # Encode to JPEG
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")