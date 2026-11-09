import cv2
import numpy as np
import time
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse, Response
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
        self.current_pose_tvec = None
        self.current_obstacles = []
        self.current_frame_size = None
        self.current_frame = None
        self.locked_target = None
        preview_ok, preview_buffer = cv2.imencode(".jpg", np.zeros((240, 320), dtype=np.uint8))
        self.processing_preview_jpeg = preview_buffer.tobytes() if preview_ok else None
        self.preview_updated_at = 0.0
        
        # Telemetry data exposed to JS
        self.telemetry = {
            "mode": self.detection_mode,
            "plane_z_cm": None,
            "locked": False,
            "target": None
        }

state = AppState()

def refresh_target_telemetry():
    target = state.locked_target
    state.telemetry["locked"] = target is not None
    state.telemetry["plane_z_cm"] = (
        round(target["z_cm"], 1) if target and target["z_cm"] is not None else None
    )
    if target is None:
        state.telemetry["target"] = None
        return

    state.telemetry["target"] = {
        "name": target["name"],
        "w_cm": round(target["w_cm"], 1) if target["w_cm"] is not None else None,
        "h_cm": round(target["h_cm"], 1) if target["h_cm"] is not None else None,
        "z_cm": round(target["z_cm"], 1) if target["z_cm"] is not None else None,
        "dist_cm": round(target["dist_cm"], 1) if target.get("dist_cm") else None,
        "marker_size_cm": round(state.estimator.marker_size * 100.0, 1)
    }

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

@app.get("/api/processing-preview")
async def get_processing_preview():
    return Response(
        content=state.processing_preview_jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"}
    )

@app.post("/api/config")
async def update_config(config: ConfigUpdate):
    previous_calibration = (state.estimator.focal_length, state.estimator.marker_size)
    state.estimator.update_calibration(config.focal, config.size)
    current_calibration = (state.estimator.focal_length, state.estimator.marker_size)
    if previous_calibration != current_calibration:
        state.locked_target = None
        state.last_valid_depth_z = None
        state.current_pose_tvec = None
        state.telemetry["locked"] = False
        state.telemetry["target"] = None
    if state.detection_mode != config.mode:
        state.locked_target = None
        state.last_valid_depth_z = None
        state.telemetry["locked"] = False
        state.telemetry["target"] = None
    state.detection_mode = config.mode
    state.telemetry["mode"] = state.detection_mode
    refresh_target_telemetry()
    return {"status": "success", "mode": state.detection_mode}

@app.post("/api/click")
async def handle_click(click: ClickTarget):
    if (
        not state.current_obstacles
        or state.current_frame_size is None
        or state.current_frame is None
        or not 0.0 <= click.x_ratio <= 1.0
        or not 0.0 <= click.y_ratio <= 1.0
    ):
        state.locked_target = None
        state.last_valid_depth_z = None
        refresh_target_telemetry()
        return {"status": "cleared"}

    frame_width, frame_height = state.current_frame_size
    click_x = min(int(click.x_ratio * frame_width), frame_width - 1)
    click_y = min(int(click.y_ratio * frame_height), frame_height - 1)
    matches = [
        obs for obs in state.current_obstacles
        if obs["bbox"][0] <= click_x < obs["bbox"][0] + obs["bbox"][2]
        and obs["bbox"][1] <= click_y < obs["bbox"][1] + obs["bbox"][3]
    ]

    if not matches:
        state.locked_target = None
        state.last_valid_depth_z = None
        refresh_target_telemetry()
        return {"status": "updated", "locked": False}

    obs = min(matches, key=lambda item: item["bbox"][2] * item["bbox"][3])
    _, _, bw, bh = obs["bbox"]
    cx, cy = obs["centroid"]
    pose_tvec = state.current_pose_tvec
    depth_z = float(abs(pose_tvec[2, 0])) if pose_tvec is not None else None
    state.last_valid_depth_z = depth_z
    w_cm = MetricGeometry.pixel_to_metric_width(bw, depth_z, state.estimator.focal_length) if depth_z is not None else None
    h_cm = MetricGeometry.pixel_to_metric_width(bh, depth_z, state.estimator.focal_length) if depth_z is not None else None
    name = obs.get("label", "Obstacle").split()[0] if state.detection_mode != "OTSU_GLOBAL" else "Otsu Object"
    state.locked_target = {
        "name": name,
        "bbox": obs["bbox"],
        "contour": obs["contour"],
        "centroid": (cx, cy),
        "w_cm": w_cm,
        "h_cm": h_cm,
        "dist_cm": None,
        "z_cm": depth_z * 100.0 if depth_z is not None else None,
        "marker_size_cm": state.estimator.marker_size * 100.0
    }
    refresh_target_telemetry()

    return {"status": "updated", "locked": True}

@app.post("/api/unlock")
async def unlock_target():
    state.locked_target = None
    state.last_valid_depth_z = None
    refresh_target_telemetry()
    return {"status": "unlocked"}

def generate_frames():
    while True:
        ret, frame = state.cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        state.current_frame_size = (w, h)
        state.current_frame = frame.copy()

        # 1. Pose estimation
        success, rvec, tvec, _, corners, ids, cam_mat = state.estimator.estimate_pose(
            frame, calculate_depth=False
        )
        pose_detected = success and corners is not None and len(corners) > 0
        if pose_detected:
            state.current_pose_tvec = tvec.copy()
            pts = corners[0].reshape((4, 2))
            state.last_aruco_center = (int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1])))

        # 2. Obstacles
        if state.detection_mode == "OTSU_GLOBAL":
            state.current_obstacles, processing_mask = state.otsu_detector.detect_obstacles(frame, corners)
        elif state.detection_mode == "YOLO_OTSU":
            state.current_obstacles, processing_mask = state.ml_detector.detect_obstacles(frame, corners, mode="YOLO_OTSU")
        else:
            state.current_obstacles, processing_mask = state.ml_detector.detect_obstacles(frame, corners, mode="YOLO_SEG")

        if processing_mask is not None and time.monotonic() - state.preview_updated_at >= 0.5:
            preview_ok, preview_buffer = cv2.imencode(".jpg", processing_mask)
            if preview_ok:
                state.processing_preview_jpeg = preview_buffer.tobytes()
                state.preview_updated_at = time.monotonic()

        if pose_detected:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            axes_length = state.estimator.marker_size * 0.75
            axis_points = np.float32([
                [0.0, 0.0, 0.0],
                [axes_length, 0.0, 0.0],
                [0.0, axes_length, 0.0],
                [0.0, 0.0, axes_length]
            ]).reshape(-1, 1, 3)
            projected_axes, _ = cv2.projectPoints(
                axis_points, rvec, tvec, cam_mat, state.estimator.dist_coeffs
            )
            endpoints = projected_axes.reshape(-1, 2)[1:]
            in_frame = np.isfinite(endpoints).all() and np.all(
                (endpoints[:, 0] >= 0)
                & (endpoints[:, 0] < w)
                & (endpoints[:, 1] >= 0)
                & (endpoints[:, 1] < h)
            )
            if in_frame:
                cv2.drawFrameAxes(
                    frame, cam_mat, state.estimator.dist_coeffs, rvec, tvec, axes_length
                )
            FrameRenderer.draw_virtual_sphere(
                frame,
                rvec,
                tvec,
                cam_mat,
                state.estimator.dist_coeffs,
                radius=0.08,
                center=(0.0, 0.0, 0.18),
            )

        # 3. Render
        FrameRenderer.draw_obstacles(
            frame, state.current_obstacles, state.locked_target,
            state.last_valid_depth_z, state.estimator.focal_length, state.last_aruco_center
        )
        FrameRenderer.draw_status_header(
            frame, success, state.last_valid_depth_z, state.last_valid_depth_z, state.detection_mode
        )

        refresh_target_telemetry()

        # Encode to JPEG
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")