import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from src.state import state, ConfigUpdate, ToolUpdate, MethodUpdate, PhysicsParams, ClickTarget
from src.stream import generate_frames, to_scalar
from src.geometry import MetricGeometry

app = FastAPI(title="SYS840 AR Simulator - Paso 1")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

class ModeUpdate(BaseModel):
    mode: str

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    try:
        return templates.TemplateResponse(request=request, name="index.html")
    except TypeError:
        return templates.TemplateResponse("index.html", {"request": request})

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/telemetry")
async def get_telemetry():
    return JSONResponse(state.telemetry)

@app.post("/api/mode")
async def update_mode(m: ModeUpdate):
    """Cambio directo de algoritmo (YOLO vs OTSU) reseteando cualquier selección previa."""
    new_mode = m.mode.strip().upper()
    if new_mode in ["YOLO", "OTSU"]:
        state.detection_mode = new_mode
        state.locked_target = None
        state.telemetry["locked"] = False
        state.telemetry["target"] = None
        state.telemetry["mode"] = state.detection_mode
    return {"status": "success", "mode": state.detection_mode}

@app.post("/api/tool")
async def update_tool(t: ToolUpdate):
    state.active_tool = "DETECT"
    state.physics.reset()
    state.telemetry["tool"] = "DETECT"
    state.telemetry["physics_active"] = False
    return {"status": "success", "tool": "DETECT"}

@app.post("/api/config")
async def update_config(config: ConfigUpdate):
    state.estimator.update_calibration(config.focal, config.size)
    new_mode = str(config.mode).strip().upper()
    if new_mode in ["YOLO", "OTSU"]:
        state.detection_mode = new_mode
        state.locked_target = None
        state.telemetry["locked"] = False
        state.telemetry["target"] = None
    state.telemetry["mode"] = state.detection_mode
    return {"status": "success", "mode": state.detection_mode}

@app.post("/api/select")
async def handle_select(click: ClickTarget):
    """Calcula e inmoviliza los parámetros (Alto, Ancho, Z) del objeto seleccionado."""
    h_frame, w_frame = state.last_frame_shape
    if h_frame == 0 or w_frame == 0:
        h_frame, w_frame = 480, 640

    u = int(click.x_ratio * w_frame)
    v = int(click.y_ratio * h_frame)

    found_obs = None
    min_dist = float("inf")

    if not state.current_obstacles:
        return {"status": "ok", "locked": False, "message": "Buscando objetos..."}

    # Pasada 1: Inclusión en polígono o caja delimitadora con margen
    for obs in state.current_obstacles:
        if not isinstance(obs, dict) or "contour" not in obs:
            continue

        cnt = np.ascontiguousarray(obs["contour"], dtype=np.int32)
        bbox = obs.get("bbox", (0, 0, 0, 0))
        bx, by, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])

        dist_poly = cv2.pointPolygonTest(cnt, (float(u), float(v)), True)
        in_bbox = ((bx - 50) <= u <= (bx + bw + 50)) and ((by - 50) <= v <= (by + bh + 50))

        if dist_poly >= -35.0 or in_bbox:
            centroid = obs.get("centroid", (bx + bw // 2, by + bh // 2))
            cx = int(centroid[0]) if isinstance(centroid, (tuple, list, np.ndarray)) else bx
            cy = int(centroid[1]) if isinstance(centroid, (tuple, list, np.ndarray)) else by
            dist_sq = (cx - u)**2 + (cy - v)**2
            if dist_sq < min_dist:
                min_dist = dist_sq
                found_obs = obs

    # Pasada 2: Respaldo por centroide cercano
    if found_obs is None:
        for obs in state.current_obstacles:
            bbox = obs.get("bbox", (0, 0, 0, 0))
            bx, by, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            centroid = obs.get("centroid", (bx + bw // 2, by + bh // 2))
            cx = int(centroid[0]) if isinstance(centroid, (tuple, list, np.ndarray)) else bx
            cy = int(centroid[1]) if isinstance(centroid, (tuple, list, np.ndarray)) else by
            dist_sq = (cx - u)**2 + (cy - v)**2
            if dist_sq < (120 ** 2) and dist_sq < min_dist:
                min_dist = dist_sq
                found_obs = obs

    if found_obs is not None:
        bbox = found_obs.get("bbox", (0, 0, 0, 0))
        bx, by, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        centroid = found_obs.get("centroid", (bx + bw // 2, by + bh // 2))
        cx = int(centroid[0]) if isinstance(centroid, (tuple, list, np.ndarray)) else bx
        cy = int(centroid[1]) if isinstance(centroid, (tuple, list, np.ndarray)) else by
        
        raw_label = str(found_obs.get("label", "Obstacle"))
        label_parts = raw_label.split()
        name = label_parts[0] if len(label_parts) > 0 else "Object"

        w_val, h_val = 0.0, 0.0
        unit = "px"
        if state.last_rvec is not None and state.last_tvec is not None:
            w_cm, h_cm = MetricGeometry.measure_object_on_plane(
                found_obs["contour"], state.last_rvec, state.last_tvec, state.estimator.cam_matrix
            )
            w_val = to_scalar(w_cm)
            h_val = to_scalar(h_cm)
            unit = "cm"
        else:
            w_val = float(bw)
            h_val = float(bh)

        z_plane_cm = round(to_scalar(state.last_valid_depth_z) * 100.0, 1) if state.last_valid_depth_z else None

        state.locked_target = {
            "name": name,
            "bbox": (bx, by, bw, bh),
            "contour": found_obs["contour"],
            "centroid": (cx, cy),
            "w_cm": w_val,
            "h_cm": h_val,
            "unit": unit,
            "z_plane_cm": z_plane_cm
        }
        state.telemetry["locked"] = True
        state.telemetry["target"] = state.locked_target

        return {
            "status": "ok",
            "locked": True,
            "click_u": u,
            "click_v": v,
            "target": {
                "name": name,
                "w_cm": w_val,
                "h_cm": h_val,
                "unit": unit,
                "z_plane_cm": z_plane_cm
            }
        }
    else:
        state.locked_target = None
        state.telemetry["locked"] = False
        state.telemetry["target"] = None
        return {"status": "ok", "locked": False}

@app.post("/api/unlock")
async def unlock_target():
    state.locked_target = None
    state.telemetry["locked"] = False
    state.telemetry["target"] = None
    return {"status": "unlocked"}