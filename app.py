import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from src.state import state, ToolUpdate, ClickTarget
from src.stream import generate_frames, to_scalar
from src.geometry import MetricGeometry

app = FastAPI(title="SYS840 AR Simulator")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

class ConfigUpdateModel(BaseModel):
    focal: str
    size: str
    mode: str = "YOLO"

class ModeUpdate(BaseModel):
    mode: str

class ProjectionUpdate(BaseModel):
    projection_mode: str
    camera_side: str

class PhysicsConfigModel(BaseModel):
    gravity: float = 980.0
    restitution: float = 0.75

class BallDropModel(BaseModel):
    x_ratio: float
    y_ratio: float

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    try:
        return templates.TemplateResponse(request=request, name="index.html")
    except TypeError:
        return templates.TemplateResponse("index.html", {"request": request})

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/telemetry", response_class=JSONResponse)
async def get_telemetry():
    # 🟢 1. Validar que el ArUco esté VISIBLE en el cuadro actual
    if getattr(state, "aruco_detected", False) and state.last_rvec is not None and state.last_tvec is not None:
        state.telemetry["cam_pos_3d"] = MetricGeometry.compute_camera_pose_3d(state.last_rvec, state.last_tvec)
        state.telemetry["tilt_angle_deg"] = to_scalar(MetricGeometry.compute_tilt_angle(state.last_rvec))
        state.telemetry["camera_side_2d"] = MetricGeometry.detect_camera_side_auto(state.last_rvec)
    else:
        state.telemetry["cam_pos_3d"] = None
        state.telemetry["tilt_angle_deg"] = 0.0

    # 🟢 2. Construir la respuesta completa para el cliente JS
    response_payload = {
        **state.telemetry,
        "focal_length_px": getattr(state, "focal_length_px", 800.0),
        "marker_size_cm": getattr(state, "marker_size_cm", 12.0),
        "camera_side_2d": state.telemetry.get("camera_side_2d", "FRONTAL"),
        "aruco_detected": getattr(state, "aruco_detected", False)  # 🟢 Booleano real
    }
    return JSONResponse(content=response_payload)

@app.post("/api/tool")
async def update_tool(t: ToolUpdate):
    """Cambio entre Herramienta 1 (DETECT) y Herramienta 2 (PHYSICS)."""
    requested_tool = str(t.tool).strip().upper()
    if requested_tool == "PHYSICS":
        if state.locked_target is None:
            return {"status": "error", "message": "Debe bloquear un objeto antes de activar la simulación física.", "tool": "DETECT"}
        state.active_tool = "PHYSICS"
    else:
        state.active_tool = "DETECT"
        state.physics.reset()

    state.telemetry["tool"] = state.active_tool
    state.telemetry["physics_active"] = state.physics.active
    return {"status": "success", "tool": state.active_tool}

@app.post("/api/physics/config")
async def update_physics_config(cfg: PhysicsConfigModel):
    state.physics.gravity = float(cfg.gravity)
    state.physics.restitution = float(cfg.restitution)
    return {"status": "success", "gravity": state.physics.gravity, "restitution": state.physics.restitution}

@app.post("/api/physics/drop")
async def drop_ball(drop: BallDropModel):
    h_frame, w_frame = state.last_frame_shape
    if h_frame == 0 or w_frame == 0:
        h_frame, w_frame = 480, 640

    u = int(drop.x_ratio * w_frame)
    v = int(drop.y_ratio * h_frame)

    state.physics.spawn_ball(u, v)
    return {"status": "success", "spawn_u": u, "spawn_v": v}

@app.post("/api/projection")
async def update_projection(p: ProjectionUpdate):
    state.projection_method = p.projection_mode
    state.telemetry["projection_mode"] = p.projection_mode
    state.telemetry["camera_side_2d"] = p.camera_side
    return {"status": "success", "mode": p.projection_mode, "side": p.camera_side}

@app.post("/api/mode", response_class=JSONResponse)
async def update_mode(mode_data: ModeUpdate):
    new_mode = str(mode_data.mode).strip().upper()
    
    if new_mode in ["YOLO", "OTSU"]:
        # 🟢 SOLO cambia el modo de segmentación y resetea la selección/física
        state.detection_mode = new_mode
        state.locked_target = None
        state.active_tool = "DETECT"
        state.physics.reset()
        
        # Sincronizar telemetría sin tocar la calibración (focal / size)
        state.telemetry["locked"] = False
        state.telemetry["target"] = None
        state.telemetry["tool"] = "DETECT"
        state.telemetry["mode"] = state.detection_mode
        
        return JSONResponse(content={"status": "success", "mode": state.detection_mode})
    
    return JSONResponse(
        status_code=400, 
        content={"status": "error", "message": "Modo de segmentación no válido"}
    )

@app.post("/api/config")
async def update_config(config: ConfigUpdateModel):
    # 🟢 1. Convertir y guardar los valores de calibración en state y estimator
    try:
        focal_val = float(config.focal)
        size_val = float(config.size)
    except ValueError:
        focal_val = 800.0
        size_val = 12.0

    state.focal_length_px = focal_val
    state.marker_size_cm = size_val
    state.estimator.update_calibration(focal_val, size_val)

    # 🟢 2. Tu lógica existente para cambiar de modo y reiniciar selección / física
    new_mode = str(config.mode).strip().upper()
    if new_mode in ["YOLO", "OTSU"]:
        state.detection_mode = new_mode
        state.locked_target = None
        state.active_tool = "DETECT"
        state.physics.reset()
        state.telemetry["locked"] = False
        state.telemetry["target"] = None

    # 🟢 3. Sincronizar el diccionario interno de telemetría
    state.telemetry["mode"] = state.detection_mode
    state.telemetry["focal_length_px"] = focal_val
    state.telemetry["marker_size_cm"] = size_val

    return {"status": "success", "mode": state.detection_mode}

@app.post("/api/select")
async def handle_select(click: ClickTarget):
    h_frame, w_frame = state.last_frame_shape
    if h_frame == 0 or w_frame == 0:
        h_frame, w_frame = 480, 640

    u = int(click.x_ratio * w_frame)
    v = int(click.y_ratio * h_frame)

    found_obs = None
    min_dist = float("inf")

    if not state.current_obstacles:
        return {"status": "ok", "locked": False}

    for obs in state.current_obstacles:
        if not isinstance(obs, dict) or "contour" not in obs:
            continue

        cnt = np.ascontiguousarray(obs["contour"], dtype=np.int32)
        bbox = obs.get("bbox", (0, 0, 0, 0))
        if len(bbox) >= 4:
            bx, by, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        else:
            bx, by, bw, bh = 0, 0, 0, 0
        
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
        tilt_angle_deg = MetricGeometry.compute_tilt_angle(state.last_rvec)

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

        proj_mode = state.telemetry.get("projection_mode", "2D")
        cam_side = state.telemetry.get("camera_side_2d", "FRONTAL")

        if proj_mode == "2D":
            if cam_side in ["FRONTAL"]:
                comp_dims = {"ancho": f"{bw} px", "alto": f"{bh} px", "largo": "N/A (Vista Frontal)"}
            elif cam_side in ["TOP", "BOTTOM"]:
                comp_dims = {"ancho": f"{bw} px", "alto": "N/A (Vista Superior)", "largo": f"{bh} px"}
            else:
                comp_dims = {"ancho": "N/A (Vista Lateral)", "alto": f"{bh} px", "largo": f"{bw} px"}
        else:
            comp_dims = {
                "ancho": f"{w_val} cm",
                "alto": f"{h_val} cm",
                "largo": f"{z_plane_cm} cm (Plano Z)" if z_plane_cm else "-- cm"
            }

        state.locked_target = {
            "name": name,
            "bbox": (bx, by, bw, bh),
            "contour": found_obs["contour"],
            "centroid": (cx, cy),
            "w_cm": w_val,
            "h_cm": h_val,
            "unit": unit,
            "z_plane_cm": z_plane_cm,
            "tilt_angle_deg": tilt_angle_deg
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
                "z_plane_cm": z_plane_cm,
                "tilt_angle_deg": tilt_angle_deg
            },
            "comparison": comp_dims
        }
    else:
        state.locked_target = None
        state.telemetry["locked"] = False
        state.telemetry["target"] = None
        return {"status": "ok", "locked": False}

@app.post("/api/unlock")
async def unlock_target():
    state.locked_target = None
    state.active_tool = "DETECT"
    state.physics.reset()
    state.telemetry["locked"] = False
    state.telemetry["target"] = None
    state.telemetry["tool"] = "DETECT"
    return {"status": "unlocked"}