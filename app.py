from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.state import state, ToolUpdate, ClickTarget
from src.stream import generate_frames, generate_otsu_frames
from src.geometry import MetricGeometry
from src.helpers import to_scalar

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
    height_cm: Optional[float] = Field(default=None, ge=0.0, le=500.0)

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    try:
        return templates.TemplateResponse(request=request, name="index.html")
    except TypeError:
        return templates.TemplateResponse("index.html", {"request": request})

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/otsu_feed")
def otsu_feed():
    return StreamingResponse(generate_otsu_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/api/calibrate", response_class=JSONResponse)
async def calibrate_camera():
    try:
        if not state.calibration_running:
            state.is_calibrated = False
            state.calibration_running = True
            state.saved_rvec = None
            state.saved_tvec = None
            state.saved_camera_matrix = None
            state.saved_dist_coeffs = None
            state.saved_marker_size = None
            state.saved_plane_z = None
            state.saved_tilt = 0.0
            state.saved_camera_side = "FRONTAL"
            state.aruco_detected = False
            state.last_rvec = None
            state.last_tvec = None
            state.last_valid_depth_z = None
            state.tilt_angle_deg = 0.0
            state.camera_side = "FRONTAL"
            state.telemetry["camera_side"] = "FRONTAL"
            state.sync_camera_state()
            return JSONResponse(content={
                "status": "tracking",
                "calibration_running": True,
                "is_calibrated": False
            })

        if state.last_rvec is None or state.last_tvec is None:
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "calibration_running": True,
                    "message": "Aucun marqueur ArUco n’a été détecté pendant la calibration."
                }
            )

        state.saved_rvec = state.last_rvec.copy()
        state.saved_tvec = state.last_tvec.copy()
        state.saved_camera_matrix = state.estimator.cam_matrix.copy()
        state.saved_dist_coeffs = state.estimator.dist_coeffs.copy()
        state.saved_marker_size = float(state.estimator.marker_size)
        raw_z = state.last_valid_depth_z
        if raw_z is None:
            raw_z = float(state.saved_tvec.reshape(-1)[2])
        raw_z = float(raw_z)
        state.saved_plane_z = raw_z * 100.0 if raw_z < 10.0 else raw_z
        state.saved_camera_side = MetricGeometry.detect_camera_side_auto(state.saved_rvec)
        state.saved_tilt = float(
            MetricGeometry.compute_camera_tilt_from_table(
                state.saved_rvec,
                state.saved_camera_side,
            )
        )
        state.camera_side = state.saved_camera_side
        state.sync_camera_state()
        state.is_calibrated = True
        state.calibration_running = False
        state.camera["status"] = "ACTIVE"
        state.camera["valid"] = True

        return JSONResponse(content={
            "status": "success",
            "calibration_running": False,
            "is_calibrated": True,
            "plane_z_cm": round(state.saved_plane_z, 2),
            "tilt_deg": round(state.saved_tilt, 1)
        })

    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})
    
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

@app.get("/api/camera/state")
async def get_state():
    state.sync_camera_state()
    pose_rvec = state.saved_rvec if state.is_calibrated else state.last_rvec
    pose_tvec = state.saved_tvec if state.is_calibrated else state.last_tvec
    state.camera["cam_pos_3d"] = (
        MetricGeometry.compute_camera_pose_3d(pose_rvec, pose_tvec)
        if pose_rvec is not None and pose_tvec is not None
        else None
    )
    cam_data = state.camera.copy()
    
    if hasattr(cam_data["tvec"], "tolist"):
        cam_data["tvec"] = cam_data["tvec"].tolist()
    if hasattr(cam_data["rvec"], "tolist"):
        cam_data["rvec"] = cam_data["rvec"].tolist()
    if hasattr(cam_data["R_matrix"], "tolist"):
        cam_data["R_matrix"] = cam_data["R_matrix"].tolist()

    return {
        "camera": cam_data,
        "obstacle": state.obstacle,
        "ball": state.ball
    }

@app.post("/api/physics/drop", response_class=JSONResponse)
async def handle_physics_drop(click: BallDropModel):
    try:
        h_frame, w_frame = state.last_frame_shape
        if h_frame == 0 or w_frame == 0:
            h_frame, w_frame = 480, 640

        u = float(click.x_ratio * w_frame)
        v = float(click.y_ratio * h_frame)

        if state.active_tool == "PHYSICS" and state.projection_method == "2D":
            state.physics.spawn_ball(u, v, state)
            return {"status": "success", "spawn_u": u, "spawn_v": v, "camera_side": state.camera_side, "projection_method": state.projection_method}
        elif state.active_tool == "PHYSICS" and state.projection_method == "3D":
            state.physics.spawn_ball(
                u,
                v,
                state,
                ball_height_cm=click.height_cm,
            )
            return {"status": "success", "spawn_u": u, "spawn_v": v, "camera_side": state.camera_side, "projection_method": state.projection_method}
        else:
            return {"status": "error", "message": "La herramienta activa no es PHYSICS o el método de proyección no es válido."}        
    except Exception as e:
        print(f"[Physics Drop Error] {e}")
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})
    
@app.post("/api/projection")
async def update_projection(p: ProjectionUpdate):
    state.projection_method = p.projection_mode
    state.telemetry["projection_mode"] = p.projection_mode
    state.telemetry["camera_side"] = p.camera_side
    return {"status": "success", "mode": p.projection_mode, "side": p.camera_side}

@app.post("/api/mode", response_class=JSONResponse)
async def update_detection_mode(mode_data: ModeUpdate):
    new_mode = str(mode_data.mode).strip().upper()
    
    if new_mode in ["YOLO", "OTSU"]:
        # 🟢 SOLO cambia el modo de segmentación y resetea la selección/física
        state.detection_mode = new_mode
        state.latest_otsu_frame = None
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
        state.latest_otsu_frame = None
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

        reference_rvec = state.saved_rvec if state.is_calibrated else state.last_rvec
        reference_tvec = state.saved_tvec if state.is_calibrated else state.last_tvec
        camera_side = (
            state.saved_camera_side
            if state.is_calibrated
            else MetricGeometry.detect_camera_side_auto(reference_rvec)
        )
        reference_camera_matrix = (
            state.saved_camera_matrix
            if state.is_calibrated and state.saved_camera_matrix is not None
            else state.estimator.cam_matrix
        )
        tilt_angle_deg = (
            state.saved_tilt
            if state.is_calibrated
            else MetricGeometry.compute_camera_tilt_from_table(reference_rvec, camera_side)
        )
        plane_contour_cm = None
        center_plane_cm = None
        center_camera_cm = None
        object_depth_cm = None
        object_distance_cm = None
        w_val, h_val = 0.0, 0.0
        unit = "px"

        if reference_rvec is not None and reference_tvec is not None:
            w_cm, h_cm = MetricGeometry.measure_object_on_plane(
                found_obs["contour"],
                reference_rvec,
                reference_tvec,
                reference_camera_matrix,
            )
            w_val = to_scalar(w_cm)
            h_val = to_scalar(h_cm)
            unit = "cm"
            plane_contour = MetricGeometry.project_pixels_to_plane_cm(
                found_obs["contour"],
                reference_rvec,
                reference_tvec,
                reference_camera_matrix,
            )
            center_plane = MetricGeometry.project_pixels_to_plane_cm(
                [[cx, cy]],
                reference_rvec,
                reference_tvec,
                reference_camera_matrix,
            )
            if plane_contour is not None:
                plane_contour_cm = plane_contour.tolist()
            if center_plane is not None:
                center_camera = MetricGeometry.plane_points_to_camera_cm(
                    center_plane,
                    reference_rvec,
                    reference_tvec,
                )
                if center_camera is not None:
                    center_plane_cm = center_plane[0].tolist()
                    center_camera_cm = center_camera[0].tolist()
                    object_depth_cm = float(center_camera[0][2])
                    object_distance_cm = float(np.linalg.norm(center_camera[0]))
        else:
            w_val = float(bw)
            h_val = float(bh)

        if state.is_calibrated:
            z_plane_cm = state.saved_plane_z
        else:
            raw_depth = state.last_valid_depth_z
            z_plane_cm = (
                round(to_scalar(raw_depth) * 100.0, 1)
                if raw_depth is not None and to_scalar(raw_depth) < 10.0
                else to_scalar(raw_depth)
            )

        proj_mode = state.telemetry.get("projection_mode", "2D")
        cam_side = state.telemetry.get("camera_side", "FRONTAL")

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
            "tilt_angle_deg": tilt_angle_deg,
            "position_table_cm": center_plane_cm,
            "position_camera_cm": center_camera_cm,
            "depth_cm": object_depth_cm,
            "distance_cm": object_distance_cm,
            "contour_plane_cm": plane_contour_cm,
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
                "tilt_angle_deg": tilt_angle_deg,
                "position_table_cm": center_plane_cm,
                "position_camera_cm": center_camera_cm,
                "depth_cm": object_depth_cm,
                "distance_cm": object_distance_cm,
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