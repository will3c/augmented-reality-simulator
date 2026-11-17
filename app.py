import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from src.state import state, ToolUpdate, ClickTarget
from src.stream import generate_frames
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
        state.telemetry["tilt_angle_deg"] = to_scalar(MetricGeometry.compute_tilt_angle(state.last_rvec))
        state.telemetry["camera_side"] = MetricGeometry.detect_camera_side_auto(state.last_rvec)
    else:
        state.telemetry["cam_pos_3d"] = None
        state.telemetry["tilt_angle_deg"] = 0.0

    is_calibrated = getattr(state, "is_calibrated", False)
    if is_calibrated:
        # 🟢 1. Usar los valores congelados fijados en la calibración
        plane_z = state.saved_plane_z
        tilt_angle = state.saved_tilt
        state.telemetry["cam_pos_3d"] = MetricGeometry.compute_camera_pose_3d(state.saved_rvec, state.saved_tvec)                
    else:
        # 🟡 2. Si no está calibrado, mostrar las lecturas en vivo con ruido
        raw_z = getattr(state, "last_valid_depth_z", None)
        plane_z = float(raw_z) * 100.0 if raw_z and float(raw_z) < 10.0 else (raw_z or 0.0)
        
        try:            
            state.telemetry["cam_pos_3d"] = MetricGeometry.compute_camera_pose_3d(state.last_rvec, state.last_tvec)                
            tilt_angle = MetricGeometry.compute_tilt_angle(state.last_rvec) if state.last_rvec is not None else 0.0
        except Exception:
            tilt_angle = 0.0

    # 🟢 2. Construir la respuesta completa para el cliente JS
    return JSONResponse(content={
        "is_calibrated": is_calibrated,
        "plane_z_cm": round(plane_z, 2) if plane_z else None,
        "tilt_angle_deg": round(tilt_angle, 1) if tilt_angle else None,        
        "focal_length_px": getattr(state, "focal_length_px", 800.0),
        "marker_size_cm": getattr(state, "marker_size_cm", 12.0),
        "camera_side": state.telemetry.get("camera_side", "FRONTAL"),
        "aruco_detected": getattr(state, "aruco_detected", False)
    })

@app.post("/api/calibrate", response_class=JSONResponse)
async def calibrate_camera():
    """
    Endpoint invocado al hacer clic en el botón de calibración desde la interfaz.
    Congela los vectores de rotación/traslación del ArUco y establece la bandera
    state.is_calibrated = True para permitir mediciones 2D/3D y física sin depender del marcador.
    """
    try:
        print(f"\n--- [PETICIÓN /api/calibrate ENTRANTE] ---")
        print(f"ID del objeto state: {id(state)}")
        print(f"ArUco detectado?: {getattr(state, 'aruco_detected', False)}")
        print(f"last_rvec existe?: {getattr(state, 'last_rvec', None) is not None}")

        # 1. Verificar si el marcador ArUco está visible en vivo en este milisegundo
        aruco_ok = getattr(state, "aruco_detected", False)
        rvec_ok = getattr(state, "last_rvec", None) is not None
        tvec_ok = getattr(state, "last_tvec", None) is not None

        if aruco_ok and rvec_ok and tvec_ok:
            # 🟢 2. Congelar copias independientes de los vectores de pose 3D
            state.saved_rvec = state.last_rvec.copy() if hasattr(state.last_rvec, "copy") else state.last_rvec
            state.saved_tvec = state.last_tvec.copy() if hasattr(state.last_tvec, "copy") else state.last_tvec

            # 🟢 3. Guardar la profundidad Z fija (escalada a centímetros)
            raw_z = None
            if hasattr(state, "last_valid_depth_z") and state.last_valid_depth_z is not None:
                raw_z = state.last_valid_depth_z
            elif state.saved_tvec is not None:
                raw_z = float(state.saved_tvec[2]) if len(state.saved_tvec) > 2 else float(state.saved_tvec[2][0])

            # Convertir a cm si viene en metros (< 10)
            if raw_z is not None:
                raw_z = float(raw_z)
                state.saved_plane_z = raw_z * 100.0 if raw_z < 10.0 else raw_z
            else:
                state.saved_plane_z = 86.6  # Valor fallback por defecto

            # 🟢 4. Calcular e indicar el ángulo de inclinación de la cámara (Tilt)
            try:
                from src.helpers import MetricGeometry
                state.saved_tilt = float(MetricGeometry.compute_tilt_angle(state.saved_rvec))
            except Exception:
                state.saved_tilt = 15.0  # Fallback si no está el método

            # 🟢 5. ACTIVAR LA BANDERA DE CALIBRACIÓN CONGELADA
            state.is_calibrated = True

            print(f"🟢 [ÉXITO] Cámara calibrada correctamente.")
            print(f"    -> depth_z: {state.saved_plane_z:.2f} cm")
            print(f"    -> tilt: {state.saved_tilt:.1f}°")
            print(f"    -> is_calibrated: {state.is_calibrated}")
            print(f"-----------------------------------------\n")

            return JSONResponse(content={
                "status": "success",
                "is_calibrated": True,
                "plane_z_cm": round(state.saved_plane_z, 2),
                "tilt_deg": round(state.saved_tilt, 1)
            })

        # 🔴 Si no se detectó el marcador al hacer clic
        print("🔴 [ERROR] No se detectó marcador ArUco al intentar calibrar.")
        print(f"-----------------------------------------\n")
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "is_calibrated": False,
                "message": "ArUco no detectado frente a la cámara al presionar el botón."
            }
        )

    except Exception as e:
        print(f"❌ [EXCEPCIÓN en /api/calibrate]: {e}")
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

@app.get("/api/debug/state", response_class=JSONResponse)
async def debug_state():
    return JSONResponse(content={
        "state_memory_id": id(state),
        "is_calibrated": getattr(state, "is_calibrated", False),
        "saved_plane_z": getattr(state, "saved_plane_z", None),
        "saved_tilt": getattr(state, "saved_tilt", None),
        "saved_rvec_exists": getattr(state, "saved_rvec", None) is not None,
        "saved_tvec_exists": getattr(state, "saved_tvec", None) is not None
    })

@app.post("/api/physics/drop", response_class=JSONResponse)
async def handle_physics_drop(click: ClickTarget):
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
            state.physics.spawn_ball(u, v, state)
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