from typing import Literal, Optional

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

app = FastAPI(title="SYS840 – Simulateur de réalité augmentée")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

@app.on_event("shutdown")
def shutdown_vtk_renderer():
    if state.vtk_renderer is not None:
        state.vtk_renderer.close()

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
    restitution: float = 0.88
    initial_speed_cm_s: Optional[float] = Field(
        default=None, ge=0.0, le=500.0
    )
    launch_angle_deg: Optional[float] = Field(
        default=None, ge=-180.0, le=180.0
    )

class BallMaterialModel(BaseModel):
    material: Literal["rubber", "billiard", "putty", "striped", "dotted"]

class BallRoughnessModel(BaseModel):
    roughness: float = Field(ge=0.0, le=1.0)

class PrismVisibilityModel(BaseModel):
    visible: bool

class OverlayVisibilityModel(BaseModel):
    selected_object: Optional[bool] = None
    aruco_axes: Optional[bool] = None

class BallDropModel(BaseModel):
    x_ratio: float
    y_ratio: float
    depth_cm: Optional[float] = Field(default=None, gt=0.0, le=500.0)
    object_height_cm: Optional[float] = Field(default=None, ge=0.0, le=500.0)
    object_width_cm: Optional[float] = Field(default=None, gt=0.0, le=500.0)
    object_depth_cm: Optional[float] = Field(default=None, gt=0.0, le=500.0)
    initial_speed_cm_s: Optional[float] = Field(
        default=None, ge=0.0, le=500.0
    )
    launch_angle_deg: Optional[float] = Field(
        default=None, ge=-180.0, le=180.0
    )

class PhysicsLaunchSettingsModel(BaseModel):
    initial_speed_cm_s: Optional[float] = Field(
        default=None, ge=0.0, le=500.0
    )
    launch_angle_deg: Optional[float] = Field(
        default=None, ge=-180.0, le=180.0
    )

class ObjectHeightUpdateModel(BaseModel):
    height_cm: float = Field(ge=0.0, le=500.0)

class ObjectFootprintUpdateModel(BaseModel):
    width_cm: float = Field(gt=0.0, le=500.0)
    depth_cm: float = Field(gt=0.0, le=500.0)

def update_locked_target_footprint(target, width_cm, depth_cm):
    contour = target.get("contour_plane_cm")
    anchor_index = MetricGeometry.lowest_image_contour_index(
        target.get("contour")
    )
    scaled_contour = MetricGeometry.scale_footprint_to_dimensions(
        contour, width_cm, depth_cm, anchor_index
    )
    if scaled_contour is None:
        return False

    target["base_width_cm"] = float(width_cm)
    target["base_depth_cm"] = float(depth_cm)
    target["collision_contour_plane_cm"] = scaled_contour.tolist()
    return True

def prepare_3d_physics_view():
    if (
        state.saved_rvec is None
        or state.saved_tvec is None
        or state.saved_camera_matrix is None
    ):
        return False

    state.physics.engine_3d.configure_table_view(
        state.saved_camera_side,
        state.saved_rvec,
        state.saved_tvec,
        state.saved_camera_matrix,
    )
    state.physics.mode_3d = True
    return True

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    try:
        return templates.TemplateResponse(request=request, name="index.html")
    except TypeError:
        return templates.TemplateResponse("index.html", {"request": request})

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/api/camera/frame")
async def receive_client_camera_frame(request: Request):
    frame_bytes = await request.body()
    if not frame_bytes or len(frame_bytes) > 4 * 1024 * 1024:
        return JSONResponse(
            status_code=413 if frame_bytes else 400,
            content={
                "status": "error",
                "message": "L’image de la caméra est vide ou dépasse la taille permise.",
            },
        )

    frame = cv2.imdecode(
        np.frombuffer(frame_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if frame is None:
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "message": "Le fichier reçu n’est pas une image valide.",
            },
        )

    state.submit_client_frame(frame)
    return {
        "status": "received",
        "width": int(frame.shape[1]),
        "height": int(frame.shape[0]),
    }

@app.post("/api/camera/stop")
async def stop_client_camera():
    state.stop_client_camera()
    return {"status": "stopped"}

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
            state.current_obstacles = []
            state.latest_otsu_frame = None
            state.locked_target = None
            state.active_tool = "DETECT"
            state.physics.reset()
            state.telemetry["locked"] = False
            state.telemetry["target"] = None
            state.telemetry["tool"] = "DETECT"
            state.telemetry["physics_active"] = False
            state.last_spawn_coords = None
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
        print(f"[Erreur de calibrage] {e}")
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "message": "Une erreur est survenue pendant le calibrage de la caméra.",
            },
        )
    
@app.post("/api/tool")
async def update_tool(t: ToolUpdate):
    """Switch between detection and physics tools."""
    requested_tool = str(t.tool).strip().upper()
    if requested_tool == "PHYSICS":
        if not state.is_calibrated:
            return {"status": "error", "message": "Terminez la calibration avant d’activer la simulation physique.", "tool": "DETECT"}
        if state.locked_target is None:
            return {"status": "error", "message": "Sélectionnez un objet avant d’activer la simulation physique.", "tool": "DETECT"}
        if (
            state.projection_method == "3D"
            and not prepare_3d_physics_view()
        ):
            return JSONResponse(
                status_code=409,
                content={
                    "status": "error",
                    "message": "Une pose ArUco calibrée est nécessaire pour activer le mode 3D.",
                    "tool": "DETECT",
                },
            )
        state.physics.mode_3d = state.projection_method == "3D"
        state.active_tool = "PHYSICS"
    else:
        state.active_tool = "DETECT"
        state.physics.reset()

    state.telemetry["tool"] = state.active_tool
    state.telemetry["physics_active"] = state.physics.active
    return {"status": "success", "tool": state.active_tool}

@app.post("/api/physics/config")
async def update_physics_config(cfg: PhysicsConfigModel):
    if not state.is_calibrated:
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Terminez la calibration avant de modifier les paramètres physiques.",
            },
        )
    state.physics.gravity = float(cfg.gravity)
    state.physics.restitution = float(cfg.restitution)
    if cfg.initial_speed_cm_s is not None:
        state.physics.initial_speed_cm_s = float(cfg.initial_speed_cm_s)
    if cfg.launch_angle_deg is not None:
        state.physics.launch_angle_deg = float(cfg.launch_angle_deg)
    state.ball["e_restitution"] = state.physics.restitution
    return {
        "status": "success",
        "gravity": state.physics.gravity,
        "restitution": state.physics.restitution,
        "initial_speed_cm_s": state.physics.initial_speed_cm_s,
        "launch_angle_deg": state.physics.launch_angle_deg,
    }

@app.post("/api/physics/material")
async def update_ball_material(update: BallMaterialModel):
    if not state.is_calibrated:
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Terminez la calibration avant de choisir le matériau de la balle.",
            },
        )
    if state.projection_method != "3D" or state.locked_target is None:
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Sélectionnez un objet et activez le mode 3D avant de choisir le matériau.",
            },
        )

    material = state.physics.set_material(update.material)
    state.ball["material_id"] = update.material
    state.ball["material"] = material["label"]
    state.ball["roughness"] = state.physics.roughness
    state.ball["e_restitution"] = state.physics.restitution
    return {
        "status": "success",
        "material": update.material,
        "label": material["label"],
        "roughness": material["roughness"],
        "restitution": state.physics.restitution,
    }

@app.post("/api/physics/roughness")
async def update_ball_roughness(update: BallRoughnessModel):
    if not state.is_calibrated:
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Terminez la calibration avant de modifier la rugosité de la balle.",
            },
        )
    if state.projection_method != "3D" or state.locked_target is None:
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Sélectionnez un objet et activez le mode 3D avant de modifier la rugosité.",
            },
        )

    state.physics.roughness = update.roughness
    state.ball["roughness"] = state.physics.roughness
    return {
        "status": "success",
        "roughness": state.physics.roughness,
        "label": state.ball["material"],
        "restitution": state.physics.restitution,
    }

@app.post("/api/physics/prism-visibility")
async def update_prism_visibility(update: PrismVisibilityModel):
    if not state.is_calibrated:
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Terminez la calibration avant de modifier l’affichage du prisme.",
            },
        )
    if state.projection_method != "3D" or state.locked_target is None:
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Sélectionnez un objet et activez le mode 3D avant de modifier le prisme.",
            },
        )

    state.physics.engine_3d.show_prism = update.visible
    return {"status": "success", "visible": state.physics.engine_3d.show_prism}

@app.post("/api/physics/object-height")
async def update_object_height(update: ObjectHeightUpdateModel):
    if not state.is_calibrated:
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Terminez la calibration avant de modifier le prisme.",
            },
        )
    if state.locked_target is None:
        return JSONResponse(
            status_code=409,
            content={"status": "error", "message": "Sélectionnez un objet d’abord."},
        )

    height_cm = float(update.height_cm)
    state.locked_target["height_cm"] = height_cm
    state.telemetry["target"] = state.locked_target
    state.physics.engine_3d.object_height_cm = height_cm
    return {"status": "success", "height_cm": height_cm}

@app.post("/api/physics/object-footprint")
async def update_object_footprint(update: ObjectFootprintUpdateModel):
    if not state.is_calibrated:
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Terminez la calibration avant de modifier le prisme.",
            },
        )
    if state.locked_target is None:
        return JSONResponse(
            status_code=409,
            content={"status": "error", "message": "Sélectionnez un objet d’abord."},
        )
    if not update_locked_target_footprint(
        state.locked_target, update.width_cm, update.depth_cm
    ):
        return JSONResponse(
            status_code=422,
            content={
                "status": "error",
                "message": "La largeur et la profondeur ne doivent pas dépasser l’empreinte détectée.",
            },
        )

    state.telemetry["target"] = state.locked_target
    return {
        "status": "success",
        "width_cm": state.locked_target["base_width_cm"],
        "depth_cm": state.locked_target["base_depth_cm"],
    }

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

    target = state.locked_target
    target_metrics = None
    if target is not None:
        target_height_cm = target.get("height_cm")
        if target_height_cm is None and target.get("unit") == "cm":
            target_height_cm = target.get("h_cm")
        target_metrics = {
            "unit": target.get("unit"),
            "w_cm": target.get("w_cm"),
            "h_cm": target.get("h_cm"),
            "position_table_cm": target.get("position_table_cm"),
            "position_camera_cm": target.get("position_camera_cm"),
            "depth_cm": target.get("depth_cm"),
            "base_width_cm": target.get("base_width_cm"),
            "base_depth_cm": target.get("base_depth_cm"),
            "height_cm": target_height_cm,
        }

    return {
        "camera": cam_data,
        "obstacle": state.obstacle,
        "ball": state.ball,
        "target": target_metrics,
        "projection_mode": state.projection_method,
        "prism": {
            "visible": state.physics.engine_3d.show_prism,
            "height_cm": state.physics.engine_3d.object_height_cm,
        },
        "physics": {
            "spawn_available": state.last_spawn_coords is not None,
            "initial_speed_cm_s": state.physics.initial_speed_cm_s,
            "launch_angle_deg": state.physics.launch_angle_deg,
        },
        "overlays": {
            "selected_object": state.show_selected_object_overlay,
            "aruco_axes": state.show_aruco_axes,
        },
    }

@app.post("/api/overlay-visibility")
async def update_overlay_visibility(update: OverlayVisibilityModel):
    if update.selected_object is None and update.aruco_axes is None:
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "message": "Indiquez au moins un contrôle de visibilité.",
            },
        )
    if update.selected_object is not None:
        state.show_selected_object_overlay = update.selected_object
    if update.aruco_axes is not None:
        state.show_aruco_axes = update.aruco_axes
    return {
        "status": "success",
        "selected_object": state.show_selected_object_overlay,
        "aruco_axes": state.show_aruco_axes,
    }

@app.post("/api/physics/drop", response_class=JSONResponse)
async def handle_physics_drop(click: BallDropModel):
    if not state.is_calibrated:
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Terminez la calibration avant de lancer une simulation.",
            },
        )
    try:
        h_frame, w_frame = state.last_frame_shape
        if h_frame == 0 or w_frame == 0:
            h_frame, w_frame = 480, 640

        u = float(click.x_ratio * w_frame)
        v = float(click.y_ratio * h_frame)
        if click.initial_speed_cm_s is not None:
            state.physics.initial_speed_cm_s = float(click.initial_speed_cm_s)
        if click.launch_angle_deg is not None:
            state.physics.launch_angle_deg = float(click.launch_angle_deg)

        if state.active_tool == "PHYSICS" and state.projection_method == "2D":
            state.physics.spawn_ball(u, v, state)
            state.last_spawn_coords = {
                "x_ratio": click.x_ratio,
                "y_ratio": click.y_ratio,
                "depth_cm": None,
            }
            return {"status": "success", "spawn_u": u, "spawn_v": v, "camera_side": state.camera_side, "projection_method": state.projection_method}
        elif state.active_tool == "PHYSICS" and state.projection_method == "3D":
            if (
                click.object_width_cm is not None
                or click.object_depth_cm is not None
            ):
                if (
                    click.object_width_cm is None
                    or click.object_depth_cm is None
                    or state.locked_target is None
                    or not update_locked_target_footprint(
                        state.locked_target,
                        click.object_width_cm,
                        click.object_depth_cm,
                    )
                ):
                    return JSONResponse(
                        status_code=422,
                        content={
                            "status": "error",
                            "message": "La largeur et la profondeur doivent être valides et ne pas dépasser l’empreinte détectée.",
                        },
                    )
            if (
                click.object_height_cm is not None
                and state.locked_target is not None
            ):
                state.locked_target["height_cm"] = float(click.object_height_cm)
                state.physics.engine_3d.object_height_cm = float(
                    click.object_height_cm
                )
            state.physics.spawn_ball(
                u,
                v,
                state,
                camera_depth_cm=click.depth_cm,
            )
            state.last_spawn_coords = {
                "x_ratio": click.x_ratio,
                "y_ratio": click.y_ratio,
                "depth_cm": click.depth_cm,
            }
            return {
                "status": "success",
                "spawn_u": u,
                "spawn_v": v,
                "spawn_height_cm": round(
                    float(state.physics.engine_3d.pos[2]), 1
                ),
                "depth_cm": round(
                    float(state.physics.engine_3d.plane_z_cm), 1
                ),
                "camera_side": state.camera_side,
                "projection_method": state.projection_method,
            }
        else:
            return {"status": "error", "message": "La simulation physique n’est pas active ou le mode de projection est invalide."}
    except ValueError as e:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(e)})
    except Exception as e:
        print(f"[Erreur de lancement physique] {e}")
        return JSONResponse(status_code=500, content={"status": "error", "message": "Une erreur est survenue pendant le lancement de la simulation."})

@app.post("/api/physics/reset", response_class=JSONResponse)
async def reset_physics_ball(settings: PhysicsLaunchSettingsModel = None):
    if not state.is_calibrated:
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Terminez la calibration avant de réinitialiser la simulation.",
            },
        )
    if state.active_tool != "PHYSICS" or state.last_spawn_coords is None:
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Lancez la balle une première fois avant de la réinitialiser.",
            },
        )

    last_spawn = state.last_spawn_coords
    if settings is not None:
        if settings.initial_speed_cm_s is not None:
            state.physics.initial_speed_cm_s = float(
                settings.initial_speed_cm_s
            )
        if settings.launch_angle_deg is not None:
            state.physics.launch_angle_deg = float(settings.launch_angle_deg)
    return await handle_physics_drop(
        BallDropModel(
            x_ratio=last_spawn["x_ratio"],
            y_ratio=last_spawn["y_ratio"],
            depth_cm=last_spawn.get("depth_cm"),
            initial_speed_cm_s=state.physics.initial_speed_cm_s,
            launch_angle_deg=state.physics.launch_angle_deg,
        )
    )
    
@app.post("/api/projection")
async def update_projection(p: ProjectionUpdate):
    if not state.is_calibrated:
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Terminez la calibration avant de modifier le mode de projection.",
            },
        )
    if p.projection_mode not in {"2D", "3D"}:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": "Le mode de projection est invalide."},
        )
    if p.projection_mode == "3D" and not prepare_3d_physics_view():
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Une pose ArUco calibrée est nécessaire pour activer le mode 3D.",
            },
        )
    state.projection_method = p.projection_mode
    state.physics.mode_3d = p.projection_mode == "3D"
    state.telemetry["projection_mode"] = p.projection_mode
    state.telemetry["camera_side"] = p.camera_side
    return {"status": "success", "mode": p.projection_mode, "side": p.camera_side}

@app.post("/api/mode", response_class=JSONResponse)
async def update_detection_mode(mode_data: ModeUpdate):
    if not state.is_calibrated:
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Terminez la calibration avant de modifier la méthode de détection.",
            },
        )
    new_mode = str(mode_data.mode).strip().upper()
    
    if new_mode in ["YOLO", "OTSU"]:
        # Only change the segmentation mode and reset selection and physics.
        state.detection_mode = new_mode
        state.latest_otsu_frame = None
        state.locked_target = None
        state.active_tool = "DETECT"
        state.physics.reset()
        state.last_spawn_coords = None
        
        # Synchronize telemetry without changing calibration (focal length / size).
        state.telemetry["locked"] = False
        state.telemetry["target"] = None
        state.telemetry["tool"] = "DETECT"
        state.telemetry["mode"] = state.detection_mode
        
        return JSONResponse(content={"status": "success", "mode": state.detection_mode})
    
    return JSONResponse(
        status_code=400, 
        content={"status": "error", "message": "La méthode de segmentation est invalide."}
    )

@app.post("/api/config")
async def update_config(config: ConfigUpdateModel):
    # 1. Convert and save calibration values in state and the estimator.
    try:
        focal_val = float(config.focal)
        size_val = float(config.size)
    except ValueError:
        focal_val = 800.0
        size_val = 12.0

    state.focal_length_px = focal_val
    state.marker_size_cm = size_val
    state.estimator.update_calibration(focal_val, size_val)

    # 2. Update the mode and reset selection and physics.
    new_mode = str(config.mode).strip().upper()
    if new_mode in ["YOLO", "OTSU"]:
        state.detection_mode = new_mode
        state.latest_otsu_frame = None
        state.locked_target = None
        state.active_tool = "DETECT"
        state.physics.reset()
        state.last_spawn_coords = None
        state.telemetry["locked"] = False
        state.telemetry["target"] = None

    # 3. Synchronize the internal telemetry dictionary.
    state.telemetry["mode"] = state.detection_mode
    state.telemetry["focal_length_px"] = focal_val
    state.telemetry["marker_size_cm"] = size_val

    return {"status": "success", "mode": state.detection_mode}

@app.post("/api/select")
async def handle_select(click: ClickTarget):
    if not state.is_calibrated:
        state.locked_target = None
        state.telemetry["locked"] = False
        state.telemetry["target"] = None
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "locked": False,
                "message": "Terminez la calibration avant de sélectionner un objet.",
            },
        )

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
        
        name = str(found_obs.get("label", "Objet détecté"))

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
                comp_dims = {"ancho": f"{bw} px", "alto": f"{bh} px", "largo": "S. O. (vue de face)"}
            elif cam_side in ["TOP", "BOTTOM"]:
                comp_dims = {"ancho": f"{bw} px", "alto": "S. O. (vue du dessus)", "largo": f"{bh} px"}
            else:
                comp_dims = {"ancho": "S. O. (vue latérale)", "alto": f"{bh} px", "largo": f"{bw} px"}
        else:
            comp_dims = {
                "ancho": f"{w_val} cm",
                "alto": f"{h_val} cm",
                "largo": f"{z_plane_cm} cm (plan Z)" if z_plane_cm else "-- cm"
            }

        collision_footprint_cm = (
            MetricGeometry.scale_footprint_to_dimensions(
                plane_contour_cm,
                w_val,
                h_val,
                MetricGeometry.lowest_image_contour_index(
                    found_obs["contour"]
                ),
            )
            if plane_contour_cm is not None and unit == "cm"
            else None
        )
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
            "base_width_cm": w_val if unit == "cm" else None,
            "base_depth_cm": h_val if unit == "cm" else None,
            "collision_contour_plane_cm": (
                collision_footprint_cm.tolist()
                if collision_footprint_cm is not None
                else None
            ),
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
                "base_width_cm": w_val if unit == "cm" else None,
                "base_depth_cm": h_val if unit == "cm" else None,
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
    state.last_spawn_coords = None
    state.telemetry["locked"] = False
    state.telemetry["target"] = None
    state.telemetry["tool"] = "DETECT"
    return {"status": "unlocked"}