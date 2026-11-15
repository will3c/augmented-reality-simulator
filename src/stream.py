import time
import cv2
import numpy as np
from src.state import state
from src.renderer import FrameRenderer
from src.geometry import MetricGeometry

def to_scalar(val, default=0.0):
    if val is None:
        return default
    if isinstance(val, (int, float, np.floating, np.integer)):
        return float(val)
    arr = np.asarray(val).flatten()
    return float(arr[0]) if len(arr) > 0 else default

def generate_frames():
    while True:
        if not state.cap.isOpened():
            time.sleep(0.05)
            continue

        ret, frame = state.cap.read()
        if not ret or frame is None:
            time.sleep(0.03)
            continue

        now = time.time()
        dt = min(0.04, now - state.last_time)
        state.last_time = now

        h, w = frame.shape[:2]
        state.last_frame_shape = (h, w)

        try:
            is_locked = state.locked_target is not None

            if is_locked:
                success = True if state.last_rvec is not None else False
                depth_z = state.last_valid_depth_z
                obstacles_to_draw = []
                auto_side = MetricGeometry.detect_camera_side_auto(state.last_rvec)
            else:
                success, rvec, tvec, depth_z, corners, ids, cam_mat = state.estimator.estimate_pose(frame)
                state.aruco_detected = False
                if success and depth_z is not None and corners is not None and len(corners) > 0:
                    state.last_valid_depth_z = to_scalar(depth_z)
                    state.last_rvec = rvec
                    state.last_tvec = tvec
                    
                    c_arr = np.asarray(corners).reshape((-1, 2))
                    state.last_aruco_center = (int(np.mean(c_arr[:, 0])), int(np.mean(c_arr[:, 1])))
                    if ids is not None and len(ids) > 0:
                        state.aruco_detected = True
                        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                        state.tilt_angle_deg = state.estimator.compute_tilt_angle(rvec)
                        state.cam_pos_3d = state.estimator.compute_cam_pos_3d(tvec)
                        state.camera_side_2d = MetricGeometry.detect_camera_side_auto(rvec)                        
                    cv2.drawFrameAxes(frame, cam_mat, state.estimator.dist_coeffs, rvec, tvec, float(state.estimator.marker_size) * 0.75)
                    auto_side = MetricGeometry.detect_camera_side_auto(rvec)
                else:
                    auto_side = "FRONTAL"

                if state.detection_mode == "OTSU":
                    state.current_obstacles, _ = state.otsu_detector.detect_obstacles(frame, corners if success else None)
                else:
                    state.current_obstacles, _ = state.ml_detector.detect_obstacles(frame, corners if success else None)
                obstacles_to_draw = state.current_obstacles

            # Guardar orientación detectada automáticamente
            state.telemetry["camera_side_2d"] = auto_side

            # Actualización del motor físico pasando la orientación automática
            if state.active_tool == "PHYSICS":
                state.physics.update(dt, camera_side=auto_side, locked_target=state.locked_target, frame_shape=(h, w))

            # Renderizado
            FrameRenderer.draw_obstacles(
                frame, 
                obstacles_to_draw, 
                locked_target=state.locked_target,
                depth_z=state.last_valid_depth_z, 
                focal_length=state.estimator.focal_length, 
                aruco_center=state.last_aruco_center
            )

            if state.active_tool == "PHYSICS":
                FrameRenderer.draw_physics_ball(frame, state.physics)

            FrameRenderer.draw_status_header(
                frame, 
                success, 
                depth_z=state.last_valid_depth_z if is_locked else depth_z, 
                last_valid_z=state.last_valid_depth_z, 
                seg_mode=state.detection_mode,
                is_locked=is_locked,
                active_tool=state.active_tool,
                camera_side=auto_side
            )

            # Telemetría
            state.telemetry["mode"] = state.detection_mode
            state.telemetry["tool"] = state.active_tool
            state.telemetry["physics_active"] = state.physics.active
            state.telemetry["plane_z_cm"] = round(to_scalar(state.last_valid_depth_z) * 100.0, 1) if state.last_valid_depth_z is not None else None
            state.telemetry["locked"] = is_locked

        except Exception as err:
            print(f"[Streaming Error] {err}")

        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')