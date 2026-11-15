import time
import cv2
import numpy as np
from src.state import state
from src.renderer import FrameRenderer
from src.geometry import MetricGeometry
from src.helpers import get_fixed_tilt_angle, get_calibration_parameters, to_scalar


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

            # 🟢 1. Estimación ArUco en vivo (si corresponde)
            should_estimate = (not getattr(state, "is_calibrated", False)) or (state.active_tool in ["DETECT", "INSPECT"])

            corners = None
            if should_estimate:
                success, rvec, tvec, depth_z, corners, ids, cam_mat = state.estimator.estimate_pose(frame)
                if success and depth_z is not None and corners is not None and len(corners) > 0:
                    state.last_rvec = rvec
                    state.last_tvec = tvec
                    state.last_valid_depth_z = to_scalar(depth_z)
                    state.aruco_detected = (ids is not None and len(ids) > 0)
                else:
                    state.aruco_detected = False
            else:
                state.aruco_detected = False

            # 🟢 2. RESOLVER POSE ACTIVA (Garantiza que la calibración NO se pierde al bloquear)
            focal_px, depth_z_use, rvec_use, tvec_use = get_calibration_parameters(state)

            state.tilt_angle_deg = get_fixed_tilt_angle(state)
            if rvec_use is not None:
                state.camera_side_2d = MetricGeometry.detect_camera_side_auto(rvec_use)
            else:
                state.camera_side_2d = "FRONTAL"

            # 🟢 3. Segmentación según el modo (YOLO / OTSU)
            corners_mask = corners if state.aruco_detected else None
            if state.detection_mode == "OTSU":
                state.current_obstacles, _ = state.otsu_detector.detect_obstacles(frame, corners_mask)
            else:
                state.current_obstacles, _ = state.ml_detector.detect_obstacles(frame, corners_mask)

            # 🟢 4. Actualización del motor físico
            if state.active_tool == "PHYSICS":
                state.physics.update(
                    dt,
                    camera_side=state.camera_side_2d,
                    locked_target=state.locked_target,
                    frame_shape=state.last_frame_shape,
                )

            # 🟢 5. Renderizado continuo sobre la pose resuelta
            FrameRenderer.draw_obstacles(
                frame,
                state.current_obstacles,
                locked_target=state.locked_target,
                depth_z=depth_z_use,
                focal_length=focal_px,
                aruco_center=state.last_aruco_center if state.aruco_detected else None
            )

            if state.active_tool == "PHYSICS":
                FrameRenderer.draw_physics_ball(frame, state.physics)

            pose_ok = state.aruco_detected or getattr(state, "is_calibrated", False)
            FrameRenderer.draw_status_header(
                frame,
                pose_ok,
                depth_z=depth_z_use,
                last_valid_z=depth_z_use,
                seg_mode=state.detection_mode,
                is_locked=is_locked,
                active_tool=state.active_tool,
                camera_side=state.camera_side_2d
            )

            # Telemetría
            state.telemetry["mode"] = state.detection_mode
            state.telemetry["tool"] = state.active_tool
            state.telemetry["physics_active"] = getattr(state.physics, "active", False)
            state.telemetry["plane_z_cm"] = round(to_scalar(depth_z_use), 1) if depth_z_use is not None else None
            state.telemetry["camera_side_2d"] = state.camera_side_2d
            state.telemetry["locked"] = is_locked

        except Exception as e:
            print(f"[Streaming Error] {e}")

        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')