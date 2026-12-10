from concurrent.futures import ThreadPoolExecutor
import time
import cv2
import numpy as np
from src.state import state
from src.renderer import FrameRenderer
from src.geometry import MetricGeometry
from src.helpers import get_fixed_tilt_angle, get_calibration_parameters, to_scalar

YOLO_DETECTION_INTERVAL_SECONDS = 0.5
YOLO_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yolo-detection")


def generate_frames():
    last_frame_id = 0
    last_yolo_detection_time = 0.0
    pending_yolo_detection = None
    while True:
        frame_id, frame = state.wait_for_client_frame(last_frame_id)
        if frame is None:
            continue
        last_frame_id = frame_id

        now = time.time()
        dt = min(0.04, now - state.last_time)
        state.last_time = now

        h, w = frame.shape[:2]
        state.last_frame_shape = (h, w)

        try:
            is_locked = state.locked_target is not None

            # 1. Estimate the live ArUco pose when needed.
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

            # 2. Resolve the active pose so calibration persists while locked.
            focal_px, depth_z_use, rvec_use, tvec_use = get_calibration_parameters(state)

            state.tilt_angle_deg = get_fixed_tilt_angle(state)
            if rvec_use is not None:
                state.camera_side = MetricGeometry.detect_camera_side_auto(rvec_use)
            else:
                state.camera_side = "FRONTAL"

            # 3. Segment according to the selected mode (YOLO / OTSU).
            corners_mask = corners if state.aruco_detected else None
            if not state.is_calibrated:
                state.current_obstacles = []
                state.latest_otsu_frame = None
            else:
                if state.detection_mode == "OTSU":
                    state.current_obstacles, otsu_mask = state.otsu_detector.detect_obstacles(frame, corners_mask)
                    if otsu_mask is not None:
                        state.latest_otsu_frame = otsu_mask.copy()
                else:
                    if (
                        pending_yolo_detection is not None
                        and pending_yolo_detection.done()
                    ):
                        try:
                            state.current_obstacles, _ = pending_yolo_detection.result()
                        except Exception as exc:
                            print(f"[Erreur de détection YOLO] {exc}")
                        finally:
                            pending_yolo_detection = None

                    detection_time = time.monotonic()
                    if (
                        pending_yolo_detection is None
                        and detection_time - last_yolo_detection_time
                        >= YOLO_DETECTION_INTERVAL_SECONDS
                    ):
                        pending_yolo_detection = YOLO_EXECUTOR.submit(
                            state.ml_detector.detect_obstacles,
                            frame.copy(),
                            corners_mask,
                        )
                        last_yolo_detection_time = detection_time

            # 4. Update the physics engine.
            if state.active_tool == "PHYSICS":
                state.physics.update(
                    dt,
                    camera_side=state.camera_side,
                    locked_target=state.locked_target,
                    frame_shape=state.last_frame_shape,
                )

            # 5. Continuously render using the resolved pose.
            FrameRenderer.draw_obstacles(
                frame,
                state.current_obstacles,
                locked_target=state.locked_target,
                depth_z=depth_z_use,
                focal_length=focal_px,
                aruco_center=state.last_aruco_center if state.aruco_detected else None,
                show_locked_overlay=state.show_selected_object_overlay,
            )

            if state.show_aruco_axes and (
                state.is_calibrated
                and state.saved_rvec is not None
                and state.saved_tvec is not None
            ):
                reference_camera_matrix = (
                    state.saved_camera_matrix
                    if state.saved_camera_matrix is not None
                    else state.estimator.cam_matrix
                )
                reference_dist_coeffs = (
                    state.saved_dist_coeffs
                    if state.saved_dist_coeffs is not None
                    else state.estimator.dist_coeffs
                )
                reference_marker_size = (
                    state.saved_marker_size
                    if state.saved_marker_size is not None
                    else state.estimator.marker_size
                )
                FrameRenderer.draw_table_reference_axes(
                    frame,
                    state.saved_rvec,
                    state.saved_tvec,
                    reference_camera_matrix,
                    reference_dist_coeffs,
                    reference_marker_size,
                    MetricGeometry.camera_vertical_reference(state.saved_camera_side),
                    state.saved_tilt,
                )
            elif state.show_aruco_axes and state.aruco_detected:
                FrameRenderer.draw_camera_axes(
                    frame,
                    state.last_rvec,
                    state.last_tvec,
                    state.estimator.cam_matrix,
                    state.estimator.dist_coeffs,
                    state.estimator.marker_size
                )

            if state.active_tool == "PHYSICS":
                FrameRenderer.draw_physics_ball(frame, state.physics, state)

            pose_ok = state.aruco_detected or getattr(state, "is_calibrated", False)
            FrameRenderer.draw_status_header(
                frame,
                pose_ok,
                depth_z=depth_z_use,
                last_valid_z=depth_z_use,
                seg_mode=state.detection_mode,
                is_locked=is_locked,
                active_tool=state.active_tool,
                camera_side=state.camera_side
            )

            # Update telemetry.
            state.telemetry["mode"] = state.detection_mode
            state.telemetry["tool"] = state.active_tool
            state.telemetry["physics_active"] = getattr(state.physics, "active", False)
            state.telemetry["plane_z_cm"] = round(to_scalar(depth_z_use), 1) if depth_z_use is not None else None
            state.telemetry["camera_side"] = state.camera_side
            state.telemetry["locked"] = is_locked

        except Exception as e:
            print(f"[Erreur de diffusion] {e}")

        encoded, buffer = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80]
        )
        if not encoded:
            raise RuntimeError("Impossible d’encoder l’image de la caméra.")
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


def generate_otsu_frames():
    last_frame = None
    while True:
        otsu_frame = state.latest_otsu_frame
        if otsu_frame is None:
            time.sleep(0.05)
            continue
        if otsu_frame is last_frame:
            time.sleep(0.05)
            continue

        encoded, buffer = cv2.imencode(".jpg", otsu_frame)
        if not encoded:
            raise RuntimeError("Impossible d’encoder l’image d’aperçu d’Otsu.")

        last_frame = otsu_frame
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.03)