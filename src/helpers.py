import numpy as np
from src.geometry import MetricGeometry

def to_scalar(val):
    """Safely convert a scalar or 1D/2D NumPy array to a native Python float."""
    if val is None:
        return None
    
    # Handle native Python and NumPy numeric types.
    if isinstance(val, (int, float, np.number)):
        return float(val)

    # In pose vectors, Z is the third component; a one-value array is still a scalar.
    if isinstance(val, (np.ndarray, list, tuple)):
        flat = np.asarray(val).flatten()
        if flat.size == 0:
            return None
        if flat.size == 1:
            return float(flat[0])
        if flat.size >= 3:
            return float(flat[2])
        return None

    try:
        return float(val)
    except Exception:
        return None

def extract_z(val):
    """Safely extract a scalar Z value from a number or array."""
    if val is None:
        return None
    
    # Handle floating-point and integer values.
    if isinstance(val, (int, float, np.number)):
        return float(val)

    # Handle lists and tuples.
    if isinstance(val, (list, tuple)):
        return float(val[-1]) if len(val) > 0 else None

    # Handle NumPy arrays (1D, 2D, or tvec [x, y, z]).
    if isinstance(val, np.ndarray):
        flat = val.flatten()
        if flat.size == 0:
            return None
        return float(flat[-1])

    try:
        return float(val)
    except Exception:
        return None
    
def get_calibration_parameters(state):
    focal = getattr(state, "focal_length_px", 800.0)

    # 1. When calibrated, always return the saved vectors and Z in centimeters.
    if getattr(state, "is_calibrated", False) and getattr(state, "saved_rvec", None) is not None:
        rvec = state.saved_rvec
        tvec = state.saved_tvec
        
        raw_z = getattr(state, "saved_plane_z", None)
        if raw_z is None and tvec is not None:
            raw_z = extract_z(tvec)
            
        # Convert to centimeters if the value is in meters (< 10).
        depth_z = (raw_z * 100.0 if raw_z < 10.0 else raw_z) if raw_z is not None else 90.0
        return focal, depth_z, rvec, tvec

    # 2. If not calibrated but an ArUco marker is detected live.
    elif getattr(state, "aruco_detected", False) and getattr(state, "last_rvec", None) is not None:
        rvec = state.last_rvec
        tvec = state.last_tvec
        raw_z = extract_z(state.last_valid_depth_z or tvec)
        depth_z = (raw_z * 100.0 if raw_z < 10.0 else raw_z) if raw_z is not None else 90.0
        return focal, depth_z, rvec, tvec

    # 3. Use the fallback values.
    else:
        raw_z = extract_z(getattr(state, "last_valid_depth_z", None))
        depth_z = (raw_z * 100.0 if raw_z < 10.0 else raw_z) if raw_z is not None else 90.0
        return focal, depth_z, None, None

def get_fixed_tilt_angle(state) -> float:
    """Return the saved calibration tilt, or the live pose tilt if uncalibrated."""
    # 1. Keep the saved pose fixed after calibration.
    if getattr(state, "is_calibrated", False) and getattr(state, "saved_rvec", None) is not None:
        return MetricGeometry.compute_camera_tilt_from_table(
            state.saved_rvec,
            getattr(state, "saved_camera_side", None),
        )
    
    # 2. Use the live pose when an ArUco marker is visible but not calibrated.
    elif getattr(state, "aruco_detected", False) and state.last_rvec is not None:
        camera_side = MetricGeometry.detect_camera_side_auto(state.last_rvec)
        return MetricGeometry.compute_camera_tilt_from_table(state.last_rvec, camera_side)
    
    # 3. Return the default when neither calibration nor an ArUco marker is available.
    return 0.0

def format_calibration_telemetry(rvec, tvec, is_calibrated=False):
    """Format rvec and tvec with explanatory labels for the interface."""
    if rvec is me or tvec is None:
        return {
            "status": "Marqueur non détecté" if not is_calibrated else "Calibrage enregistré",
            "tvec_explained": {"x_cm": 0.0, "y_cm": 0.0, "z_cm": 0.0},
            "rvec_explained": {"pitch_deg": 0.0, "yaw_deg": 0.0, "roll_deg": 0.0},
            "tilt_angle_deg": 0.0
        }

    # 1. Decompose tvec (translation in centimeters) into native floats.
    tvec_flat = np.array(tvec).flatten()
    tvec_info = {
        "x_cm": round(float(tvec_flat[0]), 2),  # Left (-) / right (+).
        "y_cm": round(float(tvec_flat[1]), 2),  # Up (-) / down (+).
        "z_cm": round(float(tvec_flat[2]), 2)   # Depth / linear distance.
    }

    # 2. Decompose rvec (rotation in degrees).
    rvec_flat = np.array(rvec).flatten()
    rvec_deg = np.degrees(rvec_flat)
    
    rvec_info = {
        "pitch_deg": round(float(rvec_deg[0]), 1), # Vertical tilt (X axis).
        "yaw_deg":   round(float(rvec_deg[1]), 1), # Lateral rotation (Y axis).
        "roll_deg":  round(float(rvec_deg[2]), 1)  # Planar rotation (Z axis).
    }

    # 3. Calculate the global plane tilt angle.
    tilt_angle = MetricGeometry.compute_camera_tilt_from_table(
        rvec,
        MetricGeometry.detect_camera_side_auto(rvec),
    )

    return {
        "tvec_explained": tvec_info,
        "rvec_explained": rvec_info,
        "tilt_angle_deg": tilt_angle
    }