import numpy as np
from src.geometry import MetricGeometry

def get_calibration_parameters(state):
    focal = getattr(state, "focal_length_px", 800.0)

    # 1. Si el ArUco está detectado en tiempo real
    if getattr(state, "aruco_detected", False) and state.last_tvec is not None:
        rvec = state.last_rvec
        tvec = state.last_tvec
        # 🟢 to_scalar extrae limpiamente la componente Z de tvec
        depth_z = to_scalar(tvec)
        return focal, depth_z, rvec, tvec

    # 2. Si se está usando la calibración guardada
    elif getattr(state, "is_calibrated", False) and getattr(state, "saved_rvec", None) is not None:
        rvec = state.saved_rvec
        tvec = state.saved_tvec
        depth_z = to_scalar(state.saved_plane_z) if getattr(state, "saved_plane_z", None) is not None else to_scalar(tvec)
        return focal, depth_z, rvec, tvec

    # 3. Fallback
    else:
        depth_z = to_scalar(getattr(state, "last_valid_depth_z", 100.0)) or 100.0
        return focal, depth_z, None, None

def get_fixed_tilt_angle(state) -> float:
    """
    Retorna el ángulo de inclinación fijo de la calibración si existe.
    Si no se ha calibrado pero hay un ArUco visible, usa la pose en vivo.
    """
    # 🟢 1. Si ya se calibró, se mantiene FIJO con la pose guardada
    if getattr(state, "is_calibrated", False) and getattr(state, "saved_rvec", None) is not None:
        return MetricGeometry.compute_tilt_angle(state.saved_rvec)
    
    # 🟢 2. Si no se ha calibrado pero el ArUco está en pantalla
    elif getattr(state, "aruco_detected", False) and state.last_rvec is not None:
        return MetricGeometry.compute_tilt_angle(state.last_rvec)
    
    # 🔴 3. Valor por defecto si no hay calibración ni ArUco
    return 0.0

def format_calibration_telemetry(rvec, tvec, is_calibrated=False):
    """
    Formatea rvec y tvec agregando etiquetas explicativas para la interfaz.
    """
    if rvec is me or tvec is None:
        return {
            "status": "No detectado" if not is_calibrated else "Calibrado (Guardado)",
            "tvec_explained": {"x_cm": 0.0, "y_cm": 0.0, "z_cm": 0.0},
            "rvec_explained": {"pitch_deg": 0.0, "yaw_deg": 0.0, "roll_deg": 0.0},
            "tilt_angle_deg": 0.0
        }

    # 🟢 1. Descomponer tvec (Traslación en cm)
    # Convertir a flotantes nativos
    tvec_flat = np.array(tvec).flatten()
    tvec_info = {
        "x_cm": round(float(tvec_flat[0]), 2),  # Izquierda (-) / Derecha (+)
        "y_cm": round(float(tvec_flat[1]), 2),  # Arriba (-) / Abajo (+)
        "z_cm": round(float(tvec_flat[2]), 2)   # Profundidad / Distancia lineal
    }

    # 🟢 2. Descomponer rvec (Rotación en grados)
    rvec_flat = np.array(rvec).flatten()
    rvec_deg = np.degrees(rvec_flat)
    
    rvec_info = {
        "pitch_deg": round(float(rvec_deg[0]), 1), # Inclinación vertical (Eje X)
        "yaw_deg":   round(float(rvec_deg[1]), 1), # Giro lateral (Eje Y)
        "roll_deg":  round(float(rvec_deg[2]), 1)  # Rotación plana (Eje Z)
    }

    # 🟢 3. Ángulo de inclinación global del plano
    tilt_angle = MetricGeometry.compute_tilt_angle(rvec)

    return {
        "tvec_explained": tvec_info,
        "rvec_explained": rvec_info,
        "tilt_angle_deg": tilt_angle
    }