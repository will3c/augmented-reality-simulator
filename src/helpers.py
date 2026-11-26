import numpy as np
from src.geometry import MetricGeometry

def to_scalar(val):
    """
    Convierte de forma segura cualquier objeto (escalares o arreglos NumPy 1D/2D) 
    a un float nativo de Python.
    """
    if val is None:
        return None
    
    # Si ya es un tipo numérico nativo de Python o NumPy
    if isinstance(val, (int, float, np.number)):
        return float(val)

    # En vectores de pose, Z es la tercera componente; un arreglo de un valor
    # sigue representando un escalar.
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
    """
    Extrae de forma segura un valor flotante escalar de Z o cualquier número/arreglo.
    """
    if val is None:
        return None
    
    # Si ya es un número flotante o entero
    if isinstance(val, (int, float, np.number)):
        return float(val)

    # Si es lista o tupla
    if isinstance(val, (list, tuple)):
        return float(val[-1]) if len(val) > 0 else None

    # Si es un arreglo de NumPy (1D, 2D, tvec [x, y, z])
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

    # 🟢 1. Si está calibrado, retornar SIEMPRE los vectores guardados y la Z en cm
    if getattr(state, "is_calibrated", False) and getattr(state, "saved_rvec", None) is not None:
        rvec = state.saved_rvec
        tvec = state.saved_tvec
        
        raw_z = getattr(state, "saved_plane_z", None)
        if raw_z is None and tvec is not None:
            raw_z = extract_z(tvec)
            
        # Convertir a cm si viene en metros (< 10)
        depth_z = (raw_z * 100.0 if raw_z < 10.0 else raw_z) if raw_z is not None else 90.0
        return focal, depth_z, rvec, tvec

    # 🟢 2. Si NO está calibrado pero detecta ArUco en vivo
    elif getattr(state, "aruco_detected", False) and getattr(state, "last_rvec", None) is not None:
        rvec = state.last_rvec
        tvec = state.last_tvec
        raw_z = extract_z(state.last_valid_depth_z or tvec)
        depth_z = (raw_z * 100.0 if raw_z < 10.0 else raw_z) if raw_z is not None else 90.0
        return focal, depth_z, rvec, tvec

    # 🟢 3. Fallback
    else:
        raw_z = extract_z(getattr(state, "last_valid_depth_z", None))
        depth_z = (raw_z * 100.0 if raw_z < 10.0 else raw_z) if raw_z is not None else 90.0
        return focal, depth_z, None, None

def get_fixed_tilt_angle(state) -> float:
    """
    Retorna el ángulo de inclinación fijo de la calibración si existe.
    Si no se ha calibrado pero hay un ArUco visible, usa la pose en vivo.
    """
    # 🟢 1. Si ya se calibró, se mantiene FIJO con la pose guardada
    if getattr(state, "is_calibrated", False) and getattr(state, "saved_rvec", None) is not None:
        return MetricGeometry.compute_camera_tilt_from_table(
            state.saved_rvec,
            getattr(state, "saved_camera_side", None),
        )
    
    # 🟢 2. Si no se ha calibrado pero el ArUco está en pantalla
    elif getattr(state, "aruco_detected", False) and state.last_rvec is not None:
        camera_side = MetricGeometry.detect_camera_side_auto(state.last_rvec)
        return MetricGeometry.compute_camera_tilt_from_table(state.last_rvec, camera_side)
    
    # 🔴 3. Valor por defecto si no hay calibración ni ArUco
    return 0.0

def format_calibration_telemetry(rvec, tvec, is_calibrated=False):
    """
    Formatea rvec y tvec agregando etiquetas explicativas para la interfaz.
    """
    if rvec is me or tvec is None:
        return {
            "status": "Marqueur non détecté" if not is_calibrated else "Calibrage enregistré",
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
    tilt_angle = MetricGeometry.compute_camera_tilt_from_table(
        rvec,
        MetricGeometry.detect_camera_side_auto(rvec),
    )

    return {
        "tvec_explained": tvec_info,
        "rvec_explained": rvec_info,
        "tilt_angle_deg": tilt_angle
    }