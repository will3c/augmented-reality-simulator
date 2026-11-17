let currentProjectionMode = "2D";
let currentCameraSide = "FRONTAL";
let currentActiveTool = "DETECT";
let isObjectLocked = false;

// 🟢 Variables globales con la calibración persistente
window.globalCalibration = {
    focal: 800,
    size: 12.0,
    tilt: 0.0,
    side: "FRONTAL",
    cam3D: { x: 0.0, y: 0.0, z: 0.0 },
    isCalibrated: false
};

// 🟢 Renderizar los valores del estado global en la interfaz de Calibración
window.renderCalibrationUI = function() {
    const cal = window.globalCalibration;
    
    const focalElem = document.getElementById("savedFocalVal");
    if (focalElem) focalElem.textContent = `${cal.focal} px`;

    const sizeElem = document.getElementById("savedSizeVal");
    if (sizeElem) sizeElem.textContent = `${Number(cal.size).toFixed(1)} cm`;

    const tiltElem = document.getElementById("savedTiltVal");
    if (tiltElem) {
        tiltElem.textContent = `${Number(cal.tilt).toFixed(1)}°`;
        tiltElem.style.color = ""; // Restablecer color predeterminado
    }

    const sideElem = document.getElementById("savedSideVal");
    if (sideElem) sideElem.textContent = cal.side;

    const cam3DElem = document.getElementById("savedCam3DVal");
    if (cam3DElem) {
        cam3DElem.textContent = `X:${cal.cam3D.x}, Y:${cal.cam3D.y}, Z:${cal.cam3D.z} cm`;
    }
};

window.switchTool = function(toolName) {
    if (toolName === "PHYSICS" && !isObjectLocked) {
        console.warn("[JS] No se puede activar Simulación Física sin un objeto bloqueado.");
        return;
    }

    currentActiveTool = toolName;
    console.log("[JS] Cambiando Herramienta a:", toolName);

    const btnDetect = document.getElementById("toolDetectBtn");
    const btnBall = document.getElementById("toolBallBtn");
    const physicsPanel = document.getElementById("physicsPanel");

    if (toolName === "PHYSICS") {
        btnBall.classList.add("active");
        btnDetect.classList.remove("active");
        if (physicsPanel) {
            physicsPanel.classList.remove("hidden");
            physicsPanel.style.display = "block";
        }
    } else {
        btnDetect.classList.add("active");
        btnBall.classList.remove("active");
        if (physicsPanel) {
            physicsPanel.classList.add("hidden");
            physicsPanel.style.display = "none";
        }
    }

    fetch("/api/tool", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tool: toolName })
    });
};

window.switchTab = function(targetTabId) {
    const tabs = ["tabCalibration", "tabAlgorithms", "tabSelectedObject"];
    tabs.forEach(tabId => {
        const content = document.getElementById(tabId);
        if (content) {
            if (tabId === targetTabId) {
                content.classList.remove("hidden");
                content.style.display = "block";
            } else {
                content.classList.add("hidden");
                content.style.display = "none";
            }
        }
    });

    const btns = document.querySelectorAll(".tab-btn");
    btns.forEach(btn => {
        if (btn.getAttribute("data-tab") === targetTabId) {
            btn.classList.add("active");
        } else {
            btn.classList.remove("active");
    }
    });
};

window.setProjectionMode = function(mode) {
    currentProjectionMode = mode;
    const btn2D = document.getElementById("btnMode2D");
    const btn3D = document.getElementById("btnMode3D");
    const panel2D = document.getElementById("panel2DControls");
    const panel3D = document.getElementById("panel3DControls");

    if (mode === "2D") {
        if (btn2D) btn2D.classList.add("active");
        if (btn3D) btn3D.classList.remove("active");
        if (panel2D) {
            panel2D.classList.remove("hidden");
            panel2D.style.display = "block";
        }
        if (panel3D) {
            panel3D.classList.add("hidden");
            panel3D.style.display = "none";
        }
    } else {
        if (btn3D) btn3D.classList.add("active");
        if (btn2D) btn2D.classList.remove("active");
        if (panel3D) {
            panel3D.classList.remove("hidden");
            panel3D.style.display = "block";
        }
        if (panel2D) {
            panel2D.classList.add("hidden");
            panel2D.style.display = "none";
        }
    }

    fetch("/api/projection", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ projection_mode: mode, camera_side: currentCameraSide })
    });
};

window.setCameraSide2D = function(side) {
    currentCameraSide = side;
    fetch("/api/projection", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ projection_mode: currentProjectionMode, camera_side: side })
    });
};

window.changeSegMode = function() {
    const mode = document.getElementById("segModeSelect")?.value || "YOLO";
    fetch("/api/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: mode })
    })
    .then(res => {
        if (!res.ok) throw new Error("Error al cambiar modo");
        return res.json();
    })
    .then(data => {
        console.log("[SegMode] Modo cambiado con éxito a:", data.mode);
        // 🟢 Limpiar solo la selección visual sin alterar window.globalCalibration
        window.resetSelectionUI();
    })
    .catch(err => console.error("[JS Error - changeSegMode]", err));
};

// Actualizar parámetros de calibración y guardarlos como valores predefinidos
window.applyCalibrationAndReset = function() {
    const focal = Number(document.getElementById("focalInput")?.value || 800);
    const size = Number(document.getElementById("sizeInput")?.value || 12);
    const mode = document.getElementById("segModeSelect")?.value || "YOLO";

    // 1. Guardar configuración básica (focal, tamaño marcador, modo segmentación)
    fetch("/api/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            focal: String(focal),
            size: String(size),
            mode: mode
        })
    })
    .then(res => res.json())
    .then(() => {
        // 🟢 2. LLAMAR AHORA SÍ A /api/calibrate PARA CONGELAR EL ESTADO (is_calibrated = True)
        return fetch("/api/calibrate", { method: "POST" });
    })
    .then(res => res.json())
    .then(calibData => {
        if (calibData.status === "success" || calibData.is_calibrated) {
            console.log("%c✓ Calibración ejecutada y congelada con éxito:", "color: green; font-weight: bold;", calibData);
        } else {
            console.warn("⚠️ Advertencia al calibrar:", calibData.message || "Aruco no detectado en el instante de hacer clic");
        }
        // 3. Actualizar la telemetría una vez para reflejar los valores congelados en pantalla
        return window.updateTelemetry();
    })
    .then(() => {
        window.resetSelectionUI();
    })
    .catch(err => console.error("[JS Error - Apply Calibration]", err));
};

window.updatePhysicsParams = function() {
    const g = document.getElementById("gravityInput")?.value || "980";
    const rest = document.getElementById("restitutionInput")?.value || "0.75";

    fetch("/api/physics/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ gravity: parseFloat(g), restitution: parseFloat(rest) })
    });
};

window.resetPhysicsBall = function() {
    fetch("/api/tool", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tool: "PHYSICS" })
    });
};

window.unlockObject = function() {
    fetch("/api/unlock", { method: "POST" })
        .then(() => window.resetSelectionUI());
};

window.resetSelectionUI = function() {
    fetch("/api/unlock", { method: "POST" }).catch(() => {});

    isObjectLocked = false;
    window.switchTool("DETECT");

    const btnBall = document.getElementById("toolBallBtn");
    if (btnBall) {
        btnBall.disabled = true;
        btnBall.classList.add("disabled");
    }

    const status = document.getElementById("targetStatusVal");
    if (status) {
        status.textContent = "Buscando objeto...";
        status.style.color = "#3fb950";
    }

    // Limpia únicamente los campos del objeto seleccionado
    document.getElementById("targetNameVal").textContent = "Ninguno";
    document.getElementById("targetWidthVal").textContent = "-- cm";
    document.getElementById("targetHeightVal").textContent = "-- cm";
    document.getElementById("targetDepthVal").textContent = "-- cm";
    document.getElementById("targetAngleVal").textContent = "--°";

    document.getElementById("compWVal").textContent = "--";
    document.getElementById("compHVal").textContent = "--";
    document.getElementById("compLVal").textContent = "--";
};

window.onVideoClick = function(evt) {
    const videoFeed = document.getElementById("videoFeed");
    if (!videoFeed) return;

    const rect = videoFeed.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    const natW = videoFeed.naturalWidth || 640;
    const natH = videoFeed.naturalHeight || 480;
    const videoAspect = natW / natH;
    const elemAspect = rect.width / rect.height;

    let renderW = rect.width;
    let renderH = rect.height;
    let offsetX = 0;
    let offsetY = 0;

    if (elemAspect > videoAspect) {
        renderW = rect.height * videoAspect;
        offsetX = (rect.width - renderW) / 2.0;
    } else {
        renderH = rect.width / videoAspect;
        offsetY = (rect.height - renderH) / 2.0;
    }

    const clickX = evt.clientX - rect.left - offsetX;
    const clickY = evt.clientY - rect.top - offsetY;

    const x_ratio = Math.max(0.0, Math.min(1.0, clickX / renderW));
    const y_ratio = Math.max(0.0, Math.min(1.0, clickY / renderH));

    if (currentActiveTool === "PHYSICS") {
        // Lanzamiento interactivo de la pelota en modo físico
        fetch("/api/physics/drop", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ x_ratio: x_ratio, y_ratio: y_ratio })
        });
    } else {
        // Selección de objeto en modo detección
        fetch("/api/select", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ x_ratio: x_ratio, y_ratio: y_ratio })
        })
        .then(res => res.json())
        .then(data => {
            if (data && data.locked && data.target) {
                isObjectLocked = true;
                
                // Activar el botón de la pelota
                const btnBall = document.getElementById("toolBallBtn");
                if (btnBall) {
                    btnBall.disabled = false;
                    btnBall.classList.remove("disabled");
                }

                const status = document.getElementById("targetStatusVal");
                if (status) {
                    status.textContent = "🔒 FIJADO Y BLOQUEADO";
                    status.style.color = "#f85149";
                }

                document.getElementById("targetNameVal").textContent = data.target.name || "Objeto";
                document.getElementById("targetWidthVal").textContent = `${data.target.w_cm ?? '--'} ${data.target.unit || 'cm'}`;
                document.getElementById("targetHeightVal").textContent = `${data.target.h_cm ?? '--'} ${data.target.unit || 'cm'}`;
                document.getElementById("targetDepthVal").textContent = data.target.z_plane_cm ? `${data.target.z_plane_cm} cm` : "-- cm";
                
                // Obtener el valor del ángulo (de target o de la raíz del objeto)
                const tiltVal = data.target.tilt_angle_deg ?? data.tilt_angle_deg ?? 0.0;
                document.getElementById("targetAngleVal").textContent = `${tiltVal}°`;

                // 🟢 Actualizar el ángulo en la pestaña de Calibración
                const savedTilt = document.getElementById("savedTiltVal");
                if (savedTilt) {
                    savedTilt.textContent = `${tiltVal}°`;
                }

                if (data.comparison) {
                    document.getElementById("compWVal").textContent = data.comparison.ancho;
                    document.getElementById("compHVal").textContent = data.comparison.alto;
                    document.getElementById("compLVal").textContent = data.comparison.largo;
                }

                window.switchTab("tabSelectedObject");
            } else {
                window.resetSelectionUI();
            }
        });
    }
};

// 🟢 Consulta /api/telemetry, guarda en globalCalibration y refresca la UI
window.updateTelemetry = function() {
    return fetch("/api/telemetry")
        .then(res => res.json())
        .then(t => {
            // 🟢 Leer la propiedad enviada desde FastAPI
            const isArucoDetected = Boolean(t.aruco_detected);
            window.globalCalibration.isCalibrated = t.is_calibrated ?? false;

            if (isArucoDetected) {
                // 🟢 Si el ArUco es visible, actualizamos la calibración global
                if (t.focal_length_px) window.globalCalibration.focal = t.focal_length_px;
                if (t.marker_size_cm) window.globalCalibration.size = t.marker_size_cm;
                window.globalCalibration.tilt = t.tilt_angle_deg ?? 0.0;
                window.globalCalibration.side = t.camera_side || "FRONTAL";
                
                if (t.cam_pos_3d) {
                    window.globalCalibration.cam3D = {
                        x: t.cam_pos_3d.x_cm ?? 0,
                        y: t.cam_pos_3d.y_cm ?? 0,
                        z: t.cam_pos_3d.z_cm ?? 0
                    };
                }
                window.globalCalibration.isCalibrated = true;

                // Actualizar interfaz normal
                window.renderCalibrationUI();
            } else {
                // 🔴 Si NO hay marcador ArUco frente a la cámara
                const savedTiltElem = document.getElementById("savedTiltVal");
                if (savedTiltElem) {
                    savedTiltElem.textContent = "⚠️ NO CALIBRADO (Sin ArUco)";
                    savedTiltElem.style.color = "#f85149"; // Rojo
                }
            }

            // Retornar el booleano para encadenar promesas
            return isArucoDetected;
        })
        .catch(err => {
            console.error("[JS Error - Telemetry]", err);
            return false;
        });
};

document.addEventListener("DOMContentLoaded", () => {
    fetch("/api/tool", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tool: "DETECT" })
    });
});