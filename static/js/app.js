let currentProjectionMode = "2D";
let currentCameraSide = "FRONTAL";
let currentActiveTool = "DETECT";
let isObjectLocked = false;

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

window.changeSegMode = function(newMode) {
    fetch("/api/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: newMode })
    })
    .then(() => window.resetSelectionUI());
};

window.applyCalibrationAndReset = function() {
    const focal = document.getElementById("focalInput")?.value || "800";
    const size = document.getElementById("sizeInput")?.value || "12";
    const mode = document.getElementById("segModeSelect")?.value || "YOLO";

    fetch("/api/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            focal: String(focal),
            size: String(size),
            mode: mode
        })
    });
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
                document.getElementById("targetAngleVal").textContent = `${data.target.tilt_angle_deg ?? 0.0}°`;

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

setInterval(() => {
    fetch("/api/telemetry")
        .then(res => res.json())
        .then(t => {
            const camPosElem = document.getElementById("camPos3DVal");
            const planeZElem = document.getElementById("planeZ3DVal");
            const sideAutoElem = document.getElementById("cameraSideAutoVal");

            if (t.cam_pos_3d && camPosElem) {
                camPosElem.textContent = `X:${t.cam_pos_3d.x_cm}, Y:${t.cam_pos_3d.y_cm}, Z:${t.cam_pos_3d.z_cm} cm`;
            }

            if (t.plane_z_cm !== null && t.plane_z_cm !== undefined && planeZElem) {
                planeZElem.textContent = `${t.plane_z_cm} cm`;
            }

            if (t.camera_side_2d && sideAutoElem) {
                sideAutoElem.textContent = t.camera_side_2d;
            }

            // Gestión de disponibilidad del botón de la herramienta de pelota
            const btnBall = document.getElementById("toolBallBtn");
            if (btnBall) {
                if (t.locked) {
                    isObjectLocked = true;
                    btnBall.disabled = false;
                    btnBall.classList.remove("disabled");
                } else {
                    isObjectLocked = false;
                    btnBall.disabled = true;
                    btnBall.classList.add("disabled");
                    if (currentActiveTool === "PHYSICS") {
                        window.switchTool("DETECT");
                    }
                }
            }
        })
        .catch(() => {});
}, 150);

document.addEventListener("DOMContentLoaded", () => {
    fetch("/api/tool", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tool: "DETECT" })
    });
});