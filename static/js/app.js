let currentProjectionMode = "2D";
let currentCameraSide = "FRONTAL";
let currentActiveTool = "DETECT";
let isObjectLocked = false;
let calibrationActionVersion = 0;

window.globalCalibration = {
    focal: 800,
    size: 12.0,
    tilt: 0.0,
    side: "FRONTAL",
    cam3D: { x: 0.0, y: 0.0, z: 0.0 },
    isCalibrated: false,
    isTracking: false
};

window.MathJax = {
    tex: {
        inlineMath: [['$', '$'], ['\\(', '\\)']],
        displayMath: [['$$', '$$'], ['\\[', '\\]']]
    },
    options: {
        skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre']
    },
    svg: {
        fontCache: 'global'
    }
};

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
    const sideLabels = {
        FRONTAL: "FRONTALE",
        TOP: "SUPÉRIEURE",
        RIGHT: "DROITE",
        LEFT: "GAUCHE"
    };
    if (sideElem) sideElem.textContent = sideLabels[cal.side] || cal.side;

    const calibrationTitle = document.getElementById("calibrationStateTitle");
    if (calibrationTitle) {
        calibrationTitle.textContent = cal.isTracking
            ? "📡 Calibration en direct"
            : cal.isCalibrated
                ? "📌 Calibration mémorisée"
                : "📌 Valeurs de calibration";
    }

    const calibrationButton = document.getElementById("applyConfigBtn");
    if (calibrationButton) {
        calibrationButton.textContent = cal.isTracking
            ? "⏹ Terminer la calibration"
            : "▶️ Démarrer la calibration";
    }
};

window.switchTool = function(toolName) {
    if (toolName === "PHYSICS" && !isObjectLocked) {
        console.warn("[JS] Impossible d’activer la simulation physique sans objet verrouillé.");
        return;
    }

    currentActiveTool = toolName;
    console.log("[JS] Outil sélectionné :", toolName);

    const btnDetect = document.getElementById("toolDetectBtn");
    const btnBall = document.getElementById("toolBallBtn");
    const simulationPanel = document.getElementById("simulationPanel");
    const detectionPanel = document.getElementById("detectionPanel");
    if (toolName === "PHYSICS") {
        btnBall.classList.add("active");
        btnDetect.classList.remove("active");
        if (simulationPanel) {
            simulationPanel.classList.remove("hidden");
            detectionPanel.classList.add("hidden");
            simulationPanel.style.display = "block";
        }
    } else {
        btnDetect.classList.add("active");
        btnBall.classList.remove("active");
        if (simulationPanel) {
            simulationPanel.classList.add("hidden");
            detectionPanel.classList.remove("hidden");
            simulationPanel.style.display = "none";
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
    const selectedMode = document.getElementById("segModeSelect")?.value || "YOLO";
    const otsuContainer = document.getElementById('otsuPreviewContainer');
    const otsuFeedImg = document.getElementById('otsuFeed');

    if (selectedMode === 'OTSU') {
        // Afficher l'aperçu du masque binaire et réactiver le flux image
        otsuContainer.style.display = 'block';
        otsuFeedImg.src = "/otsu_feed?" + new Date().getTime(); // Force le rafraîchissement
    } else {
        // Masquer l'aperçu si le mode ML (YOLO) est sélectionné
        otsuContainer.style.display = 'none';
        otsuFeedImg.src = ""; // Libère le flux d'image
    }

    fetch("/api/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: selectedMode })
    })
    .then(res => {
        if (!res.ok) throw new Error("Erreur lors du changement de mode.");
        return res.json();
    })
    .then(data => {
        console.log(`Le mode de détection a changé pour : ${selectedMode}`);
        window.resetSelectionUI();
    })
    .catch(err => console.error("[Erreur lors du changement de mode]", err));
};

window.applyCalibrationAndReset = async function() {
    calibrationActionVersion += 1;
    const calibrationButton = document.getElementById("applyConfigBtn");
    const calibrationFeedback = document.getElementById("calibrationFeedback");
    if (calibrationButton) calibrationButton.disabled = true;
    if (calibrationFeedback) {
        calibrationFeedback.hidden = true;
        calibrationFeedback.textContent = "";
    }

    try {
        if (!window.globalCalibration.isTracking) {
            const focal = Number(document.getElementById("focalInput")?.value || 800);
            const size = Number(document.getElementById("sizeInput")?.value || 12);
            const mode = document.getElementById("segModeSelect")?.value || "YOLO";
            const configResponse = await fetch("/api/config", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ focal: String(focal), size: String(size), mode })
            });
            const configData = await configResponse.json();
            if (!configResponse.ok) {
                throw new Error(configData.message || "Impossible d’appliquer la configuration caméra.");
            }
        }

        const response = await fetch("/api/calibrate", { method: "POST" });
        const calibrationData = await response.json();
        if (!response.ok) {
            throw new Error(calibrationData.message || "Impossible de terminer la calibration.");
        }

        window.globalCalibration.isTracking = Boolean(calibrationData.calibration_running);
        window.globalCalibration.isCalibrated = Boolean(calibrationData.is_calibrated);
        window.renderCalibrationUI();
        await updateStateView();

        if (calibrationData.status === "tracking") {
            window.resetSelectionUI();
        }
    } catch (error) {
        console.error("[Erreur de calibration]", error);
        if (calibrationFeedback) {
            calibrationFeedback.textContent = error.message || String(error);
            calibrationFeedback.style.color = "#f85149";
            calibrationFeedback.hidden = false;
        }
    } finally {
        if (calibrationButton) calibrationButton.disabled = false;
    }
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

window.switchTelemetryTable = function(targetTableId) {
    document.querySelectorAll(".telemetry-data-table").forEach(table => {
        const isActive = table.id === targetTableId;
        table.classList.toggle("active", isActive);
        table.hidden = !isActive;
    });

    document.querySelectorAll(".telemetry-table-tab").forEach(button => {
        const isActive = button.dataset.table === targetTableId;
        button.classList.toggle("active", isActive);
        button.setAttribute("aria-selected", String(isActive));
    });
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
        status.textContent = "Recherche d’un objet…";
        status.style.color = "#3fb950";
    }

    // Efface uniquement les champs de l’objet sélectionné.
    document.getElementById("targetNameVal").textContent = "Aucun";
    document.getElementById("targetWidthVal").textContent = "-- cm";
    document.getElementById("targetHeightVal").textContent = "-- cm";
    document.getElementById("targetDepthVal").textContent = "-- cm";
    document.getElementById("targetDistanceVal").textContent = "-- cm";
    document.getElementById("targetAngleVal").textContent = "--°";
    document.getElementById("ballHeightInput").value = "15";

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
        // Lancement interactif de la balle en mode physique.
        const heightInput = document.getElementById("ballHeightInput");
        const heightCm = heightInput.value.trim() === "" ? null : Number(heightInput.value);
        fetch("/api/physics/drop", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                x_ratio: x_ratio,
                y_ratio: y_ratio,
                height_cm: heightCm !== null && Number.isFinite(heightCm) ? heightCm : null
            })
        });
    } else {
        // Sélection d’un objet en mode détection.
        fetch("/api/select", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ x_ratio: x_ratio, y_ratio: y_ratio })
        })
        .then(res => res.json())
        .then(data => {
            if (data && data.locked && data.target) {
                isObjectLocked = true;
                
                // Active le bouton de simulation de la balle.
                const btnBall = document.getElementById("toolBallBtn");
                if (btnBall) {
                    btnBall.disabled = false;
                    btnBall.classList.remove("disabled");
                }

                const status = document.getElementById("targetStatusVal");
                if (status) {
                    status.textContent = "🔒 Objet verrouillé";
                    status.style.color = "#f85149";
                }

                document.getElementById("targetNameVal").textContent = data.target.name || "Objet";
                document.getElementById("targetWidthVal").textContent = `${data.target.w_cm ?? '--'} ${data.target.unit || 'cm'}`;
                document.getElementById("targetHeightVal").textContent = `${data.target.h_cm ?? '--'} ${data.target.unit || 'cm'}`;
                const ballHeightInput = document.getElementById("ballHeightInput");
                const estimatedObjectHeight = Number(data.target.h_cm);
                ballHeightInput.value =
                    data.target.unit === "cm" && Number.isFinite(estimatedObjectHeight) && estimatedObjectHeight > 0
                        ? estimatedObjectHeight.toFixed(1)
                        : "15";
                const targetDepth = data.target.depth_cm;
                const targetDistance = data.target.distance_cm;
                document.getElementById("targetDepthVal").textContent =
                    targetDepth != null ? `${Number(targetDepth).toFixed(1)} cm` : "-- cm";
                document.getElementById("targetDistanceVal").textContent =
                    targetDistance != null ? `${Number(targetDistance).toFixed(1)} cm` : "-- cm";
                
                // Récupère l’angle depuis la cible ou la réponse principale.
                const tiltVal = data.target.tilt_angle_deg ?? data.tilt_angle_deg ?? 0.0;
                document.getElementById("targetAngleVal").textContent = `${tiltVal}°`;

                // Met à jour l’angle dans l’onglet de calibration.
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

/**
 * Synchronisation en temps réel des structures camera, obstacle et ball.
 * Les données de calibration sont aussi fournies par /api/camera/state.
 */

setInterval(updateStateView, 2000);

async function updateStateView() {
    const requestVersion = calibrationActionVersion;
    try {
        const response = await fetch('/api/camera/state');
        const data = await response.json();
        if (requestVersion !== calibrationActionVersion) return;

        const cam = data.camera;
        const obj = data.obstacle;
        const ball = data.ball;

        if (typeof cam.is_calibrated === "boolean") {
            window.globalCalibration.isCalibrated = cam.is_calibrated;
        }
        if (typeof cam.calibration_running === "boolean") {
            window.globalCalibration.isTracking = cam.calibration_running;
        }
        window.globalCalibration.focal = cam.focal_length_px ?? cam.fx;
        window.globalCalibration.size = cam.marker_size_cm ?? cam.marker_size;
        window.globalCalibration.tilt = cam.tilt_angle_deg ?? 0;
        window.globalCalibration.side = cam.camera_side || "FRONTAL";
        if (cam.cam_pos_3d) {
            window.globalCalibration.cam3D = {
                x: cam.cam_pos_3d.x_cm ?? 0,
                y: cam.cam_pos_3d.y_cm ?? 0,
                z: cam.cam_pos_3d.z_cm ?? 0
            };
        }
        window.renderCalibrationUI();

        // 1. Colonne 1 : Modèle Sténopé & PnP (camera)
        const cameraStatusLabels = {
            SEARCHING: "Recherche du marqueur",
            ACTIVE: "Pose active",
            LOST: "Marqueur perdu"
        };
        const calibrationStatus = cam.calibration_running
            ? { label: "Calibration en cours", className: "calibrating" }
            : cam.is_calibrated
                ? { label: "Calibrée", className: "calibrated" }
                : { label: "Non calibrée", className: "not-calibrated" };
        const calibrationStatusElement = document.getElementById("calibrationStatus");
        calibrationStatusElement.innerText = calibrationStatus.label;
        calibrationStatusElement.classList.remove("calibrated", "calibrating", "not-calibrated");
        calibrationStatusElement.classList.add(calibrationStatus.className);
        document.getElementById("camPoseValid").innerText = cam.valid ? "Oui" : "Non";
        document.getElementById("arucoDetectionStatus").innerText = cam.aruco_detected ? "Oui" : "Non";
        document.getElementById('pnpStatus').innerText = cameraStatusLabels[cam.status] || cam.status;
        document.getElementById('camZ').innerText = `${cam.z_depth.toFixed(2)} cm`;
        document.getElementById("camFocalCalibration").innerText = `${Number(cam.focal_length_px ?? cam.fx).toFixed(1)} px`;
        document.getElementById('camFocal').innerText = `(${cam.fx.toFixed(1)}, ${cam.fy.toFixed(1)}) px`;
        document.getElementById("camPrincipalPoint").innerText = `(${cam.cx.toFixed(1)}, ${cam.cy.toFixed(1)}) px`;
        document.getElementById("camMarkerSize").innerText = `${Number(cam.marker_size_cm ?? cam.marker_size).toFixed(1)} cm`;
        document.getElementById("camTilt").innerText = `${Number(cam.tilt_angle_deg ?? 0).toFixed(1)}°`;
        const cameraSideLabels = {
            FRONTAL: "FRONTALE",
            TOP: "SUPÉRIEURE",
            RIGHT: "DROITE",
            LEFT: "GAUCHE"
        };
        document.getElementById("camSide").innerText = cameraSideLabels[cam.camera_side] || cam.camera_side;
        const cameraPosition = cam.cam_pos_3d;
        document.getElementById("camPosition").innerText = cameraPosition
            ? `(${cameraPosition.x_cm.toFixed(1)}, ${cameraPosition.y_cm.toFixed(1)}, ${cameraPosition.z_cm.toFixed(1)}) cm`
            : "-- cm";
        document.getElementById('camTvec').innerText = `(${cam.tvec[0].toFixed(1)}, ${cam.tvec[1].toFixed(1)}, ${cam.tvec[2].toFixed(1)}) cm`;
        document.getElementById('camRvec').innerText = `(${cam.rvec[0].toFixed(2)}, ${cam.rvec[1].toFixed(2)}, ${cam.rvec[2].toFixed(2)}) rad`;
        document.getElementById("camRotationMatrix").innerText = Array.isArray(cam.R_matrix)
            ? cam.R_matrix.map(row => `(${row.map(value => Number(value).toFixed(3)).join(", ")})`).join(" ")
            : "--";

        // 2. Colonne 2 : Binarisation & Contours (obstacle)
        document.getElementById('objId').innerText = `#${obj.selected_id}`;
        document.getElementById('objUV').innerText = `(${obj.center_uv[0]}, ${obj.center_uv[1]})`;
        document.getElementById('objArea').innerText = obj.area_px.toFixed(0);
        document.getElementById('objNormal').innerText = `(${obj.normal_vec[0].toFixed(3)}, ${obj.normal_vec[1].toFixed(3)})`;
        document.getElementById('objMode').innerText = obj.detection_mode;

        // 3. Colonne 3 : Simulation Corps Rigide (ball)
        document.getElementById('ballState').innerText = ball.is_moving ? "En vol (Euler)" : "Au repos / à l’impact";
        document.getElementById('ballPos').innerText = `(${ball.pos_3d[0].toFixed(1)}, ${ball.pos_3d[1].toFixed(1)}, ${ball.pos_3d[2].toFixed(1)})`;
        document.getElementById('ballVel').innerText = `(${ball.vel_3d[0].toFixed(1)}, ${ball.vel_3d[1].toFixed(1)}, ${ball.vel_3d[2].toFixed(1)})`;
        document.getElementById('ballMaterial').innerText = `${ball.material} (e=${ball.e_restitution}, μ=${ball.mu_friction})`;

    } catch (error) {
        console.error("[SYS840] Erreur lors de la mise à jour de l’état :", error);
    }
}

document.addEventListener("DOMContentLoaded", () => {
    updateStateView();
    fetch("/api/tool", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tool: "DETECT" })
    });
});