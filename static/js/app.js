let currentProjectionMode = "2D";
let currentCameraSide = "FRONTAL";
let currentActiveTool = "DETECT";
let isObjectLocked = false;
let calibrationActionVersion = 0;
let latestArucoDepthCm = null;
let clientCameraStream = null;
let clientCameraUploadCanvas = null;
let clientCameraUploadTimer = null;

function formatNumber(value, digits = 1) {
    return new Intl.NumberFormat("fr-CA", {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits
    }).format(Number(value));
}

function formatTelemetryValue(value) {
    return String(value).replace(/(\d)\.(\d)/g, "$1,$2");
}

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
    const calibrationComplete = Boolean(cal.isCalibrated);
    const systemStatus = document.getElementById("systemStatus");
    if (systemStatus) {
        systemStatus.textContent = cal.isTracking
            ? "Calibration en cours"
            : calibrationComplete
                ? "Système calibré"
                : "Calibration requise";
    }
    
    const focalElem = document.getElementById("savedFocalVal");
    if (focalElem) focalElem.textContent = `${formatNumber(cal.focal, 0)} px`;

    const sizeElem = document.getElementById("savedSizeVal");
    if (sizeElem) sizeElem.textContent = `${formatNumber(cal.size)} cm`;

    const tiltElem = document.getElementById("savedTiltVal");
    if (tiltElem) {
        tiltElem.textContent = `${formatNumber(cal.tilt)}°`;
        tiltElem.style.color = "";
    }

    const sideElem = document.getElementById("savedSideVal");
    const sideLabels = {
        FRONTAL: "DE FACE",
        TOP: "DU DESSUS",
        RIGHT: "À DROITE",
        LEFT: "À GAUCHE"
    };
    if (sideElem) sideElem.textContent = sideLabels[cal.side] || cal.side;

    const calibrationTitle = document.getElementById("calibrationStateTitle");
    if (calibrationTitle) {
        calibrationTitle.textContent = cal.isTracking
            ? "📡 Calibration en cours"
            : cal.isCalibrated
                ? "📌 Calibration enregistrée"
                : "📌 Paramètres de calibration";
    }

    const calibrationButton = document.getElementById("applyConfigBtn");
    if (calibrationButton) {
        calibrationButton.textContent = cal.isTracking
            ? "⏹ Terminer la calibration"
            : calibrationComplete
                ? "▶️ Recommencer la calibration"
                : "▶️ Démarrer la calibration";
    }

    const detectionButton = document.getElementById("toolDetectBtn");
    if (detectionButton) {
        detectionButton.disabled = !calibrationComplete;
        detectionButton.classList.toggle("disabled", !calibrationComplete);
        detectionButton.title = calibrationComplete
            ? ""
            : "Terminez la calibration pour activer la détection.";
    }

    const physicsButton = document.getElementById("toolBallBtn");
    if (physicsButton) {
        physicsButton.disabled = !calibrationComplete || !isObjectLocked;
        physicsButton.classList.toggle(
            "disabled",
            !calibrationComplete || !isObjectLocked
        );
        physicsButton.title = !calibrationComplete
            ? "Terminez la calibration pour activer la simulation."
            : isObjectLocked
                ? ""
                : "Sélectionnez un objet avant de lancer la simulation.";
    }

    document.querySelectorAll(
        "#tabBtnAlgo, #tabBtnSelect, #btnMode2D, #btnMode3D, "
        + "#gravityInput, #initialSpeedInput, #launchAngleInput, "
        + "#restitutionInput, #cameraDepthInput, "
        + "#objectHeightInput, #ballMaterialSelect, #ballRoughnessInput, "
        + "#prismVisibleInput, #physicsPanel button:not(#resetPhysicsBallBtn)"
    ).forEach(control => {
        control.disabled = !calibrationComplete;
    });

    [
        "ballMaterialSelect",
        "ballRoughnessInput",
        "restitutionInput",
        "prismVisibleInput",
    ].forEach(id => {
        const control = document.getElementById(id);
        if (control) {
            control.disabled =
                !calibrationComplete
                || currentProjectionMode !== "3D"
                || !isObjectLocked;
        }
    });

    if (!calibrationComplete) {
        ["objectWidth3DInput", "objectDepth3DInput"].forEach(id => {
            const input = document.getElementById(id);
            if (input) input.disabled = true;
        });
    }

    const segmentationSelect = document.getElementById("segModeSelect");
    if (segmentationSelect) {
        segmentationSelect.disabled = !calibrationComplete;
    }

    const detectionAvailability = document.getElementById("detectionAvailability");
    if (detectionAvailability) {
        detectionAvailability.hidden = calibrationComplete;
    }

    const calibrationGateStatus = document.getElementById("calibrationGateStatus");
    if (calibrationGateStatus) {
        calibrationGateStatus.textContent = cal.isTracking
            ? "Détectez le marqueur ArUco, puis terminez la calibration pour déverrouiller les autres commandes."
            : calibrationComplete
                ? "Calibration terminée. Les commandes de détection et de simulation sont déverrouillées."
                : "Terminez la calibration pour déverrouiller les commandes de détection et de simulation.";
        calibrationGateStatus.hidden = calibrationComplete;
    }
};

window.switchTool = function(toolName) {
    if (toolName === "PHYSICS" && !window.globalCalibration.isCalibrated) {
        return;
    }
    if (toolName === "PHYSICS" && !isObjectLocked) {
        console.warn("[JS] Sélectionnez un objet avant d’activer la simulation.");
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
    if (
        !window.globalCalibration.isCalibrated
        && targetTabId !== "tabCalibration"
    ) {
        return;
    }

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
    if (
        !window.globalCalibration.isCalibrated
        || !["2D", "3D"].includes(mode)
    ) {
        return;
    }

    const previousMode = currentProjectionMode;
    currentProjectionMode = mode;
    const btn2D = document.getElementById("btnMode2D");
    const btn3D = document.getElementById("btnMode3D");
    const threeDTabs = document.getElementById("projection3DTabs");
    const prismPanel = document.getElementById("panel3DPrism");
    const ballPanel = document.getElementById("panel3DBall");

    if (mode === "3D") {
        syncArucoDepthInput(latestArucoDepthCm);
    }

    if (mode === "2D") {
        if (btn2D) btn2D.classList.add("active");
        if (btn3D) btn3D.classList.remove("active");
        if (threeDTabs) threeDTabs.hidden = true;
        if (prismPanel) prismPanel.hidden = true;
        if (ballPanel) ballPanel.hidden = true;
    } else {
        if (btn3D) btn3D.classList.add("active");
        if (btn2D) btn2D.classList.remove("active");
        if (threeDTabs) threeDTabs.hidden = false;
        window.switch3DTab("panel3DPrism");
    }

    window.renderCalibrationUI();
    fetch("/api/projection", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ projection_mode: mode, camera_side: currentCameraSide })
    })
        .then(async response => {
            const data = await response.json();
            if (!response.ok || data.status === "error") {
                throw new Error(data.message || "Impossible de modifier le mode de projection.");
            }
        })
        .catch(error => {
            const status = document.getElementById("physicsDropStatus");
            status.textContent = `Erreur : ${error.message}`;
            status.style.color = "#f85149";
            console.error("[Erreur lors du changement de mode de projection]", error);
            if (previousMode !== mode) {
                currentProjectionMode = previousMode;
                window.setProjectionMode(previousMode);
            }
        });
};

window.switch3DTab = function(targetPanelId) {
    if (
        !window.globalCalibration.isCalibrated
        || currentProjectionMode !== "3D"
        || !["panel3DPrism", "panel3DBall"].includes(targetPanelId)
    ) {
        return;
    }

    const selectedButtonId =
        targetPanelId === "panel3DPrism" ? "tabBtnPrism3D" : "tabBtnBall3D";
    ["panel3DPrism", "panel3DBall"].forEach(panelId => {
        const panel = document.getElementById(panelId);
        if (panel) {
            const hidden = panelId !== targetPanelId;
            panel.hidden = hidden;
            panel.classList.toggle("hidden", hidden);
        }
    });
    ["tabBtnPrism3D", "tabBtnBall3D"].forEach(buttonId => {
        const button = document.getElementById(buttonId);
        if (!button) return;
        const selected = buttonId === selectedButtonId;
        button.classList.toggle("active", selected);
        button.setAttribute("aria-selected", String(selected));
    });
};

window.markCameraDepthEdited = function() {
    const input = document.getElementById("cameraDepthInput");
    input.dataset.manuallyEdited = "true";
    const status = document.getElementById("cameraDepthStatus");
    status.textContent = "La profondeur saisie servira à calculer la position 3D du clic.";
    status.style.color = "";
};

function syncArucoDepthInput(depthCm) {
    const input = document.getElementById("cameraDepthInput");
    const status = document.getElementById("cameraDepthStatus");
    const depth = Number(depthCm);
    latestArucoDepthCm =
        Number.isFinite(depth) && depth > 0 && depth <= 500 ? depth : null;

    if (input.dataset.manuallyEdited === "true") {
        return;
    }
    if (latestArucoDepthCm === null) {
        input.value = "";
        status.textContent = "Aucune profondeur ArUco disponible. Détectez ou calibrez le marqueur, ou saisissez une profondeur.";
        status.style.color = "";
        return;
    }

    input.value = latestArucoDepthCm.toFixed(1);
    status.textContent = "Valeur par défaut : profondeur Z mesurée par rapport au marqueur ArUco.";
    status.style.color = "";
}

window.updateObjectHeight = function() {
    const input = document.getElementById("objectHeightInput");
    const status = document.getElementById("objectHeightStatus");
    const rawHeight = input.value.trim();
    const heightCm = rawHeight === "" ? NaN : Number(rawHeight);

    if (!isObjectLocked || currentProjectionMode !== "3D") {
        return;
    }
    if (!Number.isFinite(heightCm) || heightCm < 0 || heightCm > 500) {
        input.setCustomValidity("Saisissez une hauteur entre 0 et 500 cm.");
        input.reportValidity();
        status.textContent = "Hauteur invalide : saisissez une valeur de 0 à 500 cm.";
        status.style.color = "#f85149";
        return;
    }

    input.setCustomValidity("");
    status.textContent = "Mise à jour de la hauteur du prisme…";
    status.style.color = "";
    fetch("/api/physics/object-height", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ height_cm: heightCm })
    })
        .then(async response => {
            const data = await response.json();
            if (!response.ok || data.status === "error") {
                throw new Error(data.message || "Impossible de mettre à jour la hauteur.");
            }
            return data;
        })
        .then(data => {
            status.textContent = `Hauteur du prisme : ${formatNumber(data.height_cm)} cm`;
            status.style.color = "#3fb950";
        })
        .catch(error => {
            status.textContent = `Erreur : ${error.message}`;
            status.style.color = "#f85149";
            console.error("[Erreur lors de la mise à jour de la hauteur de l’objet]", error);
        });
};

window.updateObjectFootprint = function() {
    const widthInput = document.getElementById("objectWidth3DInput");
    const depthInput = document.getElementById("objectDepth3DInput");
    const status = document.getElementById("objectFootprintStatus");
    const widthCm = Number(widthInput.value);
    const depthCm = Number(depthInput.value);
    const maxWidth = Number(widthInput.max);
    const maxDepth = Number(depthInput.max);

    if (!isObjectLocked || currentProjectionMode !== "3D") {
        return;
    }
    if (
        !Number.isFinite(widthCm)
        || !Number.isFinite(depthCm)
        || widthCm <= 0
        || depthCm <= 0
        || widthCm > maxWidth
        || depthCm > maxDepth
    ) {
        status.textContent = "La largeur et la profondeur doivent être supérieures à 0 et ne pas dépasser les dimensions détectées.";
        status.style.color = "#f85149";
        return;
    }

    status.textContent = "Mise à jour de l’empreinte du prisme…";
    status.style.color = "";
    fetch("/api/physics/object-footprint", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ width_cm: widthCm, depth_cm: depthCm })
    })
        .then(async response => {
            const data = await response.json();
            if (!response.ok || data.status === "error") {
                throw new Error(data.message || "Impossible de mettre à jour l’empreinte.");
            }
            return data;
        })
        .then(data => {
            status.textContent =
                `Empreinte : ${formatNumber(data.width_cm)} × ${formatNumber(data.depth_cm)} cm; ancrée au point le plus bas de l’objet.`;
            status.style.color = "#3fb950";
        })
        .catch(error => {
            status.textContent = `Erreur : ${error.message}`;
            status.style.color = "#f85149";
            console.error("[Erreur lors de la mise à jour de l’empreinte du prisme]", error);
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
    if (!window.globalCalibration.isCalibrated) {
        return;
    }
    const selectedMode = document.getElementById("segModeSelect")?.value || "YOLO";
    const otsuContainer = document.getElementById('otsuPreviewContainer');
    const otsuFeedImg = document.getElementById('otsuFeed');

    if (selectedMode === 'OTSU') {
        // Show the binary mask preview and restart the image stream.
        otsuContainer.style.display = 'block';
        otsuFeedImg.src = "/otsu_feed?" + new Date().getTime(); // Force a refresh.
    } else {
        // Hide the preview when the ML (YOLO) mode is selected.
        otsuContainer.style.display = 'none';
        otsuFeedImg.src = ""; // Release the image stream.
    }

    fetch("/api/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: selectedMode })
    })
    .then(res => {
        if (!res.ok) throw new Error("Impossible de modifier la méthode de segmentation.");
        return res.json();
    })
    .then(data => {
        console.log(`La méthode de détection est maintenant ${selectedMode}.`);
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
                throw new Error(configData.message || "Impossible d’appliquer les paramètres de la caméra.");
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
        window.renderCalibrationUI();
    }
};

function syncRestitutionInput(value) {
    const input = document.getElementById("restitutionInput");
    if (input && document.activeElement !== input) {
        input.value = Number(value).toFixed(2);
    }
}

function renderBallMaterialStatus(label, roughness, restitution) {
    const status = document.getElementById("ballMaterialStatus");
    status.textContent =
        `${label} — rugosité : ${formatNumber(roughness, 2)}; élasticité : ${formatNumber(restitution, 2)}.`;
    status.style.color = "#3fb950";
}

function formatMetricPosition(position, dimensions) {
    if (
        !Array.isArray(position)
        || position.length < dimensions
        || !position.slice(0, dimensions).every(value => Number.isFinite(Number(value)))
    ) {
        return "-- cm";
    }

    return `(${position.slice(0, dimensions).map(value => formatNumber(value)).join("; ")}) cm`;
}

function formatMetricDimension(value) {
    return value !== null && value !== undefined && Number.isFinite(Number(value))
        ? formatNumber(value)
        : "--";
}

function updateObstacleMetricTelemetry(data) {
    const positionLabel = document.getElementById("objMetricPositionLabel");
    const positionValue = document.getElementById("objMetricPosition");
    const dimensionsLabel = document.getElementById("objMetricDimensionsLabel");
    const dimensionsValue = document.getElementById("objMetricDimensions");
    const is3D = data.projection_mode === "3D";
    const target = data.target;
    const axialDepthValue = document.getElementById("objAxialDepth");
    if (axialDepthValue) {
        axialDepthValue.textContent =
            target?.depth_cm != null && Number.isFinite(Number(target.depth_cm))
                ? `${formatNumber(target.depth_cm)} cm`
                : "-- cm";
    }

    positionLabel.textContent = is3D
        ? "Position par rapport à la caméra (X, Y, Z) :"
        : "Position sur la table (X, Y) :";
    dimensionsLabel.textContent = is3D
        ? "Dimensions du prisme (L, P, H) :"
        : "Dimensions de l’objet (H, L) :";

    if (!target || target.unit !== "cm") {
        positionValue.textContent = "-- cm";
        dimensionsValue.textContent = "-- cm";
        return;
    }

    positionValue.textContent = formatMetricPosition(
        is3D ? target.position_camera_cm : target.position_table_cm,
        is3D ? 3 : 2
    );
    if (is3D) {
        const height = target.height_cm ?? data.prism?.height_cm;
        dimensionsValue.textContent =
            `L ${formatMetricDimension(target.base_width_cm)}; `
            + `P ${formatMetricDimension(target.base_depth_cm)}; `
            + `H ${formatMetricDimension(height)} cm`;
    } else {
        dimensionsValue.textContent =
            `H ${formatMetricDimension(target.h_cm)}; `
            + `L ${formatMetricDimension(target.w_cm)} cm`;
    }
}

window.updateOverlayVisibility = function(setting, visible) {
    const checkboxId = setting === "selected_object"
        ? "selectedObjectOverlayInput"
        : "arucoAxesVisibleInput";
    const checkbox = document.getElementById(checkboxId);
    if (!checkbox || !["selected_object", "aruco_axes"].includes(setting)) {
        return;
    }

    const previousValue = checkbox.dataset.savedVisible;
    checkbox.disabled = true;
    fetch("/api/overlay-visibility", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ [setting]: visible })
    })
        .then(async response => {
            const data = await response.json();
            if (!response.ok || data.status === "error") {
                throw new Error(data.message || "Impossible de modifier l’affichage.");
            }
            return data;
        })
        .then(data => {
            const savedValue = setting === "selected_object"
                ? data.selected_object
                : data.aruco_axes;
            checkbox.dataset.savedVisible = String(savedValue);
            checkbox.checked = savedValue;
        })
        .catch(error => {
            if (previousValue !== undefined) {
                checkbox.checked = previousValue === "true";
            }
            const feedback = document.getElementById("calibrationFeedback");
            if (feedback) {
                feedback.textContent = error.message;
                feedback.style.color = "#f85149";
                feedback.hidden = false;
            }
            console.error("[Erreur lors du changement de superposition]", error);
        })
        .finally(() => {
            checkbox.disabled = false;
        });
};

window.updatePhysicsParams = function() {
    if (!window.globalCalibration.isCalibrated) {
        return;
    }

    const g = Number(document.getElementById("gravityInput")?.value || 980);
    const rest = Number(document.getElementById("restitutionInput")?.value || 0.88);
    const initialSpeed = Number(
        document.getElementById("initialSpeedInput")?.value || 0
    );
    const launchAngle = Number(
        document.getElementById("launchAngleInput")?.value || 0
    );

    if (
        !Number.isFinite(initialSpeed)
        || initialSpeed < 0
        || initialSpeed > 500
        || !Number.isFinite(launchAngle)
        || launchAngle < -180
        || launchAngle > 180
    ) {
        const status = document.getElementById("physicsDropStatus");
        status.textContent =
            "La vitesse doit être comprise entre 0 et 500 cm/s et l’angle entre −180° et 180°.";
        status.style.color = "#f85149";
        return;
    }

    fetch("/api/physics/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            gravity: g,
            restitution: rest,
            initial_speed_cm_s: initialSpeed,
            launch_angle_deg: launchAngle
        })
    })
        .then(async response => {
            const data = await response.json();
            if (!response.ok || data.status === "error") {
                throw new Error(data.message || "Impossible de mettre à jour les paramètres physiques.");
            }
            return data;
        })
        .then(data => {
            syncRestitutionInput(data.restitution);
            document.getElementById("initialSpeedInput").value =
                String(data.initial_speed_cm_s);
            document.getElementById("launchAngleInput").value =
                String(data.launch_angle_deg);
            if (currentProjectionMode === "3D") {
                const materialSelect = document.getElementById("ballMaterialSelect");
                const roughnessInput = document.getElementById("ballRoughnessInput");
                renderBallMaterialStatus(
                    materialSelect.options[materialSelect.selectedIndex].textContent,
                    Number(roughnessInput.value),
                    data.restitution
                );
            }
        })
        .catch(error => {
            const status = document.getElementById("physicsDropStatus");
            status.textContent = `Erreur : ${error.message}`;
            status.style.color = "#f85149";
            console.error("[Erreur lors de la mise à jour des paramètres physiques]", error);
        });
};

window.updateBallMaterial = function() {
    const select = document.getElementById("ballMaterialSelect");
    const status = document.getElementById("ballMaterialStatus");
    if (
        !window.globalCalibration.isCalibrated
        || currentProjectionMode !== "3D"
    ) {
        return;
    }

    const previousMaterial = select.dataset.savedMaterial || "rubber";
    fetch("/api/physics/material", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ material: select.value })
    })
        .then(async response => {
            const data = await response.json();
            if (!response.ok || data.status === "error") {
                throw new Error(data.message || "Impossible de modifier le matériau de la balle.");
            }
            return data;
        })
        .then(data => {
            select.dataset.savedMaterial = data.material;
            const roughnessInput = document.getElementById("ballRoughnessInput");
            roughnessInput.value = Number(data.roughness).toFixed(2);
            roughnessInput.dataset.savedRoughness = roughnessInput.value;
            syncRestitutionInput(data.restitution);
            renderBallMaterialStatus(data.label, data.roughness, data.restitution);
        })
        .catch(error => {
            select.value = previousMaterial;
            status.textContent = `Erreur : ${error.message}`;
            status.style.color = "#f85149";
            console.error("[Erreur lors du changement de matériau]", error);
        });
};

window.updatePrismVisibility = function() {
    const input = document.getElementById("prismVisibleInput");
    const status = document.getElementById("prismVisibilityStatus");
    if (
        !window.globalCalibration.isCalibrated
        || currentProjectionMode !== "3D"
    ) {
        return;
    }

    const previousVisibility = input.dataset.savedVisible;
    fetch("/api/physics/prism-visibility", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ visible: input.checked })
    })
        .then(async response => {
            const data = await response.json();
            if (!response.ok || data.status === "error") {
                throw new Error(data.message || "Impossible de modifier l’affichage du prisme.");
            }
            return data;
        })
        .then(data => {
            input.checked = data.visible;
            input.dataset.savedVisible = String(data.visible);
            status.textContent = data.visible ? "Prisme affiché." : "Prisme masqué.";
            status.style.color = "#3fb950";
        })
        .catch(error => {
            if (previousVisibility !== undefined) {
                input.checked = previousVisibility === "true";
            } else {
                input.checked = !input.checked;
            }
            status.textContent = `Erreur : ${error.message}`;
            status.style.color = "#f85149";
            console.error("[Erreur lors du changement de visibilité du prisme]", error);
        });
};

window.updateBallRoughness = function() {
    const input = document.getElementById("ballRoughnessInput");
    const status = document.getElementById("ballMaterialStatus");
    if (
        !window.globalCalibration.isCalibrated
        || currentProjectionMode !== "3D"
    ) {
        return;
    }

    const roughness = Number(input.value);
    if (
        input.value.trim() === ""
        || !Number.isFinite(roughness)
        || roughness < 0
        || roughness > 1
    ) {
        input.setCustomValidity("Saisissez une rugosité entre 0 et 1.");
        input.reportValidity();
        return;
    }
    input.setCustomValidity("");

    const previousRoughness = input.dataset.savedRoughness || "0.62";
    fetch("/api/physics/roughness", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ roughness })
    })
        .then(async response => {
            const data = await response.json();
            if (!response.ok || data.status === "error") {
                throw new Error(data.message || "Impossible de modifier la rugosité de la balle.");
            }
            return data;
        })
        .then(data => {
            input.value = Number(data.roughness).toFixed(2);
            input.dataset.savedRoughness = input.value;
            renderBallMaterialStatus(
                data.label,
                data.roughness,
                data.restitution
            );
        })
        .catch(error => {
            input.value = previousRoughness;
            status.textContent = `Erreur : ${error.message}`;
            status.style.color = "#f85149";
            console.error("[Erreur lors du changement de rugosité]", error);
        });
};

window.resetPhysicsBall = function() {
    if (!window.globalCalibration.isCalibrated) {
        return;
    }

    const button = document.getElementById("resetPhysicsBallBtn");
    const status = document.getElementById("physicsDropStatus");
    const initialSpeed = Number(
        document.getElementById("initialSpeedInput")?.value || 0
    );
    const launchAngle = Number(
        document.getElementById("launchAngleInput")?.value || 0
    );
    if (
        !Number.isFinite(initialSpeed)
        || initialSpeed < 0
        || initialSpeed > 500
        || !Number.isFinite(launchAngle)
        || launchAngle < -180
        || launchAngle > 180
    ) {
        if (status) {
            status.textContent =
                "La vitesse doit être comprise entre 0 et 500 cm/s et l’angle entre −180° et 180°.";
            status.style.color = "#f85149";
        }
        return;
    }

    if (button) button.disabled = true;

    fetch("/api/physics/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            initial_speed_cm_s: initialSpeed,
            launch_angle_deg: launchAngle
        })
    })
        .then(async response => {
            const data = await response.json();
            if (!response.ok || data.status === "error") {
                throw new Error(data.message || "Impossible de réinitialiser la balle.");
            }
            return data;
        })
        .then(data => {
            if (status) {
                status.textContent = data.projection_method === "3D"
                    ? `Simulation relancée au dernier point sélectionné : hauteur ${formatNumber(data.spawn_height_cm)} cm, profondeur ${formatNumber(data.depth_cm)} cm.`
                    : "Simulation relancée au dernier point sélectionné.";
                status.style.color = "#3fb950";
            }
        })
        .catch(error => {
            if (status) {
                status.textContent = `Erreur : ${error.message}`;
                status.style.color = "#f85149";
            }
            console.error("[Erreur lors de la relance de la balle]", error);
        })
        .finally(() => {
            if (button) button.disabled = false;
        });
};

window.unlockObject = function() {
    if (!window.globalCalibration.isCalibrated) {
        return;
    }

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
        status.textContent = "En attente d’un objet…";
        status.style.color = "#3fb950";
    }

    // Clear only the selected object's fields.
    document.getElementById("targetNameVal").textContent = "Aucun";
    document.getElementById("targetWidthVal").textContent = "-- cm";
    document.getElementById("targetHeightVal").textContent = "-- cm";
    document.getElementById("targetDepthVal").textContent = "-- cm";
    document.getElementById("targetDistanceVal").textContent = "-- cm";
    document.getElementById("targetAngleVal").textContent = "--°";
    const objectHeightInput = document.getElementById("objectHeightInput");
    objectHeightInput.value = "15";
    objectHeightInput.setCustomValidity("");
    const objectHeightStatus = document.getElementById("objectHeightStatus");
    objectHeightStatus.textContent =
        "En mode 3D, cette valeur détermine la hauteur du prisme de collision.";
    objectHeightStatus.style.color = "";
    const objectWidthInput = document.getElementById("objectWidth3DInput");
    const objectDepthInput = document.getElementById("objectDepth3DInput");
    objectWidthInput.value = "";
    objectDepthInput.value = "";
    objectWidthInput.max = "";
    objectDepthInput.max = "";
    objectWidthInput.disabled = true;
    objectDepthInput.disabled = true;
    const resetBallButton = document.getElementById("resetPhysicsBallBtn");
    if (resetBallButton) resetBallButton.disabled = true;
    const footprintStatus = document.getElementById("objectFootprintStatus");
    footprintStatus.textContent = "Sélectionnez un objet mesuré en unités métriques pour définir sa base.";
    footprintStatus.style.color = "";

    document.getElementById("compWVal").textContent = "--";
    document.getElementById("compHVal").textContent = "--";
    document.getElementById("objAxialDepth").textContent = "-- cm";
};

window.onVideoClick = function(evt) {
    if (!window.globalCalibration.isCalibrated) return;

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
        // In 3D, the entered depth and ArUco pose determine the click height.
        const depthInput = document.getElementById("cameraDepthInput");
        const depthRaw = depthInput.value.trim();
        const depthCm = depthRaw === "" ? NaN : Number(depthRaw);
        const objectHeightInput = document.getElementById("objectHeightInput");
        const objectHeightRaw = objectHeightInput.value.trim();
        const objectHeightValue = objectHeightRaw === "" ? NaN : Number(objectHeightRaw);
        const status = document.getElementById("physicsDropStatus");
        const is3D = currentProjectionMode === "3D";
        if (
            is3D
            && (!Number.isFinite(depthCm) || depthCm <= 0 || depthCm > 500)
        ) {
            depthInput.setCustomValidity("Saisissez une profondeur supérieure à 0 et d’au plus 500 cm.");
            depthInput.reportValidity();
            return;
        }
        if (
            is3D
            && (!Number.isFinite(objectHeightValue)
                || objectHeightValue < 0
                || objectHeightValue > 500)
        ) {
            objectHeightInput.setCustomValidity("Saisissez une hauteur entre 0 et 500 cm.");
            objectHeightInput.reportValidity();
            return;
        }
        const objectWidthInput = document.getElementById("objectWidth3DInput");
        const objectDepthInput = document.getElementById("objectDepth3DInput");
        const objectWidthValue = Number(objectWidthInput.value);
        const objectDepthValue = Number(objectDepthInput.value);
        const initialSpeed = Number(
            document.getElementById("initialSpeedInput").value
        );
        const launchAngle = Number(
            document.getElementById("launchAngleInput").value
        );
        if (
            !Number.isFinite(initialSpeed)
            || initialSpeed < 0
            || initialSpeed > 500
            || !Number.isFinite(launchAngle)
            || launchAngle < -180
            || launchAngle > 180
        ) {
            status.textContent =
                "La vitesse doit être comprise entre 0 et 500 cm/s et l’angle entre −180° et 180°.";
            status.style.color = "#f85149";
            return;
        }
        if (
            is3D
            && (!Number.isFinite(objectWidthValue)
                || !Number.isFinite(objectDepthValue)
                || objectWidthValue <= 0
                || objectDepthValue <= 0
                || objectWidthValue > Number(objectWidthInput.max)
                || objectDepthValue > Number(objectDepthInput.max))
        ) {
            document.getElementById("objectFootprintStatus").textContent =
                "Ajustez la largeur et la profondeur de la base avant de lancer la simulation.";
            return;
        }
        depthInput.setCustomValidity("");
        objectHeightInput.setCustomValidity("");
        status.textContent = "Calcul de la position 3D du clic…";
        status.style.color = "";
        fetch("/api/physics/drop", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                x_ratio: x_ratio,
                y_ratio: y_ratio,
                depth_cm: is3D ? depthCm : null,
                object_height_cm: is3D
                    && Number.isFinite(objectHeightValue)
                    && objectHeightValue >= 0
                    && objectHeightValue <= 500
                        ? objectHeightValue
                        : null,
                object_width_cm: is3D ? objectWidthValue : null,
                object_depth_cm: is3D ? objectDepthValue : null,
                initial_speed_cm_s: initialSpeed,
                launch_angle_deg: launchAngle
            })
        })
            .then(async response => {
                const data = await response.json();
                if (!response.ok || data.status === "error") {
                    throw new Error(data.message || "Impossible de lancer la simulation.");
                }
                return data;
            })
            .then(data => {
                status.textContent = is3D
                        ? `Hauteur au point de clic : ${formatNumber(data.spawn_height_cm)} cm; profondeur : ${formatNumber(data.depth_cm)} cm.`
                            : "Balle lancée.";
                status.style.color = "#3fb950";
                const resetBallButton = document.getElementById("resetPhysicsBallBtn");
                if (resetBallButton) resetBallButton.disabled = false;
            })
            .catch(error => {
                status.textContent = `Erreur : ${error.message}`;
                status.style.color = "#f85149";
                console.error("[Erreur au démarrage de la simulation]", error);
            });
    } else {
        // Select an object in detection mode.
        fetch("/api/select", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ x_ratio: x_ratio, y_ratio: y_ratio })
        })
        .then(res => res.json())
        .then(data => {
            if (data && data.locked && data.target) {
                isObjectLocked = true;
                
                // Enable the ball simulation button.
                const btnBall = document.getElementById("toolBallBtn");
                if (btnBall) {
                    btnBall.disabled = false;
                    btnBall.classList.remove("disabled");
                }

                const status = document.getElementById("targetStatusVal");
                if (status) {
                    status.textContent = "🔒 Objet sélectionné";
                    status.style.color = "#f85149";
                }
                window.renderCalibrationUI();

                document.getElementById("targetNameVal").textContent = data.target.name || "Objet";
                const targetUnit = data.target.unit || "cm";
                document.getElementById("targetWidthVal").textContent =
                    `${data.target.w_cm != null && Number.isFinite(Number(data.target.w_cm)) ? formatNumber(data.target.w_cm) : "--"} ${targetUnit}`;
                document.getElementById("targetHeightVal").textContent =
                    `${data.target.h_cm != null && Number.isFinite(Number(data.target.h_cm)) ? formatNumber(data.target.h_cm) : "--"} ${targetUnit}`;
                const objectHeightInput = document.getElementById("objectHeightInput");
                objectHeightInput.setCustomValidity("");
                const estimatedFootprintHeight = Number(data.target.h_cm);
                objectHeightInput.value =
                    data.target.unit === "cm" && Number.isFinite(estimatedFootprintHeight) && estimatedFootprintHeight > 0
                        ? estimatedFootprintHeight.toFixed(1)
                        : "15";
                const objectHeightStatus = document.getElementById("objectHeightStatus");
                objectHeightStatus.style.color = "";
                objectHeightStatus.textContent =
                    data.target.unit === "cm"
                        ? "Valeur initiale estimée à partir de l’empreinte; corrigez-la selon la hauteur réelle."
                        : "Saisissez la hauteur réelle de l’objet en centimètres.";
                const objectWidthInput = document.getElementById("objectWidth3DInput");
                const objectDepthInput = document.getElementById("objectDepth3DInput");
                const footprintStatus = document.getElementById("objectFootprintStatus");
                const baseWidth = Number(data.target.base_width_cm ?? data.target.w_cm);
                const baseDepth = Number(data.target.base_depth_cm ?? data.target.h_cm);
                const hasMetricFootprint =
                    data.target.unit === "cm"
                    && Number.isFinite(baseWidth)
                    && Number.isFinite(baseDepth)
                    && baseWidth > 0
                    && baseDepth > 0;
                objectWidthInput.disabled = !hasMetricFootprint;
                objectDepthInput.disabled = !hasMetricFootprint;
                objectWidthInput.max = hasMetricFootprint ? baseWidth.toFixed(1) : "";
                objectDepthInput.max = hasMetricFootprint ? baseDepth.toFixed(1) : "";
                objectWidthInput.value = hasMetricFootprint ? baseWidth.toFixed(1) : "";
                objectDepthInput.value = hasMetricFootprint ? baseDepth.toFixed(1) : "";
                footprintStatus.textContent = hasMetricFootprint
                    ? "La base sera recalculée en gardant fixe le point le plus bas détecté."
                    : "Impossible de mesurer la base en centimètres avec la pose ArUco actuelle.";
                footprintStatus.style.color = "";
                const targetDepth = data.target.depth_cm;
                const targetDistance = data.target.distance_cm;
                document.getElementById("targetDepthVal").textContent =
                    targetDepth != null ? `${formatNumber(targetDepth)} cm` : "-- cm";
                document.getElementById("targetDistanceVal").textContent =
                    targetDistance != null ? `${formatNumber(targetDistance)} cm` : "-- cm";
                
                // Read the angle from the target or the main response.
                const tiltVal = data.target.tilt_angle_deg ?? data.tilt_angle_deg ?? 0.0;
                document.getElementById("targetAngleVal").textContent = `${tiltVal}°`;

                // Update the angle in the calibration tab.
                const savedTilt = document.getElementById("savedTiltVal");
                if (savedTilt) {
                    savedTilt.textContent = `${tiltVal}°`;
                }

                if (data.comparison) {
                    document.getElementById("compWVal").textContent = formatTelemetryValue(data.comparison.ancho);
                    document.getElementById("compHVal").textContent = formatTelemetryValue(data.comparison.alto);
                }
                document.getElementById("objAxialDepth").textContent =
                    data.target.depth_cm != null
                        ? `${formatNumber(data.target.depth_cm)} cm`
                        : "-- cm";

                window.switchTab("tabSelectedObject");
            } else {
                window.resetSelectionUI();
            }
        });
    }
};

/**
 * Synchronize camera, obstacle, ball, and prism structures in real time.
 * Calibration data is also provided by /api/camera/state.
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
        const restitution = Number(ball.e_restitution);
        if (Number.isFinite(restitution)) {
            syncRestitutionInput(restitution);
        }
        const roughnessInput = document.getElementById("ballRoughnessInput");
        const roughness = Number(ball.roughness);
        if (roughnessInput && Number.isFinite(roughness)) {
            const formattedRoughness = roughness.toFixed(2);
            roughnessInput.dataset.savedRoughness = formattedRoughness;
            if (document.activeElement !== roughnessInput) {
                roughnessInput.value = formattedRoughness;
            }
        }
        const materialSelect = document.getElementById("ballMaterialSelect");
        if (
            materialSelect
            && ["rubber", "billiard", "putty", "striped", "dotted"].includes(ball.material_id)
        ) {
            materialSelect.value = ball.material_id;
            materialSelect.dataset.savedMaterial = ball.material_id;
        }
        const prismVisibleInput = document.getElementById("prismVisibleInput");
        if (prismVisibleInput && typeof data.prism?.visible === "boolean") {
            prismVisibleInput.dataset.savedVisible = String(data.prism.visible);
            if (document.activeElement !== prismVisibleInput) {
                prismVisibleInput.checked = data.prism.visible;
                const prismStatus = document.getElementById("prismVisibilityStatus");
                prismStatus.textContent = data.prism.visible
                    ? "Prisme affiché."
                    : "Prisme masqué.";
                prismStatus.style.color = "#3fb950";
            }
        }
        syncArucoDepthInput(cam.plane_z_cm);

        if (typeof cam.is_calibrated === "boolean") {
            window.globalCalibration.isCalibrated = cam.is_calibrated;
        }
        if (typeof cam.calibration_running === "boolean") {
            window.globalCalibration.isTracking = cam.calibration_running;
        }
        const resetBallButton = document.getElementById("resetPhysicsBallBtn");
        if (resetBallButton && data.physics) {
            resetBallButton.disabled =
                !window.globalCalibration.isCalibrated
                || !data.physics.spawn_available;
        }
        if (data.physics) {
            const speedInput = document.getElementById("initialSpeedInput");
            const angleInput = document.getElementById("launchAngleInput");
            if (speedInput && document.activeElement !== speedInput) {
                speedInput.value = String(data.physics.initial_speed_cm_s);
            }
            if (angleInput && document.activeElement !== angleInput) {
                angleInput.value = String(data.physics.launch_angle_deg);
            }
        }
        [
            ["selectedObjectOverlayInput", data.overlays?.selected_object],
            ["arucoAxesVisibleInput", data.overlays?.aruco_axes],
        ].forEach(([id, visible]) => {
            const input = document.getElementById(id);
            if (input && typeof visible === "boolean") {
                input.dataset.savedVisible = String(visible);
                if (document.activeElement !== input) {
                    input.checked = visible;
                }
            }
        });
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

        // 1. Column 1: pinhole camera model and PnP.
        const cameraStatusLabels = {
            SEARCHING: "Recherche du marqueur",
            ACTIVE: "Pose active",
            LOST: "Marqueur perdu"
        };
        const calibrationStatus = cam.calibration_running
            ? { label: "En cours", className: "calibrating" }
            : cam.is_calibrated
                ? { label: "Terminée", className: "calibrated" }
                : { label: "Non effectuée", className: "not-calibrated" };
        const calibrationStatusElement = document.getElementById("calibrationStatus");
        calibrationStatusElement.innerText = calibrationStatus.label;
        calibrationStatusElement.classList.remove("calibrated", "calibrating", "not-calibrated");
        calibrationStatusElement.classList.add(calibrationStatus.className);
        document.getElementById("camPoseValid").innerText = cam.valid ? "Oui" : "Non";
        document.getElementById("arucoDetectionStatus").innerText = cam.aruco_detected ? "Oui" : "Non";
        document.getElementById('pnpStatus').innerText = cameraStatusLabels[cam.status] || cam.status;
        document.getElementById('camZ').innerText = `${formatNumber(cam.z_depth, 2)} cm`;
        document.getElementById("camFocalCalibration").innerText = `${formatNumber(cam.focal_length_px ?? cam.fx)} px`;
        document.getElementById('camFocal').innerText = `(${formatNumber(cam.fx)}; ${formatNumber(cam.fy)}) px`;
        document.getElementById("camPrincipalPoint").innerText = `(${formatNumber(cam.cx)}; ${formatNumber(cam.cy)}) px`;
        document.getElementById("camMarkerSize").innerText = `${formatNumber(cam.marker_size_cm ?? cam.marker_size)} cm`;
        document.getElementById("camTilt").innerText = `${formatNumber(cam.tilt_angle_deg ?? 0)}°`;
        const cameraSideLabels = {
            FRONTAL: "DE FACE",
            TOP: "DU DESSUS",
            RIGHT: "À DROITE",
            LEFT: "À GAUCHE"
        };
        document.getElementById("camSide").innerText = cameraSideLabels[cam.camera_side] || cam.camera_side;
        const cameraPosition = cam.cam_pos_3d;
        document.getElementById("camPosition").innerText = cameraPosition
            ? `(${formatNumber(cameraPosition.x_cm)}; ${formatNumber(cameraPosition.y_cm)}; ${formatNumber(cameraPosition.z_cm)}) cm`
            : "-- cm";
        document.getElementById('camTvec').innerText = `(${cam.tvec.map(value => formatNumber(value)).join("; ")}) cm`;
        document.getElementById('camRvec').innerText = `(${cam.rvec.map(value => formatNumber(value, 2)).join("; ")}) rad`;
        document.getElementById("camRotationMatrix").innerText = Array.isArray(cam.R_matrix)
            ? cam.R_matrix.map(row => `(${row.map(value => formatNumber(value, 3)).join("; ")})`).join(" ")
            : "--";

        // 2. Column 2: binarization and contours.
        document.getElementById('objId').innerText = `#${obj.selected_id}`;
        document.getElementById('objUV').innerText = `(${obj.center_uv[0]}, ${obj.center_uv[1]})`;
        document.getElementById('objArea').innerText = formatNumber(obj.area_px, 0);
        document.getElementById('objNormal').innerText = `(${obj.normal_vec.map(value => formatNumber(value, 3)).join("; ")})`;
        document.getElementById('objMode').innerText = obj.detection_mode;
        updateObstacleMetricTelemetry(data);

        // 3. Column 3: rigid-body simulation.
        document.getElementById('ballState').innerText = ball.is_moving ? "En mouvement" : "Au repos / en collision";
        document.getElementById('ballPos').innerText = `(${ball.pos_3d.map(value => formatNumber(value)).join("; ")})`;
        document.getElementById('ballVel').innerText = `(${ball.vel_3d.map(value => formatNumber(value)).join("; ")})`;
        document.getElementById('ballMaterial').innerText =
            `${ball.material} (e=${formatNumber(ball.e_restitution, 2)}; μ=${formatNumber(ball.mu_friction, 2)})`;

    } catch (error) {
        console.error("[SYS840] Erreur lors de la mise à jour de l’état :", error);
    }
}

document.addEventListener("DOMContentLoaded", () => {
    window.renderCalibrationUI();
    updateStateView();
    window.addEventListener("pagehide", () => {
        clearTimeout(clientCameraUploadTimer);
        if (clientCameraStream) {
            clientCameraStream.getTracks().forEach(track => track.stop());
            navigator.sendBeacon("/api/camera/stop");
            clientCameraStream = null;
        }
    });
    document.getElementById("startClientCameraBtn")
        ?.addEventListener("click", startClientCamera);
    document.getElementById("stopClientCameraBtn")
        ?.addEventListener("click", stopClientCamera);
    fetch("/api/tool", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tool: "DETECT" })
    });
});

function setClientCameraStatus(message) {
    const status = document.getElementById("clientCameraStatus");
    if (status) status.textContent = message;
}

async function startClientCamera() {
    const startButton = document.getElementById("startClientCameraBtn");
    const stopButton = document.getElementById("stopClientCameraBtn");
    const sourceVideo = document.getElementById("clientCameraSource");
    const videoFeed = document.getElementById("videoFeed");
    const placeholder = document.getElementById("cameraPlaceholder");

    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
        setClientCameraStatus(
            "La caméra exige une connexion HTTPS (ou localhost) et un navigateur compatible."
        );
        return;
    }

    startButton.disabled = true;
    setClientCameraStatus("Demande d’accès à la caméra…");

    try {
        clientCameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: { ideal: "environment" },
                width: { ideal: 640 },
                height: { ideal: 480 }
            },
            audio: false
        });
        sourceVideo.srcObject = clientCameraStream;
        if (sourceVideo.readyState < HTMLMediaElement.HAVE_METADATA) {
            await new Promise((resolve, reject) => {
                sourceVideo.addEventListener("loadedmetadata", resolve, { once: true });
                sourceVideo.addEventListener("error", reject, { once: true });
            });
        }
        await sourceVideo.play();

        clientCameraUploadCanvas = document.createElement("canvas");
        videoFeed.src = `/video_feed?client=${Date.now()}`;
        videoFeed.hidden = false;
        placeholder.hidden = true;
        startButton.hidden = true;
        stopButton.hidden = false;
        setClientCameraStatus("Caméra active; envoi des images au serveur.");
        uploadClientCameraFrame();
    } catch (error) {
        clientCameraStream?.getTracks().forEach(track => track.stop());
        clientCameraStream = null;
        startButton.disabled = false;

        if (error.name === "NotAllowedError" || error.name === "SecurityError") {
            setClientCameraStatus(
                "Accès à la caméra refusé. Autorisez la caméra dans les paramètres du navigateur."
            );
        } else if (error.name === "NotFoundError") {
            setClientCameraStatus("Aucune caméra n’a été trouvée sur cet appareil.");
        } else {
            setClientCameraStatus(`Impossible d’activer la caméra : ${error.message}`);
        }
    }
}

async function uploadClientCameraFrame() {
    if (!clientCameraStream) return;

    try {
        const sourceVideo = document.getElementById("clientCameraSource");
        if (!sourceVideo.videoWidth || !sourceVideo.videoHeight) {
            clientCameraUploadTimer = setTimeout(uploadClientCameraFrame, 100);
            return;
        }
        const canvas = clientCameraUploadCanvas;
        const scale = Math.min(
            1,
            640 / sourceVideo.videoWidth,
            480 / sourceVideo.videoHeight
        );
        canvas.width = Math.max(1, Math.round(sourceVideo.videoWidth * scale));
        canvas.height = Math.max(1, Math.round(sourceVideo.videoHeight * scale));
        canvas.getContext("2d").drawImage(
            sourceVideo, 0, 0, canvas.width, canvas.height
        );

        const image = await new Promise(resolve =>
            canvas.toBlob(resolve, "image/jpeg", 0.75)
        );
        if (!image) throw new Error("Impossible de préparer l’image.");

        const response = await fetch("/api/camera/frame", {
            method: "POST",
            headers: { "Content-Type": "image/jpeg" },
            body: image
        });
        if (!response.ok) {
            const result = await response.json().catch(() => ({}));
            throw new Error(result.message || "Le serveur a refusé l’image.");
        }
    } catch (error) {
        setClientCameraStatus(`Erreur d’envoi de l’image : ${error.message}`);
    } finally {
        if (clientCameraStream) {
            clientCameraUploadTimer = setTimeout(uploadClientCameraFrame, 100);
        }
    }

}

async function stopClientCamera() {
    clearTimeout(clientCameraUploadTimer);
    clientCameraStream?.getTracks().forEach(track => track.stop());
    clientCameraStream = null;
    clientCameraUploadCanvas = null;

    const sourceVideo = document.getElementById("clientCameraSource");
    const videoFeed = document.getElementById("videoFeed");
    sourceVideo.srcObject = null;
    videoFeed.removeAttribute("src");
    videoFeed.hidden = true;
    document.getElementById("cameraPlaceholder").hidden = false;
    document.getElementById("startClientCameraBtn").hidden = false;
    document.getElementById("startClientCameraBtn").disabled = false;
    document.getElementById("stopClientCameraBtn").hidden = true;
    setClientCameraStatus("Caméra arrêtée.");

    try {
        await fetch("/api/camera/stop", { method: "POST" });
    } catch (error) {
        setClientCameraStatus(`Impossible d’arrêter le flux côté serveur : ${error.message}`);
    }
}