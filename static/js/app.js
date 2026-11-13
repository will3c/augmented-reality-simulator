// --- FUNCIONES GLOBALES INMEDIATAS ---

window.switchTab = function(targetTabId) {
    console.log("[JS] Cambiando a pestaña:", targetTabId);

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

window.changeSegMode = function(newMode) {
    console.log("[JS] Cambiando modelo de segmentación a:", newMode);
    fetch("/api/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: newMode })
    })
    .then(res => res.json())
    .then(data => {
        console.log("[JS] Modo actualizado en servidor:", data);
        window.resetSelectionUI();
    })
    .catch(err => console.error("[JS] Error cambiando modo:", err));
};

window.applyCalibration = function() {
    console.log("[JS] Aplicando calibración...");
    const focal = document.getElementById("focalInput")?.value || "800";
    const size = document.getElementById("sizeInput")?.value || "12";
    const mode = document.getElementById("segModeSelect")?.value || "YOLO";

    fetch("/api/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ focal: String(focal), size: String(size), mode: mode })
    })
    .then(res => res.json())
    .then(data => console.log("[JS] Calibración guardada:", data))
    .catch(err => console.error("[JS] Error en calibración:", err));
};

window.unlockObject = function() {
    console.log("[JS] Desbloqueando objeto...");
    fetch("/api/unlock", { method: "POST" })
        .then(() => window.resetSelectionUI())
        .catch(err => console.error("[JS] Error desbloqueando:", err));
};

window.resetSelectionUI = function() {
    const status = document.getElementById("targetStatusVal");
    if (status) {
        status.textContent = "Buscando objeto...";
        status.style.color = "#3fb950";
    }
    const name = document.getElementById("targetNameVal");
    if (name) name.textContent = "Ninguno";

    const w = document.getElementById("targetWidthVal");
    if (w) w.textContent = "-- cm";

    const h = document.getElementById("targetHeightVal");
    if (h) h.textContent = "-- cm";

    const z = document.getElementById("targetDepthVal");
    if (z) z.textContent = "-- cm";

    const px = document.getElementById("clickPixelVal");
    if (px) px.textContent = "--";
};

window.onVideoClick = function(evt) {
    const videoFeed = document.getElementById("videoFeed");
    if (!videoFeed) return;

    const rect = videoFeed.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    // Compensación por Aspect-Ratio de la imagen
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

    console.log(`[JS] Clic relativo: (${clickX.toFixed(0)}, ${clickY.toFixed(0)}) px -> Ratios: [${x_ratio.toFixed(3)}, ${y_ratio.toFixed(3)}]`);

    fetch("/api/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ x_ratio: x_ratio, y_ratio: y_ratio })
    })
    .then(res => res.json())
    .then(data => {
        console.log("[JS] Respuesta de /api/select:", data);
        if (data && data.locked && data.target) {
            const status = document.getElementById("targetStatusVal");
            if (status) {
                status.textContent = "🔒 FIJADO Y BLOQUEADO";
                status.style.color = "#f85149";
            }
            const name = document.getElementById("targetNameVal");
            if (name) name.textContent = data.target.name || "Objeto";

            const w = document.getElementById("targetWidthVal");
            if (w) w.textContent = `${data.target.w_cm ?? '--'} ${data.target.unit || 'cm'}`;

            const h = document.getElementById("targetHeightVal");
            if (h) h.textContent = `${data.target.h_cm ?? '--'} ${data.target.unit || 'cm'}`;

            const z = document.getElementById("targetDepthVal");
            if (z) z.textContent = data.target.z_plane_cm ? `${data.target.z_plane_cm} cm` : "-- cm";

            const px = document.getElementById("clickPixelVal");
            if (px) px.textContent = `(${data.click_u ?? Math.round(x_ratio * natW)}, ${data.click_v ?? Math.round(y_ratio * natH)}) px`;

            // Conmutación automática a la pestaña 3
            window.switchTab("tabSelectedObject");
        } else {
            window.resetSelectionUI();
        }
    })
    .catch(err => console.error("[JS] Error seleccionando:", err));
};

document.addEventListener("DOMContentLoaded", () => {
    fetch("/api/tool", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tool: "DETECT" })
    });
});