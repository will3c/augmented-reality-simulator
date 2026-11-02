document.addEventListener("DOMContentLoaded", () => {
    const videoStream = document.getElementById("videoStream");
    const focalInput = document.getElementById("focalInput");
    const sizeInput = document.getElementById("sizeInput");
    const modeButtons = document.querySelectorAll(".mode-btn");
    const unlockBtn = document.getElementById("unlockBtn");
    const telemetryContent = document.getElementById("telemetryContent");
    const planeStatusDot = document.getElementById("plane-status-dot");
    const planeStatusText = document.getElementById("plane-status-text");

    let currentMode = "YOLO_SEG";

    // 1. Send Configuration updates
    function sendConfig() {
        fetch("/api/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                focal: focalInput.value,
                size: sizeInput.value,
                mode: currentMode
            })
        });
    }

    focalInput.addEventListener("change", sendConfig);
    sizeInput.addEventListener("change", sendConfig);

    // 2. Mode Button Switch
    modeButtons.forEach(btn => {
        btn.addEventListener("click", () => {
            modeButtons.forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            currentMode = btn.dataset.mode;
            sendConfig();
        });
    });

    // 3. Click on Video to Lock Target
    videoStream.addEventListener("click", (e) => {
        const rect = videoStream.getBoundingClientRect();
        const x_ratio = (e.clientX - rect.left) / rect.width;
        const y_ratio = (e.clientY - rect.top) / rect.height;

        fetch("/api/click", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ x_ratio, y_ratio })
        });
    });

    // 4. Unlock button
    unlockBtn.addEventListener("click", () => {
        fetch("/api/unlock", { method: "POST" });
    });

    // 5. Polling Telemetry updates (every 250ms)
    setInterval(async () => {
        try {
            const res = await fetch("/api/telemetry");
            const data = await res.json();

            // Update Plane Z status header
            if (data.plane_z_cm) {
                planeStatusDot.classList.add("active");
                planeStatusText.textContent = `Plano Z Calibrado: ${data.plane_z_cm} cm`;
            } else {
                planeStatusDot.classList.remove("active");
                planeStatusText.textContent = "Buscando ArUco...";
            }

            // Update Target Telemetry card
            if (data.locked && data.target) {
                const t = data.target;
                telemetryContent.className = "telemetry-body";
                telemetryContent.innerHTML = `
                    <div class="telemetry-row"><span class="label">Objetivo:</span><span class="val">${t.name}</span></div>
                    <div class="telemetry-row"><span class="label">Ancho (W):</span><span class="val">${t.w_cm} cm</span></div>
                    <div class="telemetry-row"><span class="label">Alto (H):</span><span class="val">${t.h_cm} cm</span></div>
                    <div class="telemetry-row"><span class="label">Distancia a Origen:</span><span class="val">${t.dist_cm ? t.dist_cm + ' cm' : 'N/A'}</span></div>
                    <div class="telemetry-row"><span class="label">Tamaño ArUco:</span><span class="val">${t.marker_size_cm} cm</span></div>
                `;
            } else {
                telemetryContent.className = "telemetry-body empty";
                telemetryContent.innerHTML = `<p class="placeholder-text">Haz clic sobre un objeto en la cámara para inspeccionar sus dimensiones.</p>`;
            }
        } catch (err) {
            console.error("Error polling telemetry:", err);
        }
    }, 250);
});