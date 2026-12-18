const state = {
  activeMeshPath: null,
  viewports: {},
};

function showAlert(msg) {
  const el = document.getElementById("alertBanner");
  el.textContent = msg;
  el.classList.remove("hidden");
  setTimeout(() => el.classList.add("hidden"), 7000);
}

async function api(url, opts = {}) {
  const resp = await fetch(url, opts);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const detail = typeof data.detail === "object" ? (data.detail.error || JSON.stringify(data.detail)) : (data.detail || resp.statusText);
    showAlert(`Error: ${detail}`);
    throw new Error(detail);
  }
  return data;
}

function setActiveMesh(meshPath) {
  if (!meshPath) return;
  state.activeMeshPath = meshPath;
  document.getElementById("topMesh").textContent = meshPath.split(/[\\/]/).pop();
  document.getElementById("matMeshPath").value = meshPath;
  const dlUrl = `/api/files/download?path=${encodeURIComponent(meshPath)}`;
  for (const id of ["btnDashDownload", "t23dDownload", "mainPreviewDownload"]) {
    const a = document.getElementById(id);
    a.href = dlUrl;
    a.classList.remove("hidden");
  }
  if (meshPath.toLowerCase().endsWith(".glb")) {
    Object.values(state.viewports).forEach((vp) => vp.loadGLB(dlUrl).then((stats) => {
      document.getElementById("dashMeshStats").textContent = `${stats.vertices} verts / ${stats.triangles} tris`;
      document.getElementById("mainPreviewInfo").textContent = `Loaded ${meshPath} (${stats.vertices} verts, ${stats.triangles} tris)`;
    }).catch(() => {}));
  }
}

async function refreshHealth() {
  const h = await api("/api/health");
  document.getElementById("envBadge").textContent = `ENV: ${h.environment.toUpperCase()}`;
  document.getElementById("blenderBadge").textContent = `BLENDER 5.1: ${h.blender.bridge_connected ? "LIVE" : (h.blender.blender_detected ? "DETECTED" : "OFFLINE")}`;
  document.getElementById("topGpu").textContent = h.hardware.gpu.primary_gpu || "CPU Only";
  document.getElementById("topVram").textContent = `${h.hardware.gpu.free_vram_gb || 0} / ${h.hardware.gpu.total_vram_gb || 0} GB`;
  document.getElementById("topRam").textContent = `${h.hardware.memory.ram_available_gb} / ${h.hardware.memory.ram_total_gb} GB`;
  const gpuGrid = document.getElementById("gpuVisualGrid");
  if (gpuGrid) {
    const tiles = [
      ["Primary GPU", h.hardware.gpu.primary_gpu || "CPU Only"],
      ["CUDA Active", String(h.hardware.gpu.cuda_available)],
      ["VRAM Free / Total", `${h.hardware.gpu.free_vram_gb || 0} / ${h.hardware.gpu.total_vram_gb || 0} GB`],
      ["RAM Free / Total", `${h.hardware.memory.ram_available_gb} / ${h.hardware.memory.ram_total_gb} GB`],
      ["Workspace Disk", `${h.hardware.disk.workspace_used_gb} GB`],
      ["Blender 5.1", h.blender.bridge_connected ? "LIVE" : (h.blender.blender_detected ? "Detected" : "Offline")],
    ];
    gpuGrid.innerHTML = tiles.map(([k, v]) => `<div class="stat-tile"><span class="muted">${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong></div>`).join("");
  }
  document.getElementById("blenderStatusBox").textContent = JSON.stringify(h.blender, null, 2);

  const cards = [
    ["Environment", h.environment.toUpperCase()],
    ["Primary GPU", h.hardware.gpu.primary_gpu || "None"],
    ["CUDA Available", String(h.hardware.gpu.cuda_available)],
    ["Workspace Used", `${h.hardware.disk.workspace_used_gb} GB`],
  ];
  document.getElementById("dashCards").innerHTML = cards.map(([k, v]) =>
    `<div class="stat-tile"><span class="muted">${k}</span><strong>${v}</strong></div>`
  ).join("");
}

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

async function refreshLibrary() {
  const q = document.getElementById("libSearch").value || "";
  const data = await api(`/api/library?q=${encodeURIComponent(q)}`);
  const grid = document.getElementById("libraryGrid");
  if (!data.assets.length) {
    grid.innerHTML = `<p class="muted">No generated assets in library yet.</p>`;
    return;
  }
  grid.innerHTML = data.assets.map((a) => `
    <div class="lib-card">
      <strong>${escapeHtml(a.name)}</strong>
      <span class="muted">${escapeHtml(a.source_type)}</span>
      <span class="muted">${escapeHtml(a.prompt || "")}</span>
      <div class="row-actions">
        <button class="btn-outline" data-preview-path="${escapeHtml(a.mesh_path)}">Preview</button>
        <a class="btn-neon-blue" href="/api/files/download?path=${encodeURIComponent(a.mesh_path)}" target="_blank">Download</a>
      </div>
    </div>
  `).join("");
  grid.querySelectorAll("[data-preview-path]").forEach((btn) => {
    btn.addEventListener("click", () => setActiveMesh(btn.getAttribute("data-preview-path")));
  });
}

async function refreshPresetsAndLogs() {
  const mats = await api("/api/materials/presets");
  const sel = document.getElementById("matPreset");
  sel.innerHTML = Object.keys(mats.presets).map((p) => `<option value="${p}">${p}</option>`).join("");
  document.getElementById("paintStatusBox").textContent = JSON.stringify(mats, null, 2);

  const logs = await api("/api/logs?limit=120");
  const logsBox = document.getElementById("logsVisualBox");
  if (logsBox) {
    logsBox.innerHTML = (logs.logs || []).slice().reverse().map((l) =>
      `<div>[${escapeHtml(String(l.timestamp || "").slice(0, 19))}] <strong>${escapeHtml(l.level)}</strong> ${escapeHtml(l.logger)}: ${escapeHtml(l.message)}</div>`
    ).join("") || "No logs yet.";
  }

  const cfg = await api("/api/settings");
  if (document.getElementById("setSteps")) {
    document.getElementById("setSteps").value = cfg.generation?.default_steps ?? 25;
    document.getElementById("setGuidance").value = cfg.generation?.default_guidance ?? 5.0;
    document.getElementById("setOctree").value = String(cfg.generation?.default_octree_resolution ?? 256);
    document.getElementById("setFaces").value = cfg.geometry?.target_max_faces ?? 100000;
    document.getElementById("setUeScale").value = cfg.unreal?.unit_scale_cm ?? 100;
    document.getElementById("setBlenderExe").value = cfg.blender?.executable_path ?? "";
  }
}

window.addEventListener("DOMContentLoaded", () => {
  state.viewports.dash = new RedAIViewport(document.getElementById("dashCanvas"));
  state.viewports.t23d = new RedAIViewport(document.getElementById("t23dCanvas"));
  state.viewports.i23d = new RedAIViewport(document.getElementById("i23dCanvas"));
  state.viewports.main = new RedAIViewport(document.getElementById("mainPreviewCanvas"));

  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`sec-${btn.dataset.section}`).classList.add("active");
      Object.values(state.viewports).forEach((v) => v.render());
    });
  });

  document.getElementById("btnRefreshHealth").onclick = refreshHealth;
  document.getElementById("btnGpuRefresh").onclick = refreshHealth;
  document.getElementById("btnLibRefresh").onclick = refreshLibrary;
  document.getElementById("btnLogsRefresh").onclick = refreshPresetsAndLogs;
  document.getElementById("btnReloadSettings").onclick = refreshPresetsAndLogs;
  document.getElementById("btnSaveSettings").onclick = async () => {
    const res = await api("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        updates: {
          "generation.default_steps": Number(document.getElementById("setSteps").value),
          "generation.default_guidance": Number(document.getElementById("setGuidance").value),
          "generation.default_octree_resolution": Number(document.getElementById("setOctree").value),
          "geometry.target_max_faces": Number(document.getElementById("setFaces").value),
          "unreal.unit_scale_cm": Number(document.getElementById("setUeScale").value),
          "blender.executable_path": document.getElementById("setBlenderExe").value.trim(),
        },
      }),
    });
    const st = document.getElementById("settingsStatusCard");
    st.textContent = `Saved configuration to ${res.saved_to}`;
    st.classList.remove("hidden");
  };

  document.getElementById("btnDashWire").onclick = () => {
    state.viewports.dash.wireframe = !state.viewports.dash.wireframe;
    state.viewports.main.wireframe = state.viewports.dash.wireframe;
    state.viewports.dash.render();
    state.viewports.main.render();
  };

  document.getElementById("btnCreateBackup").onclick = async () => {
    const res = await api("/api/storage/backup", { method: "POST" });
    showAlert(`Backup verified: ${res.backup_path} (${res.file_count} files)`);
  };

  const renderChatFeed = (messages, suggestions) => {
    const feed = document.getElementById("cmdChatFeed");
    if (feed && Array.isArray(messages) && messages.length) {
      feed.innerHTML = messages.map((m) => `<div class="chat-msg ${m.role === "user" ? "user" : "assistant"}">${escapeHtml(m.content)}</div>`).join("");
      feed.scrollTop = feed.scrollHeight;
    }
    const sugWrap = document.getElementById("cmdSuggestions");
    if (sugWrap && Array.isArray(suggestions) && suggestions.length) {
      sugWrap.innerHTML = suggestions.map((s) => `<button class="chip-btn" type="button" data-prompt="${escapeHtml(s)}">${escapeHtml(s)}</button>`).join("");
      sugWrap.querySelectorAll(".chip-btn").forEach((b) => {
        b.onclick = () => { document.getElementById("cmdInput").value = b.dataset.prompt; };
      });
    }
  };

  document.querySelectorAll("#cmdSuggestions .chip-btn").forEach((b) => {
    b.onclick = () => { document.getElementById("cmdInput").value = b.dataset.prompt; };
  });

  document.getElementById("btnExecuteCmd").onclick = async () => {
    const prompt = document.getElementById("cmdInput").value;
    const res = await api("/api/assistant/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, mesh_path: state.activeMeshPath, allow_procedural_fallback: true }),
    });
    document.getElementById("cmdPlanBox").textContent = JSON.stringify(res, null, 2);
    document.getElementById("cmdInput").value = "";
    renderChatFeed(res.chat_history, res.suggestions);
    const outMesh = res.active_mesh_path || (res.generation && (res.generation.glb_path || res.generation.mesh_path)) || (res.geometry && res.geometry.mesh_path) || (res.texture && res.texture.glb_path);
    if (outMesh) setActiveMesh(outMesh);
    refreshLibrary();
  };

  document.getElementById("btnAnalyzeCmd").onclick = async () => {
    const prompt = document.getElementById("cmdInput").value;
    const plan = await api("/api/understand", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, mesh_path: state.activeMeshPath }),
    });
    document.getElementById("cmdPlanBox").textContent = JSON.stringify(plan, null, 2);
  };

  document.getElementById("btnQuickText3D").onclick = async () => {
    const prompt = document.getElementById("cmdInput").value || "Create a futuristic military vehicle";
    const res = await api("/api/generate/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, allow_procedural_fallback: true }),
    });
    document.getElementById("cmdPlanBox").textContent = JSON.stringify(res, null, 2);
    setActiveMesh(res.glb_path || res.mesh_path);
    refreshLibrary();
  };

  document.getElementById("btnRunText3D").onclick = async () => {
    const res = await api("/api/generate/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: document.getElementById("t23dPrompt").value,
        style: document.getElementById("t23dStyle").value,
        steps: Number(document.getElementById("t23dSteps").value),
        octree_resolution: Number(document.getElementById("t23dOctree").value),
        seed: Number(document.getElementById("t23dSeed").value),
        allow_procedural_fallback: document.getElementById("t23dFallback").checked,
      }),
    });
    document.getElementById("t23dResult").textContent = JSON.stringify(res, null, 2);
    setActiveMesh(res.glb_path || res.mesh_path);
    refreshLibrary();
  };

  document.getElementById("btnRunImage3D").onclick = async () => {
    const fileInput = document.getElementById("i23dFile");
    if (!fileInput.files.length) return showAlert("Select an image first.");
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    fd.append("steps", document.getElementById("i23dSteps").value);
    fd.append("guidance", document.getElementById("i23dGuidance").value);
    fd.append("octree_resolution", document.getElementById("i23dOctree").value);
    fd.append("seed", document.getElementById("i23dSeed").value);
    fd.append("remove_background", document.getElementById("i23dRembg").checked);
    fd.append("project_colors", document.getElementById("i23dProjColor").checked);
    const res = await api("/api/generate/image", { method: "POST", body: fd });
    document.getElementById("i23dResult").textContent = JSON.stringify(res, null, 2);
    setActiveMesh(res.glb_path || res.mesh_path);
    refreshLibrary();
  };

  document.getElementById("btnGeoRepair").onclick = async () => {
    if (!state.activeMeshPath) return showAlert("Generate or select a mesh first.");
    const res = await api("/api/geometry/process", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mesh_path: state.activeMeshPath, optimize: false, generate_uvs: true }),
    });
    document.getElementById("geoOutputBox").textContent = JSON.stringify(res, null, 2);
    setActiveMesh(res.mesh_path);
  };

  document.getElementById("btnGeoOptimize").onclick = async () => {
    if (!state.activeMeshPath) return showAlert("Generate or select a mesh first.");
    const res = await api("/api/geometry/process", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mesh_path: state.activeMeshPath, optimize: true, target_faces: 15000, generate_uvs: true }),
    });
    document.getElementById("geoOutputBox").textContent = JSON.stringify(res, null, 2);
    setActiveMesh(res.mesh_path);
  };

  document.getElementById("btnUnrealExport").onclick = async () => {
    if (!state.activeMeshPath) return showAlert("Generate or select a mesh first.");
    const res = await api("/api/unreal/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mesh_path: state.activeMeshPath }),
    });
    document.getElementById("geoOutputBox").textContent = JSON.stringify(res, null, 2);
  };

  document.getElementById("btnApplyMaterial").onclick = async () => {
    const mesh = document.getElementById("matMeshPath").value || state.activeMeshPath;
    if (!mesh) return showAlert("Specify or generate a mesh first.");
    const res = await api("/api/materials/apply", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mesh_path: mesh,
        prompt: document.getElementById("matPrompt").value,
        preset: document.getElementById("matPreset").value,
        resolution: Number(document.getElementById("matResolution").value),
      }),
    });
    document.getElementById("matResultBox").textContent = JSON.stringify(res, null, 2);
    setActiveMesh(res.glb_path || res.mesh_path);
  };

  document.getElementById("btnBlenderPlan").onclick = async () => {
    const res = await api("/api/blender/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: document.getElementById("blenderPrompt").value,
        asset_path: state.activeMeshPath,
        confirm_destructive: document.getElementById("blenderConfirmDestructive").checked,
      }),
    });
    document.getElementById("blenderOutput").textContent = JSON.stringify(res, null, 2);
  };

  document.getElementById("btnBlenderExec").onclick = async () => {
    const res = await api("/api/blender/execute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: document.getElementById("blenderPrompt").value,
        asset_path: state.activeMeshPath,
        execute: document.getElementById("blenderLiveExec").checked,
        confirm_destructive: document.getElementById("blenderConfirmDestructive").checked,
      }),
    });
    document.getElementById("blenderOutput").textContent = JSON.stringify(res, null, 2);
  };

  refreshHealth();
  refreshLibrary();
  refreshPresetsAndLogs();
  setInterval(() => refreshHealth().catch(() => {}), 4000);
});
