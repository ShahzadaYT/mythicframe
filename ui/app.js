let activeProjectId = null;

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function showBox(id, text) {
  const el = document.getElementById(id);
  el.textContent = text;
  el.classList.remove("hidden");
}

async function refreshHealth() {
  const h = await api("/api/health");
  document.getElementById("gpu-badge").textContent = h.gpu_class;
  const active = h.backends.find((b) => b.available);
  document.getElementById("backend-pill").textContent = `backend: ${active ? active.name : "none"}`;
  document.getElementById("gate-pill").textContent = `gate: ${h.gate_mode}`;
  document.getElementById("vram-pill").textContent = h.vram.busy ? `gpu lock: ${h.vram.holder}` : "gpu lock: free";
}

async function refreshModels() {
  const { models } = await api("/api/models");
  const el = document.getElementById("models-list");
  el.innerHTML = models
    .map(
      (m) =>
        `<div class="item-row"><span><strong>${m.name}</strong> · ${m.architecture} (${m.format})</span><span>${m.license_tier}</span></div>`
    )
    .join("");
}

async function refreshProjects() {
  const { projects } = await api("/api/projects");
  const el = document.getElementById("projects-list");
  el.innerHTML = "";
  for (const p of projects) {
    const btn = document.createElement("button");
    btn.className = `tab ${p.id === activeProjectId ? "active" : ""}`;
    btn.textContent = `${p.name} (${p.shot_count} shots · ${p.approved_takes} ok)`;
    btn.onclick = () => selectProject(p.id);
    el.appendChild(btn);
  }
  if (!activeProjectId && projects.length) {
    await selectProject(projects[0].id);
  }
}

async function selectProject(id) {
  activeProjectId = id;
  const proj = await api(`/api/projects/${id}`);
  document.getElementById("project-detail").classList.remove("hidden");
  document.getElementById("render-cut-btn").disabled = !proj.takes.some((t) => t.status === "approved");

  const shotsEl = document.getElementById("shots-list");
  shotsEl.innerHTML = "";
  for (const s of proj.shots) {
    const row = document.createElement("div");
    row.className = "item-row";
    row.innerHTML = `<span><strong>${s.title}</strong> — ${s.prompt} (${s.duration_sec}s)</span>`;
    const gen = document.createElement("button");
    gen.textContent = "Generate";
    gen.onclick = () => generateShot(s.id);
    row.appendChild(gen);
    shotsEl.appendChild(row);
  }

  const takesEl = document.getElementById("takes-list");
  takesEl.innerHTML = "";
  for (const t of proj.takes) {
    const card = document.createElement("div");
    card.className = "take-card";
    const media = t.media_url
      ? `<video controls src="${t.media_url}"></video>`
      : `<div class="muted">No media</div>`;
    const sheet = t.contact_sheet_url
      ? `<img src="${t.contact_sheet_url}" alt="4x3 contact sheet" />`
      : "";
    card.innerHTML = `
      ${media}
      ${sheet}
      <div class="row-between">
        <span class="status-${t.status}">${t.status}</span>
        <span class="muted">${t.backend} · ${t.render_ms}ms</span>
      </div>
    `;
    const actions = document.createElement("div");
    actions.className = "take-actions";
    const okBtn = document.createElement("button");
    okBtn.className = "ok";
    okBtn.textContent = "Approve";
    okBtn.onclick = () => reviewTake(t.id, "approved");
    const badBtn = document.createElement("button");
    badBtn.className = "bad";
    badBtn.textContent = "Reject";
    badBtn.onclick = () => reviewTake(t.id, "rejected");
    actions.append(okBtn, badBtn);
    card.appendChild(actions);
    takesEl.appendChild(card);
  }
}

async function generateShot(shotId) {
  const job = await api("/api/jobs", { method: "POST", body: JSON.stringify({ shot_id: shotId }) });
  const poll = setInterval(async () => {
    const cur = await api(`/api/jobs/${job.id}`);
    if (cur.state === "done" || cur.state === "failed") {
      clearInterval(poll);
      await selectProject(activeProjectId);
      await refreshProjects();
      await refreshHealth();
    }
  }, 500);
}

async function reviewTake(takeId, status) {
  await api(`/api/takes/${takeId}/review`, { method: "POST", body: JSON.stringify({ status }) });
  await selectProject(activeProjectId);
  await refreshProjects();
}

document.getElementById("import-model-btn").onclick = async () => {
  const path = document.getElementById("model-path-input").value.trim();
  if (!path) return;
  try {
    const m = await api("/api/models/import", { method: "POST", body: JSON.stringify({ path }) });
    showBox("drop-result", `Registered: ${m.name}\nArch: ${m.architecture} (${m.format})\nLicense: ${m.license_tier}`);
    await refreshModels();
  } catch (err) {
    showBox("drop-result", `Error: ${err.message}`);
  }
};

document.getElementById("create-project-btn").onclick = async () => {
  const name = document.getElementById("project-name-input").value.trim();
  if (!name) return;
  const p = await api("/api/projects", { method: "POST", body: JSON.stringify({ name }) });
  document.getElementById("project-name-input").value = "";
  activeProjectId = p.id;
  await refreshProjects();
  await selectProject(p.id);
};

document.getElementById("add-shot-btn").onclick = async () => {
  if (!activeProjectId) return;
  const title = document.getElementById("shot-title-input").value.trim() || "Shot";
  const prompt = document.getElementById("shot-prompt-input").value.trim();
  const duration_sec = Number(document.getElementById("shot-dur-input").value || 2);
  if (!prompt) return;
  await api(`/api/projects/${activeProjectId}/shots`, {
    method: "POST",
    body: JSON.stringify({ title, prompt, duration_sec }),
  });
  document.getElementById("shot-title-input").value = "";
  document.getElementById("shot-prompt-input").value = "";
  await selectProject(activeProjectId);
  await refreshProjects();
};

document.getElementById("render-cut-btn").onclick = async () => {
  if (!activeProjectId) return;
  const res = await api(`/api/projects/${activeProjectId}/cut`, { method: "POST", body: "{}" });
  showBox("cut-result", `Cut ready (${res.clip_count} clips, ${res.total_duration_sec}s)\nMP4: ${res.cut_url}\nFCPXML: ${res.fcpxml_url}`);
};

const dropZone = document.getElementById("drop-zone");
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", async (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  if (file.name.toLowerCase().endsWith(".json")) {
    try {
      const wf = JSON.parse(await file.text());
      const recipe = await api("/api/workflows/compile", {
        method: "POST",
        body: JSON.stringify({ workflow: wf }),
      });
      showBox(
        "drop-result",
        `Compiled ${file.name} -> ${recipe.task} (${recipe.width}x${recipe.height}, ${recipe.steps} steps)\nNative: ${recipe.native_compatible}\nWarnings: ${recipe.warnings.join("; ") || "none"}`
      );
    } catch (err) {
      showBox("drop-result", `Compile error: ${err.message}`);
    }
  } else {
    showBox("drop-result", `Dropped ${file.name}. Paste its full local path above to inspect headers without uploading gigabytes.`);
  }
});

Promise.all([refreshHealth(), refreshModels(), refreshProjects()]).catch(console.error);
