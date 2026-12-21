let activeProjectId = null;
let currentGateMode = "report";
let lastCompiledRecipe = null;
let activePollTimer = null;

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

function switchView(viewName) {
  document.querySelectorAll(".view").forEach((v) => v.classList.add("hidden"));
  document.getElementById(`view-${viewName}`).classList.remove("hidden");
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === viewName);
  });
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.onclick = () => switchView(btn.dataset.view);
});

async function refreshHealth() {
  const h = await api("/api/health");
  currentGateMode = h.gate_mode;
  document.getElementById("gpu-badge").textContent = h.gpu_class;
  const active = h.backends.find((b) => b.available);
  document.getElementById("backend-pill").textContent = `backend: ${active ? active.name : "none"}`;
  document.getElementById("gate-toggle-btn").textContent = `gate: ${h.gate_mode}`;
  document.getElementById("vram-pill").textContent = h.vram.busy ? `gpu lock: ${h.vram.holder}` : "gpu lock: free";
  document.getElementById("backends-list").innerHTML = h.backends
    .map(
      (b) =>
        `<div class="item-row"><span><strong>${b.name}</strong> (${b.kind} · ${b.license})</span><span class="${
          b.available ? "status-ok" : "muted"
        }">${b.available ? "ready" : b.reason}</span></div>`
    )
    .join("");
}

document.getElementById("gate-toggle-btn").onclick = async () => {
  const next = currentGateMode === "report" ? "enforce" : "report";
  await api("/api/settings/gate-mode", { method: "POST", body: JSON.stringify({ mode: next }) });
  await refreshHealth();
};

async function refreshModels() {
  const { models } = await api("/api/models");
  document.getElementById("models-list").innerHTML = models.length
    ? models
        .map(
          (m) =>
            `<div class="item-row"><span><strong>${m.name}</strong> · ${m.architecture} (${m.format})</span><span class="muted">${m.license_tier}</span></div>`
        )
        .join("")
    : `<div class="muted">No local models registered yet.</div>`;
}

async function refreshTemplates() {
  const { templates } = await api("/api/templates");
  const bar = document.getElementById("templates-bar");
  bar.innerHTML = "";
  for (const t of templates) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = `+ ${t.name} (${t.shots.length} shots)`;
    btn.title = t.description;
    btn.onclick = async () => {
      if (!activeProjectId) return;
      await api(`/api/projects/${activeProjectId}/apply-template`, {
        method: "POST",
        body: JSON.stringify({ template_id: t.id }),
      });
      await selectProject(activeProjectId);
      await refreshProjects();
    };
    bar.appendChild(btn);
  }
}

async function refreshProjects() {
  const { projects } = await api("/api/projects");
  const el = document.getElementById("projects-list");
  el.innerHTML = "";
  for (const p of projects) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `proj-btn ${p.id === activeProjectId ? "active" : ""}`;
    btn.textContent = `${p.name} (${p.shot_count}·${p.approved_takes}✓)`;
    btn.onclick = () => selectProject(p.id);
    el.appendChild(btn);
  }
  if (!activeProjectId && projects.length) {
    await selectProject(projects[0].id);
  }
}

async function refreshJobs() {
  const { jobs } = await api("/api/jobs");
  const el = document.getElementById("jobs-list");
  el.innerHTML = "";
  for (const j of jobs.slice(0, 20)) {
    const row = document.createElement("div");
    row.className = "item-row";
    row.innerHTML = `<span><strong>${j.id}</strong> · <span class="status-${j.state}">${j.state}</span> · ${Math.round(
      j.progress * 100
    )}% · ${j.backend}</span>`;
    if (j.state === "queued") {
      const cancel = document.createElement("button");
      cancel.textContent = "Cancel";
      cancel.onclick = async () => {
        await api(`/api/jobs/${j.id}/cancel`, { method: "POST", body: "{}" });
        await refreshJobs();
      };
      row.appendChild(cancel);
    }
    el.appendChild(row);
  }
  const hasActive = jobs.some((j) => j.state === "queued" || j.state === "running");
  if (hasActive && !activePollTimer) {
    activePollTimer = setInterval(async () => {
      await refreshJobs();
      await refreshHealth();
      if (activeProjectId) await selectProject(activeProjectId);
    }, 600);
  } else if (!hasActive && activePollTimer) {
    clearInterval(activePollTimer);
    activePollTimer = null;
  }
}

async function selectProject(id) {
  activeProjectId = id;
  const proj = await api(`/api/projects/${id}`);
  document.getElementById("render-cut-btn").disabled = !proj.takes.some((t) => t.status === "approved");

  // Story Bible
  const bibleEl = document.getElementById("bible-list");
  bibleEl.innerHTML = "";
  for (const e of proj.bible || []) {
    const row = document.createElement("div");
    row.className = "item-row";
    row.innerHTML = `<span><strong>[${e.kind}] ${e.name}</strong> — ${e.description}</span>`;
    const del = document.createElement("button");
    del.className = "bad";
    del.textContent = "Remove";
    del.onclick = async () => {
      await api(`/api/bible/${e.id}`, { method: "DELETE" });
      await selectProject(id);
    };
    row.appendChild(del);
    bibleEl.appendChild(row);
  }

  // Director gates
  const dirEl = document.getElementById("director-list");
  dirEl.innerHTML = "";
  for (const t of proj.director_tasks || []) {
    const row = document.createElement("div");
    row.className = "item-row";
    row.innerHTML = `<span><strong>${t.gate || t.capability}</strong> · <span class="status-${t.state}">${t.state}</span></span>`;
    const acts = document.createElement("div");
    acts.className = "item-actions";
    if (t.state === "queued") {
      const b = document.createElement("button");
      b.textContent = "Start";
      b.onclick = () => transitionTask(t.id, "running");
      acts.appendChild(b);
    } else if (t.state === "running") {
      const next = t.requires_approval ? "awaiting_approval" : "done";
      const b = document.createElement("button");
      b.textContent = t.requires_approval ? "Request Approval" : "Complete";
      b.onclick = () => transitionTask(t.id, next);
      acts.appendChild(b);
    } else if (t.state === "awaiting_approval") {
      const b = document.createElement("button");
      b.className = "ok";
      b.textContent = "Approve Gate";
      b.onclick = () => transitionTask(t.id, "done");
      acts.appendChild(b);
    }
    row.appendChild(acts);
    dirEl.appendChild(row);
  }

  // Shots
  const shotsEl = document.getElementById("shots-list");
  shotsEl.innerHTML = "";
  for (const s of proj.shots) {
    const row = document.createElement("div");
    row.className = "item-row";
    row.innerHTML = `<span><strong>${s.title}</strong> — ${s.prompt} (${s.duration_sec}s · ${s.width}×${s.height})</span>`;
    const gen = document.createElement("button");
    gen.textContent = "Generate";
    gen.onclick = async () => {
      await api("/api/jobs", { method: "POST", body: JSON.stringify({ shot_id: s.id }) });
      await refreshJobs();
    };
    row.appendChild(gen);
    shotsEl.appendChild(row);
  }

  // Takes & QC
  const takesEl = document.getElementById("takes-list");
  takesEl.innerHTML = "";
  for (const t of proj.takes) {
    const card = document.createElement("div");
    card.className = "take-card";
    const media = t.media_url ? `<video controls src="${t.media_url}"></video>` : `<div class="muted">No media</div>`;
    const sheet = t.contact_sheet_url ? `<img src="${t.contact_sheet_url}" alt="4x3 QC sheet" />` : "";
    const hash = t.provenance?.prompt_hash ? ` · #${t.provenance.prompt_hash}` : "";
    card.innerHTML = `
      ${media}
      ${sheet}
      <div class="row-between">
        <span class="status-${t.status}">${t.status}</span>
        <span class="muted">${t.backend} · ${t.render_ms}ms${hash}</span>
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

  // Cuts history
  const cutsEl = document.getElementById("cuts-list");
  cutsEl.innerHTML = (proj.cuts || [])
    .map(
      (c) =>
        `<div class="item-row"><span><strong>${c.clip_count} clips</strong> · ${c.total_duration_sec}s · ${c.settings?.transition}/${c.settings?.look}</span><span><a href="${c.cut_url}" target="_blank">MP4</a> · <a href="${c.fcpxml_url}" target="_blank">FCPXML</a></span></div>`
    )
    .join("");
}

async function transitionTask(taskId, state) {
  await api(`/api/director/tasks/${taskId}/transition`, {
    method: "POST",
    body: JSON.stringify({ state }),
  });
  if (activeProjectId) await selectProject(activeProjectId);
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
    document.getElementById("compiled-actions").classList.add("hidden");
    await refreshModels();
  } catch (err) {
    showBox("drop-result", `Error: ${err.message}`);
  }
};

document.getElementById("add-compiled-shot-btn").onclick = async () => {
  if (!lastCompiledRecipe || !activeProjectId) return;
  await api(`/api/projects/${activeProjectId}/shots`, {
    method: "POST",
    body: JSON.stringify({
      title: "Compiled Shot",
      prompt: lastCompiledRecipe.prompt || "Imported workflow shot",
      task: lastCompiledRecipe.task,
      width: lastCompiledRecipe.width,
      height: lastCompiledRecipe.height,
      seed: lastCompiledRecipe.seed,
      duration_sec: 2.0,
    }),
  });
  await selectProject(activeProjectId);
  await refreshProjects();
  switchView("shots");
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

document.getElementById("plan-script-btn").onclick = async () => {
  if (!activeProjectId) return;
  const script = document.getElementById("script-input").value.trim();
  if (!script) return;
  const res = await api(`/api/projects/${activeProjectId}/plan-from-script`, {
    method: "POST",
    body: JSON.stringify({ script }),
  });
  document.getElementById("plan-status").textContent = `Added ${res.bible_added} bible, ${res.shots_added} shots, ${res.gates_added} gates`;
  await selectProject(activeProjectId);
  await refreshProjects();
};

document.getElementById("add-bible-btn").onclick = async () => {
  if (!activeProjectId) return;
  const kind = document.getElementById("bible-kind-select").value;
  const name = document.getElementById("bible-name-input").value.trim();
  const description = document.getElementById("bible-desc-input").value.trim();
  if (!name) return;
  await api(`/api/projects/${activeProjectId}/bible`, {
    method: "POST",
    body: JSON.stringify({ kind, name, description }),
  });
  document.getElementById("bible-name-input").value = "";
  document.getElementById("bible-desc-input").value = "";
  await selectProject(activeProjectId);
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

document.getElementById("generate-all-btn").onclick = async () => {
  if (!activeProjectId) return;
  await api(`/api/projects/${activeProjectId}/generate-all`, { method: "POST", body: "{}" });
  await refreshJobs();
};

document.getElementById("render-cut-btn").onclick = async () => {
  if (!activeProjectId) return;
  const transition = document.getElementById("cut-transition").value;
  const look = document.getElementById("cut-look").value;
  const normalize_lufs = document.getElementById("cut-lufs").checked;
  const res = await api(`/api/projects/${activeProjectId}/cut`, {
    method: "POST",
    body: JSON.stringify({ transition, look, normalize_lufs }),
  });
  const preview = document.getElementById("cut-preview");
  preview.innerHTML = `<video controls src="${res.cut_url}"></video><div class="muted">${res.clip_count} clips · ${res.total_duration_sec}s · <a href="${res.cut_url}" target="_blank">Download MP4</a> · <a href="${res.fcpxml_url}" target="_blank">Download FCPXML 1.9</a></div>`;
  preview.classList.remove("hidden");
  await selectProject(activeProjectId);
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
      lastCompiledRecipe = recipe;
      showBox(
        "drop-result",
        `Compiled ${file.name} -> ${recipe.task} (${recipe.width}x${recipe.height}, ${recipe.steps} steps)\nNative: ${recipe.native_compatible}\nWarnings: ${recipe.warnings.join("; ") || "none"}`
      );
      document.getElementById("compiled-actions").classList.remove("hidden");
    } catch (err) {
      showBox("drop-result", `Compile error: ${err.message}`);
    }
  } else {
    showBox("drop-result", `Dropped ${file.name}. Paste its local path above to inspect headers without uploading gigabytes.`);
  }
});

Promise.all([refreshHealth(), refreshModels(), refreshTemplates(), refreshProjects(), refreshJobs()]).catch(console.error);
