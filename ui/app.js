let activeProjectId = null;
let currentGateMode = "report";
let lastCompiledRecipe = null;
let activePollTimer = null;

function showToast(msg, kind = "info") {
  const c = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  c.appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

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

document.querySelectorAll(".chip").forEach((chip) => {
  chip.onclick = () => {
    document.getElementById("quick-prompt-input").value = chip.dataset.sample || "";
  };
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
  try {
    const next = currentGateMode === "report" ? "enforce" : "report";
    await api("/api/settings/gate-mode", { method: "POST", body: JSON.stringify({ mode: next }) });
    showToast(`Gate mode set to ${next}`, "ok");
    await refreshHealth();
  } catch (err) {
    showToast(err.message, "error");
  }
};

async function refreshModels() {
  const { models } = await api("/api/models");
  document.getElementById("models-list").innerHTML = models.length
    ? models
        .map(
          (m) =>
            `<div class="item-row"><span><strong>${m.name}</strong> · ${m.architecture} (${m.format}${
              m.estimated_vram_gb ? ` · ~${m.estimated_vram_gb} GB` : ""
            })</span><span class="muted">${m.license_tier}</span></div>`
        )
        .join("")
    : `<div class="muted">No local models registered yet.</div>`;
}

async function refreshRecipes() {
  const { recipes } = await api("/api/recipes");
  const listEl = document.getElementById("recipes-list");
  listEl.innerHTML = "";
  if (!recipes.length) {
    listEl.innerHTML = `<div class="muted">No saved presets yet. Compile a ComfyUI workflow above and save it.</div>`;
  } else {
    for (const r of recipes) {
      const row = document.createElement("div");
      row.className = "item-row";
      row.innerHTML = `<span><strong>${r.name}</strong> · ${r.task} (${r.recipe?.width || "?"}×${r.recipe?.height || "?"})</span>`;
      const del = document.createElement("button");
      del.className = "icon-btn bad";
      del.textContent = "×";
      del.onclick = async () => {
        await api(`/api/recipes/${r.id}`, { method: "DELETE" });
        await refreshRecipes();
      };
      row.appendChild(del);
      listEl.appendChild(row);
    }
  }
  const sel = document.getElementById("quick-recipe");
  const prev = sel.value;
  sel.innerHTML = `<option value="">Default</option>` + recipes.map((r) => `<option value="${r.id}">${r.name}</option>`).join("");
  if (recipes.some((r) => r.id === prev)) sel.value = prev;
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
      if (!activeProjectId) {
        showToast("Create or select a project first", "error");
        return;
      }
      await api(`/api/projects/${activeProjectId}/apply-template`, {
        method: "POST",
        body: JSON.stringify({ template_id: t.id }),
      });
      showToast(`Added ${t.name} template`, "ok");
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
    const row = document.createElement("div");
    row.className = "proj-row";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `proj-btn ${p.id === activeProjectId ? "active" : ""}`;
    btn.textContent = `${p.name} (${p.shot_count}·${p.approved_takes}✓)`;
    btn.onclick = () => selectProject(p.id);
    const del = document.createElement("button");
    del.type = "button";
    del.className = "icon-btn bad";
    del.textContent = "×";
    del.title = `Delete ${p.name}`;
    del.onclick = async () => {
      await api(`/api/projects/${p.id}`, { method: "DELETE" });
      if (activeProjectId === p.id) activeProjectId = null;
      showToast(`Deleted ${p.name}`, "ok");
      await refreshProjects();
    };
    row.append(btn, del);
    el.appendChild(row);
  }
  if (!activeProjectId && projects.length) {
    await selectProject(projects[0].id);
  }
}

function updateGlobalProgress(jobs) {
  const bar = document.getElementById("global-progress");
  const fill = document.getElementById("global-progress-fill");
  const active = jobs.filter((j) => j.state === "queued" || j.state === "running");
  if (!active.length) {
    bar.classList.add("hidden");
    fill.style.width = "0%";
    return;
  }
  bar.classList.remove("hidden");
  const avg = active.reduce((s, j) => s + Number(j.progress || 0), 0) / active.length;
  fill.style.width = `${Math.max(8, Math.round(avg * 100))}%`;
}

async function refreshJobs() {
  const { jobs } = await api("/api/jobs");
  updateGlobalProgress(jobs);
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
    }, 500);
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
    del.className = "bad icon-btn";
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
    const acts = document.createElement("div");
    acts.className = "item-actions";
    const up = document.createElement("button");
    up.className = "icon-btn";
    up.textContent = "↑";
    up.onclick = async () => {
      await api(`/api/shots/${s.id}/move`, { method: "POST", body: JSON.stringify({ direction: "up" }) });
      await selectProject(id);
    };
    const dn = document.createElement("button");
    dn.className = "icon-btn";
    dn.textContent = "↓";
    dn.onclick = async () => {
      await api(`/api/shots/${s.id}/move`, { method: "POST", body: JSON.stringify({ direction: "down" }) });
      await selectProject(id);
    };
    const gen = document.createElement("button");
    gen.textContent = "Generate";
    gen.onclick = async () => {
      await api("/api/jobs", { method: "POST", body: JSON.stringify({ shot_id: s.id }) });
      showToast(`Queued ${s.title}`, "info");
      await refreshJobs();
    };
    const del = document.createElement("button");
    del.className = "icon-btn bad";
    del.textContent = "×";
    del.onclick = async () => {
      await api(`/api/shots/${s.id}`, { method: "DELETE" });
      await selectProject(id);
      await refreshProjects();
    };
    acts.append(up, dn, gen, del);
    row.appendChild(acts);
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
    card.dataset.takeId = t.id;
    card.innerHTML = `
      ${media}
      ${sheet}
      <div class="row-between">
        <span class="take-status status-${t.status}">${t.status}</span>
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
  showToast(`Gate -> ${state}`, "ok");
  if (activeProjectId) await selectProject(activeProjectId);
}

async function reviewTake(takeId, status) {
  await api(`/api/takes/${takeId}/review`, { method: "POST", body: JSON.stringify({ status }) });
  // Update status badge in-place so existing <video> elements do not abort range requests.
  const card = document.querySelector(`.take-card[data-take-id="${takeId}"]`);
  if (card) {
    const badge = card.querySelector(".take-status");
    if (badge) {
      badge.className = `take-status status-${status}`;
      badge.textContent = status;
    }
  }
  document.getElementById("render-cut-btn").disabled = !document.querySelector(".take-status.status-approved");
  showToast(`Take marked ${status}`, status === "approved" ? "ok" : "info");
  await refreshProjects();
}

// Quick Create
document.getElementById("quick-create-btn").onclick = async () => {
  const prompt = document.getElementById("quick-prompt-input").value.trim();
  if (!prompt) {
    showToast("Enter a prompt first", "error");
    return;
  }
  const style = document.getElementById("quick-style").value;
  const aspect = document.getElementById("quick-aspect").value;
  const duration_sec = Number(document.getElementById("quick-duration").value || 2);
  const accel_profile = document.getElementById("quick-accel").value || "balanced";
  const recipe_id = document.getElementById("quick-recipe").value || null;
  const statusEl = document.getElementById("quick-status");
  const previewEl = document.getElementById("quick-preview");
  statusEl.textContent = "Generating…";
  statusEl.classList.remove("hidden");
  previewEl.classList.add("hidden");

  try {
    const res = await api("/api/quick-create", {
      method: "POST",
      body: JSON.stringify({ prompt, style, aspect, duration_sec, accel_profile, recipe_id }),
    });
    activeProjectId = res.project_id;
    await refreshProjects();
    await refreshJobs();
    const jobId = res.job.id;
    const poll = setInterval(async () => {
      const j = await api(`/api/jobs/${jobId}`);
      if (j.state === "done") {
        clearInterval(poll);
        const proj = await api(`/api/projects/${res.project_id}`);
        const take = proj.takes.find((t) => t.id === j.take_id);
        statusEl.textContent = `Done in ${take ? take.render_ms : 0} ms (${j.backend})`;
        if (take && take.media_url) {
          previewEl.innerHTML = `<video controls src="${take.media_url}"></video><div class="muted"><a href="${take.media_url}" target="_blank">Open MP4</a> · 4×3 sheet in Takes & QC</div>`;
          previewEl.classList.remove("hidden");
        }
        await selectProject(res.project_id);
        await refreshJobs();
        showToast("Quick Create video ready", "ok");
      } else if (j.state === "failed" || j.state === "cancelled") {
        clearInterval(poll);
        statusEl.textContent = `Failed: ${j.error || j.state}`;
        showToast(j.error || "Render failed", "error");
      }
    }, 350);
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
    showToast(err.message, "error");
  }
};

// Sample ComfyUI Workflow compiler button
document.getElementById("sample-workflow-btn").onclick = async () => {
  const sample = {
    "1": { class_type: "UNETLoader", inputs: { unet_name: "ltx_25_distilled.safetensors" } },
    "2": { class_type: "LoraLoaderModelOnly", inputs: { lora_name: "cinematic_turbo.safetensors", strength_model: 0.75 } },
    "3": { class_type: "CLIPTextEncode", inputs: { text: "Calm aerial reveal over sunlit coastal cliffs" } },
    "4": { class_type: "EmptyLTXVLatentVideo", inputs: { width: 960, height: 544, length: 121 } },
    "5": { class_type: "KSampler", inputs: { steps: 8, cfg: 1.5, seed: 42, positive: ["3", 0] } },
    "6": { class_type: "SaveVideo", inputs: {} },
  };
  try {
    const recipe = await api("/api/workflows/compile", {
      method: "POST",
      body: JSON.stringify({ workflow: sample }),
    });
    lastCompiledRecipe = recipe;
    showBox(
      "drop-result",
      `Compiled sample workflow -> ${recipe.task} (${recipe.width}x${recipe.height}, ${recipe.steps} steps)\nModel: ${recipe.model}\nNative: ${recipe.native_compatible}\nWarnings: ${recipe.warnings.join("; ") || "none"}`
    );
    document.getElementById("compiled-actions").classList.remove("hidden");
    showToast("Sample workflow compiled", "ok");
  } catch (err) {
    showToast(err.message, "error");
  }
};

document.getElementById("import-model-btn").onclick = async () => {
  const path = document.getElementById("model-path-input").value.trim();
  if (!path) return;
  try {
    const m = await api("/api/models/import", { method: "POST", body: JSON.stringify({ path }) });
    showBox("drop-result", `Registered: ${m.name}\nArch: ${m.architecture} (${m.format})\nLicense: ${m.license_tier}`);
    document.getElementById("compiled-actions").classList.add("hidden");
    await refreshModels();
    showToast(`Scanned ${m.name}`, "ok");
  } catch (err) {
    showBox("drop-result", `Error: ${err.message}`);
    showToast(err.message, "error");
  }
};

document.getElementById("add-compiled-shot-btn").onclick = async () => {
  if (!lastCompiledRecipe) return;
  if (!activeProjectId) {
    const p = await api("/api/projects", { method: "POST", body: JSON.stringify({ name: "Imported Workflows" }) });
    activeProjectId = p.id;
  }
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
  await refreshProjects();
  await selectProject(activeProjectId);
  showToast("Added compiled recipe as shot", "ok");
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
  showToast(`Created ${p.name}`, "ok");
};

document.getElementById("plan-script-btn").onclick = async () => {
  if (!activeProjectId) {
    showToast("Create or select a project first", "error");
    return;
  }
  const script = document.getElementById("script-input").value.trim();
  if (!script) return;
  const res = await api(`/api/projects/${activeProjectId}/plan-from-script`, {
    method: "POST",
    body: JSON.stringify({ script }),
  });
  document.getElementById("plan-status").textContent = `Added ${res.bible_added} bible, ${res.shots_added} shots, ${res.gates_added} gates`;
  await selectProject(activeProjectId);
  await refreshProjects();
  showToast("Film plan generated", "ok");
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
  const res = await api(`/api/projects/${activeProjectId}/generate-all`, { method: "POST", body: "{}" });
  showToast(`Queued ${res.queued_count} shot(s)`, "info");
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
  showToast("Master cut rendered", "ok");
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

document.getElementById("save-compiled-recipe-btn").onclick = async () => {
  if (!lastCompiledRecipe) return;
  const label = `${lastCompiledRecipe.task.toUpperCase()} ${lastCompiledRecipe.width}x${lastCompiledRecipe.height}`;
  await api("/api/recipes", {
    method: "POST",
    body: JSON.stringify({ name: label, recipe: lastCompiledRecipe, source: "compiled" }),
  });
  await refreshRecipes();
  showToast(`Saved preset: ${label}`, "ok");
};

document.getElementById("scan-folder-btn").onclick = async () => {
  const path = document.getElementById("model-folder-input").value.trim();
  if (!path) return;
  try {
    const res = await api("/api/models/scan-folder", {
      method: "POST",
      body: JSON.stringify({ path, recursive: true }),
    });
    await refreshModels();
    showToast(`Scanned ${res.scanned_count} model(s)`, "ok");
  } catch (err) {
    showToast(err.message, "error");
  }
};

Promise.all([refreshHealth(), refreshModels(), refreshRecipes(), refreshTemplates(), refreshProjects(), refreshJobs()]).catch(console.error);
