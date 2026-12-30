// Browsers give no clipboard to a plain http address, which is how another device at home opens this page.
if (!navigator.clipboard) {
  Object.defineProperty(navigator, "clipboard", { value: {
    writeText: async (text) => {
      const box = document.createElement("textarea");
      box.value = text;
      box.style.cssText = "position:fixed;opacity:0";
      (document.querySelector("dialog[open]") || document.body).append(box);
      box.select();
      const done = document.execCommand("copy");
      box.remove();
      if (!done) throw new Error("copy failed");
    },
  } });
}

let activeProjectId = null;
let currentGateMode = "report";
let lastCompiledRecipe = null;
let activePollTimer = null;
let selectedStartFrame = null;
let selectedEndFrame = null;
let selectedEditPhoto = null;

const ICO = {
  up: '<svg class="ico-sm" viewBox="0 0 24 24"><polyline points="18 15 12 9 6 15"/></svg>',
  down: '<svg class="ico-sm" viewBox="0 0 24 24"><polyline points="6 9 12 15 18 9"/></svg>',
  trash: '<svg class="ico-sm" viewBox="0 0 24 24"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/><path d="M10 11v6M14 11v6"/></svg>',
  play: '<svg class="ico-sm" viewBox="0 0 24 24"><polygon points="5 3 19 12 5 21 5 3" fill="currentColor" stroke="none"/></svg>',
  check: '<svg class="ico-sm" viewBox="0 0 24 24"><polyline points="20 6 9 17 4 12"/></svg>',
  x: '<svg class="ico-sm" viewBox="0 0 24 24"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>',
  edit: '<svg class="ico-sm" viewBox="0 0 24 24"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>',
};

// Names, prompts and model titles come from users and downloaded files: escape them before they go into HTML.
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

const fmtTime = (ms) => {
  const s = Math.round(Number(ms || 0) / 1000);
  return s < 1 ? "under 1 s" : s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`;
};

const MODEL_NAMES = [[/ltx-?_?2\.5/, "LTX 2.5"], [/minimax_?h3/, "MiniMax H3"], [/wan2?[._]2/, "Wan 2.2"], [/z-?_?image/, "Z-Image"], [/flux/, "FLUX"], [/sensenova/, "SenseNova"], [/qwen-?_?image/, "Qwen-Image"], [/dreamshaper/, "DreamShaper"], [/realvis/, "RealVis"]];

// What made a take. ffmpeg_local renders a colour-bar test pattern, never AI output: say so wherever a take is shown.
const friendlyModel = (file) => MODEL_NAMES.find(([re]) => re.test(file.toLowerCase()))?.[1] || file.replace(/\.(safetensors|gguf)$/, "");
const takeLabel = (backend, provenance) => {
  if (backend === "ffmpeg_local") return "TEST PATTERN (no AI model)";
  const file = String(provenance?.model_path || "").split(/[\\/]/).pop();
  const extra = provenance?.enlarged_by === "RelayVSR" ? " · more detail" : provenance?.no_extra_detail ? " · no extra detail this time" : "";
  return file ? friendlyModel(file) + extra : backend || "waiting";
};

function showToast(msg, kind = "info") {
  const c = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  c.appendChild(el);
  setTimeout(() => el.remove(), 3400);
}

// Any button whose request fails shows why, even when its own code has no error handling.
window.addEventListener("unhandledrejection", (e) => showToast(String(e.reason?.message || e.reason).slice(0, 200), "error"));

async function api(url, opts = {}) {
  let res;
  try {
    res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
  } catch {
    document.getElementById("backend-label").textContent = "Engine stopped";
    document.getElementById("backend-dot").classList.add("off");
    throw new Error("The MythicFrame engine is not running. Start MythicFrame again; your work is saved.");
  }
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function showBox(id, text) {
  const el = document.getElementById(id);
  el.textContent = text;
  el.classList.remove("hidden");
}

const FILM_VIEWS = new Set(["bible", "shots", "takes", "cut"]);
let showAllProjects = false;

let currentView = "home";
const isPro = () => document.body.classList.contains("pro");
function switchView(viewName, exact = false) {
  if (viewName === "long" && isPro() && !exact) viewName = "bible"; // Pro: the film pages with every step by hand
  currentView = viewName;
  if (viewName === "drop") {
    refreshPipeline().catch(() => {});
    setTimeout(() => proWriter.draw());
  }
  if (viewName === "long") drawLong().catch(console.error);
  if (viewName === "home") refreshHome().catch(console.error);
  if (viewName === "director") directorSent().then(drawMade).catch(console.error);
  if (["quick", "photo", "assets", "creator", "director", "long"].includes(viewName)) refreshCharacters().catch(console.error);
  document.getElementById(viewName === "drama" ? "drama-film" : "film-home").append(document.querySelector(".film-card")); // one timeline, on both pages
  document.querySelectorAll(".view").forEach((v) => {
    v.querySelectorAll("video").forEach((vid) => {
      try {
        vid.pause();
      } catch {}
    });
    v.classList.add("hidden");
  });
  const target = (!isPro() && document.getElementById(`view-s-${viewName}`)) || document.getElementById(`view-${viewName}`);
  if (target) target.classList.remove("hidden");
  if (!isPro() && typeof simplePages === "object") callSimple(viewName, "show");
  const ws = document.querySelector(".workspace");
  if (ws) ws.scrollTop = 0;
  document.querySelectorAll(".nav-btn").forEach((b) => {
    const isFilmBtn = b.dataset.group === "film";
    const on = b.dataset.view === viewName || (isFilmBtn && FILM_VIEWS.has(viewName));
    b.classList.toggle("active", on);
    on ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current");
    if (on && innerWidth <= 640) requestAnimationFrame(() => b.scrollIntoView({ block: "nearest", inline: "center" }));
  });
  document.querySelector(".rail-projects").classList.toggle("hidden", !FILM_VIEWS.has(viewName)); // they are films
  const stepper = document.getElementById("film-stepper-bar");
  if (stepper) {
    stepper.classList.toggle("hidden", !FILM_VIEWS.has(viewName));
    stepper.querySelectorAll(".film-step-btn").forEach((s) => {
      s.classList.toggle("active", s.dataset.filmView === viewName);
    });
  }
  if (viewName === "cut" && activeProjectId) {
    selectProject(activeProjectId).catch(console.error);
  }
  if (viewName === "drama" && typeof refreshDramaSeries === "function") {
    refreshDramaSeries().catch(console.error);
  }
  if (viewName === "creator" && typeof refreshCreatorProfiles === "function") {
    refreshCreatorProfiles().catch(console.error);
  }
}

document.querySelectorAll(".film-step-btn").forEach((btn) => {
  btn.onclick = () => switchView(btn.dataset.filmView, true);
});
const shortcutsOpenBtn = document.getElementById("shortcuts-open-btn");
if (shortcutsOpenBtn) {
  shortcutsOpenBtn.onclick = () => {
    const modal = document.getElementById("shortcuts-modal");
    if (modal) modal.classList.toggle("hidden");
  };
}
const showAllBtn = document.getElementById("projects-show-all-btn");
if (showAllBtn) {
  showAllBtn.onclick = () => {
    showAllProjects = !showAllProjects;
    showAllBtn.textContent = showAllProjects ? "Fewer" : "All";
    refreshProjects().catch(console.error);
  };
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.onclick = () => switchView(btn.dataset.view);
});
document.getElementById("mcp-jump-btn").onclick = () => switchView("agents");

// One lit button in a group.
function pressOne(boxId, btn) {
  for (const b of document.getElementById(boxId).children) {
    b.classList.toggle("active", b === btn);
    b.setAttribute("aria-pressed", String(b === btn));
  }
}

// Simple hides the fine settings, Pro shows them, on every page.
function setPro(on) {
  const same = isPro() === on;
  document.body.classList.toggle("pro", on);
  if (!same) switchView(!on && FILM_VIEWS.has(currentView) ? "long" : currentView); // the other design of the same page
  localStorage.setItem("mf-pro", on ? "1" : "");
  document.querySelectorAll("[data-pro]").forEach((b) => b.setAttribute("aria-pressed", String((b.dataset.pro === "1") === on)));
}
// Simple is the design at "/" now, so this page is always Pro. Its own simple half stays in the code, hidden.
document.querySelector('[data-pro="0"]').onclick = () => (location.href = "/");
setPro(true);

// Segmented controls & style cards
const ownStyle = document.getElementById("quick-own-style");
document.querySelectorAll("#style-cards .choice").forEach((btn) => {
  btn.onclick = () => {
    pressOne("style-cards", btn);
    const own = "own" in btn.dataset;
    ownStyle.classList.toggle("hidden", !own);
    document.getElementById("quick-style").value = own ? ownStyle.value : btn.dataset.style;
    if (own) ownStyle.focus();
  };
});
ownStyle.oninput = () => (document.getElementById("quick-style").value = ownStyle.value);

document.querySelectorAll("#aspect-pills button").forEach((btn) => {
  btn.onclick = () => {
    pressOne("aspect-pills", btn);
    document.getElementById("quick-aspect").value = btn.dataset.aspect;
    updateVideoResUI();
  };
});

document.querySelectorAll("#duration-pills button").forEach((btn) => {
  btn.onclick = () => {
    pressOne("duration-pills", btn);
    document.getElementById("quick-duration").value = btn.dataset.duration;
    drawQuality("video");
  };
});

const RES_SHORT_SIDE = { "360p": 360, "480p": 480, "720p": 720, "1080p": 1080, "1440p": 1440, "2160p": 2160 };
const PROFILE_DEFAULT_STEPS = { turbo: 4, fast: 8, balanced: 12, quality: 20 };

function computeDims(aspect, resolution, customW, customH) {
  if (resolution === "custom") {
    return `${Math.max(256, Number(customW || 640))}×${Math.max(256, Number(customH || 360))}`;
  }
  const s = RES_SHORT_SIDE[resolution] || 360;
  let w = Math.round((s * 16) / 9), h = s;
  if (aspect === "9:16") { w = s; h = Math.round((s * 16) / 9); }
  else if (aspect === "1:1") { w = s; h = s; }
  else if (aspect === "4:3") { w = Math.round((s * 4) / 3); h = s; }
  w = Math.floor(Math.max(256, w) / 2) * 2;
  h = Math.floor(Math.max(256, h) / 2) * 2;
  return `${w}×${h}`;
}

function updateVideoResUI() {
  const res = document.getElementById("video-resolution").value;
  const aspect = document.getElementById("quick-aspect").value;
  document.getElementById("video-custom-dims").classList.toggle("hidden", res !== "custom");
  document.getElementById("video-res-readout").textContent = computeDims(
    aspect, res, document.getElementById("video-width").value, document.getElementById("video-height").value
  );
}

function updatePhotoResUI() {
  const res = document.getElementById("photo-resolution").value;
  const aspect = document.getElementById("photo-aspect").value;
  document.getElementById("photo-custom-dims").classList.toggle("hidden", res !== "custom");
  document.getElementById("photo-res-readout").textContent = computeDims(
    aspect, res, document.getElementById("photo-width").value, document.getElementById("photo-height").value
  );
}

let videoLoras = null;
let photoLoras = null;
const loraSummary = (picker) => (picker?.refs().length ? ` · ${picker.refs().length} LoRA` : "");

// Show the step count that will really be used; the slider only counts when nothing overrides it.
function syncSteps(prefix, picker) {
  const slider = document.getElementById(`${prefix}-steps`);
  slider.min = picker?.minSteps() || 4;
  const own = picker?.refs().length ? null : modelChoices.find((c) => c.model_id === document.getElementById(`${prefix}-model`).value)?.steps;
  const fixed = picker?.fixedSteps(Number(slider.value)) || own;
  const steps = fixed || Number(slider.value);
  slider.disabled = Boolean(fixed);
  slider.title = fixed ? "Set by the model or its speed-up LoRA" : "";
  document.getElementById(`${prefix}-steps-val`).textContent = fixed ? `${steps} (fixed)` : String(steps);
  return steps;
}

// Quality buttons: each one sets model, LoRA, steps and profile together. What is lit up is read from the panel, never stored apart.
let qualityChoices = { video: [], photo: [] };
const qualityPanel = (kind) => (kind === "video" ? { picker: videoLoras, accel: "quick-accel", pills: "accel-pills" } : { picker: photoLoras, accel: "photo-accel", pills: "photo-accel-pills" });

function activeQuality(kind) {
  const { picker, accel } = qualityPanel(kind);
  const val = (id) => document.getElementById(id).value;
  return qualityChoices[kind].find((q) =>
    val(`${kind}-model`) === q.model_id && val(accel) === q.accel_profile && Number(val(`${kind}-steps`)) === q.steps &&
    JSON.stringify(picker.refs()) === JSON.stringify(q.lora_paths));
}

function setQuality(kind, q) {
  const { picker, accel, pills } = qualityPanel(kind);
  const model = document.getElementById(`${kind}-model`);
  if (model.value !== q.model_id) {
    model.value = q.model_id;
    model.dispatchEvent(new Event("change"));
  }
  document.getElementById(accel).value = q.accel_profile;
  document.querySelectorAll(`#${pills} .seg`).forEach((b) => b.classList.toggle("active", b.dataset.accel === q.accel_profile));
  picker.set(q.lora_paths);
  document.getElementById(`${kind}-steps`).value = String(q.steps);
  updateAdvSummaries();
}

function drawQuality(kind) {
  const list = qualityChoices[kind];
  document.getElementById(`${kind}-quality-group`).classList.toggle("hidden", !list.length);
  if (!list.length) return;
  const box = document.getElementById(`${kind}-quality`);
  const active = activeQuality(kind);
  if (box.children.length !== list.length) {
    box.replaceChildren(...list.map((q) => {
      const btn = document.createElement("button");
      Object.assign(btn, { type: "button", className: kind === "video" ? "choice" : "seg", textContent: q.label });
      btn.dataset.quality = q.id;
      btn.onclick = () => {
        localStorage.setItem(`mf-quality-${kind}`, q.id);
        setQuality(kind, q);
      };
      return btn;
    }));
  }
  for (const btn of box.children) {
    btn.classList.toggle("active", btn.dataset.quality === active?.id);
    btn.setAttribute("aria-pressed", String(btn.dataset.quality === active?.id));
  }
  let note = "Your own settings are on. Pick a button to go back to tested ones.";
  if (active) {
    const [one, five] = active.seconds;
    let seconds = five ? one + ((five - one) / 4) * (Math.min(5, Number(document.getElementById("quick-duration").value)) - 1) : one; // longer clips are drawn smaller, so they take about as long as 5 s
    const photo = kind === "video" && qualityChoices.photo.find((q) => q.id === photoFirst());
    if (photo) seconds += photo.seconds[0] + 30; // the card also has to swap the photo model for the video one
    note = `${active.note}. About ${seconds < 90 ? `${Math.ceil(seconds / 5) * 5} seconds` : `${Math.round(seconds / 30) / 2} minutes`} on an RTX 4080.`;
  }
  const quick = kind === "photo" && active && chosenPeople.photo.size && list.find((q) => q.id === "fast");
  if (quick) note = `Photos with a person always use the quick setting: it keeps the face best. About ${quick.seconds[0] + 3} seconds on an RTX 4080.`;
  document.getElementById(`${kind}-quality-note`).textContent = note;
}

function updateAdvSummaries() {
  const vm = document.getElementById("video-model");
  const vs = document.getElementById("video-adv-summary");
  if (vm && vs) {
    const mName = vm.value === "auto" ? "Auto" : friendlyModel((vm.options[vm.selectedIndex]?.text || vm.value).split(" (")[0]);
    const res = document.getElementById("video-resolution")?.value || "360p";
    const steps = syncSteps("video", videoLoras);
    const prof = document.getElementById("quick-accel")?.value || "balanced";
    vs.textContent = `${mName} · ${res} · ${steps} steps · ${prof}${loraSummary(videoLoras)}`;
  }
  const pm = document.getElementById("photo-model");
  const ps = document.getElementById("photo-adv-summary");
  if (pm && ps) {
    const mName = pm.value === "auto" ? "Auto" : friendlyModel((pm.options[pm.selectedIndex]?.text || pm.value).split(" (")[0]);
    const res = document.getElementById("photo-resolution")?.value || "480p";
    const steps = syncSteps("photo", photoLoras);
    const prof = document.getElementById("photo-accel")?.value || "balanced";
    ps.textContent = `${mName} · ${res} · ${steps} steps · ${prof}${loraSummary(photoLoras)}`;
  }
  drawQuality("video");
  drawQuality("photo");
}

document.getElementById("video-resolution").addEventListener("change", () => { updateVideoResUI(); updateAdvSummaries(); });
document.getElementById("video-width").addEventListener("input", updateVideoResUI);
document.getElementById("video-height").addEventListener("input", updateVideoResUI);
document.getElementById("video-model").addEventListener("change", updateAdvSummaries);
document.getElementById("photo-resolution").addEventListener("change", () => { updatePhotoResUI(); updateAdvSummaries(); });
document.getElementById("photo-width").addEventListener("input", updatePhotoResUI);
document.getElementById("photo-height").addEventListener("input", updatePhotoResUI);
document.getElementById("photo-model").addEventListener("change", () => { updateAdvSummaries(); drawFaceNote(); });

document.getElementById("video-steps").addEventListener("input", (e) => {
  document.getElementById("video-steps-val").textContent = e.target.value;
  updateAdvSummaries();
});
document.getElementById("photo-steps").addEventListener("input", (e) => {
  document.getElementById("photo-steps-val").textContent = e.target.value;
  updateAdvSummaries();
});

document.querySelectorAll("#accel-pills .seg").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll("#accel-pills .seg").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const prof = btn.dataset.accel;
    document.getElementById("quick-accel").value = prof;
    const defSteps = PROFILE_DEFAULT_STEPS[prof] || 12;
    document.getElementById("video-steps").value = String(defSteps);
    document.getElementById("video-steps-val").textContent = String(defSteps);
    updateAdvSummaries();
  };
});

document.querySelectorAll("#photo-accel-pills .seg").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll("#photo-accel-pills .seg").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const prof = btn.dataset.accel;
    document.getElementById("photo-accel").value = prof;
    const defSteps = PROFILE_DEFAULT_STEPS[prof] || 12;
    document.getElementById("photo-steps").value = String(defSteps);
    document.getElementById("photo-steps-val").textContent = String(defSteps);
    updateAdvSummaries();
  };
});

document.querySelectorAll("#video-mode-pills button").forEach((btn) => {
  btn.onclick = () => {
    setVideoMode(btn.dataset.mode);
  };
});

function setVideoMode(mode) {
  pressOne("video-mode-pills", document.querySelector(`#video-mode-pills [data-mode="${mode}"]`));
  document.getElementById("video-mode").value = mode;
  document.getElementById("start-frame-group").classList.toggle("hidden", mode !== "i2v");
  document.getElementById("reference-group").classList.toggle("hidden", mode !== "t2v");
  document.getElementById("photo-first-row").classList.toggle("hidden", mode !== "t2v" || chosenPeople.quick.size > 0);
  document.getElementById("quick-people").parentElement.classList.toggle("hidden", mode === "i2v");
  const swap = mode === "swap";
  document.getElementById("quick-people-label").textContent = swap ? "Who comes in" : "Who is in it";
  document.getElementById("swap-controls-panel").classList.toggle("hidden", !swap);
  document.getElementById("standard-video-controls").classList.toggle("swapping", swap);
  if (swap && Number(document.getElementById("quick-duration").value) > 5) document.querySelector('#duration-pills [data-duration="5"]').click();
  if (swap) [...chosenPeople.quick].slice(1).forEach((id) => chosenPeople.quick.delete(id));
  drawPeoplePicker("quick");
}

// Start and end photo of a clip: your own file, or one sent over from Photo Studio.
const framePhotos = {
  start: { chip: "start-frame-chip", empty: "Choose a photo, or press “Animate” on one you made.", get: () => selectedStartFrame, set: (url) => (selectedStartFrame = url) },
  end: { chip: "end-frame-chip", empty: "The clip ends on this photo.", get: () => selectedEndFrame, set: (url) => (selectedEndFrame = url) },
  edit: { chip: "edit-photo-chip", empty: "Pick a photo, then describe what to change.", full: "Say what to change and what to keep.", get: () => selectedEditPhoto, set: (url) => (selectedEditPhoto = url) },
};

async function pickPhoto(use) {
  const input = document.getElementById("frame-file");
  input.value = "";
  input.onchange = async () => {
    const file = input.files?.[0];
    if (!file) return;
    try {
      const data = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error("Could not read that file"));
        reader.readAsDataURL(file);
      });
      use((await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: file.name, data_base64: data, kind: "image" }) })).url);
    } catch (err) {
      showToast(err.message, "error");
    }
  };
  input.click();
}

// People or products that must look the same: [{ path, name }], the name is used in the prompt.
let referencePhotos = [];
let referenceModel = "";
function drawReferences() {
  const rows = referencePhotos.map((ref, i) => {
    const row = document.createElement("div");
    row.className = "start-frame-chip";
    row.style.marginBottom = "6px";
    const img = document.createElement("img");
    img.className = "start-frame-thumb";
    img.src = ref.path;
    img.alt = ref.name || `Reference ${i + 1}`;
    const name = document.createElement("input");
    name.type = "text";
    name.maxLength = 80;
    name.value = ref.name;
    name.placeholder = "Who or what? e.g. the woman";
    name.setAttribute("aria-label", `Name of reference ${i + 1}`);
    name.style.cssText = "flex:1;min-width:0";
    name.oninput = () => (ref.name = name.value.trim());
    const clear = document.createElement("button");
    clear.type = "button";
    clear.className = "btn-icon danger";
    clear.innerHTML = ICO.x;
    clear.title = "Remove this photo";
    clear.onclick = () => {
      referencePhotos.splice(i, 1);
      drawReferences();
    };
    row.append(img, name, clear);
    return row;
  });
  const hint = document.createElement("div");
  hint.className = "muted tiny";
  const models = modelChoices.filter((c) => (c.blocker || "").includes("reference photos")).map((c) => c.name);
  hint.textContent = referencePhotos.length ? "Use the same names in your words. Saved people are not used together with these." : "";
  const isOwn = (name) => name.toLowerCase().startsWith("minimax_h3_ref2va");
  models.sort((a, b) => isOwn(b) - isOwn(a) || a.localeCompare(b));
  const model = document.createElement("select");
  model.id = "reference-model";
  model.className = "dir-chip-select";
  model.style.cssText = "width:100%;margin-top:6px";
  model.setAttribute("aria-label", "Reference model");
  model.append(...models.map((name) => new Option(isOwn(name) ? "MiniMax's own reference model" : name, name)));
  if (models.includes(referenceModel)) model.value = referenceModel;
  model.onchange = () => (referenceModel = model.value);
  model.classList.toggle("hidden", models.length < 2 || !referencePhotos.length);
  document.getElementById("reference-list").replaceChildren(...rows, hint, model);
}

function drawFramePhoto(which) {
  const slot = framePhotos[which];
  const url = slot.get();
  const chip = document.getElementById(slot.chip);
  const info = document.createElement("div");
  info.style.cssText = "display:flex;align-items:center;gap:8px;min-width:0;flex:1";
  if (url) {
    const img = document.createElement("img");
    img.className = "start-frame-thumb";
    img.src = url;
    img.alt = `${which} photo`;
    info.appendChild(img);
  }
  const text = document.createElement("span");
  text.className = url ? "tiny" : "muted tiny";
  text.textContent = url ? slot.full || `Clip ${which}s here` : slot.empty;
  info.appendChild(text);
  const choose = document.createElement("button");
  choose.type = "button";
  choose.className = "btn-secondary btn-sm";
  choose.style.whiteSpace = "nowrap";
  choose.textContent = url ? "Change" : "Choose photo";
  choose.setAttribute("aria-label", `Choose ${which} photo`);
  choose.onclick = () => pickPhoto((url) => {
    slot.set(url);
    drawFramePhoto(which);
  });
  chip.replaceChildren(info, choose);
  if (url) {
    const clear = document.createElement("button");
    clear.type = "button";
    clear.className = "btn-icon danger";
    clear.innerHTML = ICO.x;
    clear.title = `Remove ${which} photo`;
    clear.onclick = () => {
      slot.set(null);
      drawFramePhoto(which);
    };
    chip.appendChild(clear);
  }
}

function setStartFrame(url, promptHint = "") {
  selectedStartFrame = url;
  drawFramePhoto("start");
  if (!url) return;
  setVideoMode("i2v");
  if (promptHint) {
    const inp = document.getElementById("quick-prompt-input");
    if (!inp.value.trim()) {
      inp.value = promptHint;
      document.getElementById("prompt-char-count").textContent = `${inp.value.length} chars`;
    }
  }
}

// Photo Studio controls
document.querySelectorAll("#photo-style-cards .style-card").forEach((card) => {
  card.onclick = () => {
    document.querySelectorAll("#photo-style-cards .style-card").forEach((c) => c.classList.remove("active"));
    card.classList.add("active");
    setPhotoOwnStyle(false);
    document.getElementById("photo-style").value = card.dataset.style;
  };
});

function setPhotoOwnStyle(on) {
  const btn = document.getElementById("photo-own-btn"), words = document.getElementById("photo-own-style");
  btn.classList.toggle("active", on);
  btn.setAttribute("aria-pressed", String(on));
  words.classList.toggle("hidden", !on);
}
document.getElementById("photo-own-btn").onclick = () => {
  document.querySelectorAll("#photo-style-cards .style-card").forEach((c) => c.classList.remove("active"));
  setPhotoOwnStyle(true);
  document.getElementById("photo-style").value = document.getElementById("photo-own-style").value;
  document.getElementById("photo-own-style").focus();
};
document.getElementById("photo-own-style").oninput = (e) => (document.getElementById("photo-style").value = e.target.value);

document.querySelectorAll("#photo-aspect-pills .seg").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll("#photo-aspect-pills .seg").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("photo-aspect").value = btn.dataset.aspect;
    updatePhotoResUI();
  };
});

document.querySelectorAll(".photo-starter").forEach((card) => {
  card.onclick = () => {
    const inp = document.getElementById("photo-prompt-input");
    inp.value = card.dataset.sample || "";
    document.getElementById("photo-char-count").textContent = `${inp.value.length} chars`;
    inp.focus();
  };
});

document.getElementById("photo-prompt-input").addEventListener("input", (e) => {
  document.getElementById("photo-char-count").textContent = `${e.target.value.length} chars`;
});
document.getElementById("photo-prompt-input").addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    document.getElementById("photo-create-btn").click();
  }
});

document.querySelectorAll("#look-swatches .look-btn").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll("#look-swatches .look-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("cut-look").value = btn.dataset.look;
  };
});

document.querySelectorAll(".starter-card:not(.photo-starter)").forEach((card) => {
  card.onclick = () => {
    const inp = document.getElementById("quick-prompt-input");
    inp.value = card.dataset.sample || "";
    document.getElementById("prompt-char-count").textContent = `${inp.value.length} chars`;
    inp.focus();
  };
});

document.getElementById("quick-prompt-input").addEventListener("input", (e) => {
  document.getElementById("prompt-char-count").textContent = `${e.target.value.length} chars`;
});
document.getElementById("quick-prompt-input").addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    document.getElementById("quick-create-btn").click();
  }
});

// Lightbox
function openLightbox(src) {
  document.getElementById("lightbox-img").src = src;
  document.getElementById("lightbox").classList.remove("hidden");
}
document.getElementById("lightbox-close").onclick = () => document.getElementById("lightbox").classList.add("hidden");
document.getElementById("lightbox").onclick = (e) => {
  if (e.target.id === "lightbox") document.getElementById("lightbox").classList.add("hidden");
};
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    document.getElementById("lightbox").classList.add("hidden");
    document.getElementById("shortcuts-modal").classList.add("hidden");
    return;
  }
  const tag = (e.target?.tagName || "").toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select") return;
  if (e.key === "?") {
    document.getElementById("shortcuts-modal").classList.toggle("hidden");
    return;
  }
  const views = ["home", "director", "photo", "quick", "long", "drama", "creator", "assets", "editing"];
  const idx = Number(e.key) - 1;
  if (idx >= 0 && idx < views.length && e.key.length === 1) {
    switchView(views[idx]);
  }
});
document.getElementById("shortcuts-close").onclick = () =>
  document.getElementById("shortcuts-modal").classList.add("hidden");
document.getElementById("shortcuts-modal").onclick = (e) => {
  if (e.target.id === "shortcuts-modal") document.getElementById("shortcuts-modal").classList.add("hidden");
};
document.getElementById("cut-music-vol").addEventListener("input", (e) => {
  document.getElementById("cut-music-vol-label").textContent = `${Math.round(Number(e.target.value) * 100)}%`;
});

// Copy helpers
async function copyText(text, label) {
  try {
    await navigator.clipboard.writeText(text);
    showToast(`Copied ${label}`, "ok");
  } catch {
    showToast(`Could not copy ${label}`, "error");
  }
}
document.getElementById("copy-http-btn").onclick = () =>
  copyText(document.getElementById("mcp-http-box").textContent.trim(), "HTTP MCP URL");
api("/api/mcp-config").then((cfg) => {
  document.getElementById("mcp-stdio-box").textContent = JSON.stringify(cfg, null, 2);
}).catch(() => {});
document.getElementById("copy-stdio-btn").onclick = () =>
  copyText(document.getElementById("mcp-stdio-box").textContent.trim(), "stdio config");
const copyOpenApiBtn = document.getElementById("copy-openapi-btn");
if (copyOpenApiBtn) {
  copyOpenApiBtn.onclick = () =>
    copyText(document.getElementById("mcp-openapi-box").textContent.trim(), "OpenAPI schema URL");
}
const copyCoreBtn = document.getElementById("copy-core-btn");
if (copyCoreBtn) {
  copyCoreBtn.onclick = () =>
    copyText(document.getElementById("mcp-core-box").textContent.trim(), "Local 8-tool config");
}
document.querySelectorAll("#mcp-client-tabs [data-mcp-tab]").forEach((btn) => {
  btn.onclick = () => {
    const target = btn.getAttribute("data-mcp-tab");
    document.querySelectorAll("#mcp-client-tabs [data-mcp-tab]").forEach((b) =>
      b.classList.toggle("active", b === btn)
    );
    document.querySelectorAll(".mcp-pane[data-mcp-pane]").forEach((pane) =>
      pane.classList.toggle("hidden", pane.getAttribute("data-mcp-pane") !== target)
    );
  };
});

// Health
async function refreshHealth() {
  const h = await api("/api/health");
  currentGateMode = h.gate_mode;
  const vTag = document.getElementById("app-version-tag");
  if (vTag && h.version) vTag.textContent = `v${h.version}`;
  document.getElementById("gpu-badge").textContent = h.gpu_class;
  const active = h.backends.find((b) => b.available);
  const nv = h.hardware?.nvidia;
  const gb = (mib) => (mib / 1024).toFixed(1);
  const label = document.getElementById("backend-label");
  if (active?.name === "torch_cuda") label.textContent = nv?.vram_free_mib != null ? `GPU ready · ${gb(nv.vram_free_mib)} GB free` : "GPU ready";
  else label.textContent = active?.name === "ffmpeg_local" ? "No GPU engine: test patterns only" : `backend: ${active ? active.name : "none"}`;
  label.parentElement.title = nv?.vram_total_mib ? `${gb(nv.vram_free_mib)} of ${gb(nv.vram_total_mib)} GB GPU memory free. Renders need at least 5 GB.` : "";
  document.getElementById("backend-dot").classList.toggle("off", !active);
  document.getElementById("gate-label").textContent = `gate: ${h.gate_mode}`;
  document.getElementById("vram-pill").textContent = h.vram.busy ? `gpu lock: ${h.vram.holder}` : "gpu lock: free";
  document.getElementById("backends-list").innerHTML = h.backends
    .map(
      (b) =>
        `<div class="item-row"><span><strong>${esc(b.name)}</strong> <span class="muted">(${b.kind} · ${b.license})</span></span><span class="badge-status ${
          b.available ? "status-done" : ""
        }">${b.available ? "ready" : b.reason}</span></div>`
    )
    .join("");
}

// Free GPU memory changes with other programs, and work can be started by an AI agent or another window.
setInterval(() => {
  if (document.hidden) return;
  refreshHealth().catch(() => {});
  if (!activePollTimer) refreshJobs().catch(() => {});
}, 10000);

document.getElementById("gate-toggle-btn").onclick = async () => {
  try {
    const next = currentGateMode === "report" ? "enforce" : "report";
    await api("/api/settings/gate-mode", { method: "POST", body: JSON.stringify({ mode: next }) });
    showToast(`Safety gate set to ${next}`, "ok");
    await refreshHealth();
  } catch (err) {
    showToast(err.message, "error");
  }
};

// Models & Recipes
function syncModelDropdown(selectId, kind, choices) {
  const sel = document.getElementById(selectId);
  if (!sel) return;
  const prev = sel.value;
  const cloud = sel.querySelector('optgroup[data-cloud-models="1"]');
  sel.replaceChildren(new Option("Auto (Best Installed)", "auto"));
  const mine = choices.filter((c) => c.kind === kind);
  for (const [label, list] of [
    ["Installed", mine.filter((c) => !c.blocker && !c.helper)],
    ["Not usable yet", mine.filter((c) => c.blocker)],
  ]) {
    if (!list.length) continue;
    const og = document.createElement("optgroup");
    og.label = label;
    for (const c of list) {
      const opt = new Option(c.blocker ? `${c.name} — ${c.blocker}` : `${c.name} (${c.architecture})${c.far ? ", on a network drive: slow to start" : ""}`, c.model_id);
      opt.disabled = Boolean(c.blocker);
      og.appendChild(opt);
    }
    sel.appendChild(og);
  }
  if (cloud) sel.appendChild(cloud);
  if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
}

let modelChoices = [];
let loraChoices = {}; // model id -> LoRAs that fit it
let autoModels = {}; // what "Auto" stands for: {photo, video}
const loraPickers = [];

// List of LoRAs with strengths for the model chosen in `selectId`. Starts with the ones paired with that model.
function createLoraPicker(boxId, selectId, kind, onChange = () => {}) {
  const box = document.getElementById(boxId);
  const sel = document.getElementById(selectId);
  let picked = null; // null: unchanged, use the model's own pairing
  const modelId = () => (sel.value === "auto" ? autoModels[kind] : sel.value);
  const refs = () => picked ?? (pipelineStacks.find((s) => s.model_id === modelId())?.lora_paths || []);
  const set = (list) => {
    picked = list;
    render();
    onChange();
  };
  const render = () => {
    const fits = loraChoices[modelId()] || [];
    box.replaceChildren();
    refs().forEach((ref, i) => {
      const [path, strength] = splitLora(ref);
      const info = fits.find((l) => l.path === path);
      const name = info?.name || path.split(/[\\/]/).pop();
      const row = document.createElement("div");
      row.className = "lora-row";
      const label = document.createElement("span");
      label.className = "lora-name";
      label.textContent = label.title = name;
      const num = document.createElement("input");
      Object.assign(num, { type: "number", min: "0", max: "2", step: "0.05", value: strength, title: "Strength (1 = full)" });
      num.setAttribute("aria-label", `Strength of ${name}`);
      num.onchange = () => set(refs().flatMap((r, k) => (k === i ? joinLora(path, String(Math.min(2, Math.max(0, Number(num.value) || 0)))) : [r])));
      const del = document.createElement("button");
      del.type = "button";
      del.className = "btn-icon";
      del.innerHTML = ICO.x;
      del.setAttribute("aria-label", `Remove ${name}`);
      del.onclick = () => set(refs().filter((_, k) => k !== i));
      row.append(label, num, del);
      box.appendChild(row);
    });
    const add = document.createElement("select");
    add.setAttribute("aria-label", "Add a LoRA");
    add.add(new Option(fits.length ? "+ Add LoRA…" : "No installed LoRA fits this model", ""));
    add.disabled = !fits.length;
    const used = new Set(refs().map((r) => splitLora(r)[0]));
    const good = fits.filter((l) => !l.note);
    const groups = [...new Set(good.map((l) => l.purpose))].sort((a, b) => (a === "Other") - (b === "Other") || a.localeCompare(b));
    for (const [title, list] of [...groups.map((g) => [g, good.filter((l) => l.purpose === g)]), ["May not suit this model", fits.filter((l) => l.note)]]) {
      const free = list.filter((l) => !used.has(l.path));
      if (!free.length) continue;
      const og = document.createElement("optgroup");
      og.label = title;
      for (const l of free) og.appendChild(new Option(l.name + (l.steps ? ` · ${l.steps} steps` : "") + (l.note ? ` · ${l.note}` : ""), l.path));
      add.appendChild(og);
    }
    add.onchange = () => add.value && set([...refs(), add.value]);
    box.appendChild(add);
    if (fits.length) box.appendChild(el("p", { className: "tiny muted lora-help", textContent: `${fits.length === 1 ? "1 LoRA on this PC fits" : `${fits.length} LoRAs on this PC fit`} this model. The Quality button turns on the right speed one by itself. You can add more, for example for skin, looks or camera, each with its own strength.` }));
  };
  sel.addEventListener("change", () => {
    picked = null;
    render();
    onChange();
  });
  const picker = {
    render,
    refs,
    value: () => (picked === null ? undefined : picked),
    set,
    // Steps set by the model (LTX 2.5) or a speed-up LoRA, whatever the slider says; null when the slider decides.
    fixedSteps: (wanted) => {
      if (modelChoices.find((c) => c.model_id === modelId())?.architecture === "ltx") return 8;
      const fits = loraChoices[modelId()] || [];
      const max = refs().map((r) => (Number(splitLora(r)[1]) < 0.9 ? null : fits.find((l) => l.path === splitLora(r)[0])?.steps)).find(Boolean);
      return max ? Math.min(max, wanted) : null;
    },
    // H3 and Wan need this many steps when no speed-up LoRA is on; the engine raises lower numbers by itself.
    minSteps: () => {
      const speed = refs().some((r) => Number(splitLora(r)[1]) >= 0.9 && (loraChoices[modelId()] || []).find((l) => l.path === splitLora(r)[0])?.steps);
      return !speed && ["minimax-h3", "wan"].includes(modelChoices.find((c) => c.model_id === modelId())?.architecture) ? 12 : 4;
    },
  };
  loraPickers.push(picker);
  return picker;
}

async function refreshModels() {
  const { models, choices, loras, auto, quality } = await api("/api/models");
  modelChoices = choices;
  drawReferences();
  loraChoices = loras || {};
  autoModels = auto || {};
  const first = !qualityChoices.video.length && !qualityChoices.photo.length;
  qualityChoices = quality || qualityChoices;
  syncModelDropdown("video-model", "video", choices);
  syncModelDropdown("photo-model", "photo", choices);
  syncModelDropdown("asset-model", "photo", choices);
  syncModelDropdown("dir-model-select", "video", choices);
  drawCreatorModels();
  // Start on the button used last time, or on Fast. A panel that was already changed by hand is left alone.
  if (first) {
    for (const [kind, usual] of [["video", "preview"], ["photo", "fast"]]) {
      const saved = localStorage.getItem(`mf-quality-${kind}`);
      const q = qualityChoices[kind].find((x) => x.id === saved) || qualityChoices[kind].find((x) => x.id === usual) || qualityChoices[kind][0];
      if (q && document.getElementById(`${kind}-model`).value === "auto") setQuality(kind, q);
    }
  }
  if (typeof refreshPipeline === "function") refreshPipeline().catch(() => {});
  if (first) drawDirector(); // it needs the quality buttons
  if (!isPro()) callSimple(currentView, "people"); // and these the list of models
  renderUsableModels();
  const el = document.getElementById("models-list");
  document.getElementById("models-count").textContent = models.length ? `${models.length} files` : "";
  if (!models.length) {
    el.innerHTML = `<div class="muted tiny">No local models scanned yet. Drop a workflow or scan a models folder above.</div>`;
    return;
  }
  el.innerHTML = models
    .map(
      (m) => `
      <div class="model-card">
        <div class="row-between">
          <strong>${m.name}</strong>
          <span class="kind-tag">${esc(m.architecture)}</span>
        </div>
        <div class="muted tiny">${esc(m.format)}${m.estimated_vram_gb ? ` · ~${m.estimated_vram_gb} GB VRAM` : ""}</div>
      </div>`
    )
    .join("");
  filterModels();
}

const FAMILY_LABELS = { "minimax-h3": "MiniMax H3", ltx: "LTX", wan: "Wan", "z-image": "Z-Image", sensenova: "SenseNova", "qwen-image": "Qwen-Image (non-commercial use only)", sdxl: "SDXL", flux: "FLUX", hunyuan: "Hunyuan" };

function renderUsableModels() {
  const row = (name, meta) => {
    const div = document.createElement("div");
    div.className = "item-row";
    const info = document.createElement("div");
    info.style.cssText = "min-width:0;overflow-wrap:anywhere";
    const title = document.createElement("strong");
    title.className = "tiny";
    title.textContent = name;
    const sub = document.createElement("div");
    sub.className = "muted tiny";
    sub.textContent = meta;
    info.append(title, sub);
    div.appendChild(info);
    return div;
  };
  const ready = modelChoices.filter((c) => !c.blocker && !c.helper);
  document.getElementById("home-setup").classList.toggle("hidden", ready.length > 0);
  const blocked = modelChoices.filter((c) => c.blocker);
  document.getElementById("usable-count").textContent = ready.length ? `${ready.length} model${ready.length > 1 ? "s" : ""}` : "";
  const list = document.getElementById("usable-list");
  list.replaceChildren(
    ...ready.map((c) => {
      const fits = (loraChoices[c.model_id] || []).length;
      const family = FAMILY_LABELS[c.architecture] || c.architecture;
      const div = row(c.name, `${family} · ${c.kind} · ${fits ? `${fits} LoRA${fits > 1 ? "s" : ""} fit` : "no LoRAs for it yet"}`);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-secondary btn-sm";
      btn.style.whiteSpace = "nowrap";
      btn.textContent = c.kind === "photo" ? "Use for photos" : "Use for videos";
      btn.setAttribute("aria-label", `${btn.textContent}: ${c.name}`);
      btn.onclick = () => {
        const sel = document.getElementById(`${c.kind}-model`);
        sel.value = c.model_id;
        sel.dispatchEvent(new Event("change", { bubbles: true }));
        switchView(c.kind === "photo" ? "photo" : "quick");
      };
      div.appendChild(btn);
      return div;
    })
  );
  if (!ready.length) {
    list.textContent = "Nothing can render yet. Press Find my models above.";
    list.classList.add("muted", "tiny");
  } else list.classList.remove("muted", "tiny");
  document.getElementById("blocked-details").classList.toggle("hidden", !blocked.length);
  const models = blocked.filter((c) => !c.helper);
  const helpers = blocked.filter((c) => c.helper);
  document.getElementById("blocked-summary").textContent = `${models.length} model${models.length === 1 ? "" : "s"} MythicFrame cannot run yet, and ${helpers.length} helper file${helpers.length === 1 ? "" : "s"}`;
  document.getElementById("blocked-list").replaceChildren(...models.map((c) => row(c.name, c.blocker)));
  document.getElementById("helper-list").textContent = helpers.length ? `Helper files. They never make pictures by themselves, so nothing is wrong with them: ${helpers.map((c) => c.name).join(", ")}` : "";
}

async function busyButton(id, label, work) {
  const btn = document.getElementById(id);
  const text = btn.textContent;
  btn.disabled = true;
  btn.textContent = label;
  try {
    await work();
    await refreshModels();
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = text;
  }
}

document.getElementById("scan-all-btn").onclick = () =>
  busyButton("scan-all-btn", "Searching drives…", async () => {
    const r = await api("/api/models/scan-all", { method: "POST", body: "{}" });
    const el = document.getElementById("scan-folder-status");
    el.className = "tiny status-done";
    el.textContent =
      `${r.total} files in ${r.folders.length} folders, ${r.new} new, ${r.ready.length} models ready.` +
      (r.removed.length ? ` ${r.removed.length} no longer on disk, removed from the list.` : "");
    el.title = r.folders.map((f) => `${f.path}: ${f.found} files, ${f.duplicates} duplicates`).join("\n");
  });

document.getElementById("gather-btn").onclick = () =>
  busyButton("gather-btn", "Gathering… other drives take minutes", async () => {
    const r = await api("/api/models/gather", { method: "POST", body: "{}" });
    const el = document.getElementById("gather-status");
    el.classList.remove("hidden");
    el.textContent =
      `Library: ${r.path}. ${r.linked} linked, ${r.copied} copied; originals kept.` +
      (r.skipped.length ? ` Skipped: ${r.skipped.map((s) => `${s.name} (${s.reason})`).join("; ")}` : "");
  });

function filterModels() {
  const q = document.getElementById("models-filter").value.trim().toLowerCase();
  document.querySelectorAll("#models-list .model-card").forEach((c) => c.classList.toggle("hidden", !c.textContent.toLowerCase().includes(q)));
}
document.getElementById("models-filter").addEventListener("input", filterModels);

async function refreshStarterModels() {
  const grid = document.getElementById("starter-models-grid");
  if (!grid) return;
  try {
    const data = await api("/api/models/starter-catalog");
    const dls = data.downloads || {};
    grid.innerHTML = "";
    for (const m of data.models || []) {
      const st = dls[m.id];
      const tr = document.createElement("tr");
      const kindCls = m.kind === "photo" ? "background:rgba(96,165,250,0.14);color:#93c5fd" : "";
      tr.innerHTML = `
        <td>
          <div style="font-weight:600">${m.name}</div>
          <div class="muted tiny" style="font-size:13px">${m.notes}</div>
        </td>
        <td><span class="kind-tag" style="${kindCls}">${m.kind}</span></td>
        <td class="mono muted" style="font-size:13px">~${m.vram_gb}G / ${m.size_gb}G</td>
        <td style="text-align:right" class="dl-cell"></td>
      `;
      const cell = tr.querySelector(".dl-cell");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-secondary btn-sm";
      btn.style.whiteSpace = "nowrap";
      if (st?.state === "downloading") {
        btn.disabled = true;
        btn.textContent = `${Math.round((st.progress || 0) * 100)}%`;
      } else if (st?.state === "done") {
        btn.textContent = "Ready ✓";
        btn.disabled = true;
      } else {
        btn.textContent = "Download";
        btn.onclick = async () => {
          try {
            await api("/api/models/download", { method: "POST", body: JSON.stringify({ model_id: m.id }) });
            showToast(`Started download: ${m.name}`, "info");
            await refreshStarterModels();
          } catch (err) {
            showToast(err.message, "error");
          }
        };
      }
      cell.appendChild(btn);
      if (st?.state === "failed" && st.error) {
        const errDiv = document.createElement("div");
        errDiv.className = "tiny status-failed";
        errDiv.textContent = st.error.slice(0, 48);
        cell.appendChild(errDiv);
      }
      grid.appendChild(tr);
    }
  } catch (err) {
    console.error("Failed to load starter catalog:", err);
  }
}

let savedRecipes = [];

// A preset sets the whole panel, so what is on screen is what gets rendered.
function applyRecipe(r) {
  const c = r.recipe || {};
  const photo = c.task === "t2i";
  const set = (id, value) => {
    const el = document.getElementById(id);
    if (!el || value === undefined || value === null || value === "") return;
    el.value = value;
    el.dispatchEvent(new Event(el.tagName === "SELECT" ? "change" : "input", { bubbles: true }));
  };
  const at = photo ? "photo" : "video";
  if (!photo) {
    document.querySelector(`#video-mode-pills [data-mode="${c.task}"]`)?.click();
    const want = (c.frames || 49) / (c.fps || 24);
    const pills = [...document.querySelectorAll("#duration-pills button")];
    pills.sort((a, b) => Math.abs(a.dataset.duration - want) - Math.abs(b.dataset.duration - want))[0]?.click();
  }
  // Only Quality renders large videos at their real size; it also resets the steps, so it goes first.
  if (!photo) document.querySelector(`#accel-pills [data-accel="${Math.max(c.width, c.height) > 720 ? "quality" : "balanced"}"]`)?.click();
  if (c.model_id) set(`${at}-model`, c.model_id);
  if (c.lora_paths) (photo ? photoLoras : videoLoras).set(c.lora_paths);
  set(`${at}-resolution`, "custom");
  set(`${at}-width`, c.width);
  set(`${at}-height`, c.height);
  set(`${at}-steps`, c.steps);
  const prompt = document.getElementById(photo ? "photo-prompt-input" : "quick-prompt-input");
  if (!prompt.value.trim() && c.prompt) set(prompt.id, c.prompt);
  updateAdvSummaries();
  showToast(`Preset set: ${r.name}`, "ok");
}
for (const id of ["quick-recipe", "photo-recipe"]) {
  document.getElementById(id)?.addEventListener("change", (e) => {
    const r = savedRecipes.find((x) => x.id === e.target.value);
    if (r) applyRecipe(r);
  });
}

async function refreshRecipes() {
  const { recipes } = await api("/api/recipes");
  const listEl = document.getElementById("recipes-list");
  listEl.innerHTML = "";
  if (!recipes.length) {
    listEl.innerHTML = `<div class="muted tiny">No saved presets yet. Compile a ComfyUI workflow above and save it.</div>`;
  } else {
    for (const r of recipes) {
      const row = document.createElement("div");
      row.className = "item-row";
      row.innerHTML = `<span><strong>${esc(r.name)}</strong> <span class="muted">· ${r.task} (${r.recipe?.width || "?"}×${r.recipe?.height || "?"})</span></span>`;
      const del = document.createElement("button");
      del.className = "btn-icon danger";
      del.innerHTML = ICO.trash;
      del.title = "Delete preset";
      del.onclick = async () => {
        await api(`/api/recipes/${r.id}`, { method: "DELETE" });
        await refreshRecipes();
      };
      row.appendChild(del);
      listEl.appendChild(row);
    }
  }
  savedRecipes = recipes;
  const sel = document.getElementById("quick-recipe");
  const prev = sel.value;
  const optsHtml =
    `<option value="">No preset</option>` +
    recipes.map((r) => `<option value="${r.id}">${esc(r.name)}</option>`).join("");
  sel.innerHTML = optsHtml;
  if (recipes.some((r) => r.id === prev)) sel.value = prev;
  const psel = document.getElementById("photo-recipe");
  if (psel) {
    const pprev = psel.value;
    psel.innerHTML = optsHtml;
    if (recipes.some((r) => r.id === pprev)) psel.value = pprev;
  }
}

let lastCompiledName = "";
function showCompiledRecipe(recipe, label = "Compiled workflow") {
  lastCompiledRecipe = recipe;
  lastCompiledName = label.replace(/\.json$/i, "");
  setModelsTab("advanced");
  document.getElementById("compiled-card").classList.remove("hidden");
  const chips = document.getElementById("recipe-chips");
  chips.innerHTML = [
    `<span class="stat-chip">Task: <strong>${recipe.task}</strong></span>`,
    `<span class="stat-chip">Size: <strong>${recipe.width}×${recipe.height}</strong></span>`,
    `<span class="stat-chip">Steps: <strong>${recipe.steps}</strong></span>`,
    `<span class="stat-chip">Model: <strong>${recipe.model || "auto"}</strong></span>`,
    `<span class="stat-chip">LoRAs: <strong>${(recipe.loras || []).length}</strong></span>`,
    `<span class="stat-chip"><strong class="${recipe.model_id && !(recipe.problems || []).length ? "status-done" : "status-failed"}">${recipe.model_id && !(recipe.problems || []).length ? "Ready to use" : "Something is missing"}</strong></span>`,
  ].join("");
  showBox(
    "drop-result",
    `${label} -> ${recipe.task} (${recipe.width}x${recipe.height}, ${recipe.steps} steps)\nModel: ${
      recipe.model || "auto"
    }\n${[...(recipe.problems || []), ...recipe.warnings].join("\n") || "Everything this workflow needs is here."}`
  );
}

// Templates
async function refreshTemplates() {
  const { templates } = await api("/api/templates");
  const bar = document.getElementById("templates-bar");
  bar.innerHTML = "";
  for (const t of templates) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "tpl-card";
    btn.innerHTML = `<strong>${esc(t.name)}</strong><span class="muted tiny">${esc(t.description)}</span><span class="kind-tag" style="align-self:flex-start;margin-top:4px">${t.shots.length} shots</span>`;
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

function isInternalProject(name) {
  const n = String(name || "");
  return (
    n === "Video Studio" ||
    n === "Photo Studio" ||
    n === "Asset Sheets" ||
    n === "Quick Creates" ||
    n.startsWith("IG · ") ||
    n.startsWith("Persona: ") ||
    / Ep \d+$/.test(n) ||
    n.startsWith("Vertical Drama ")
  );
}

// Projects
async function refreshProjects() {
  const { projects } = await api("/api/projects");
  const filtered = showAllProjects ? projects : projects.filter((p) => !isInternalProject(p.name));
  const displayList = filtered; // clips, dramas and characters have their own pages
  document.getElementById("project-count").textContent = String(displayList.length);
  const el = document.getElementById("projects-list");
  el.innerHTML = "";
  for (const p of displayList) {
    const row = document.createElement("div");
    row.className = "proj-row";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.dataset.id = p.id;
    btn.className = `proj-btn ${p.id === activeProjectId ? "active" : ""}`;
    btn.innerHTML = `<span class="proj-name">${esc(p.name)}</span><span class="proj-meta">${p.shot_count}·${p.approved_takes}✓</span>`;
    btn.onclick = async () => {
      if (document.getElementById("film-stepper-bar").classList.contains("hidden")) switchView("shots");
      await selectProject(p.id);
    };
    const del = document.createElement("button");
    del.type = "button";
    del.className = "btn-icon danger";
    del.innerHTML = ICO.x;
    del.title = `Delete ${p.name}`;
    del.onclick = async () => {
      if (p.shot_count && !confirm(`Delete "${p.name}" with its ${p.shot_count} shot(s) and takes? This cannot be undone.`)) return;
      await api(`/api/projects/${p.id}`, { method: "DELETE" });
      if (activeProjectId === p.id) activeProjectId = null;
      showToast(`Deleted ${p.name}`, "ok");
      await refreshProjects();
    };
    row.append(btn, del);
    el.appendChild(row);
  }
  if (!activeProjectId && displayList.length) {
    await selectProject(displayList[0].id);
  }
}

// Progress & Jobs
// The top bar says on every page what is being made, how far it is and for how long.
let workSince = [null, 0];
function showWork(jobs) {
  const now = jobs.find((j) => j.state === "running") || jobs.findLast((j) => j.state === "queued");
  const label = document.getElementById("work-label");
  const stop = document.getElementById("work-stop");
  label.classList.toggle("hidden", !now);
  stop.classList.toggle("hidden", !now);
  document.getElementById("backend-pill").classList.toggle("working", Boolean(now));
  if (!now) return;
  if (workSince[0] !== now.id + now.state) workSince = [now.id + now.state, now.admission?.started * 1000 || Date.now()];
  const what = /photo/.test(now.backend) || now.task === "t2i" ? "photo" : "video";
  const waiting = jobs.filter((j) => j.state === "queued" && j !== now).length;
  const pct = Math.round((now.progress || 0) * 100);
  const doing = now.state === "running" ? `Making a ${what} · ${pct ? `${pct}%` : "getting ready"} · ${fmtTime(Date.now() - workSince[1])}`
    : now.admission?.status === "waiting" ? `Waiting: ${now.admission.reasons[0]}` : `Next: a ${what}`;
  label.textContent = doing + (waiting ? ` · ${waiting} more waiting` : "");
  label.title = label.textContent;
  stop.onclick = () => stopJob(now.id);
}

function updateGlobalProgress(jobs) {
  showWork(jobs);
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
  fill.style.width = `${Math.max(10, Math.round(avg * 100))}%`;
}

let lastJobStates = "";
const shotTitles = new Map();
async function refreshJobs() {
  const { jobs } = await api("/api/jobs");
  updateGlobalProgress(jobs);
  const el = document.getElementById("jobs-list");
  const states = jobs.map((j) => j.id + j.state).join();
  const changed = states !== lastJobStates;
  lastJobStates = states;
  if (changed && currentView === "director") drawMade();
  if (changed && currentView === "home") refreshHome().catch(() => {});
  el.innerHTML = "";
  if (!jobs.length) {
    el.innerHTML = `<div class="muted tiny">Nothing is being made.</div>`;
  } else {
    // Finished ones show on the page itself; what is left is in work, or needs a decision.
    const open = jobs.filter((j) => shotTitles.has(j.shot_id) && ["queued", "running", "failed"].includes(j.state)).slice(0, 15);
    if (!open.length) el.innerHTML = `<div class="muted tiny">Nothing is being made.</div>`;
    for (const j of open) {
      const row = document.createElement("div");
      row.className = "item-row";
      const leftSpan = document.createElement("span");
      leftSpan.innerHTML = `<strong>${esc(shotTitles.get(j.shot_id))}</strong> · <span class="badge-status status-${j.state}">${j.state}</span> · ${Math.round(
        j.progress * 100
      )}% <span class="muted">· ${takeLabel(j.backend)}</span>`;
      if (j.state === "failed" && j.error) {
        const errEl = document.createElement("div");
        errEl.className = "muted tiny";
        errEl.style.cssText = "color:var(--danger,#ef4444);margin-top:2px";
        errEl.textContent = String(j.error).slice(0, 140);
        leftSpan.appendChild(errEl);
      }
      if (j.state === "queued" && j.admission?.status === "waiting") {
        const why = document.createElement("div");
        why.className = "muted tiny";
        why.style.marginTop = "2px";
        why.textContent = `Waiting: ${j.admission.reasons[0]}`;
        leftSpan.appendChild(why);
      }
      row.appendChild(leftSpan);
      if (j.state === "queued" || j.state === "running") {
        const cancel = document.createElement("button");
        cancel.className = "btn-secondary btn-sm";
        cancel.textContent = j.state === "running" ? "Stop" : "Cancel";
        cancel.onclick = () => stopJob(j.id);
        row.appendChild(cancel);
      } else if (j.state === "failed" || j.state === "cancelled") {
        const retry = document.createElement("button");
        retry.className = "btn-secondary btn-sm";
        retry.textContent = "Retry";
        retry.onclick = async () => {
          try {
            await api(`/api/jobs/${j.id}/retry`, { method: "POST", body: "{}" });
            showToast(`Retried ${j.id}`, "ok");
            await refreshJobs();
          } catch (err) {
            showToast(err.message, "error");
          }
        };
        row.appendChild(retry);
      }
      el.appendChild(row);
    }
  }
  const hasActive = jobs.some((j) => j.state === "queued" || j.state === "running");
  if (hasActive && !activePollTimer) {
    activePollTimer = setInterval(async () => {
      try {
        // Rebuilding the project reloads every clip on the page, so only do it when a job started or finished.
        if ((await refreshJobs()) && activeProjectId) {
          await refreshHealth();
          await selectProject(activeProjectId);
        }
      } catch {} // server restarting; the next tick tries again
    }, 1200);
  } else if (!hasActive && activePollTimer) {
    clearInterval(activePollTimer);
    activePollTimer = null;
  }
  return changed;
}

async function stopJob(id) {
  try {
    await api(`/api/jobs/${id}/cancel`, { method: "POST", body: "{}" });
    showToast("Stopping. The GPU is free again after the current step.", "ok");
    await refreshJobs();
  } catch (err) {
    showToast(err.message, "error");
  }
}

// Follow one render on a studio stage: progress, elapsed time, Stop button, then onDone(take).
function watchJob(jobId, projectId, prefix, onDone) {
  const $ = (name) => document.getElementById(name);
  const [status, stop, overlay, empty, preview] = [`${prefix}-status`, `${prefix}-stop-btn`, ...(prefix === "photo" ? ["photo-rendering", "photo-empty", "photo-preview"] : ["stage-rendering", "stage-empty", "quick-preview"])].map($);
  const started = Date.now();
  stop.onclick = () => stopJob(jobId);
  let busy = false;
  const poll = setInterval(async () => {
    if (busy) return;
    busy = true;
    try {
      const j = await api(`/api/jobs/${jobId}`);
      const label = j.admission?.status === "waiting" ? `Waiting: ${j.admission.reasons[0]}` : j.state === "queued" ? "Waiting in the queue" : `Rendering ${Math.round(j.progress * 100)}%`;
      status.textContent = `${label} · ${fmtTime(Date.now() - started)}`;
      if (!["done", "failed", "cancelled"].includes(j.state)) return;
      clearInterval(poll);
      overlay.classList.add("hidden");
      if (j.state === "done") {
        const proj = await api(`/api/projects/${projectId}`);
        onDone(proj.takes.find((t) => t.id === j.take_id));
        await selectProject(projectId);
      } else {
        empty.classList.toggle("hidden", !preview.classList.contains("hidden"));
        showToast(j.state === "cancelled" ? "Render stopped" : j.error || "Render failed", j.state === "cancelled" ? "info" : "error");
      }
      await refreshJobs();
    } catch {
      // one missed poll is not a failed render
    } finally {
      busy = false;
    }
  }, 700);
}

function renderPhotoStrip(takes) {
  const photos = takes.filter((t) => (t.media_url || "").endsWith(".png"));
  const bar = document.getElementById("recent-photos");
  const track = document.getElementById("photo-strip-track");
  if (!photos.length) {
    bar.classList.add("hidden");
    return;
  }
  bar.classList.remove("hidden");
  track.innerHTML = "";
  for (const t of photos.slice(0, 8)) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "film-thumb";
    btn.innerHTML = `<img src="${t.media_url}" alt="Photo thumbnail"/><div class="film-thumb-cap">${esc(takeLabel(t.backend, t.provenance))} · ${fmtTime(t.render_ms)}</div>`;
    btn.onclick = () => showPhotoOnStage(t, t.provenance?.prompt || "");
    track.appendChild(withBin(btn, t.id));
  }
}

function showPhotoOnStage(take, promptHint = "") {
  const url = take.media_url;
  const emptyEl = document.getElementById("photo-empty");
  const preview = document.getElementById("photo-preview");
  preview.dataset.take = take.id;
  callSimple("photo", "showTake", take, promptHint);
  emptyEl.classList.add("hidden");
  preview.innerHTML = `<img src="${url}" alt="Generated photo"/><div class="stage-meta-bar"><span class="stage-meta-pill">${esc(takeLabel(take.backend, take.provenance))} · ${fmtTime(take.render_ms)}</span><span class="stage-meta-pill" style="display:flex;gap:10px"><a href="${url}" download>Download PNG</a><button type="button" class="btn-link" id="edit-photo-btn">Change this photo</button><button type="button" class="btn-link" id="animate-photo-btn">Animate it →</button><button type="button" class="btn-link danger-text" id="delete-photo-btn">Delete</button></span></div>`;
  preview.querySelector("#delete-photo-btn").onclick = () => askDelete([take.id]);
  preview.querySelector("img").onclick = () => openLightbox(url);
  preview.querySelector("#edit-photo-btn").onclick = (e) => {
    e.stopPropagation();
    selectedEditPhoto = url.split("?")[0];
    drawFramePhoto("edit");
    const input = document.getElementById("photo-prompt-input");
    input.value = "";
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.focus();
  };
  const animBtn = preview.querySelector("#animate-photo-btn");
  if (animBtn) {
    animBtn.onclick = (e) => {
      e.stopPropagation();
      setStartFrame(url, promptHint);
      switchView("quick");
      showToast("Start frame sent to Video Studio", "ok");
    };
  }
  preview.classList.remove("hidden");
}

function showVideoOnStage(take) {
  const preview = document.getElementById("quick-preview");
  preview.dataset.take = take.id;
  document.getElementById("stage-empty").classList.add("hidden");
  preview.innerHTML = `<video controls autoplay src="${take.media_url}"></video><div class="stage-meta-bar"><span class="stage-meta-pill">${esc(takeLabel(take.backend, take.provenance))} · ${fmtTime(take.render_ms)}</span></div>`;
  preview.classList.remove("hidden");
  const act = (text, onclick, cls = "") => el("button", { type: "button", className: `btn-secondary ${cls}`, textContent: text, onclick });
  const box = document.getElementById("video-actions");
  box.replaceChildren(
    act("Edit this clip", () => openInEditor(take)),
    el("a", { className: "btn-secondary", href: take.media_url, download: "", textContent: "Save" }),
    act("Try again", () => document.getElementById("quick-create-btn").click()),
    act("Delete", () => askDelete([take.id]), "danger-text"),
  );
  box.classList.remove("hidden");
}
let openInEditor = () => {}; // set by the Edit a Clip page

// Nothing on the stage any more: its clip was deleted.
function clearStage(ids) {
  const done = (id) => ids.includes(id);
  for (const [box, empty] of [["quick-preview", "stage-empty"], ["photo-preview", "photo-empty"]]) {
    const node = document.getElementById(box);
    if (!done(node.dataset.take)) continue;
    node.replaceChildren();
    node.classList.add("hidden");
    document.getElementById(empty).classList.remove("hidden");
    if (box === "quick-preview") document.getElementById("video-actions").classList.add("hidden");
  }
}

function renderFilmstrip(takes) {
  renderPhotoStrip(takes);
  const videos = takes.filter((t) => !(t.media_url || "").endsWith(".png"));
  const bar = document.getElementById("recent-filmstrip");
  const track = document.getElementById("filmstrip-track");
  if (!videos.length) {
    bar.classList.add("hidden");
    return;
  }
  bar.classList.remove("hidden");
  track.innerHTML = "";
  for (const t of videos.slice(0, 8)) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "film-thumb";
    btn.innerHTML = `${t.poster_url || t.contact_sheet_url ? `<img src="${t.poster_url || t.contact_sheet_url}" alt=""/>` : ""}<div class="film-thumb-cap">${esc(takeLabel(t.backend, t.provenance))} · ${fmtTime(t.render_ms)}</div>`;
    btn.onclick = () => showVideoOnStage(t);
    track.appendChild(withBin(btn, t.id));
  }
}

async function selectProject(id) {
  activeProjectId = id;
  document.querySelectorAll(".proj-btn").forEach((b) => b.classList.toggle("active", b.dataset.id === id));
  const proj = await api(`/api/projects/${id}`);
  if (activeProjectId !== id) return; // another project was opened meanwhile
  document.getElementById("render-cut-btn").disabled = !proj.shots.length || proj.shots.some((s) => !s.take_id);
  renderFilmstrip(proj.takes);

  shotTitles.clear();
  for (const s of proj.shots) shotTitles.set(s.id, s.title);
  lastJobStates = "";

  // Story Bible
  syncSceneBibleDropdowns(proj.bible || []);
  const bibleEl = document.getElementById("bible-list");
  bibleEl.innerHTML = "";
  if (!(proj.bible || []).length) {
    bibleEl.innerHTML = `<div class="muted tiny">Nothing here yet.</div>`;
  } else {
    for (const e of proj.bible) {
      const card = document.createElement("div");
      card.className = "bible-card";
      card.innerHTML = `<div class="row-between"><span class="kind-tag">${e.kind}</span></div><strong>${esc(e.name)}</strong><div class="muted tiny">${esc(e.description)}</div>`;
      const del = document.createElement("button");
      del.className = "btn-secondary btn-sm";
      del.style.alignSelf = "flex-start";
      del.textContent = "Remove";
      del.onclick = async () => {
        await api(`/api/bible/${e.id}`, { method: "DELETE" });
        await selectProject(id);
      };
      card.appendChild(del);
      bibleEl.appendChild(card);
    }
  }

  // Director Gate Stepper
  const dirEl = document.getElementById("director-list");
  dirEl.innerHTML = "";
  if (!(proj.director_tasks || []).length) {
    dirEl.innerHTML = `<div class="muted tiny">Nothing to check yet.</div>`;
  } else {
    for (const t of proj.director_tasks) {
      const card = document.createElement("div");
      card.className = `gate-card ${t.state}`;
      card.innerHTML = `<div class="row-between"><strong>${t.gate || t.capability}</strong><span class="badge-status status-${t.state}">${t.state}</span></div><div class="muted tiny">${t.capability}</div>`;
      if (t.state === "queued") {
        const b = document.createElement("button");
        b.className = "btn-secondary btn-sm";
        b.textContent = "Start Gate";
        b.onclick = () => transitionTask(t.id, "running");
        card.appendChild(b);
      } else if (t.state === "running") {
        const next = t.requires_approval ? "awaiting_approval" : "done";
        const b = document.createElement("button");
        b.className = "btn-primary btn-sm";
        b.textContent = t.requires_approval ? "Request Approval" : "Complete";
        b.onclick = () => transitionTask(t.id, next);
        card.appendChild(b);
      } else if (t.state === "awaiting_approval") {
        const b = document.createElement("button");
        b.className = "btn-approve";
        b.innerHTML = `${ICO.check} Approve Gate`;
        b.onclick = () => transitionTask(t.id, "done");
        card.appendChild(b);
      }
      dirEl.appendChild(card);
    }
  }

  drawFilm(proj);

  // Takes & QC
  const takesEl = document.getElementById("takes-list");
  takesEl.innerHTML = "";
  if (!proj.takes.length) {
    takesEl.innerHTML = `<div class="card muted tiny">No clips yet. Make them in step 2.</div>`;
  } else {
    for (const t of proj.takes) {
      const card = document.createElement("div");
      card.className = "take-card";
      card.dataset.takeId = t.id;
      const hash = t.provenance?.prompt_hash ? ` · #${t.provenance.prompt_hash}` : "";

      const mediaWrap = document.createElement("div");
      mediaWrap.className = "take-media";
      const vid = document.createElement("video");
      vid.controls = true;
      vid.preload = "none";
      if (t.poster_url) vid.poster = t.poster_url;
      vid.src = t.media_url || "";
      const img = document.createElement("img");
      img.src = t.contact_sheet_url || "";
      img.alt = "4x3 QC sheet";
      img.className = "hidden";
      img.onclick = () => openLightbox(t.contact_sheet_url);
      mediaWrap.append(vid, img);

      const body = document.createElement("div");
      body.className = "take-body";
      const metaRow = document.createElement("div");
      metaRow.className = "row-between";
      metaRow.innerHTML = `<span class="take-status badge-status status-${t.status}">${t.status.replace("_", " ")}</span>`;

      if (t.contact_sheet_url) {
        const toggle = document.createElement("div");
        toggle.className = "media-toggle";
        const bVid = document.createElement("button");
        bVid.textContent = "Video";
        bVid.className = "active";
        const bSheet = document.createElement("button");
        bSheet.textContent = "Frames";
        bVid.onclick = () => {
          vid.classList.remove("hidden");
          img.classList.add("hidden");
          bVid.classList.add("active");
          bSheet.classList.remove("active");
        };
        bSheet.onclick = () => {
          vid.classList.add("hidden");
          img.classList.remove("hidden");
          bSheet.classList.add("active");
          bVid.classList.remove("active");
        };
        toggle.append(bVid, bSheet);
        metaRow.appendChild(toggle);
      }

      const prov = document.createElement("div");
      prov.className = "muted tiny mono";
      prov.textContent = `${takeLabel(t.backend, t.provenance)} · ${fmtTime(t.render_ms)}${hash}`;

      const noteInput = document.createElement("input");
      noteInput.type = "text";
      noteInput.className = "review-note-input";
      noteInput.placeholder = "Review note…";
      noteInput.value = t.note || "";

      const actions = document.createElement("div");
      actions.className = "take-actions";
      const okBtn = document.createElement("button");
      okBtn.className = "btn-approve";
      okBtn.innerHTML = `${ICO.check} Approve`;
      okBtn.onclick = () => reviewTake(t.id, "approved", noteInput.value);
      const badBtn = document.createElement("button");
      badBtn.className = "btn-reject";
      badBtn.innerHTML = `${ICO.x} Reject`;
      const hdBtn = document.createElement("button");
      hdBtn.className = "btn-secondary btn-sm";
      hdBtn.textContent = "Make in 1080p";
      hdBtn.title = "Render this shot again with the same seed: up to 1280 px for real, then enlarged to 1080p";
      hdBtn.onclick = async () => {
        hdBtn.disabled = true;
        try {
          const pr = await api(`/api/takes/${t.id}/promote-hd`, {
            method: "POST",
            body: JSON.stringify({ resolution: "1080p", steps: 14 }),
          });
          showToast(`Queued 1080p version (seed ${pr.locked_seed})`, "ok");
        } catch (err) {
          showToast(err.message, "error");
        } finally {
          hdBtn.disabled = false;
        }
      };
      badBtn.onclick = () => reviewTake(t.id, "rejected", noteInput.value);
      actions.append(okBtn, badBtn, hdBtn, binButton(t.id));

      body.append(metaRow, prov, noteInput, actions);
      card.append(mediaWrap, body);
      takesEl.appendChild(card);
    }
  }

  // Visual Timeline Track
  const tl = document.getElementById("timeline-track");
  const inFilm = proj.shots.map((x) => proj.takes.find((t) => t.id === x.take_id));
  tl.replaceChildren(
    ...proj.shots.map((x, i) => {
      const t = inFilm[i];
      const clip = el("div", { className: `tl-clip${t ? "" : " empty"}` }, el("span", { className: "tl-clip-title", textContent: `${i + 1}. ${x.title}` }), el("span", { className: "tl-clip-dur", textContent: t ? `${Number(t.duration_sec || 0).toFixed(1)}s` : "No clip yet" }));
      clip.style.flex = Math.max(1, Number(t?.duration_sec || x.duration_sec || 2));
      return clip;
    })
  );
  if (!inFilm.length) tl.innerHTML = `<div class="muted tiny" style="align-self:center">No shots yet. Make them in step 2.</div>`;

  // Cuts history
  const cutsEl = document.getElementById("cuts-list");
  cutsEl.innerHTML = (proj.cuts || []).length
    ? proj.cuts
        .map(
          (c) =>
            `<div class="item-row"><span><strong>${c.clip_count} clips</strong> · ${c.total_duration_sec}s <span class="muted">· ${c.settings?.transition} / ${c.settings?.look}</span></span><span class="item-actions"><a href="${c.cut_url}" target="_blank">MP4</a> · <a href="${c.fcpxml_url}" target="_blank">FCPXML</a></span></div>`
        )
        .join("")
    : `<div class="muted tiny">No mastered cuts rendered yet.</div>`;
  (proj.cuts || []).forEach((c, i) => cutsEl.children[i].querySelector(".item-actions").append(binButton(c.id, () => {
    const shown = document.querySelector("#cut-preview video");
    if (shown?.getAttribute("src") === c.cut_url) document.getElementById("cut-preview").replaceChildren();
  })));
}

async function transitionTask(taskId, state) {
  await api(`/api/director/tasks/${taskId}/transition`, {
    method: "POST",
    body: JSON.stringify({ state }),
  });
  showToast(`Gate -> ${state}`, "ok");
  if (activeProjectId) await selectProject(activeProjectId);
}

async function reviewTake(takeId, status, note = "") {
  await api(`/api/takes/${takeId}/review`, { method: "POST", body: JSON.stringify({ status, note }) });
  const card = document.querySelector(`.take-card[data-take-id="${takeId}"]`);
  if (card) {
    const badge = card.querySelector(".take-status");
    if (badge) {
      badge.className = `take-status badge-status status-${status}`;
      badge.textContent = status;
    }
  }
  showToast(`Take marked ${status}`, status === "approved" ? "ok" : "info");
  await refreshProjects();
}

// Quick Create
const customDims = (prefix) =>
  document.getElementById(`${prefix}-resolution`).value === "custom"
    ? { width: Number(document.getElementById(`${prefix}-width`).value), height: Number(document.getElementById(`${prefix}-height`).value) }
    : {};

// Everything the Video Studio panel is set to; Generate and 4x Seeds send the same settings.
function videoPayload() {
  const val = (id) => document.getElementById(id).value;
  const task = val("video-mode") || "t2v";
  if (task === "swap") {
    if (!swapClip) throw new Error("Choose your video first");
    if (!val("swap-who").trim()) throw new Error("Say who gets replaced");
    if (!chosenPeople.quick.size) throw new Error("Pick the person who comes in");
    return { task: "t2v", prompt: val("swap-who").trim(), source_video: swapClip.url, source_start: Number(val("swap-start")) || 0, duration_sec: Number(val("quick-duration")), characters: [...chosenPeople.quick] };
  }
  const prompt = val("quick-prompt-input").trim();
  if (!prompt) throw new Error("Enter a prompt first");
  if (task === "i2v" && !selectedStartFrame && !selectedEndFrame) throw new Error("Choose a start photo first");
  return {
    task, prompt, ...customDims("video"),
    style: val("quick-style"), aspect: val("quick-aspect"), resolution: val("video-resolution"), steps: Number(val("video-steps")),
    model_name: val("video-model"), duration_sec: Number(val("quick-duration")), accel_profile: val("quick-accel"),
    recipe_id: val("quick-recipe") || null, start_image: task === "i2v" ? selectedStartFrame : null, end_image: task === "i2v" ? selectedEndFrame : null,
    reference_images: task === "t2v" && referencePhotos.length ? referencePhotos : null,
    reference_model: task === "t2v" && referencePhotos.length ? referenceModel : "",
    lora_paths: videoLoras.value(),
    characters: task === "t2v" ? [...chosenPeople.quick] : null, photo_first: photoFirst(),
  };
}

function photoPayload() {
  const val = (id) => document.getElementById(id).value;
  const prompt = val("photo-prompt-input").trim();
  if (!prompt) throw new Error("Enter a photo prompt first");
  const seed = val("photo-seed-input").trim();
  return {
    task: "t2i", prompt, ...customDims("photo"), start_image: selectedEditPhoto,
    negative_prompt: val("photo-neg-input").trim(), style: val("photo-style"), aspect: val("photo-aspect"), resolution: val("photo-resolution"),
    steps: Number(val("photo-steps")), model_name: val("photo-model"), accel_profile: val("photo-accel"),
    seed: seed ? Number(seed) : null, recipe_id: val("photo-recipe") || null, lora_paths: photoLoras.value(),
    characters: selectedEditPhoto ? null : [...chosenPeople.photo],
  };
}

async function createFrom(button, payload, prefix, overlayId, emptyId, onDone, count = 1) {
  let body;
  try {
    body = payload();
  } catch (err) {
    showToast(err.message, "error");
    return;
  }
  const overlay = document.getElementById(overlayId);
  button.disabled = true; // a double click must not queue two renders
  document.getElementById(`${prefix}-status`).textContent = "Starting…";
  try {
    const res = await api(count > 1 ? "/api/quick-create/batch" : "/api/quick-create", { method: "POST", body: JSON.stringify(count > 1 ? { ...body, count } : body) });
    const jobs = res.jobs || [res.job];
    overlay.classList.remove("hidden");
    document.getElementById(emptyId).classList.add("hidden");
    const follow = (i) => watchJob(jobs[i].id, res.project_id, prefix, (take) => {
      onDone(take);
      if (!jobs[i + 1]) return;
      overlay.classList.remove("hidden");
      follow(i + 1);
    });
    follow(0);
    if (count > 1) showToast(`Making ${count} versions, one after the other`, "ok");
    await refreshProjects();
    await refreshJobs();
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    button.disabled = false;
  }
}

const makeVideo = (count) => (e) =>
  createFrom(e.currentTarget, videoPayload, "quick", "stage-rendering", "stage-empty", (take) => {
    if (take?.media_url) showVideoOnStage(take);
    showToast("Video ready", "ok");
  }, count);
document.getElementById("quick-create-btn").onclick = makeVideo(1);
document.getElementById("video-batch-btn").onclick = makeVideo(4);

// Photo Studio Generate
const makePhoto = (count) => (e) =>
  createFrom(e.currentTarget, photoPayload, "photo", "photo-rendering", "photo-empty", (take) => {
    if (take?.media_url) showPhotoOnStage(take, take.provenance?.prompt || document.getElementById("photo-prompt-input").value.trim());
    showToast("Photo ready", "ok");
  }, count);
document.getElementById("photo-create-btn").onclick = makePhoto(1);
document.getElementById("photo-batch-btn").onclick = makePhoto(4);

// Workflow compiler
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
    showCompiledRecipe(recipe, "Sample workflow");
    showToast("Sample workflow compiled", "ok");
  } catch (err) {
    showToast(err.message, "error");
  }
};

document.getElementById("save-compiled-recipe-btn").onclick = async () => {
  if (!lastCompiledRecipe) return;
  const label = lastCompiledName || `${lastCompiledRecipe.task.toUpperCase()} ${lastCompiledRecipe.width}x${lastCompiledRecipe.height}`;
  await api("/api/recipes", {
    method: "POST",
    body: JSON.stringify({ name: label, recipe: lastCompiledRecipe, source: "compiled" }),
  });
  await refreshRecipes();
  showToast(`Saved preset: ${label}`, "ok");
};

async function runFolderScan(rawPath) {
  const statusEl = document.getElementById("scan-folder-status");
  const btn = document.getElementById("scan-folder-btn");
  const cleaned = (rawPath || "").trim();
  if (!cleaned) {
    statusEl.textContent = "Enter a folder path or click Browse… to choose one.";
    statusEl.className = "muted tiny";
    return;
  }
  btn.disabled = true;
  btn.textContent = "Scanning…";
  statusEl.textContent = `Scanning ${cleaned}…`;
  statusEl.className = "muted tiny";
  try {
    const res = await api("/api/models/scan-folder", {
      method: "POST",
      body: JSON.stringify({ path: cleaned, recursive: true }),
    });
    await refreshModels();
    await refreshPipeline();
    await refreshRecipes();
    if (res.scanned_count > 0) {
      const c = res.counts_by_role || {};
      const parts = [];
      if (c.diffusion) parts.push(`${c.diffusion} diffusion`);
      if (c.vae) parts.push(`${c.vae} VAE`);
      if (c.text_encoder) parts.push(`${c.text_encoder} encoder${c.text_encoder > 1 ? "s" : ""}`);
      if (c.lora) parts.push(`${c.lora} LoRA`);
      if (c.audio) parts.push(`${c.audio} audio`);
      if (c.vision) parts.push(`${c.vision} vision`);
      const breakdown = parts.length ? ` (${parts.join(", ")})` : "";
      const pairedNote = res.auto_paired_count ? ` · Auto-paired ${res.auto_paired_count} stack${res.auto_paired_count > 1 ? "s" : ""}` : "";
      statusEl.textContent = `Scanned ${res.scanned_count} file(s)${breakdown}${pairedNote}`;
      statusEl.className = "tiny status-done";
      showToast(`Found ${res.scanned_count} file(s)${pairedNote}`, "ok");
    } else {
      statusEl.textContent = `No .safetensors or .gguf files found in ${cleaned}`;
      statusEl.className = "tiny status-pending_review";
      showToast("No model files found in that folder", "info");
    }
  } catch (err) {
    statusEl.textContent = `Scan error: ${err.message}`;
    statusEl.className = "tiny status-failed";
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Scan";
  }
}

document.getElementById("browse-folder-btn").onclick = async () => {
  const btn = document.getElementById("browse-folder-btn");
  btn.disabled = true;
  try {
    const res = await api("/api/dialog/pick-folder", { method: "POST", body: "{}" });
    if (res.path) {
      document.getElementById("model-folder-input").value = res.path;
      await runFolderScan(res.path);
    }
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
  }
};

document.getElementById("scan-folder-btn").onclick = async () => {
  const val = document.getElementById("model-folder-input").value.trim();
  if (!val) {
    document.getElementById("browse-folder-btn").click();
    return;
  }
  await runFolderScan(val);
};

document.getElementById("model-folder-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") document.getElementById("scan-folder-btn").click();
});
document.getElementById("model-path-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") document.getElementById("import-model-btn").click();
});

document.getElementById("import-model-btn").onclick = async () => {
  const path = document.getElementById("model-path-input").value.trim();
  if (!path) return;
  try {
    const m = await api("/api/models/import", { method: "POST", body: JSON.stringify({ path }) });
    await refreshModels();
    showToast(`Scanned ${m.name} (${m.architecture})`, "ok");
  } catch (err) {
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

// --- Film timeline: the shots in order, one look for all, and the ticked ones made again ---
let film = null;
let filmOpen = null; // the shot shown under the strip
const filmTicked = new Set();
const filmDrag = { id: null };

async function filmSave(work, said = "") {
  const pid = activeProjectId;
  try {
    await work(pid);
    document.getElementById("film-said").textContent = said;
  } catch (err) {
    showToast(err.message, "error");
  }
  if (activeProjectId === pid) await selectProject(pid);
  if (onDramaPage()) await drawDramaBoard();
}

const onDramaPage = () => !document.getElementById("view-drama").classList.contains("hidden");

function filmMove(id, to) {
  const ids = film.shots.map((s) => s.id);
  const from = ids.indexOf(id);
  if (to < 0 || to >= ids.length || to === from) return;
  ids.splice(to, 0, ...ids.splice(from, 1));
  return filmSave((pid) => api(`/api/projects/${pid}/order`, { method: "POST", body: JSON.stringify({ shot_ids: ids }) }), `Moved to place ${to + 1} of ${ids.length}`);
}

const filmState = (s) => {
  const job = s.job;
  if (job?.state === "running") return ["Making", "queued"];
  if (job?.state === "queued") return ["Waiting", "queued"];
  if (job?.state === "failed") return ["Failed", "failed"];
  if (!s.take_id) return ["No clip", ""];
  return s.changed ? ["Changed", "queued"] : ["Ready", "done"];
};

function filmButtons() {
  for (const id of [...filmTicked]) if (!film.shots.some((s) => s.id === id)) filmTicked.delete(id);
  const changed = film.shots.filter((s) => s.changed && s.take_id);
  const all = film.shots.length > 0 && filmTicked.size === film.shots.length;
  const get = (id) => document.getElementById(id);
  get("film-tick-btn").textContent = all ? "Untick all" : "Tick all";
  get("film-tick-btn").disabled = !film.shots.length;
  get("film-changed-btn").textContent = `Tick changed (${changed.length})`;
  get("film-changed-btn").classList.toggle("hidden", !changed.length);
  get("film-remake-btn").textContent = filmTicked.size ? `Make ${filmTicked.size} ticked` : "Make ticked again";
  get("film-remake-btn").disabled = !filmTicked.size;
  const missing = film.shots.filter((s) => !s.take_id).length;
  get("generate-all-btn").disabled = !missing;
  get("film-total").textContent = film.shots.length
    ? `${film.shots.length} ${film.shots.length === 1 ? "shot" : "shots"}, ${Math.round(film.shots.reduce((n, s) => n + Number(s.duration_sec || 0), 0))} seconds${missing ? `, ${missing} without a clip` : ""}`
    : "";
}

function drawFilm(proj) {
  film = proj;
  const style = document.getElementById("film-style");
  if (document.activeElement !== style) {
    style.value = (proj.bible || []).filter((e) => e.kind === "style").map((e) => (e.name && e.name !== "Look" ? `${e.name}: ${e.description}` : e.description)).join(", ");
    style.dataset.saved = style.value;
  }
  const strip = document.getElementById("film-strip");
  strip.classList.toggle("tall", film.shots[0]?.height > film.shots[0]?.width);
  const hadFocus = strip.contains(document.activeElement) ? document.activeElement.closest("li")?.dataset.id : null;
  const scroll = strip.scrollLeft;
  strip.replaceChildren();
  if (!proj.shots.length) strip.append(el("li", { className: "film-empty muted", textContent: "No shots yet. Write the story in step 1, or add a shot here." }));
  if (!proj.shots.some((s) => s.id === filmOpen)) filmOpen = proj.shots[0]?.id || null;
  proj.shots.forEach((s, i) => {
    const take = proj.takes.find((t) => t.id === s.take_id);
    const picture = take?.poster_url || ((take?.media_url || "").endsWith(".png") ? take.media_url : "") || s.photo_url;
    const [word, tone] = filmState(s);
    const li = el("li", { className: `film-clip${s.id === filmOpen ? " open" : ""}${s.continues && i ? " joined" : ""}`, draggable: true });
    li.dataset.id = s.id;
    li.style.flexGrow = Math.max(1, Number(s.duration_sec || 1));
    const tick = el("input", { type: "checkbox", checked: filmTicked.has(s.id) });
    tick.setAttribute("aria-label", `Tick shot ${i + 1}`);
    tick.onchange = () => {
      filmTicked[tick.checked ? "add" : "delete"](s.id);
      filmButtons();
    };
    const open = el("button", { type: "button", className: "film-clip-btn" },
      picture ? el("img", { src: picture, alt: "", loading: "lazy", draggable: false }) : el("span", { className: "film-blank", textContent: "No picture yet" }),
      el("span", { className: "film-clip-name", textContent: `${i + 1}. ${s.title}` }),
      el("span", { className: "row-between" }, el("span", { className: "tiny muted", textContent: s.task === "t2i" ? "photo" : `${Number(s.duration_sec)} s` }), el("span", { className: `badge-status ${tone ? `status-${tone}` : ""}`, textContent: word })));
    open.setAttribute("aria-pressed", String(s.id === filmOpen));
    open.title = "Alt and an arrow key moves this shot";
    open.onclick = () => {
      filmOpen = s.id;
      strip.querySelectorAll(".film-clip").forEach((x) => {
        x.classList.toggle("open", x === li);
        x.querySelector("button").setAttribute("aria-pressed", String(x === li));
      });
      drawFilmShot(true);
    };
    open.onkeydown = (e) => {
      if (!e.altKey || (e.key !== "ArrowLeft" && e.key !== "ArrowRight")) return;
      e.preventDefault(); // Alt+Left is "back" in a browser
      filmMove(s.id, i + (e.key === "ArrowLeft" ? -1 : 1));
    };
    li.ondragstart = (e) => {
      filmDrag.id = s.id;
      e.dataTransfer.effectAllowed = "move";
      e.dataTransfer.setData("text/plain", s.title);
      li.classList.add("dragging");
    };
    li.ondragend = () => {
      filmDrag.id = null;
      strip.querySelectorAll(".dragging, .drop-here").forEach((x) => x.classList.remove("dragging", "drop-here"));
    };
    li.ondragover = (e) => {
      if (!filmDrag.id || filmDrag.id === s.id) return;
      e.preventDefault();
      li.classList.add("drop-here");
    };
    li.ondragleave = () => li.classList.remove("drop-here");
    li.ondrop = (e) => {
      if (!filmDrag.id) return;
      e.preventDefault();
      filmMove(filmDrag.id, i);
    };
    li.append(el("label", { className: "film-tick" }, tick), open);
    strip.append(li);
  });
  strip.scrollLeft = scroll;
  if (hadFocus) strip.querySelector(`li[data-id="${hadFocus}"] .film-clip-btn`)?.focus({ preventScroll: true });
  filmButtons();
  drawFilmShot(false);
}

function drawFilmShot(always) {
  const box = document.getElementById("film-shot");
  const i = film.shots.findIndex((s) => s.id === filmOpen);
  box.classList.toggle("hidden", i < 0);
  if (i < 0) return;
  if (!always && box.dataset.id === filmOpen && box.contains(document.activeElement) && document.activeElement.matches("textarea, input:not([type=checkbox])")) return; // never take away words being typed
  const s = film.shots[i];
  const take = film.takes.find((t) => t.id === s.take_id);
  const id = s.id;
  const last = film.shots.length - 1;
  const save = (fields) => filmSave(() => api(`/api/shots/${id}`, { method: "PATCH", body: JSON.stringify(fields) }), "Saved");
  const button = (text, cls, onclick, disabled = false) => el("button", { type: "button", className: `${cls} btn-sm`, textContent: text, onclick, disabled });
  const old = box.querySelector("video");
  let view;
  if (take?.media_url && !take.media_url.endsWith(".png")) {
    view = old && box.dataset.id === id && old.getAttribute("src") === take.media_url ? old : el("video", { controls: true, preload: "metadata", poster: take.poster_url || "", src: take.media_url }); // the same clip keeps playing
  } else if (take?.media_url || s.photo_url) view = el("img", { src: take?.media_url || s.photo_url, alt: `Shot ${i + 1}` });
  else view = el("div", { className: "film-blank", textContent: "This shot has no clip yet" });

  const title = el("input", { type: "text", id: "film-title", value: s.title, maxLength: 80 });
  title.onchange = () => title.value.trim() && save({ title: title.value.trim() });
  const words = el("textarea", { id: "film-words", rows: 5, value: s.prompt.includes("integrated_multimodal_description:") ? plainPrompt(s.prompt) : s.prompt, placeholder: 'Lena opens the door and says "Who is there?"' });
  words.onchange = () => words.value.trim() && save({ prompt: words.value.trim() });
  const secs = el("output", { textContent: `${Number(s.duration_sec)} seconds` });
  const long = el("input", { type: "range", id: "film-long", min: 1, max: 15, step: 0.5, value: s.duration_sec });
  long.oninput = () => { secs.textContent = `${Number(long.value)} seconds`; };
  long.onchange = () => save({ duration_sec: Number(long.value) });
  const goes = el("input", { type: "checkbox", checked: Boolean(s.continues) });
  goes.onchange = () => save({ continues: goes.checked });

  if (onDramaPage()) showDramaPhone({ video: take?.media_url, photo: take?.poster_url || s.photo_url });
  const busy = ["queued", "running"].includes(s.job?.state);
  const note = s.job?.state === "failed" ? el("p", { className: "tiny film-problem", textContent: s.job.error || "It failed. Try again." })
    : s.changed && take ? el("p", { className: "tiny film-problem", textContent: "This clip was made before your last change. Make it again to see the change." }) : "";
  const make = button(take ? "Make again" : "Make clip", "btn-primary", () => filmMake([id]), !s.prompt.trim());
  const photo = button(s.photo_url ? "New start photo" : "Make start photo", "btn-secondary", () => filmSave(() => api("/api/jobs", { method: "POST", body: JSON.stringify({ shot_id: id, backend: "scene-photo", fresh: Boolean(s.photo_url) }) }).then(refreshJobs)));
  const full = el("pre", { className: "result-box hidden" });
  const see = button("What the model reads", "btn-secondary", async () => {
    if (full.classList.toggle("hidden")) return;
    try {
      full.textContent = (await api(`/api/projects/${film.id}/preview-prompt`, { method: "POST", body: JSON.stringify({ prompt: words.value.trim() || s.prompt }) })).prompt;
    } catch (err) {
      full.textContent = err.message;
    }
  });
  box.dataset.id = id;
  box.replaceChildren(
    el("div", { className: "film-view" }, view),
    el("div", { className: "film-fields" }, note,
      el("div", {}, el("label", { htmlFor: "film-title", className: "dock-label", textContent: `Shot ${i + 1} of ${film.shots.length}` }), title),
      el("div", {}, el("label", { htmlFor: "film-words", className: "dock-label", textContent: "What happens" }), words, improveButton(words, "clip")),
      s.task === "t2i" ? "" : el("div", {}, el("div", { className: "dock-label-row" }, el("label", { htmlFor: "film-long", className: "dock-label", textContent: "Length" }), secs), long),
      i && s.task !== "t2i" ? el("label", { className: "switch-row" }, goes, el("span", { textContent: `Goes on from the end of shot ${i}: same place, clothes and movement` })) : "",
      el("div", { className: "row-gap" }, busy ? button("Stop", "btn-secondary", () => stopJob(s.job.id).then(() => filmSave(() => {}, "Stopped"))) : make, busy || s.continues && i || s.task === "t2i" ? "" : photo, button("Earlier", "btn-secondary", () => filmMove(id, i - 1), i === 0), button("Later", "btn-secondary", () => filmMove(id, i + 1), i === last), see,
        button("Delete", "btn-secondary danger", () => {
          if (confirm(`Delete shot ${i + 1}, "${s.title}", from this film?`)) filmSave(() => api(`/api/shots/${id}`, { method: "DELETE" }), "Deleted").then(refreshProjects);
        })),
      full));
}

async function filmMake(ids) {
  await filmSave(async (pid) => {
    await api(`/api/projects/${pid}/generate-all`, { method: "POST", body: JSON.stringify({ shot_ids: ids, quality: document.getElementById("film-quality").value }) });
    ids.forEach((id) => filmTicked.delete(id));
    await refreshJobs();
  }, `${ids.length} being made`);
}

document.getElementById("film-tick-btn").onclick = () => {
  const all = filmTicked.size === film.shots.length;
  film.shots.forEach((s) => filmTicked[all ? "delete" : "add"](s.id));
  drawFilm(film);
};
document.getElementById("film-changed-btn").onclick = () => {
  film.shots.forEach((s) => s.changed && s.take_id && filmTicked.add(s.id));
  drawFilm(film);
};
document.getElementById("film-remake-btn").onclick = () => filmMake([...filmTicked]);
document.getElementById("film-style").onchange = (e) => {
  if (!activeProjectId || e.target.value === e.target.dataset.saved) return;
  e.target.dataset.saved = e.target.value;
  filmSave((pid) => api(`/api/projects/${pid}/style`, { method: "POST", body: JSON.stringify({ text: e.target.value }) }), "Look saved for every shot");
};
document.getElementById("add-shot-btn").onclick = () => {
  if (!activeProjectId) return;
  const near = film.shots[film.shots.length - 1];
  filmSave(async (pid) => {
    const shot = await api(`/api/projects/${pid}/shots`, { method: "POST", body: JSON.stringify({ title: `Shot ${film.shots.length + 1}`, prompt: "", duration_sec: 3, width: near?.width, height: near?.height, seed: Math.floor(Math.random() * 90000), model_name: near?.model_name }) });
    filmOpen = shot.id;
  }).then(() => document.getElementById("film-words")?.focus());
};

for (const [id, body, none] of [["generate-all-btn", null, "Every shot has a clip."], ["photos-all-btn", '{"backend":"scene-photo"}', "Every shot has a photo."]]) {
  document.getElementById(id).onclick = async () => {
    if (!activeProjectId) return;
    try {
      const { queued_count: n } = await api(`/api/projects/${activeProjectId}/generate-all`, { method: "POST", body: body || JSON.stringify({ quality: document.getElementById("film-quality").value }) });
      showToast(n ? `${n} being made` : none, "info");
      await refreshJobs();
    } catch (err) {
      showToast(err.message, "error");
    }
  };
}

document.getElementById("render-cut-btn").onclick = async () => {
  if (!activeProjectId) return;
  const transition = document.getElementById("cut-transition").value;
  const look = document.getElementById("cut-look").value;
  const normalize_lufs = document.getElementById("cut-lufs").checked;
  const music_path = document.getElementById("cut-music-path").value.trim() || null;
  const music_volume = Number(document.getElementById("cut-music-vol").value || 0.22);
  const btn = document.getElementById("render-cut-btn");
  btn.disabled = true;
  showToast("Rendering the master cut…");
  const res = await api(`/api/projects/${activeProjectId}/cut`, {
    method: "POST",
    body: JSON.stringify({ transition, look, normalize_lufs, music_path, music_volume, every_shot: true }),
  }).finally(() => (btn.disabled = false));
  const preview = document.getElementById("cut-preview");
  preview.innerHTML = `<video controls src="${res.cut_url}"></video><div class="row-between"><span class="muted tiny">${res.clip_count} clips · ${res.total_duration_sec}s</span><span class="item-actions"><a class="btn-secondary btn-sm" href="${res.cut_url}" target="_blank">Download MP4</a><a class="btn-secondary btn-sm" href="${res.fcpxml_url}" target="_blank">FCPXML 1.9</a></span></div>`;
  await selectProject(activeProjectId);
  showToast("Master cut rendered", "ok");
};

async function handleWorkflowFile(file) {
  if (!file) return;
  if (file.name.toLowerCase().endsWith(".json")) {
    try {
      const wf = JSON.parse(await file.text());
      const recipe = await api("/api/workflows/compile", {
        method: "POST",
        body: JSON.stringify({ workflow: wf }),
      });
      showCompiledRecipe(recipe, file.name);
      showToast(`Compiled ${file.name}`, "ok");
    } catch (err) {
      showToast(err.message, "error");
    }
  } else {
    showToast(`Paste full path for ${file.name} below to scan headers`, "info");
  }
}

document.getElementById("choose-workflow-btn").onclick = () =>
  document.getElementById("workflow-file-input").click();
document.getElementById("workflow-file-input").addEventListener("change", (e) => {
  handleWorkflowFile(e.target.files?.[0]);
});

const dropZone = document.getElementById("drop-zone");
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", async (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  await handleWorkflowFile(e.dataTransfer?.files?.[0]);
});

updateVideoResUI();
updatePhotoResUI();
initAssetBuilder();
drawFramePhoto("start");
drawFramePhoto("end");
drawFramePhoto("edit");
drawReferences();
// Not before the page is ready: the LoRA pickers are made then, and a quick answer about the models needs them.
document.addEventListener("DOMContentLoaded", () => {
  Promise.all([refreshHealth(), refreshModels(), refreshStarterModels(), refreshRecipes(), refreshTemplates(), refreshProjects(), refreshJobs()]).catch(console.error);
});

// --- Asset & Sheet Builder (Character / Location / Scene) ---
let assetPresetsData = null;
let assetKind = "character";
let assetSelectedViews = ["portrait", "left_portrait", "front", "left_side", "back", "hands", "footwear"];
let assetPartOverrides = {};
let assetSizeMode = "auto";
let assetSceneMode = "single";
let lastAssetMediaUrl = null;
let lastAssetCompiled = null;

function syncSceneBibleDropdowns(bibleEntries) {
  const cSel = document.getElementById("scene-char-select");
  const lSel = document.getElementById("scene-loc-select");
  if (!cSel || !lSel) return;
  const chars = bibleEntries.filter((e) => e.kind === "character");
  const locs = bibleEntries.filter((e) => e.kind === "location");
  cSel.innerHTML =
    `<option value="">None</option>` +
    chars.map((e) => `<option value="${esc(e.name + ": " + e.description)}">${esc(e.name)}</option>`).join("");
  lSel.innerHTML =
    `<option value="">None</option>` +
    locs.map((e) => `<option value="${esc(e.name + ": " + e.description)}">${esc(e.name)}</option>`).join("");
}

const CHAR_VIEW_ICONS = {
  portrait: '<svg class="ico" viewBox="0 0 24 24"><circle cx="12" cy="9" r="4"/><path d="M5 20c1.5-3.5 4.2-5 7-5s5.5 1.5 7 5"/></svg>',
  left_portrait: '<svg class="ico" viewBox="0 0 24 24"><path d="M14 5a4.5 4.5 0 0 0-4.5 4.5V12l-2 2.5 2 1V18h5v-3.5c1.5-1 2.5-2.8 2.5-5A4.5 4.5 0 0 0 14 5z"/></svg>',
  front: '<svg class="ico" viewBox="0 0 24 24"><circle cx="12" cy="5" r="2.5"/><path d="M9 9h6l1.5 6h-2l-.5 6h-4l-.5-6h-2z"/></svg>',
  left_side: '<svg class="ico" viewBox="0 0 24 24"><circle cx="12" cy="5" r="2.3"/><path d="M10.5 9h3v12h-2l-.5-6h-1.5V9z"/></svg>',
  back: '<svg class="ico" viewBox="0 0 24 24"><circle cx="12" cy="5" r="2.5"/><path d="M8.5 9h7l1 6h-2l-.5 6h-4l-.5-6h-2z"/><line x1="12" y1="10" x2="12" y2="14"/></svg>',
  hands: '<svg class="ico" viewBox="0 0 24 24"><path d="M7 13V7a1 1 0 0 1 2 0v4m0-5a1 1 0 0 1 2 0v5m0-4a1 1 0 0 1 2 0v4m0-3a1 1 0 0 1 2 0v6a5 5 0 0 1-10 0v-2"/></svg>',
  footwear: '<svg class="ico" viewBox="0 0 24 24"><path d="M5 17h14v2H5zM6 17l1-9h4l1 5 6 2v2"/></svg>',
  expressions: '<svg class="ico" viewBox="0 0 24 24"><circle cx="12" cy="12" r="8.5"/><path d="M9 10h.01M15 10h.01"/><path d="M8.5 14.5c1 1.5 2.2 2 3.5 2s2.5-.5 3.5-2"/></svg>',
};

function renderAssetViewTiles() {
  if (!assetPresetsData) return;
  const isChar = assetKind === "character";
  const allViews = isChar ? assetPresetsData.character_views : assetPresetsData.location_views;
  const grid = document.getElementById("view-tiles-grid");
  grid.innerHTML = "";
  for (const v of allViews) {
    const active = assetSelectedViews.includes(v.id);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `view-tile ${active ? "active" : ""}`;
    const iconSvg = isChar
      ? (CHAR_VIEW_ICONS[v.id] || '<svg class="ico" viewBox="0 0 24 24"><circle cx="12" cy="7" r="3"/><path d="M7 20v-2a5 5 0 0 1 10 0v2"/></svg>')
      : '<svg class="ico" viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 15l5-5 4 4 4-4 5 5"/></svg>';
    btn.innerHTML = `<span class="tile-check">✓</span>${iconSvg}<span>${esc(v.label)}</span>`;
    btn.onclick = () => {
      if (assetSelectedViews.includes(v.id)) {
        if (assetSelectedViews.length <= 1) return;
        assetSelectedViews = assetSelectedViews.filter((x) => x !== v.id);
      } else {
        assetSelectedViews = [...assetSelectedViews, v.id];
      }
      renderAssetViewTiles();
      updateAssetBlueprint();
    };
    grid.appendChild(btn);
  }
  document.getElementById("asset-selected-count").textContent = `${assetSelectedViews.length}/${allViews.length} selected`;
}

function renderAssetPresetSelect() {
  if (!assetPresetsData) return;
  const presets = assetKind === "character" ? assetPresetsData.character_presets : assetPresetsData.location_presets;
  const sel = document.getElementById("sheet-preset-select");
  sel.innerHTML = Object.entries(presets)
    .map(([id, p]) => `<option value="${id}">${esc(p.label)}</option>`)
    .join("");
  sel.onchange = () => {
    const chosen = presets[sel.value];
    if (chosen) {
      assetSelectedViews = [...chosen.views];
      renderAssetViewTiles();
      updateAssetBlueprint();
    }
  };
}

function updateAssetBlueprint() {
  if (!assetPresetsData) return;
  if (assetKind === "scene") {
    document.getElementById("asset-selected-count").textContent = assetSceneMode === "board-4" ? "4 beats" : "1 frame";
    return;
  }
  const count = Math.max(1, assetSelectedViews.length);
  const cols = count <= 4 ? count : count <= 6 ? 3 : Math.ceil(count / 2);
  const rows = count <= 4 ? 1 : 2;
  let w, h;
  if (assetSizeMode === "manual") {
    w = Math.floor(Math.max(256, Math.min(4096, Number(document.getElementById("sheet-manual-w").value || 2816))) / 2) * 2;
    h = Math.floor(Math.max(256, Math.min(4096, Number(document.getElementById("sheet-manual-h").value || 1280))) / 2) * 2;
  } else {
    const ph = Number(document.getElementById("sheet-panel-height").value || 1120);
    const pw = Math.round(ph * (assetKind === "character" ? 0.56 : 1.15));
    w = Math.floor(Math.max(512, Math.min(3840, cols * pw)) / 2) * 2;
    h = Math.floor(Math.max(384, Math.min(2160, rows === 1 ? ph : Math.round(ph * 1.15))) / 2) * 2;
  }
  const mp = ((w * h) / 1_000_000).toFixed(2);
  document.getElementById("sheet-res-readout").textContent = `${w} × ${h} · ${mp} MP`;

  const allViews = assetKind === "character" ? assetPresetsData.character_views : assetPresetsData.location_views;
  const byId = Object.fromEntries(allViews.map((v) => [v.id, v]));
  const bp = document.getElementById("sheet-layout-box");
  bp.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`;
  bp.innerHTML = assetSelectedViews
    .map((vid) => `<div class="bp-panel">${(byId[vid]?.label || vid)}</div>`)
    .join("");

  const pBox = document.getElementById("sheet-prompts-box");
  pBox.innerHTML = "";
  for (const vid of assetSelectedViews) {
    const meta = byId[vid] || { label: vid, prompt: "" };
    const row = document.createElement("div");
    row.className = "dock-group";
    const lbl = document.createElement("label");
    lbl.className = "muted tiny";
    lbl.textContent = meta.label;
    const inp = document.createElement("input");
    inp.type = "text";
    inp.value = assetPartOverrides[vid] || meta.prompt;
    inp.oninput = (e) => {
      assetPartOverrides[vid] = e.target.value;
    };
    row.append(lbl, inp);
    pBox.appendChild(row);
  }
}

async function initAssetBuilder() {
  try {
    assetPresetsData = await api("/api/sheets/presets");
  } catch (err) {
    console.error("Failed to load sheet presets:", err);
    return;
  }

  document.querySelectorAll("#asset-kind-pills .seg").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("#asset-kind-pills .seg").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      assetKind = btn.dataset.kind;
      const isPersona = assetKind === "persona";
      const isLibrary = assetKind === "library";
      document.getElementById("character-library").classList.toggle("hidden", !isLibrary);
      document.getElementById("asset-sheet-layout").classList.toggle("hidden", isPersona || isLibrary);
      document.getElementById("persona-studio-panel").classList.toggle("hidden", !isPersona);
      if (isPersona) {
        refreshPersonas().catch(console.error);
        return;
      }
      if (isLibrary) return;
      const isScene = assetKind === "scene";
      document.getElementById("sheet-designer-controls").classList.toggle("hidden", isScene);
      document.getElementById("scene-builder-controls").classList.toggle("hidden", !isScene);
      document.getElementById("asset-subject-label").textContent =
        assetKind === "character" ? "Character Description" : assetKind === "location" ? "Location Description" : "Scene Action";
      document.getElementById("asset-generate-label").textContent =
        assetKind === "character" ? "Generate Character Sheet" : assetKind === "location" ? "Generate Location Sheet" : "Generate Scene Keyframe";
      if (!isScene) {
        assetSelectedViews =
          assetKind === "character"
            ? [...assetPresetsData.character_presets["detail-7"].views]
            : [...assetPresetsData.location_presets["set-3"].views];
        renderAssetPresetSelect();
        renderAssetViewTiles();
      }
      updateAssetBlueprint();
    };
  });

  initPersonaStudio();

  document.querySelectorAll("#sheet-size-mode .seg").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("#sheet-size-mode .seg").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      assetSizeMode = btn.dataset.size;
      document.getElementById("sheet-auto-row").classList.toggle("hidden", assetSizeMode !== "auto");
      document.getElementById("sheet-manual-row").classList.toggle("hidden", assetSizeMode !== "manual");
      updateAssetBlueprint();
    };
  });

  document.querySelectorAll("#sheet-subtabs .seg").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("#sheet-subtabs .seg").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const showLayout = btn.dataset.subtab === "layout";
      document.getElementById("sheet-layout-box").classList.toggle("hidden", !showLayout);
      document.getElementById("sheet-prompts-box").classList.toggle("hidden", showLayout);
    };
  });

  document.querySelectorAll("#scene-mode-pills .seg").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("#scene-mode-pills .seg").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      assetSceneMode = btn.dataset.scenemode;
      updateAssetBlueprint();
    };
  });

  document.getElementById("sheet-panel-height").addEventListener("change", updateAssetBlueprint);
  document.getElementById("sheet-manual-w").addEventListener("input", updateAssetBlueprint);
  document.getElementById("sheet-manual-h").addEventListener("input", updateAssetBlueprint);
  document.getElementById("asset-steps").addEventListener("input", (e) => {
    document.getElementById("asset-steps-val").textContent = e.target.value;
  });

  renderAssetPresetSelect();
  renderAssetViewTiles();
  updateAssetBlueprint();

  document.getElementById("asset-generate-btn").onclick = async () => {
    const subject = document.getElementById("asset-subject").value.trim();
    if (!subject) {
      showToast("Describe your character, location, or scene first", "error");
      return;
    }
    const renderingEl = document.getElementById("asset-rendering");
    const emptyEl = document.getElementById("asset-empty");
    const previewEl = document.getElementById("asset-preview");
    renderingEl.classList.remove("hidden");
    emptyEl.classList.add("hidden");

    const payload = {
      kind: assetKind,
      subject,
      views: assetSelectedViews,
      panel_height: Number(document.getElementById("sheet-panel-height").value || 1120),
      size_mode: assetSizeMode,
      manual_width: assetSizeMode === "manual" ? Number(document.getElementById("sheet-manual-w").value || 2816) : null,
      manual_height: assetSizeMode === "manual" ? Number(document.getElementById("sheet-manual-h").value || 1280) : null,
      part_prompts: assetPartOverrides,
      camera: document.getElementById("scene-camera-select").value,
      lighting: document.getElementById("scene-lighting-select").value,
      scene_mode: assetSceneMode,
      character_desc: document.getElementById("scene-char-select").value,
      location_desc: document.getElementById("scene-loc-select").value,
      model_name: document.getElementById("asset-model").value || "auto",
      steps: Number(document.getElementById("asset-steps").value || 12),
    };

    try {
      const res = await api("/api/sheets/generate", { method: "POST", body: JSON.stringify(payload) });
      lastAssetCompiled = res.compiled;
      document.getElementById("asset-compiled-prompt").textContent = res.compiled.prompt;
      document.getElementById("asset-prompt-preview-card").classList.remove("hidden");

      const poll = setInterval(async () => {
        const j = await api(`/api/jobs/${res.job.id}`);
        if (j.state === "done") {
          clearInterval(poll);
          renderingEl.classList.add("hidden");
          const proj = await api(`/api/projects/${res.project_id}`);
          const take = proj.takes.find((t) => t.id === j.take_id);
          if (take && take.media_url) {
            lastAssetMediaUrl = take.media_url;
            const saveLabel = assetKind === "scene" ? "Add as Shot" : "Save to Story Bible";
            previewEl.innerHTML = `<img src="${take.media_url}" alt="Generated sheet"/><div class="stage-meta-bar"><span class="stage-meta-pill">${res.compiled.width}×${res.compiled.height} · ${res.compiled.megapixels} MP</span><span class="stage-meta-pill" style="display:flex;gap:10px"><a href="${take.media_url}" download>Download PNG</a><button type="button" class="btn-link" id="asset-save-bible-btn">${saveLabel}</button><button type="button" class="btn-link" id="asset-animate-btn">Animate it →</button></span></div>`;
            previewEl.querySelector("img").onclick = () => openLightbox(take.media_url);
            previewEl.querySelector(".stage-meta-bar").lastChild.append(binButton(take.id, () => {
              previewEl.classList.add("hidden");
              emptyEl.classList.remove("hidden");
            }));
            previewEl.querySelector("#asset-animate-btn").onclick = (e) => {
              e.stopPropagation();
              setStartFrame(take.media_url, subject);
              switchView("quick");
              showToast("Asset sent to Video Studio", "ok");
            };
            previewEl.querySelector("#asset-save-bible-btn").onclick = async (e) => {
              e.stopPropagation();
              if (!activeProjectId) {
                const p = await api("/api/projects", { method: "POST", body: JSON.stringify({ name: "My Film" }) });
                activeProjectId = p.id;
              }
              if (assetKind === "scene") {
                await api(`/api/projects/${activeProjectId}/shots`, {
                  method: "POST",
                  body: JSON.stringify({
                    title: subject.slice(0, 32),
                    prompt: res.compiled.prompt,
                    task: "i2v",
                    duration_sec: 2.0,
                    width: 640,
                    height: 360,
                  }),
                });
                showToast("Scene added to Shots & Queue", "ok");
              } else {
                await api(`/api/projects/${activeProjectId}/bible`, {
                  method: "POST",
                  body: JSON.stringify({
                    kind: assetKind,
                    name: subject.split(",")[0].slice(0, 32).trim(),
                    description: subject,
                    ref_media: lastAssetMediaUrl,
                  }),
                });
                showToast(`Saved ${assetKind} to Story Bible`, "ok");
              }
              await refreshProjects();
              await selectProject(activeProjectId);
            };
            previewEl.classList.remove("hidden");
          }
          await refreshProjects();
          showToast("Sheet generated cleanly", "ok");
        } else if (j.state === "failed" || j.state === "cancelled") {
          clearInterval(poll);
          renderingEl.classList.add("hidden");
          emptyEl.classList.remove("hidden");
          showToast(j.error || "Sheet render failed", "error");
        }
      }, 300);
    } catch (err) {
      renderingEl.classList.add("hidden");
      emptyEl.classList.remove("hidden");
      showToast(err.message, "error");
    }
  };
}


// --- 4-Step Persona & Dataset Studio ---
let activePersonaId = null;

async function refreshPersonas() {
  const { personas } = await api("/api/personas");
  const sel = document.getElementById("persona-select");
  if (!sel) return;
  sel.innerHTML =
    `<option value="">Select persona…</option>` +
    personas.map((p) => `<option value="${p.id}">${esc(p.name)} (${esc(p.trigger_word)})</option>`).join("");
  if (activePersonaId && personas.some((p) => p.id === activePersonaId)) {
    sel.value = activePersonaId;
    await loadPersona(activePersonaId);
  } else if (personas.length) {
    activePersonaId = personas[0].id;
    sel.value = activePersonaId;
    await loadPersona(activePersonaId);
  }
}

async function loadPersona(id) {
  activePersonaId = id;
  const p = await api(`/api/personas/${id}`);
  document.getElementById("persona-active-label").textContent = `${p.name} · trigger: ${p.trigger_word} (${p.body_preset})`;

  const setThumb = (elId, url, label) => {
    const el = document.getElementById(elId);
    if (!url) {
      el.innerHTML = `<span class="muted tiny">${label}</span>`;
      return;
    }
    el.innerHTML = `<img src="${url}" alt="${label}" />`;
    el.querySelector("img").onclick = () => openLightbox(url);
  };
  setThumb("thumb-face", p.face_url, "Not generated");
  setThumb("thumb-body", p.body_url, "Not generated");
  setThumb("thumb-sheet", p.sheet_url, "Not generated");

  const grid = document.getElementById("dataset-grid");
  grid.innerHTML = "";
  const items = p.items || [];
  if (!items.length) {
    grid.innerHTML = `<div class="muted tiny">No dataset images yet. Pick a pack above and click Generate Dataset Batch.</div>`;
    return;
  }
  for (const it of items) {
    const card = document.createElement("div");
    card.className = `ds-card ${it.kept ? "" : "dropped"}`;
    const media = it.media_url
      ? `<img src="${it.media_url}" alt="${esc(it.label)}" />`
      : `<div class="step-thumb"><span class="spinner"></span></div>`;
    card.innerHTML = `${media}<div class="ds-body"><div class="row-between"><strong class="tiny">${esc(it.label)}</strong><span class="badge-status ${it.kept ? "status-done" : "status-failed"}">${it.kept ? "keep" : "drop"}</span></div><div class="ds-caption">${esc(it.caption)}</div></div>`;
    const img = card.querySelector("img");
    if (img) img.onclick = () => openLightbox(it.media_url);
    const body = card.querySelector(".ds-body");
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "btn-secondary btn-sm";
    toggle.textContent = it.kept ? "Drop" : "Keep";
    toggle.onclick = async () => {
      await api(`/api/dataset-items/${it.id}/keep`, { method: "POST", body: JSON.stringify({ kept: !it.kept }) });
      await loadPersona(id);
    };
    body.appendChild(toggle);
    if (it.media_url) body.appendChild(binButton(it.media_url, () => loadPersona(id)));
    grid.appendChild(card);
  }
}

function pollJobThenReloadPersona(jobId, personaId, toastMsg) {
  const poll = setInterval(async () => {
    const j = await api(`/api/jobs/${jobId}`);
    if (j.state === "done") {
      clearInterval(poll);
      await loadPersona(personaId);
      showToast(toastMsg, "ok");
    } else if (j.state === "failed" || j.state === "cancelled") {
      clearInterval(poll);
      showToast(j.error || "Render failed", "error");
    }
  }, 300);
}

function initPersonaStudio() {
  document.getElementById("persona-select").onchange = (e) => {
    if (e.target.value) loadPersona(e.target.value).catch(console.error);
  };

  document.getElementById("persona-create-btn").onclick = async () => {
    const name = document.getElementById("persona-name").value.trim();
    const trigger_word = document.getElementById("persona-trigger").value.trim() || name.toLowerCase().replace(/\s+/g, "_");
    if (!name) {
      showToast("Enter a persona name first", "error");
      return;
    }
    const per = await api("/api/personas", {
      method: "POST",
      body: JSON.stringify({
        name,
        trigger_word,
        body_preset: document.getElementById("persona-body-preset").value,
        traits: document.getElementById("persona-traits").value.trim(),
        marks: document.getElementById("persona-marks").value.trim(),
        wardrobe: document.getElementById("persona-wardrobe").value.trim(),
      }),
    });
    activePersonaId = per.id;
    document.getElementById("persona-name").value = "";
    document.getElementById("persona-trigger").value = "";
    await refreshPersonas();
    showToast(`Created persona ${per.name}`, "ok");
  };

  ["face", "body", "sheet"].forEach((step) => {
    document.getElementById(`btn-step-${step}`).onclick = async () => {
      if (!activePersonaId) {
        showToast("Create or select a persona first", "error");
        return;
      }
      const res = await api(`/api/personas/${activePersonaId}/step`, {
        method: "POST",
        body: JSON.stringify({
          step,
          model_name: document.getElementById("asset-model").value || "auto",
          steps: Number(document.getElementById("asset-steps").value || 12),
        }),
      });
      showToast(`Generating ${step}…`, "info");
      pollJobThenReloadPersona(res.job_id, activePersonaId, `Persona ${step} ready`);
    };
  });

  document.getElementById("btn-generate-dataset").onclick = async () => {
    if (!activePersonaId) {
      showToast("Create or select a persona first", "error");
      return;
    }
    const pack_id = document.getElementById("dataset-pack-select").value;
    const res = await api(`/api/personas/${activePersonaId}/dataset`, {
      method: "POST",
      body: JSON.stringify({
        pack_id,
        model_name: document.getElementById("asset-model").value || "auto",
        steps: Number(document.getElementById("asset-steps").value || 12),
      }),
    });
    showToast(`Queued ${res.queued_count} dataset image(s)`, "info");
    await loadPersona(activePersonaId);
    let checks = 0;
    const poll = setInterval(async () => {
      checks += 1;
      await loadPersona(activePersonaId);
      const { jobs } = await api("/api/jobs");
      const active = jobs.some((j) => j.state === "queued" || j.state === "running");
      if (!active || checks > 40) {
        clearInterval(poll);
        if (!active) showToast("Dataset batch complete", "ok");
      }
    }, 500);
  };

  document.getElementById("btn-export-dataset").onclick = async () => {
    if (!activePersonaId) {
      showToast("Create or select a persona first", "error");
      return;
    }
    try {
      const res = await api(`/api/personas/${activePersonaId}/export`, { method: "POST", body: "{}" });
      const box = document.getElementById("dataset-export-box");
      box.innerHTML = `Exported <strong>${res.image_count} image(s)</strong> + <strong>${res.caption_count} .txt caption(s)</strong> (${Math.round(res.bytes / 1024)} KB) — <a href="${res.zip_url}" download>Download LoRA .zip</a>`;
      box.classList.remove("hidden");
      showToast("LoRA dataset .zip ready", "ok");
    } catch (err) {
      showToast(err.message, "error");
    }
  };

  document.getElementById("persona-save-bible-btn").onclick = async () => {
    if (!activePersonaId) {
      showToast("Create or select a persona first", "error");
      return;
    }
    if (!activeProjectId) {
      const p = await api("/api/projects", { method: "POST", body: JSON.stringify({ name: "My Film" }) });
      activeProjectId = p.id;
    }
    await api(`/api/personas/${activePersonaId}/save-bible`, {
      method: "POST",
      body: JSON.stringify({ project_id: activeProjectId }),
    });
    await refreshProjects();
    await selectProject(activeProjectId);
    showToast("Persona saved to Story Bible", "ok");
  };
}

function readFileAsBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(reader.error || new Error("Failed to read file"));
    reader.readAsDataURL(file);
  });
}

// --- Put a saved person into an existing clip ---
let swapClip = null; // { url, name }

function setSwapClip(url, name) {
  swapClip = { url, name };
  document.getElementById("swap-start").value = "0";
  drawSwapClip();
}

function drawSwapClip() {
  const startGroup = document.getElementById("swap-start-group");
  startGroup.classList.add("hidden");
  const info = el("div", { className: "swap-clip-info" });
  if (swapClip) {
    const clip = swapClip;
    const video = el("video", { src: clip.url, muted: true, preload: "metadata", className: "start-frame-thumb" });
    video.onloadedmetadata = () => {
      if (clip !== swapClip) return;
      document.getElementById("swap-start").max = String(Math.max(0, Math.floor(video.duration - 1)));
      document.getElementById("swap-length").textContent = `(the clip is ${video.duration.toFixed(1)} s long)`;
      startGroup.classList.toggle("hidden", video.duration < 3);
    };
    info.append(video);
  }
  info.append(el("span", { className: swapClip ? "tiny" : "muted tiny", textContent: swapClip?.name || "Movement, place and sound come from this clip." }));
  const input = document.getElementById("swap-file");
  const choose = el("button", { type: "button", className: "btn-secondary btn-sm", textContent: swapClip ? "Change" : "Choose video" });
  choose.onclick = () => input.click();
  input.onchange = async () => {
    const file = input.files?.[0];
    if (!file) return;
    choose.disabled = true;
    choose.textContent = "Loading…";
    try {
      const res = await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: file.name, data_base64: await readFileAsBase64(file), kind: "video" }) });
      setSwapClip(res.url, file.name);
    } catch (err) {
      drawSwapClip();
      showToast(err.message, "error");
    }
    input.value = "";
  };
  document.getElementById("swap-clip").replaceChildren(info, choose);
}

function drawSwapNote() {
  const who = characters.find((c) => chosenPeople.quick.has(c.id));
  document.getElementById("swap-note").textContent =
    (who && !who.traits ? `Describe ${who.name}'s hair and clothes under Characters first, then they come out right. ` : "") + `Takes about 4 to 6 minutes on an RTX 4080. Only use clips where everyone agreed to it.`;
}

function setDropSubtab(tab) {
  document.querySelectorAll("#drop-subtab-pills .seg").forEach((b) => b.classList.toggle("active", b.dataset.dtab === tab));
  ["models", "workflows", "prompts"].forEach((t) => {
    const el = document.getElementById(`drop-tab-${t}`);
    if (el) el.classList.toggle("hidden", t !== tab);
  });
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("#drop-subtab-pills .seg").forEach((b) => {
    b.onclick = () => setDropSubtab(b.dataset.dtab);
  });
  const copyBtn = document.getElementById("models-compile-copy-btn");
  if (copyBtn) {
    copyBtn.onclick = () => {
      const txt = document.getElementById("models-compile-output")?.textContent || "";
      if (!txt) {
        showToast("Compile a prompt first", "error");
        return;
      }
      navigator.clipboard?.writeText(txt).catch(() => {});
      showToast("Compiled prompt copied", "ok");
    };
  }
  drawSwapClip();
  // The page shows ready-to-copy addresses; use the port this copy really runs on.
  document.querySelectorAll("pre, .pb-code").forEach((el) => {
    if (el.textContent.includes("http://127.0.0.1:4200")) el.textContent = el.textContent.replaceAll("http://127.0.0.1:4200", location.origin);
  });
  initPipelineUI();
  initCloudProviders();
  initPlaybooks();
  initDirectorChips();
  initEditingRoom();
  initCharacters();
  initShortDrama().catch(console.error);
  initDirector();
  initLong();
  refreshHome().catch(console.error);
  initPromptOptimizer();
  initCreatorStudio();
  initDirectorStudio();
});

// --- Studio Playbooks (Interactive Local Learning & Recipe Hub) ---
const PB_STORAGE_KEY = "mf_playbooks_done_v1";

const PB_COMPARISONS = {
  video: {
    beforeTitle: "Raw 1-line idea",
    beforeText: "girl walking in rainy neon alley at night",
    afterTitle: "MythicFrame Compiled (LTX 2.5)",
    afterMeta: "8 steps · FlowMatch Euler · CFG 3.0",
    afterText: "Tracking 35mm medium shot moving beside a lone traveler in a rain-slicked Tokyo alley at night, amber lantern reflections rippling across wet asphalt, soft volumetric mist, natural coat fabric physics, subtle handheld micro-shake, shallow depth of field.",
    strip: [
      ["Camera Grammar", "Adds focal length, tracking move, and framing automatically."],
      ["Optimal Steps", "Auto-sets 8 steps for LTX 2.5 instead of slow 20+ defaults."],
      ["Physics & Light", "Describes reflections, mist, and cloth motion cleanly."],
    ],
    targetView: "quick",
    targetPromptId: "quick-prompt-input",
    targetModelId: "video-model",
    targetModel: "ltx-2.5",
    img: "/assets/playbooks/rain_alley.jpg",
  },
  characters: {
    beforeTitle: "Unstructured character note",
    beforeText: "cyberpunk courier girl teal jacket silver hair",
    afterTitle: "7-View Reference Sheet Blueprint",
    afterMeta: "Auto panel grid · Identity locked",
    afterText: "Portrait + Left Portrait + Front + Left Side + Back + Hands + Footwear sheet of a cyberpunk courier in cropped teal jacket, silver bob hair, combat boots, neutral studio grey seamless backdrop, consistent lighting across angles, explicitly clothed, no logos and no lettering.",
    strip: [
      ["Consistent Angles", "7 distinct orthographic silhouettes ready for Video & LoRA."],
      ["Clean Outputs", "Appends 'no logos and no lettering' to avoid garbled text."],
      ["Story Bible Ready", "Lock directly into your Film Studio cast for continuity."],
    ],
    targetView: "assets",
    targetPromptId: null,
    targetModelId: null,
    targetModel: null,
    img: "/assets/playbooks/character_sheet.jpg",
  },
  drama: {
    beforeTitle: "Plain dialogue scene",
    beforeText: "Maya confronts Leo about the missing ledger in the rain.",
    afterTitle: "9:16 Vertical Thriller Plan (5 Beats)",
    afterMeta: "Hook → Shot/Reverse → Cliffhanger + .SRT",
    afterText: "[B1 HOOK 2s] Tight close-up rain on glass, Maya turns sharply.\n[B2 LINE 3s] Maya: \"You knew the vault was empty.\"\n[B3 REVERSE 3s] Leo glances at the wet keycard.\n[B4 ESCALATE 2s] Distant siren cuts through alley.\n[B5 CLIFFHANGER 2s] Cut to black on the ledger seal.",
    strip: [
      ["Safe-Zone Framing", "Built for 9:16 Reels/Shorts with caption margin guides."],
      ["Paced Beat Timing", "Splits scripts into shot/reverse-shot dialogue beats."],
      ["Export Bundle", "One-click vertical MP4 + .SRT captions + FCPXML."],
    ],
    targetView: "drama",
    targetPromptId: null,
    targetModelId: null,
    targetModel: null,
    img: "/assets/playbooks/vertical_thriller.jpg",
  },
  product: {
    beforeTitle: "Generic product prompt",
    beforeText: "espresso machine on kitchen counter",
    afterTitle: "Editorial Still (FLUX / Z-Image)",
    afterMeta: "4–6 steps · Clean studio lighting",
    afterText: "Minimalist matte-black espresso machine on honed travertine counter, soft morning window sidelight, delicate curl of steam rising from ceramic cup, brushed steel reflections, architectural shallow depth of field, zero brand logos and no lettering.",
    strip: [
      ["Instant Keyframes", "Z-Image (6 steps) and FLUX Schnell (4 steps) iterate fast."],
      ["Zero Artifacts", "Suppresses random melted labels and fake watermarks."],
      ["Animate in 1 Click", "Send any still straight into Video Studio (i2v)."],
    ],
    targetView: "photo",
    targetPromptId: "photo-prompt-input",
    targetModelId: "photo-model",
    targetModel: "z-image-turbo",
    img: "/assets/playbooks/product_still.jpg",
  },
};

const PB_LABS = [
  { id: "lab1", label: "Render first clip in Video Studio", view: "quick" },
  { id: "lab2", label: "Optimize a prompt (auto-sets steps)", view: "quick" },
  { id: "lab3", label: "Generate a Photo Studio keyframe", view: "photo" },
  { id: "lab4", label: "Build a Character Sheet", view: "assets" },
  { id: "lab5", label: "Check Module Guard in Drop & Models", view: "drop" },
  { id: "lab6", label: "Plan a 30-day AI Creator calendar", view: "creator" },
];

const PB_RECIPES = [
  {
    title: "Cinematic Rain Alley",
    tag: "Video · LTX 2.5 · 8 steps",
    img: "/assets/playbooks/rain_alley.jpg",
    desc: "Moody wet-asphalt tracking shot with lantern reflections and mist.",
    view: "quick",
    model: "ltx-2.5",
    prompt: "Tracking 35mm medium shot in a rain-slicked alley at night, amber lantern reflections on wet asphalt, gentle mist, natural coat motion, cinematic contrast.",
  },
  {
    title: "7-View Character Sheet",
    tag: "Asset Builder · Sheet",
    img: "/assets/playbooks/character_sheet.jpg",
    desc: "Lock face, angles, hands, and footwear before animating scenes.",
    view: "assets",
    model: null,
    prompt: null,
  },
  {
    title: "9:16 Vertical Thriller",
    tag: "Short Drama · 5 Beats",
    img: "/assets/playbooks/vertical_thriller.jpg",
    desc: "Hook, shot/reverse-shot dialogue, cliffhanger, and safe-zone .SRT.",
    view: "drama",
    model: null,
    prompt: null,
  },
  {
    title: "Golden Hour IG Creator",
    tag: "AI Creator · 30-Day Plan",
    img: "/assets/playbooks/ig_creator.jpg",
    desc: "Realistic persona dossier, multi-shot carousel pack, and CSV export.",
    view: "creator",
    model: null,
    prompt: null,
  },
  {
    title: "Editorial Product Still",
    tag: "Photo · Z-Image · 6 steps",
    img: "/assets/playbooks/product_still.jpg",
    desc: "Travertine counter, morning window light, steam curl, zero logos.",
    view: "photo",
    model: "z-image-turbo",
    prompt: "Minimalist matte-black espresso machine on honed travertine counter, soft morning window sidelight, rising steam from ceramic cup, no logos and no lettering.",
  },
  {
    title: "Mix-and-Match Model Lab",
    tag: "Drop & Models · Safe Guard",
    img: "/assets/playbooks/model_lab.jpg",
    desc: "Pair Diffusion, VAE, Text, Audio & Vision encoders without crashes.",
    view: "drop",
    model: null,
    prompt: null,
  },
];

function _loadPbDone() {
  try {
    const raw = JSON.parse(localStorage.getItem(PB_STORAGE_KEY) || "[]");
    return new Set(Array.isArray(raw) ? raw : []);
  } catch {
    return new Set();
  }
}

function _savePbDone(doneSet) {
  try {
    localStorage.setItem(PB_STORAGE_KEY, JSON.stringify([...doneSet]));
  } catch {
    // ignore storage errors
  }
}

function _launchPlaybookRecipe(recipe) {
  switchView(recipe.view);
  if (recipe.model) {
    const selId = recipe.view === "photo" ? "photo-model" : "video-model";
    const sel = document.getElementById(selId);
    if (sel) {
      // Recipes name a model family; use an installed match, else Auto.
      const family = recipe.model.split("-")[0].toLowerCase();
      const match = [...sel.options].find((o) => !o.disabled && o.textContent.toLowerCase().includes(`(${family}`));
      sel.value = match ? match.value : "auto";
      sel.dispatchEvent(new Event("change"));
    }
  }
  if (recipe.prompt) {
    const inpId = recipe.view === "photo" ? "photo-prompt-input" : "quick-prompt-input";
    const cntId = recipe.view === "photo" ? "photo-char-count" : "prompt-char-count";
    const inp = document.getElementById(inpId);
    if (inp) {
      inp.value = recipe.prompt;
      const cnt = document.getElementById(cntId);
      if (cnt) cnt.textContent = `${recipe.prompt.length} chars`;
    }
  }
  showToast(`Loaded "${recipe.title}"`, "ok");
}

function initPlaybooks() {
  const beforeEl = document.getElementById("pb-before-card");
  const afterEl = document.getElementById("pb-after-card");
  const stripEl = document.getElementById("pb-compare-strip");
  const checklistEl = document.getElementById("pb-checklist");
  const recipesEl = document.getElementById("pb-recipes-grid");
  if (!beforeEl || !afterEl || !checklistEl || !recipesEl) return;

  const renderCompare = (key) => {
    const c = PB_COMPARISONS[key] || PB_COMPARISONS.video;
    beforeEl.innerHTML =
      `<div class="row-between"><span class="badge-status">Before</span><span class="muted tiny">${c.beforeTitle}</span></div>` +
      `<div class="pb-code mono" style="color:#a1a1aa">${c.beforeText}</div>` +
      `<div class="muted tiny" style="margin-top:auto">Unstructured prompt with no camera, lighting, step count, or artifact guard.</div>`;
    afterEl.innerHTML =
      `<div class="row-between"><span class="badge-status status-done">After · MythicFrame</span><span class="tiny mono" style="color:var(--accent,#e5a93c)">${c.afterMeta}</span></div>` +
      (c.img ? `<div class="pb-cmp-visual"><img src="${c.img}" alt="${c.afterTitle}" loading="lazy" decoding="async" /></div>` : "") +
      `<div class="pb-code">${c.afterText}</div>` +
      `<div class="row-between" style="margin-top:auto"><span class="tiny muted">${c.afterTitle}</span><button type="button" class="btn-primary btn-sm" id="pb-try-cmp-btn">Try in Studio →</button></div>`;
    const tryBtn = document.getElementById("pb-try-cmp-btn");
    if (tryBtn) {
      tryBtn.onclick = () =>
        _launchPlaybookRecipe({
          title: c.afterTitle,
          view: c.targetView,
          model: c.targetModel,
          prompt: c.targetPromptId ? c.beforeText : null,
        });
    }
    if (stripEl) {
      stripEl.innerHTML = c.strip
        .map(([t, d]) => `<div class="pb-strip-item"><strong class="tiny" style="color:var(--accent,#e5a93c)">${t}</strong><div class="muted tiny" style="margin-top:2px">${d}</div></div>`)
        .join("");
    }
  };

  document.querySelectorAll("#pb-compare-tabs .seg").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("#pb-compare-tabs .seg").forEach((b) => b.classList.toggle("active", b === btn));
      renderCompare(btn.dataset.pbc);
    };
  });
  renderCompare("video");

  const doneSet = _loadPbDone();
  const updateProgressUI = () => {
    const count = doneSet.size;
    const pill = document.getElementById("pb-progress-pill");
    const badge = document.getElementById("pb-path-badge");
    if (pill) pill.textContent = `${count} / ${PB_LABS.length} done`;
    if (badge) badge.textContent = count >= PB_LABS.length ? "All Complete ✓" : `Step ${count + 1} of ${PB_LABS.length}`;
    const nextLbl = document.getElementById("pb-next-label");
    if (nextLbl) {
      const next = PB_LABS.find((l) => !doneSet.has(l.id));
      nextLbl.textContent = next ? next.label : "All 6 Labs Complete";
    }
  };

  checklistEl.innerHTML = "";
  for (const lab of PB_LABS) {
    const row = document.createElement("div");
    row.className = "pb-check-row";
    const lbl = document.createElement("label");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = doneSet.has(lab.id);
    cb.onchange = () => {
      if (cb.checked) doneSet.add(lab.id);
      else doneSet.delete(lab.id);
      _savePbDone(doneSet);
      updateProgressUI();
    };
    const txt = document.createElement("span");
    txt.textContent = lab.label;
    lbl.appendChild(cb);
    lbl.appendChild(txt);
    const go = document.createElement("button");
    go.type = "button";
    go.className = "btn-link";
    go.textContent = "Go →";
    go.onclick = () => switchView(lab.view);
    row.appendChild(lbl);
    row.appendChild(go);
    checklistEl.appendChild(row);
  }
  updateProgressUI();

  recipesEl.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (const r of PB_RECIPES) {
    const card = document.createElement("div");
    card.className = "pb-recipe-card";
    card.innerHTML =
      `<div class="pb-recipe-thumb"><img class="pb-recipe-img" src="${r.img}" alt="${esc(r.title)}" loading="lazy" decoding="async" /><div class="pb-recipe-scrim"><span>${r.tag}</span></div></div>` +
      `<strong style="font-size:13.5px">${esc(r.title)}</strong>` +
      `<div class="muted tiny">${r.desc}</div>`;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-secondary btn-sm";
    btn.style.marginTop = "auto";
    btn.textContent = "Run in Studio →";
    btn.onclick = () => _launchPlaybookRecipe(r);
    card.appendChild(btn);
    frag.appendChild(card);
  }
  recipesEl.appendChild(frag);

  document.getElementById("pb-start-lab-btn")?.addEventListener("click", () => _launchPlaybookRecipe(PB_RECIPES[0]));
  document.getElementById("pb-next-lab-btn")?.addEventListener("click", () => {
    const next = PB_LABS.find((l) => !doneSet.has(l.id)) || PB_LABS[0];
    switchView(next.view);
  });
  document.getElementById("pb-jump-recipes-btn")?.addEventListener("click", () => {
    recipesEl.scrollIntoView({ behavior: "smooth", block: "start" });
  });
  document.getElementById("pb-copy-mcp-btn")?.addEventListener("click", () => {
    navigator.clipboard?.writeText(`${location.origin}/mcp`).catch(() => {});
    showToast("Copied MCP endpoint URL", "ok");
  });
  document.querySelectorAll("[data-pb-goto]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.pbGoto));
  });

  // 3-Column Showcase & Prompt Portal
  const PORTAL_FILMS = [
    {
      num: "01",
      title: "Rain Alley Tracking Shot",
      syn: "35mm night alley walk with lantern reflections and mist.",
      chip: "LTX 2.5 · 8 steps",
      img: "/assets/playbooks/rain_alley.jpg",
      view: "quick",
      model: "ltx-2.5",
      prompt: "LOOK: 35mm anamorphic night film, deep obsidian shadows, warm amber reflections.\n0.0-2.5s SHOT 1: Tracking medium shot behind lone traveler entering wet Tokyo alley.\n2.5-5.0s SHOT 2: Low push-in on lantern ripples across wet asphalt as mist drifts.\nAUDIO: Steady rainfall, distant hum, soft footsteps.",
    },
    {
      num: "02",
      title: "Cyberpunk 3-Angle Sheet",
      syn: "Consistent turnaround reference ready for Video & LoRA.",
      chip: "Asset Builder · 7 Views",
      img: "/assets/playbooks/character_sheet.jpg",
      view: "assets",
      model: null,
      prompt: "LOOK: Dark charcoal studio backdrop, amber + cyan rim lighting.\nPANELS: Front portrait | Side profile | Three-quarter view.\nSUBJECT: Cyberpunk courier, cropped teal jacket, silver bob hair, natural skin texture.\nGUARD: Explicitly clothed, no logos and no lettering.",
    },
    {
      num: "03",
      title: "Courtyard Confrontation",
      syn: "Neo-noir rain thriller beat built for 9:16 Short Drama.",
      chip: "Short Drama · 5 Beats",
      img: "/assets/playbooks/vertical_thriller.jpg",
      view: "drama",
      model: null,
      prompt: "LOOK: Neo-noir sodium streetlamp backlight through falling rain.\n0.0-2.0s HOOK: Wide silhouette of two rivals across wet courtyard.\n2.0-5.0s DIALOGUE: Tight reverse-shot as rain beads on collar.\nAUDIO: Thunder roll, crisp dialogue, cut to silence.",
    },
    {
      num: "04",
      title: "Golden Hour Rooftop",
      syn: "Candid 85mm lifestyle portrait for AI Creator Studio.",
      chip: "AI Creator · 4:5 Feed",
      img: "/assets/playbooks/ig_creator.jpg",
      view: "creator",
      model: null,
      prompt: "LOOK: Warm golden hour rooftop cafe, shallow 85mm bokeh, subtle film grain.\nSUBJECT: Smiling creator, candid mid-laugh, natural skin pores.\nSETTING: European stone balcony overlooking warm rooftops.\nGUARD: Explicitly clothed, no logos and no lettering.",
    },
    {
      num: "05",
      title: "Espresso Architectural",
      syn: "Minimalist studio still for rapid Z-Image keyframing.",
      chip: "Z-Image · 6 steps",
      img: "/assets/playbooks/product_still.jpg",
      view: "photo",
      model: "z-image-turbo",
      prompt: "LOOK: Architectural product photography, soft morning window sidelight.\nSUBJECT: Matte-black espresso machine on honed travertine counter.\nDETAIL: Delicate steam curl rising from small ceramic cup, brushed metal highlights.\nGUARD: Zero brand logos and no lettering.",
    },
    {
      num: "06",
      title: "Modular Neural Stack",
      syn: "Visual blueprint of MythicFrame's safe-swap component pipeline.",
      chip: "Drop & Models · Guarded",
      img: "/assets/playbooks/model_lab.jpg",
      view: "drop",
      model: null,
      prompt: "STACK: Diffusion (01) + VAE (02) + Text Encoders (03-04) + LoRA (05) + Audio/Vision (06-07).\nGUARD: Verifies latent_channels before swapping VAE; blocks incompatible Music3 on H3.\nSPEED: Warm pipeline cache reuses shared encoders across switches.",
    },
  ];
  const pList = document.getElementById("pb-portal-list");
  if (pList) {
    let activeIdx = 0;
    const renderPortal = (idx) => {
      activeIdx = idx;
      const f = PORTAL_FILMS[idx];
      document.getElementById("pb-portal-img").src = f.img;
      document.getElementById("pb-portal-title").textContent = f.title;
      document.getElementById("pb-portal-syn").textContent = f.syn;
      document.getElementById("pb-portal-chip").textContent = f.chip;
      document.getElementById("pb-portal-num").textContent = `${f.num} / 0${PORTAL_FILMS.length}`;
      document.getElementById("pb-portal-prompt-text").textContent = f.prompt;
      pList.querySelectorAll(".pb-portal-item").forEach((el, i) => el.classList.toggle("active", i === idx));
    };
    pList.innerHTML = "";
    PORTAL_FILMS.forEach((f, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pb-portal-item ${idx === 0 ? "active" : ""}`;
      btn.innerHTML = `<img src="${f.img}" alt="${esc(f.title)}" loading="lazy" decoding="async" /><div style="min-width:0"><div class="mono muted" style="font-size:13px">${f.num}</div><strong class="tiny" style="display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(f.title)}</strong></div>`;
      btn.onclick = () => renderPortal(idx);
      pList.appendChild(btn);
    });
    renderPortal(0);
    document.getElementById("pb-portal-recreate-btn")?.addEventListener("click", () => {
      const f = PORTAL_FILMS[activeIdx];
      _launchPlaybookRecipe({
        title: f.title,
        view: f.view,
        model: f.model,
        prompt: f.view === "quick" || f.view === "photo" ? f.prompt.replace(/\n/g, " ") : null,
      });
    });
    document.getElementById("pb-portal-copy-btn")?.addEventListener("click", () => {
      navigator.clipboard?.writeText(PORTAL_FILMS[activeIdx].prompt).catch(() => {});
      showToast("Prompt copied", "ok");
    });
  }
}

// --- Tactile Director Chips (Camera / Palette / Lighting / @Bible) ---
function initDirectorChips() {
  const CHIP_OPTIONS = {
    camera: ["35mm tracking shot", "85mm shallow portrait", "Low-angle dolly push", "Handheld micro-shake", "Wide establishing pan", "Overhead drone glide"],
    palette: ["Teal & warm amber", "Moody obsidian noir", "Golden hour film", "Muted editorial pastel", "Cool neon cyberpunk", "Warm Kodak Portra"],
    lighting: ["Soft window daylight", "Backlit rain streetlamp", "Golden hour rim light", "Volumetric mist beams", "Harsh chiaroscuro", "Overcast diffused sky"],
  };
  const appendToken = (bar, token) => {
    if (!token) return;
    const inp = document.getElementById(bar.dataset.target);
    if (!inp) return;
    const cur = inp.value.trim();
    inp.value = cur ? `${cur}${cur.endsWith(".") || cur.endsWith(",") ? " " : ", "}${token}` : token;
    const cnt = document.getElementById(bar.dataset.counter);
    if (cnt) cnt.textContent = `${inp.value.length} chars`;
    showToast(`Added "${token}"`, "info");
  };
  document.querySelectorAll(".director-chips-bar").forEach((bar) => {
    for (const kind of ["camera", "palette", "lighting"]) {
      const sel = bar.querySelector(`[data-chip="${kind}"]`);
      if (!sel) continue;
      for (const opt of CHIP_OPTIONS[kind]) {
        const o = document.createElement("option");
        o.value = opt;
        o.textContent = opt;
        sel.appendChild(o);
      }
      sel.onchange = () => {
        appendToken(bar, sel.value);
        sel.value = "";
      };
    }
    const bibleSel = bar.querySelector('[data-chip="bible"]');
    if (bibleSel) {
      bibleSel.addEventListener("focus", async () => {
        if (bibleSel.dataset.loaded === "1") return;
        try {
          const { profiles } = await api("/api/creator/profiles");
          for (const p of profiles || []) {
            const slug = String(p.name || "").toLowerCase().replace(/\s+/g, "_");
            if (!slug) continue;
            const o = document.createElement("option");
            o.value = `@${slug}`;
            o.textContent = `@${slug} (${p.niche})`;
            bibleSel.appendChild(o);
          }
          bibleSel.dataset.loaded = "1";
        } catch {
          // ignore
        }
      });
      bibleSel.onchange = () => {
        appendToken(bar, bibleSel.value);
        bibleSel.value = "";
      };
    }
  });
}

// --- Local Editing Room (Video-to-Video Preset Palette) ---
function initEditingRoom() {
  const recentSel = document.getElementById("edit-recent-select");
  const uploadInp = document.getElementById("edit-upload-input");
  const srcLabel = document.getElementById("edit-source-label");
  const preview = document.getElementById("edit-preview-video");
  const statusPill = document.getElementById("edit-status-pill");
  const metaText = document.getElementById("edit-meta-text");
  const dlLink = document.getElementById("edit-download-link");
  if (!recentSel || !preview) return;

  let currentSourceRef = "";
  const setSource = (ref, url, label) => {
    currentSourceRef = ref;
    if (srcLabel) srcLabel.textContent = label || ref;
    if (url) {
      preview.src = url;
      preview.load();
    }
    if (dlLink) dlLink.classList.add("hidden");
  };

  const loadRecent = async () => {
    try {
      const data = await api("/api/edit-room/recent");
      const clips = data.clips || [];
      recentSel.innerHTML =
        `<option value="">Select recent rendered clip…</option>` +
        clips.map((c) => `<option value="${c.media_url}" data-path="${c.media_path}">${esc(c.project_name)} · ${c.take_id} (${Number(c.duration_sec || 0).toFixed(1)}s)</option>`).join("");
      if (!currentSourceRef && clips.length) {
        recentSel.value = clips[0].media_url;
        setSource(clips[0].media_url, clips[0].media_url, `${clips[0].project_name} · ${clips[0].take_id}`);
      }
    } catch {
      // ignore
    }
  };
  loadRecent();
  openInEditor = (take) => {
    recentSel.value = take.media_url; // empty when it is not in the list yet
    setSource(take.media_url, take.media_url, "The clip you picked");
    switchView("editing");
  };

  recentSel.onchange = () => {
    if (!recentSel.value) return;
    const lbl = recentSel.options[recentSel.selectedIndex]?.textContent || recentSel.value;
    setSource(recentSel.value, recentSel.value, lbl);
  };

  if (uploadInp) {
    uploadInp.onchange = async () => {
      const file = uploadInp.files?.[0];
      if (!file) return;
      if (statusPill) statusPill.textContent = "Uploading…";
      try {
        const b64 = await new Promise((resolve, reject) => {
          const r = new FileReader();
          r.onload = () => resolve(String(r.result || ""));
          r.onerror = reject;
          r.readAsDataURL(file);
        });
        const res = await api("/api/swaps/upload", {
          method: "POST",
          body: JSON.stringify({ filename: file.name, data_base64: b64, kind: "video" }),
        });
        setSource(res.url || res.path, res.url, file.name);
        if (statusPill) statusPill.textContent = "Ready";
        showToast(`Loaded ${file.name}`, "ok");
      } catch (err) {
        if (statusPill) statusPill.textContent = "Error";
        showToast(err.message, "error");
      }
    };
  }

  const chainToggle = document.getElementById("edit-chain-toggle");
  const chainBar = document.getElementById("edit-chain-bar");
  const chainSummary = document.getElementById("edit-chain-summary");
  const runChainBtn = document.getElementById("edit-run-chain-btn");
  const clearChainBtn = document.getElementById("edit-clear-chain-btn");
  const chainOps = [];
  const updateChainUI = () => {
    if (chainBar) chainBar.classList.toggle("hidden", !chainToggle?.checked);
    if (runChainBtn) runChainBtn.textContent = `Run (${chainOps.length})`;
    if (chainSummary) {
      chainSummary.textContent = chainOps.length
        ? chainOps.map((k) => document.querySelector(`[data-edit-op="${k}"] strong`)?.textContent || k).join(" → ")
        : "Select 2+ operations to chain in one pass.";
    }
    document.querySelectorAll(".edit-op-btn").forEach((b) => {
      b.classList.toggle("selected", chainOps.includes(b.dataset.editOp));
    });
  };
  if (chainToggle) chainToggle.onchange = updateChainUI;
  if (clearChainBtn) {
    clearChainBtn.onclick = () => {
      chainOps.length = 0;
      updateChainUI();
    };
  }

  const executeEdit = async (payload, triggerBtn) => {
    if (!currentSourceRef) {
      showToast("Select a recent clip or upload an MP4 first", "error");
      return;
    }
    if (statusPill) {
      statusPill.textContent = "Processing…";
      statusPill.className = "badge-status status-pending_review";
    }
    if (triggerBtn) triggerBtn.disabled = true;
    try {
      const res = await api("/api/edit-room/process", {
        method: "POST",
        body: JSON.stringify({ media_url: currentSourceRef, ...payload }),
      });
      if (res.output_url) {
        preview.src = res.output_url;
        preview.load();
        if (dlLink) {
          dlLink.href = res.output_url;
          dlLink.classList.remove("hidden");
          dlLink.parentElement.querySelector(".edit-bin")?.remove();
          const bin = binButton(res.output_url, () => {
            bin.remove();
            setSource(currentSourceRef, currentSourceRef, "The clip before the edit");
          });
          bin.classList.add("edit-bin");
          dlLink.after(bin);
        }
      }
      if (statusPill) {
        statusPill.textContent = `Done · ${res.render_ms}ms`;
        statusPill.className = "badge-status status-done";
      }
      if (metaText) metaText.textContent = `${res.label} · ${Math.round((res.bytes || 0) / 1024)} KB · ${res.render_ms}ms`;
      showToast(`${res.label} complete`, "ok");
    } catch (err) {
      if (statusPill) {
        statusPill.textContent = "Failed";
        statusPill.className = "badge-status status-failed";
      }
      showToast(err.message, "error");
    } finally {
      if (triggerBtn) triggerBtn.disabled = false;
    }
  };

  if (runChainBtn) {
    runChainBtn.onclick = async () => {
      if (!chainOps.length) {
        showToast("Pick at least 1 operation to chain", "error");
        return;
      }
      await executeEdit({ operations: [...chainOps] }, runChainBtn);
    };
  }

  document.querySelectorAll(".edit-op-btn").forEach((btn) => {
    btn.onclick = async () => {
      const op = btn.dataset.editOp;
      if (chainToggle?.checked) {
        const idx = chainOps.indexOf(op);
        if (idx >= 0) chainOps.splice(idx, 1);
        else chainOps.push(op);
        updateChainUI();
        return;
      }
      await executeEdit({ operation: op }, btn);
    };
  });

  document.getElementById("edit-swap-jump-btn")?.addEventListener("click", () => {
    if (currentSourceRef) setSwapClip(preview.getAttribute("src") || currentSourceRef, srcLabel?.textContent || "Clip from Edit");
    switchView("quick");
    setVideoMode("swap");
  });
}

// --- Opt-In Cloud APIs & LAN GPU Providers ---
async function refreshCloudProviders() {
  const listEl = document.getElementById("cloud-providers-list");
  const tbody = document.getElementById("cloud-models-body");
  if (!listEl || !tbody) return;
  try {
    const data = await api("/api/providers");
    const providers = data.providers || [];
    const models = data.models || [];

    listEl.innerHTML = "";
    for (const p of providers) {
      const card = document.createElement("div");
      card.className = "card";
      card.style.cssText = "display:flex;flex-direction:column;gap:8px";

      const head = document.createElement("div");
      head.className = "row-between";
      head.innerHTML = `<strong>${esc(p.name)}</strong><span class="badge-status ${p.configured ? "status-done" : ""}">${p.configured ? "Configured" : "Optional"}</span>`;
      card.appendChild(head);

      const desc = document.createElement("div");
      desc.className = "muted tiny";
      desc.textContent = p.description || "";
      card.appendChild(desc);

      const keyInp = document.createElement("input");
      keyInp.type = "password";
      keyInp.placeholder = p.key_masked
        ? `Saved (${p.key_masked}) — paste new key to replace`
        : p.requires_key
          ? `API Key (or env ${p.env_var})`
          : "Optional Bearer token (usually blank for LAN)";
      card.appendChild(keyInp);

      const urlInp = document.createElement("input");
      urlInp.type = "text";
      urlInp.value = p.base_url || "";
      urlInp.placeholder = p.requires_url ? "http://192.168.1.50:4200" : p.default_base_url || "Base URL";
      card.appendChild(urlInp);

      const actions = document.createElement("div");
      actions.className = "row-gap";
      actions.style.marginTop = "4px";

      const saveBtn = document.createElement("button");
      saveBtn.type = "button";
      saveBtn.className = "btn-primary btn-sm";
      saveBtn.textContent = "Save";
      saveBtn.onclick = async () => {
        saveBtn.disabled = true;
        try {
          await api(`/api/providers/${p.id}`, {
            method: "POST",
            body: JSON.stringify({
              api_key: keyInp.value.trim() || undefined,
              base_url: urlInp.value.trim(),
              enabled: true,
            }),
          });
          keyInp.value = "";
          showToast(`Saved ${p.name}`, "ok");
          await refreshCloudProviders();
          await refreshHealth();
        } catch (err) {
          showToast(err.message, "error");
        } finally {
          saveBtn.disabled = false;
        }
      };

      const testBtn = document.createElement("button");
      testBtn.type = "button";
      testBtn.className = "btn-secondary btn-sm";
      testBtn.textContent = "Test";
      testBtn.onclick = async () => {
        testBtn.disabled = true;
        try {
          const res = await api(`/api/providers/${p.id}/test`, { method: "POST", body: "{}" });
          showToast(res.message || (res.ok ? "OK" : "Failed"), res.ok ? "ok" : "error");
        } catch (err) {
          showToast(err.message, "error");
        } finally {
          testBtn.disabled = false;
        }
      };

      const clearBtn = document.createElement("button");
      clearBtn.type = "button";
      clearBtn.className = "btn-secondary btn-sm";
      clearBtn.textContent = "Clear";
      clearBtn.onclick = async () => {
        try {
          await api(`/api/providers/${p.id}`, { method: "DELETE" });
          showToast(`Cleared ${p.name}`, "ok");
          await refreshCloudProviders();
          await refreshHealth();
        } catch (err) {
          showToast(err.message, "error");
        }
      };

      actions.appendChild(saveBtn);
      actions.appendChild(testBtn);
      actions.appendChild(clearBtn);
      card.appendChild(actions);
      listEl.appendChild(card);
    }

    tbody.innerHTML = "";
    if (!models.length) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td colspan="4" class="muted tiny">No cloud or LAN providers configured yet — MythicFrame runs 100% locally.</td>`;
      tbody.appendChild(tr);
    } else {
      for (const m of models) {
        const tr = document.createElement("tr");
        tr.innerHTML =
          `<td><strong>${esc(m.name)}</strong><div class="muted tiny mono">${m.id}</div></td>` +
          `<td class="tiny">${m.provider_name}</td>` +
          `<td><span class="badge-status">${m.kind}</span></td>` +
          `<td style="text-align:right"><button type="button" class="btn-secondary btn-sm cloud-use-btn">Use in Studio</button></td>`;
        tr.querySelector(".cloud-use-btn").onclick = () => {
          const targetView = m.kind === "photo" ? "photo" : "quick";
          const selId = m.kind === "photo" ? "photo-model" : "video-model";
          switchView(targetView);
          const sel = document.getElementById(selId);
          if (sel) sel.value = m.id;
          showToast(`Selected ${m.name}`, "ok");
        };
        tbody.appendChild(tr);
      }
    }

    // Sync opt-in cloud models AFTER local models in Video/Photo Studio dropdowns.
    for (const [selId, kind] of [
      ["video-model", "video"],
      ["photo-model", "photo"],
    ]) {
      const sel = document.getElementById(selId);
      if (!sel) continue;
      const oldGroup = sel.querySelector('optgroup[data-cloud-models="1"]');
      if (oldGroup) oldGroup.remove();
      const matching = models.filter((m) => m.kind === kind);
      if (matching.length) {
        const og = document.createElement("optgroup");
        og.label = "Cloud API Models (Opt-In)";
        og.dataset.cloudModels = "1";
        for (const m of matching) {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = m.name;
          og.appendChild(opt);
        }
        sel.appendChild(og);
      }
    }
  } catch {
    // ignore transient load failures
  }
}

function initCloudProviders() {
  refreshCloudProviders();
}

// --- Unified Model Pipeline & Component Stacks ---
// LoRAs are stored as "path@strength"; a plain path means full strength.
const splitLora = (ref) => {
  const m = /^(.*)@(\d*\.?\d+)$/.exec(ref || "");
  return m ? [m[1], m[2]] : [ref || "", "1"];
};
const joinLora = (path, strength) => (path ? [Number(strength) === 1 || strength === "" ? path : `${path}@${Number(strength)}`] : []);

// Show the parts paired with a model; empty means the "Auto" option of that box.
const fillWireParts = (stack) => {
  const setOpt = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.value = [...el.options].some((o) => o.value === val) ? val : "";
  };
  const encoders = Object.values(stack.text_encoders || {});
  setOpt("wire-vae-select", stack.vae_path);
  setOpt("wire-enc1-select", encoders[0]);
  setOpt("wire-enc2-select", encoders[1]);
  setOpt("wire-audio-select", stack.audio_vae_path || stack.audio_encoder_path || stack.vocoder_path);
  setOpt("wire-vision-select", stack.vision_encoder_path);
};

let wireLoras = null;
let pipelineStacks = [];
let pipelineRefreshSeq = 0;
async function refreshPipeline() {
  const seq = ++pipelineRefreshSeq;
  const pill = document.getElementById("pipeline-state-pill");
  const list = document.getElementById("pipeline-stacks-list");
  const gpuBanner = document.getElementById("pipeline-gpu-banner");
  if (!pill || !list) return;
  try {
    const [data, health] = await Promise.all([
      api("/api/pipeline/status"),
      api("/api/health").catch(() => null),
    ]);
    if (seq !== pipelineRefreshSeq) return; // a newer refresh is on its way; don't overwrite it with old data
    if (gpuBanner && health && health.hardware && health.hardware.gpu_profile) {
      const gp = health.hardware.gpu_profile;
      const vramTxt = gp.vram_gb ? `${gp.vram_gb} GB` : "shared/auto";
      const ramTxt = gp.ram_total_gb ? `${gp.ram_total_gb} GB (${gp.ram_tier || "auto"})` : "auto";
      const quantTxt = gp.recommended_quant ? ` · quant: ${gp.recommended_quant}` : "";
      const capTxt = gp.native_video_cap ? ` · native cap: ${gp.native_video_cap}p → Turbo-HD` : "";
      gpuBanner.innerHTML =
        `<span class="tiny"><strong>GPU:</strong> ${gp.gpu_name} <span class="badge-status">${gp.vendor.toUpperCase()}</span></span>` +
        `<span class="tiny mono muted">profile: ${gp.vram_profile} · RAM: ${ramTxt} · precision: ${gp.precision} · offload: ${gp.offload}${quantTxt}${capTxt} (${vramTxt})</span>`;
    }

    const mgr = data.manager || {};
    if (mgr.state === "loaded" && mgr.active_model) {
      pill.textContent = `Loaded · ${mgr.active_model} · ${mgr.switch_count || 0} switches`;
      pill.className = "badge-status status-done";
    } else {
      pill.textContent = "Graphics card is free";
      pill.className = "badge-status";
    }

    const stacks = data.stacks || [];
    pipelineStacks = stacks;
    const vaes = (data.components && data.components.vaes) || [];
    const encoders = (data.components && data.components.text_encoders) || [];
    const loras = (data.components && data.components.loras) || [];
    const audioItems = [
      ...((data.components && data.components.audio_vaes) || []),
      ...((data.components && data.components.audio_encoders) || []),
      ...((data.components && data.components.vocoders) || []),
    ];
    const visionEncs = (data.components && data.components.vision_encoders) || [];

    // Populate always-visible Stack Wiring Bar dropdowns
    const fillOpt = (selId, emptyLabel, items, valFn, lblFn) => {
      const el = document.getElementById(selId);
      if (!el) return;
      el.innerHTML =
        `<option value="">${emptyLabel}</option>` +
        items.map((x) => `<option value="${esc(valFn(x))}">${esc(lblFn(x))}</option>`).join("");
    };
    fillOpt("wire-diffusion-select", stacks.length ? "Select diffusion model…" : "Scan models folder…", stacks, (s) => s.model_id, (s) => `${s.name} (${s.architecture})`);
    fillOpt("wire-vae-select", vaes.length ? "Auto-detect VAE" : "No VAE scanned yet", vaes, (v) => v.path, (v) => `${v.name} (${v.component_type || "vae"})`);
    fillOpt("wire-enc1-select", encoders.length ? "Auto-detect Encoder 1" : "No encoder scanned yet", encoders, (e) => e.path, (e) => `${e.name} (${e.component_type || "enc"})`);
    fillOpt("wire-enc2-select", encoders.length ? "None / Optional" : "No encoder scanned yet", encoders, (e) => e.path, (e) => `${e.name} (${e.component_type || "enc"})`);
    fillOpt("wire-audio-select", audioItems.length ? "None / Auto" : "No Audio module scanned yet", audioItems, (a) => a.path, (a) => `${a.name} (${a.component_type || a.role || "audio"})`);
    fillOpt("wire-vision-select", visionEncs.length ? "None / Auto" : "No Vision/Video encoder scanned yet", visionEncs, (v) => v.path, (v) => `${v.name} (${v.component_type || "vision"})`);

    // Render Default Pairing & Last Working Preset inside CURRENT USED PRESETS
    const presetBox = document.getElementById("active-pairing-presets");
    const defPair = data.default_pairing || null;
    const lastPair = data.last_working_pairing || null;
    if (presetBox) {
      presetBox.textContent = "";
      if (defPair && defPair.model_id) {
        const compCount =
          (defPair.vae_path ? 1 : 0) +
          Object.keys(defPair.text_encoders || {}).length +
          (defPair.lora_paths || []).length +
          (defPair.audio_vae_path ? 1 : 0) +
          (defPair.vision_encoder_path ? 1 : 0);
        const row = document.createElement("div");
        row.className = "item-row";
        const info = document.createElement("div");
        info.innerHTML = "";
        const title = document.createElement("strong");
        title.className = "tiny";
        title.textContent = `${defPair.name || defPair.model_id}`;
        const meta = document.createElement("span");
        meta.className = "tiny muted";
        meta.textContent = ` · ${defPair.architecture || "model"} · ${compCount} paired`;
        info.appendChild(title);
        info.appendChild(meta);
        const badge = document.createElement("span");
        badge.className = "badge-status status-done";
        badge.textContent = "Default";
        row.appendChild(info);
        row.appendChild(badge);
        presetBox.appendChild(row);
      }
      if (lastPair && lastPair.model_id) {
        const row = document.createElement("div");
        row.className = "item-row";
        const info = document.createElement("div");
        const lbl = document.createElement("span");
        lbl.className = "tiny muted";
        lbl.textContent = "Last working: ";
        const title = document.createElement("strong");
        title.className = "tiny";
        title.textContent = `${lastPair.name || lastPair.model_id}`;
        info.appendChild(lbl);
        info.appendChild(title);
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn-secondary btn-sm";
        btn.id = "use-last-working-btn";
        btn.style.whiteSpace = "nowrap";
        btn.textContent = "Use Last Working";
        btn.onclick = async () => {
          btn.disabled = true;
          try {
            const res = await api("/api/pipeline/use-last-working", { method: "POST", body: "{}" });
            const stName = res.stack?.name || lastPair.name || "preset";
            showToast(`Restored & set default: ${stName}`, "ok");
            await refreshPipeline();
            const targetSel = res.stack?.kind === "photo" ? "photo-model" : "video-model";
            const selEl = document.getElementById(targetSel);
            if (selEl && res.stack?.model_id) {
              selEl.value = res.stack.model_id;
              if (typeof updateAdvSummaries === "function") updateAdvSummaries();
            }
          } catch (err) {
            showToast(err.message, "error");
          } finally {
            btn.disabled = false;
          }
        };
        row.appendChild(info);
        row.appendChild(btn);
        presetBox.appendChild(row);
      }
    }

    // Pre-select default pairing inside the component selector table
    if (defPair && defPair.model_id) {
      const dSel = document.getElementById("wire-diffusion-select");
      if (dSel && [...dSel.options].some((o) => o.value === defPair.model_id)) {
        dSel.value = defPair.model_id;
        const activeStack = stacks.find((s) => s.model_id === defPair.model_id);
        if (activeStack) {
          fillWireParts(activeStack);
        }
      }
    }

    loraPickers.forEach((p) => p.render());
    updateAdvSummaries();

    if (!stacks.length) {
      list.innerHTML = `<div class="muted tiny">No diffusion stacks detected yet. Use the selectors above after scanning a local models folder to pair Model + VAE + Text Encoders + LoRA.</div>`;
      return;
    }

    list.innerHTML = "";
    const blocked = new Map(modelChoices.filter((c) => c.blocker).map((c) => [c.model_id, c.blocker]));
    if (blocked.size) {
      const more = document.createElement("details");
      more.className = "adv-drawer blocked-models";
      more.innerHTML =
        `<summary class="adv-summary"><span>Cannot run yet</span><span class="muted tiny">${blocked.size} files</span></summary><div class="adv-body">` +
        stacks.filter((s) => blocked.has(s.model_id)).map((s) => `<div class="tiny"><strong>${esc(s.name)}</strong><div class="muted">${esc(blocked.get(s.model_id))}</div></div>`).join("") +
        `</div>`;
      list.appendChild(more);
    }
    for (const st of stacks.filter((s) => !blocked.has(s.model_id))) {
      const isActive = mgr.active_model_id === st.model_id;
      const row = document.createElement("div");
      row.className = `stack-row ${isActive ? "active-stack" : ""}`;

      const badgeClass = st.ready ? "status-done" : "status-pending_review";
      const badgeText = st.ready ? "Ready" : `Missing: ${(st.missing_roles || []).join(", ")}`;
      const encMap = st.text_encoders || {};
      const encEntries = Object.entries(encMap);
      const curEnc1 = encEntries[0] ? encEntries[0][1] : "";
      const curEnc2 = encEntries[1] ? encEntries[1][1] : "";
      const [curLora] = splitLora(st.lora_paths && st.lora_paths[0]);

      const compat = st.compatibility || {};
      const compatPill =
        compat.status === "adapted"
          ? `<span class="badge-status status-pending_review" title="${String((compat.adaptations || []).join("; ")).replace(/"/g, "&quot;")}">Auto-Adapted</span>`
          : `<span class="badge-status status-done">Native Match</span>`;
      row.innerHTML =
        `<div class="row-between">` +
        `<div class="stack-meta"><strong>${esc(st.name)}</strong><span class="badge-status">${st.architecture}</span>${compatPill}<span class="badge-status ${badgeClass}">${badgeText}</span></div>` +
        `</div>` +
        `<div class="stack-controls-full">` +
        `<div class="dock-group"><label class="dock-label">VAE</label><select class="stack-vae-select"></select></div>` +
        `<div class="dock-group"><label class="dock-label">Text Encoder 1</label><select class="stack-enc1-select"></select></div>` +
        `<div class="dock-group"><label class="dock-label">Text Encoder 2</label><select class="stack-enc2-select"></select></div>` +
        `<div class="dock-group"><label class="dock-label">LoRA</label><select class="stack-lora-select"></select></div>` +
        `<button type="button" class="btn-secondary btn-sm stack-switch-btn">${isActive ? "Loaded" : "Switch / Load"}</button>` +
        `</div>`;

      const vaeSel = row.querySelector(".stack-vae-select");
      const enc1Sel = row.querySelector(".stack-enc1-select");
      const enc2Sel = row.querySelector(".stack-enc2-select");
      const loraSel = row.querySelector(".stack-lora-select");

      vaeSel.innerHTML =
        `<option value="">${st.self_contained ? "Bundled VAE" : "Auto"}</option>` +
        vaes.map((v) => `<option value="${v.path}" ${st.vae_path === v.path ? "selected" : ""}>${esc(v.name)} (${v.component_type || "vae"})</option>`).join("");
      enc1Sel.innerHTML =
        `<option value="">Auto</option>` +
        encoders.map((e) => `<option value="${e.path}" ${curEnc1 === e.path ? "selected" : ""}>${esc(e.name)} (${e.component_type || "enc"})</option>`).join("");
      enc2Sel.innerHTML =
        `<option value="">None</option>` +
        encoders.map((e) => `<option value="${e.path}" ${curEnc2 === e.path ? "selected" : ""}>${esc(e.name)} (${e.component_type || "enc"})</option>`).join("");
      loraSel.innerHTML =
        `<option value="">None</option>` +
        loras
          .filter((l) => l.path === curLora || (loraChoices[st.model_id] || []).some((x) => x.path === l.path))
          .map((l) => `<option value="${l.path}" ${curLora === l.path ? "selected" : ""}>${esc(l.name)}</option>`).join("");

      const saveOverride = async () => {
        const te = {};
        if (enc1Sel.value) te.primary = enc1Sel.value;
        if (enc2Sel.value) te.secondary = enc2Sel.value;
        const lps = loraSel.value === curLora ? st.lora_paths || [] : joinLora(loraSel.value, "1");
        try {
          await api("/api/pipeline/override", {
            method: "POST",
            body: JSON.stringify({
              model_id: st.model_id,
              vae_path: vaeSel.value || null,
              text_encoders: te,
              lora_paths: lps,
            }),
          });
          showToast(`Saved pairing for ${st.name}`, "ok");
          await refreshPipeline();
        } catch (err) {
          showToast(err.message, "error");
        }
      };
      vaeSel.onchange = saveOverride;
      enc1Sel.onchange = saveOverride;
      enc2Sel.onchange = saveOverride;
      loraSel.onchange = saveOverride;

      const swBtn = row.querySelector(".stack-switch-btn");
      swBtn.onclick = async () => {
        swBtn.disabled = true;
        try {
          const res = await api("/api/pipeline/switch", {
            method: "POST",
            body: JSON.stringify({ model_ref: st.model_id }),
          });
          const tr = res.transition || {};
          const reused = (tr.reused_components || []).length;
          showToast(`Switched to ${st.name} (${tr.action}, ${reused} reused)`, "ok");
          await refreshPipeline();
        } catch (err) {
          showToast(err.message, "error");
        } finally {
          swBtn.disabled = false;
        }
      };

      list.insertBefore(row, list.querySelector(".blocked-models"));
    }
  } catch {
    // ignore transient load failures
  }
}

function initPipelineUI() {
  videoLoras = createLoraPicker("video-loras", "video-model", "video", updateAdvSummaries);
  photoLoras = createLoraPicker("photo-loras", "photo-model", "photo", updateAdvSummaries);
  wireLoras = createLoraPicker("wire-loras", "wire-diffusion-select", "video");
  const benchBtn = document.getElementById("run-benchmark-btn");
  const benchBar = document.getElementById("benchmark-result-bar");
  if (benchBtn && benchBar) {
    benchBtn.onclick = async () => {
      benchBtn.disabled = true;
      benchBtn.textContent = "Testing…";
      try {
        const b = await api("/api/benchmark/run", { method: "POST", body: "{}" });
        benchBar.classList.remove("hidden");
        benchBar.innerHTML =
          `<span class="tiny"><strong>FFmpeg only, not the GPU:</strong> Video 360p <code>${b.video_ms}ms</code> · Photo 512px <code>${b.photo_ms}ms</code></span>` +
          `<span class="tiny mono muted">profile: ${b.gpu_profile} · rec: ${b.recommended_steps} steps @ ${b.recommended_resolution} (${b.backend})</span>`;
        showToast("FFmpeg speed test done", "ok");
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        benchBtn.disabled = false;
        benchBtn.textContent = "Test FFmpeg Speed";
      }
    };
  }

  const unloadBtn = document.getElementById("pipeline-unload-btn");
  if (unloadBtn) {
    unloadBtn.onclick = async () => {
      unloadBtn.disabled = true;
      try {
        const res = await api("/api/pipeline/unload", { method: "POST", body: "{}" });
        showToast(res.unloaded ? `Unloaded (${(res.evicted_components || []).length} freed)` : "Pipeline already idle", "ok");
        await refreshPipeline();
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        unloadBtn.disabled = false;
      }
    };
  }

  const wireSave = document.getElementById("wire-save-btn");
  const wireLoad = document.getElementById("wire-load-btn");
  const collectWireOverride = () => {
    const te = {};
    const e1 = document.getElementById("wire-enc1-select")?.value;
    const e2 = document.getElementById("wire-enc2-select")?.value;
    if (e1) te.primary = e1;
    if (e2) te.secondary = e2;
    const aud = document.getElementById("wire-audio-select")?.value || null;
    const vis = document.getElementById("wire-vision-select")?.value || null;
    return {
      model_id: document.getElementById("wire-diffusion-select")?.value || "",
      vae_path: document.getElementById("wire-vae-select")?.value || null,
      text_encoders: te,
      lora_paths: wireLoras.refs(),
      audio_vae_path: aud,
      vision_encoder_path: vis,
    };
  };
  const renderCompatBanner = (validation) => {
    const banner = document.getElementById("wire-compat-banner");
    if (!banner) return;
    if (!validation || !validation.model_id) {
      banner.classList.add("hidden");
      return;
    }
    const compat = validation.compatibility || {};
    const notes = compat.adaptations || [];
    banner.classList.remove("hidden");
    banner.textContent = "";
    const tag = document.createElement("strong");
    if (compat.status === "adapted") {
      tag.textContent = "Auto-Adapted (Crash Prevented): ";
      tag.style.color = "var(--warn, #f59e0b)";
    } else if (!validation.ready && (validation.missing_roles || []).length) {
      tag.textContent = `Missing: ${validation.missing_roles.join(", ")} · `;
      tag.style.color = "var(--warn, #f59e0b)";
    } else {
      tag.textContent = "Native Match: ";
      tag.style.color = "var(--ok, #22c55e)";
    }
    banner.appendChild(tag);
    const detail = document.createElement("span");
    detail.textContent = notes.length
      ? notes.join(" · ")
      : `${validation.architecture || "model"} pairing verified (${(validation.inference_preset && validation.inference_preset.scheduler) || "default"}).`;
    banner.appendChild(detail);
  };
  for (const id of [
    "wire-diffusion-select",
    "wire-vae-select",
    "wire-enc1-select",
    "wire-enc2-select",
    "wire-audio-select",
    "wire-vision-select",
  ]) {
    const el = document.getElementById(id);
    if (el) {
      el.addEventListener("change", async () => {
        const picked = id === "wire-diffusion-select" && pipelineStacks.find((s) => s.model_id === el.value);
        if (picked) fillWireParts(picked);
        const ov = collectWireOverride();
        if (!ov.model_id) {
          renderCompatBanner(null);
          return;
        }
        try {
          const val = await api("/api/pipeline/validate", {
            method: "POST",
            body: JSON.stringify(ov),
          });
          renderCompatBanner(val);
        } catch {
          // ignore transient validation errors
        }
      });
    }
  }
  if (wireSave) {
    wireSave.onclick = async () => {
      const ov = collectWireOverride();
      if (!ov.model_id) {
        showToast("Scan a models folder and select a diffusion model first", "error");
        return;
      }
      const res = await api("/api/pipeline/override", {
        method: "POST",
        body: JSON.stringify({ ...ov, set_default: true }),
      });
      renderCompatBanner(res.validation);
      const st = res.validation?.compatibility?.status;
      showToast(st === "adapted" ? "Saved, auto-adapted & set as default" : "Saved pairing & set as current default", "ok");
      await refreshPipeline();
      const targetSel = res.default_pairing?.kind === "photo" ? "photo-model" : "video-model";
      const selEl = document.getElementById(targetSel);
      if (selEl && res.default_pairing?.model_id && [...selEl.options].some((o) => o.value === res.default_pairing.model_id)) {
        selEl.value = res.default_pairing.model_id;
        if (typeof updateAdvSummaries === "function") updateAdvSummaries();
      }
    };
  }
  if (wireLoad) {
    wireLoad.onclick = async () => {
      const mid = document.getElementById("wire-diffusion-select").value;
      if (!mid) {
        showToast("Select a diffusion model to load", "error");
        return;
      }
      const res = await api("/api/pipeline/switch", { method: "POST", body: JSON.stringify({ model_ref: mid }) });
      showToast(`Loaded ${res.stack.name} (${res.transition.action})`, "ok");
      await refreshPipeline();
    };
  }

  const modelsCompileBtn = document.getElementById("models-prompt-compile-btn");
  if (modelsCompileBtn) {
    modelsCompileBtn.onclick = async () => {
      const story = document.getElementById("models-compile-story").value.trim();
      if (!story) {
        showToast("Write a short story or @tag prompt first", "error");
        return;
      }
      try {
        const res = await api("/api/prompts/compile", {
          method: "POST",
          body: JSON.stringify({
            story,
            model: document.getElementById("models-compile-target").value,
            dialogue: document.getElementById("models-compile-dialogue").value.trim(),
          }),
        });
        const out = document.getElementById("models-compile-output");
        out.textContent = res.compiled_prompt;
        out.classList.remove("hidden");
        showToast(`Compiled for ${res.family}`, "ok");
      } catch (err) {
        showToast(err.message, "error");
      }
    };
  }

  refreshPipeline();
}

// --- Home, characters and Short Drama ---
let characters = [];
const chosenPeople = { quick: new Set(), photo: new Set(), director: new Set(), long: new Set() };
const MAX_PEOPLE = 3;

document.addEventListener("click", (e) => {
  const go = e.target.closest?.("[data-goto]");
  if (go) switchView(go.dataset.goto);
});

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

// Delete beside any result. id: a result id, or the address of its picture.
function binButton(id, after) {
  const b = el("button", { type: "button", className: "btn-secondary btn-sm danger-text", textContent: "Delete" });
  b.onclick = async (e) => {
    e.stopPropagation();
    if ((await askDelete([id])) && after) await after();
  };
  return b;
}
function withBin(node, id, after) {
  const b = binButton(id, after);
  b.className = "home-bin";
  return el("div", { className: "bin-wrap" }, node, b);
}

const home = { kind: "", limit: 60, picking: false, picked: new Set(), takes: [] };

async function refreshHome() {
  home.takes = (await api(`/api/recent?limit=${home.limit}`)).takes;
  for (const t of home.takes) t.kind ||= t.media_url.split("?")[0].endsWith(".mp4") ? "video" : "photo";
  drawHome();
}

function drawHome() {
  const box = $id("home-recent");
  const shown = home.takes.filter((t) => (!home.kind || t.kind === home.kind) && !(home.picking && t.film)); // a film's photos are changed in the film
  for (const id of home.picked) if (!shown.some((t) => t.id === id)) home.picked.delete(id);
  $id("home-more").classList.toggle("hidden", home.takes.length < home.limit || home.limit >= 500);
  $id("home-select").textContent = home.picking ? "Stop selecting" : "Select several";
  $id("home-select").setAttribute("aria-pressed", String(home.picking));
  $id("home-select").classList.toggle("hidden", !shown.length);
  $id("home-delete").classList.toggle("hidden", !home.picking);
  $id("home-delete").disabled = !home.picked.size;
  $id("home-delete").textContent = home.picked.size ? `Delete ${home.picked.size}` : "Delete selected";
  if (!shown.length) {
    const what = { photo: "photos", video: "videos", long: "long videos" }[home.kind] || "photos and videos";
    return box.replaceChildren(el("p", { className: "muted", textContent: `Your ${what} show up here. Type an idea above, or pick a page from the menu.` }));
  }
  box.replaceChildren(...shown.map((t) => {
    const words = t.prompt?.match(/ says[^"]*"([^"]+)"/)?.[1] || plainPrompt(t.prompt) || (t.kind === "photo" ? "Photo" : "Video");
    const still = t.kind === "photo" ? t.media_url : t.poster_url || t.contact_sheet_url;
    const open = el("button", { type: "button", className: "home-open", title: words });
    if (still) open.append(el("img", { src: still, alt: "", loading: "lazy" }));
    else open.append(el("video", { src: `${t.media_url}#t=0.5`, preload: "metadata", muted: true, tabIndex: -1 }));
    open.append(el("span", { className: "home-words", textContent: t.film ? `Film: ${t.film.name}` : `${t.kind === "photo" ? "" : "▶ "}${words}` }));
    const tile = el("div", { className: `home-tile${home.picked.has(t.id) ? " picked" : ""}` }, open);
    if (home.picking) {
      open.setAttribute("aria-pressed", String(home.picked.has(t.id)));
      open.onclick = () => {
        home.picked.has(t.id) ? home.picked.delete(t.id) : home.picked.add(t.id);
        drawHome();
        box.children[shown.indexOf(t)].firstChild.focus();
      };
      return tile;
    }
    open.onclick = () => {
      if (t.film) return openFilm(t.film).catch((err) => showToast(err.message, "error"));
      if (t.kind === "long") return playVideo(t.media_url);
      switchView(t.kind === "video" ? "quick" : "photo");
      if (t.kind === "video") showVideoOnStage(t);
      else showPhotoOnStage(t, words);
    };
    if (t.film) return tile;
    const bin = el("button", { type: "button", className: "home-bin", textContent: "Delete", onclick: () => askDelete([t.id]) });
    bin.setAttribute("aria-label", `Delete ${words.slice(0, 60)}`);
    tile.append(bin);
    return tile;
  }));
}

function playVideo(url) {
  const box = $id("player-dialog");
  const film = box.querySelector("video");
  film.src = url;
  box.onclose = () => film.removeAttribute("src") || film.load();
  box.showModal();
  film.play().catch(() => {});
}

// Ask once, then take the results out of every list and their files off the disk.
async function askDelete(ids) {
  const box = $id("delete-dialog");
  try {
    const plan = await api("/api/results/delete", { method: "POST", body: JSON.stringify({ ids, check: true }) });
    if (!plan.count) return showToast(plan.kept[0] || "It is already gone", "error");
    $id("delete-title").textContent = plan.count === 1 ? "Delete this one?" : `Delete these ${plan.count}?`;
    const film = plan.in_film ? `${plan.in_film === 1 ? "One is" : `${plan.in_film} are`} used in a long video or drama. That scene is empty until you make it again.` : "";
    $id("delete-note").textContent = [film, ...plan.kept].filter(Boolean).join(" ");
    box.returnValue = "";
    box.showModal();
    await new Promise((done) => box.addEventListener("close", done, { once: true }));
    if (box.returnValue !== "delete") return;
    clearStage(ids);
    const open = plan.urls.map((u) => u.split("?")[0]);
    for (const v of document.querySelectorAll("video")) if (open.includes((v.getAttribute("src") || "").split(/[?#]/)[0])) v.pause(), v.removeAttribute("src"), v.load(); // an open video keeps its file in use
    const res = await api("/api/results/delete", { method: "POST", body: JSON.stringify({ ids }) });
    showToast(`Deleted ${res.deleted.length === 1 ? "it" : res.deleted.length}. ${res.where ? `The file is in the ${res.where === "Recycle Bin" ? res.where : `folder ${res.where}`}.` : ""}`, "ok");
    home.picked.clear();
    home.picking = false;
    await refreshHome();
    if (activeProjectId) await selectProject(activeProjectId);
    return true;
  } catch (err) {
    showToast(err.message, "error");
  }
}

document.querySelectorAll("#home-filter button").forEach((b) => (b.onclick = () => {
  pressOne("home-filter", b);
  home.kind = b.dataset.kind;
  drawHome();
}));
document.getElementById("home-select").onclick = () => {
  home.picking = !home.picking;
  home.picked.clear();
  drawHome();
};
document.getElementById("home-delete").onclick = () => askDelete([...home.picked]);
document.getElementById("home-more").onclick = () => {
  home.limit = Math.min(500, home.limit + 60);
  refreshHome().catch(console.error);
};
document.getElementById("home-idea").onsubmit = (e) => {
  e.preventDefault();
  const idea = $id("home-idea-input").value.trim();
  if (!idea) return $id("home-idea-input").focus();
  $id("dr-idea").value = idea;
  document.querySelector('#dr-kind [data-kind=""]').click();
  switchView("director");
  directorPlan();
};

// --- Long Video: one button. The engine writes, renders and joins; this page only shows how far it is. ---
const long = { brief: null, pid: localStorage.getItem("mf-long") || null, timer: 0, drawn: "" };
const LONG_SPEED = { preview: 12, good: 47, best: 94 }; // seconds of work for one second of video, measured on an RTX 4080 Super
const longPick = (id) => $id(id).querySelector(".active").dataset.v;

function initLong() {
  $id("long-look").replaceChildren(...[...document.querySelectorAll("#style-cards .choice")].map((c) => {
    const b = el("button", { type: "button", className: `choice${c.dataset.style === "Cinematic" ? " active" : ""}`, textContent: c.textContent });
    b.dataset.v = "own" in c.dataset ? "own" : c.dataset.style;
    b.setAttribute("aria-pressed", String(b.className.includes("active")));
    return b;
  }));
  const eta = () => {
    const mins = Number(longPick("long-length")) * LONG_SPEED[longPick("long-quality")] / 60 + 2;
    $id("long-eta").textContent = `About ${mins < 90 ? `${Math.round(mins)} minutes` : `${(mins / 60).toFixed(1)} hours`} on an RTX 4080. It goes on when you close this page, as long as the app runs.`;
  };
  for (const id of ["long-kind", "long-look", "long-shape", "long-quality", "long-length", "long-flow"])
    $id(id).querySelectorAll("button").forEach((b) => (b.onclick = () => {
      pressOne(id, b);
      if (id === "long-look") {
        $id("long-own-look").classList.toggle("hidden", b.dataset.v !== "own");
        if (b.dataset.v === "own") $id("long-own-look").focus();
      }
      eta();
    }));
  eta();
  $id("long-by-hand").onclick = () => switchView("bible");
  $id("long-form").onsubmit = async (e) => {
    e.preventDefault();
    const story = $id("long-story").value.trim();
    if (!story) {
      showToast("Write the story first. One or two sentences are enough.", "error");
      return $id("long-story").focus();
    }
    pickNamed("long", story);
    const look = longPick("long-look");
    const kind = longPick("long-kind");
    $id("long-go").disabled = true;
    try {
      long.brief = await api("/api/long-video", { method: "POST", body: JSON.stringify({
        story: kind ? `${kind} ${story}` : story, seconds: Number(longPick("long-length")), people: [...chosenPeople.long], shape: longPick("long-shape"),
        quality: longPick("long-quality"), look: look === "own" ? $id("long-own-look").value.trim() : look, photos_first: $id("long-photos").checked, one_take: Boolean(longPick("long-flow")) }) });
      long.pid = null;
      await drawLong();
      if (innerWidth <= 1040) $id("long-side").scrollIntoView({ block: "start" });
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      $id("long-go").disabled = false;
    }
  };
}

async function drawLong() {
  clearTimeout(long.timer);
  const again = (ms) => { long.timer = setTimeout(() => $id("view-long").classList.contains("hidden") || drawLong().catch(() => again(5000)), ms); };
  const box = $id("long-side");
  const show = (...nodes) => { long.drawn = ""; box.replaceChildren(el("div", { className: "card long-card" }, ...nodes)); };
  const button = (text, onclick, cls = "btn-secondary") => el("button", { type: "button", className: cls, textContent: text, onclick });
  if (long.brief) {
    const b = (long.brief = await api(`/api/director/brief/${long.brief.id}`).catch(() => ({ state: "failed", error: "The plan was stopped or replaced by a newer one." })));
    if (b.state === "working") {
      show(el("h2", { textContent: "Writing the scenes" }), el("p", { textContent: `${b.step || "Almost ready"}…` }), el("p", { className: "step-hint", textContent: "This runs on the processor and takes one to three minutes." }),
        button("Stop", async () => {
          await api(`/api/director/brief/${b.id}/stop`, { method: "POST", body: "{}" });
          long.brief = null;
          drawLong();
        }));
      return again(1500);
    }
    if (b.state === "failed") {
      long.brief = null;
      return show(el("h2", { textContent: "The scenes could not be written" }), el("p", { textContent: b.error }), el("p", { className: "step-hint", textContent: "Your story is still on the left. Press the button to try again." }));
    }
    long.brief = null;
    long.pid = b.project_id;
    localStorage.setItem("mf-long", long.pid);
    refreshProjects().catch(() => {});
    refreshJobs().catch(() => {});
  }
  const p = long.pid && (await api(`/api/projects/${long.pid}`).catch(() => null));
  if (!p?.shots.length) {
    return show(el("h2", { textContent: "What happens when you press the button" }), el("ol", { className: "long-how" },
      ...["The app writes the scenes from your story.", "It makes one picture of each place, so a kitchen stays the same kitchen.", "It makes a clip of about 4 seconds for each scene, with the faces you picked and sound.", "It joins the clips and evens out the sound."].map((t) => el("li", { textContent: t }))),
      el("p", { className: "step-hint", textContent: "If one scene is bad, make only that one again. The video is joined again by itself." }));
  }
  const busy = p.shots.filter((s) => ["queued", "running"].includes(s.job?.state));
  const clips = p.shots.filter((s) => s.take_id).length;
  const waits = p.auto_join === "photos";
  const photos = p.shots.filter((s) => s.photo_url).length;
  const film = p.cuts[0];
  const key = JSON.stringify([film?.id, clips, photos, waits, p.shots.map((s) => [s.id, s.title, s.job?.state, s.take_id, s.photo_url])]);
  const now = busy.find((s) => s.job.state === "running");
  const doing = busy.length ? `${waits ? "Scene photos" : "Clips"}: ${waits ? photos : p.shots.length - busy.length} of ${p.shots.length} ready${now ? ` · scene ${p.shots.indexOf(now) + 1} at ${Math.round(now.job.progress * 100)}%` : ""}`
    : waits ? (photos < p.shots.length ? "Some scene photos are missing" : "The scene photos are ready. Look at them, then make the clips.")
    : clips < p.shots.length ? `${p.shots.length - clips} ${p.shots.length - clips === 1 ? "scene has" : "scenes have"} no clip` : film ? "Ready" : "Joining the clips…";
  const share = ((waits ? photos : p.shots.length - busy.length) + (now?.job.progress || 0)) / p.shots.length;
  if (busy.length) again(2000);
  else if (!waits && clips === p.shots.length && !film) again(3000);
  if (key === long.drawn) { // only the numbers moved: leave a playing video and the focus alone
    $id("long-doing").textContent = doing;
    $id("long-bar").value = share;
    return;
  }
  const quality = longPick("long-quality");
  const run = (work) => async () => {
    try {
      await work();
      await refreshJobs();
      await drawLong();
    } catch (err) {
      showToast(err.message, "error");
    }
  };
  const post = (url, body) => api(url, { method: "POST", body: JSON.stringify(body) });
  const redo = (s) => run(() => (waits ? post("/api/jobs", { shot_id: s.id, backend: "scene-photo", fresh: true }) : post(`/api/projects/${p.id}/long-video`, { quality, shot_ids: [s.id] })));
  const rows = p.shots.map((s, i) => {
    const take = p.takes.find((t) => t.id === s.take_id);
    const still = take?.poster_url || s.photo_url;
    const words = plainPrompt(s.prompt) || s.title;
    const pic = still ? el("img", { src: still, alt: "", loading: "lazy" }) : el("span", { className: "long-blank" });
    const [word, tone] = waits && s.photo_url && !s.job?.state?.match(/queued|running/) ? ["Photo ready", "done"] : filmState(s);
    const li = el("li", { className: "long-row" }, el("b", { textContent: i + 1 }),
      take ? Object.assign(el("button", { type: "button", className: "long-play", title: "Play this scene", onclick: () => playVideo(take.media_url) }, pic), { ariaLabel: `Play scene ${i + 1}` }) : pic,
      el("div", {}, el("strong", { textContent: s.title }), el("span", { className: "long-words", textContent: words }), el("span", { className: `badge-status ${tone ? `status-${tone}` : ""}`, textContent: word }),
        s.job?.state === "failed" ? el("span", { className: "warn-text", textContent: s.job.error || "" }) : ""),
      ["queued", "running"].includes(s.job?.state) ? "" : Object.assign(button(take || (waits && s.photo_url) ? "Redo" : "Make", redo(s)), { ariaLabel: `Make scene ${i + 1} again` }));
    return li;
  });
  const top = [el("h2", { textContent: p.name })];
  if (film) top.push(el("video", { controls: true, preload: "metadata", src: film.cut_url, className: "long-film" }));
  top.push(el("p", { id: "long-doing", role: "status", textContent: doing }));
  if (busy.length) top.push(Object.assign(el("progress", { id: "long-bar", max: 1, value: share }), { ariaLabel: "How far it is" }));
  else top.push(el("progress", { id: "long-bar", className: "hidden", max: 1, value: share }));
  const acts = el("div", { className: "video-actions" });
  if (busy.length) acts.append(button("Stop", run(() => Promise.all(busy.map((s) => api(`/api/jobs/${s.job.id}/cancel`, { method: "POST", body: "{}" }))))));
  else if (waits || clips < p.shots.length) acts.append(button(waits ? "Make the clips" : "Make what is missing", run(() => post(`/api/projects/${p.id}/long-video`, { quality })), "btn-primary"));
  if (film) acts.append(el("a", { className: "btn-secondary", href: film.cut_url, download: "", textContent: "Save" }), el("a", { className: "btn-secondary", href: film.fcpxml_url, download: "", textContent: "For DaVinci Resolve" }));
  acts.append(button("Change scenes, music, order", async () => {
    await selectProject(p.id);
    switchView("shots");
  }));
  if (film) acts.append(button("Delete", () => {
    box.querySelector(".long-film")?.removeAttribute("src");
    box.querySelector(".long-film")?.load();
    return askDelete([film.id]).then(() => { long.drawn = ""; return drawLong(); });
  }, "btn-secondary danger-text"));
  box.replaceChildren(el("div", { className: "card long-card" }, ...top, acts, el("ol", { className: "long-rows" }, ...rows)));
  long.drawn = key;
}

// "Improve my words" on every page: the writer on this PC fills in what is missing. Press again for another version.
// kind: photo, clip, story, person, outfit, clothes, place or lines (a photo per line). kind and people may be functions.
function improveButton(box, kind, people = () => [], cls = "btn-link") {
  const btn = el("button", { type: "button", className: cls, textContent: "Improve my words", title: "Fills in what is missing. Press again for another version" });
  const back = el("button", { type: "button", className: `${cls} hidden`, textContent: "Back to my words" });
  let mine = "", last = null;
  const write = (text) => {
    box.value = text;
    for (const e of ["input", "change"]) box.dispatchEvent(new Event(e, { bubbles: true }));
  };
  back.onclick = () => { write(mine); last = null; back.classList.add("hidden"); btn.focus(); };
  btn.onclick = async () => {
    const now = box.value.trim(), k = typeof kind === "function" ? kind() : kind;
    if (!k) return;
    if (!now) return showToast("Write a few words first", "error"), box.focus();
    const idea = now === last ? mine : now; // another version starts from the user's own words
    btn.disabled = true;
    btn.textContent = k === "lines" ? "Writing… about 15 seconds a line" : "Writing… about 20 seconds";
    try {
      const { better } = await api("/api/prompts/improve", { method: "POST", body: JSON.stringify({ kind: k, idea, people: people() }) });
      if (box.value.trim() !== now) return showToast("You changed the words meanwhile, so they stay as they are.", "ok");
      if (!better) return showToast("The writer lost a name or something in quotes, so your words stay. Press again to try once more.", "error");
      write(box.maxLength > 0 ? better.slice(0, box.maxLength) : better);
      mine = idea;
      last = box.value.trim();
      back.classList.remove("hidden");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Improve my words";
    }
  };
  return el("div", { className: "row-gap improve-row" }, btn, back);
}
const photoWordsKind = () => (selectedEditPhoto ? void showToast("An edit works best in your own words: say what to change and what to keep.", "ok") : "photo");

// The user's own words out of a prompt that was put into a model's layout.
function plainPrompt(text) {
  const body = String(text || "").split("integrated_multimodal_description:").pop().split("overall_soundscape:")[0];
  return body.replace(/\[[^\]]*\]|<\/?d>/g, "").replace(/\s+/g, " ").trim();
}

const facePicture = (c, cls) =>
  c.face_url ? el("img", { src: c.face_url, alt: "", className: cls, loading: "lazy" }) : el("span", { className: `${cls} face-empty`, textContent: c.name.slice(0, 1).toUpperCase() });

async function refreshCharacters() {
  characters = (await api("/api/personas")).personas;
  drawPeoplePicker("quick");
  drawPeoplePicker("photo");
  drawPeoplePicker("director");
  drawPeoplePicker("long");
  if (!$id("dr-plan").contains(document.activeElement)) drawDirector();
  drawCharacterLibrary();
  if (!isPro()) callSimple(currentView, "people");
  const face = document.getElementById("creator-persona"), keep = face.value;
  face.replaceChildren(new Option("Make a new person", ""), ...characters.map((c) => new Option(c.name, c.id)));
  face.value = characters.some((c) => c.id === keep) ? keep : "";
}

// "Remove" at the end of every list of people: press it, then press who should go. Press it again to stop.
let removingPeople = false;
async function removePerson(c) {
  if (!confirm(`Delete ${c.name}? They leave every list. Photos and videos already made stay.`)) return false;
  try {
    await api(`/api/personas/${c.id}`, { method: "DELETE" });
    if (editedCharacter?.id === c.id) editCharacter(null);
    if (characters.length < 2) removingPeople = false;
    await refreshCharacters();
    showToast(`${c.name} is deleted`, "ok");
    return true;
  } catch (err) {
    showToast(err.message, "error");
    return false;
  }
}
function removeChip(redraw) {
  const chip = el("button", { type: "button", className: `person-chip person-remove${removingPeople ? " active" : ""}`, textContent: removingPeople ? "Done removing" : "Remove" });
  chip.setAttribute("aria-pressed", String(removingPeople));
  chip.onclick = () => {
    const box = chip.parentElement;
    removingPeople = !removingPeople;
    redraw();
    box.querySelector(".person-remove")?.focus();
  };
  return characters.length ? chip : "";
}
function goingChip(chip, c) {
  chip.classList.remove("active");
  chip.classList.add("going");
  chip.disabled = false;
  chip.removeAttribute("aria-pressed");
  chip.ariaLabel = `Delete ${c.name}`;
  chip.append(el("span", { textContent: "×", ariaHidden: "true" }));
  chip.onclick = async () => {
    const box = chip.parentElement;
    (await removePerson(c)) && box.querySelector(".person-remove")?.focus();
  };
}

// Shows whose saved picture the next photo is made from. letAppChoose: goes back to the app's own model, which can use a saved face.
function fillFaceSource(box, letAppChoose) {
  const picked = characters.filter((c) => chosenPeople.photo.has(c.id)), names = (list) => list.map((c) => c.name).join(" and ");
  box.hidden = !picked.length || Boolean(selectedEditPhoto);
  if (box.hidden) return;
  const app = qualityChoices.photo[0]?.model_id || autoModels.photo, own = document.getElementById("photo-model").value;
  const can = (id) => FACE_MODELS[modelChoices.find((c) => c.model_id === id)?.architecture];
  const now = modelChoices.some((c) => c.model_id === own) ? own : app;
  const say = (text) => el("span", { textContent: text });
  if (!can(now)) {
    box.replaceChildren(say(`This model cannot use a saved picture, so ${names(picked)} will look different.`));
    if (now !== app && can(app)) box.append(el("button", { type: "button", className: "btn-secondary btn-sm", textContent: "Use one that can", onclick: letAppChoose }));
    return;
  }
  const ready = picked.filter((c) => c.face_url), without = picked.filter((c) => !c.face_url);
  box.replaceChildren(...ready.map((c) => el("img", { src: c.face_url, alt: `Saved picture of ${c.name}` })), say([
    ready.length && `The next photo is made from the saved picture of ${names(ready)}.`,
    without.length && `${names(without)} ${without.length > 1 ? "have" : "has"} no picture yet. The app makes one first and keeps it.`].filter(Boolean).join(" ")));
}
const drawFaceNote = () => fillFaceSource(document.getElementById("photo-face-note"), () => document.querySelector("#view-photo .pro-auto")?.click());

// A saved person named in the idea is meant, also when nobody was picked. Without this a stranger called Omar played the part.
function pickNamed(kind, text) {
  const chosen = chosenPeople[kind], names = new Set(characters.filter((c) => chosen.has(c.id)).map((c) => c.name.trim()));
  for (const c of characters) {
    const name = c.name.trim();
    if (chosen.size >= MAX_PEOPLE || name.length < 2 || names.has(name)) continue; // two people can have one name: the first, or the one picked by hand
    if (!new RegExp(`(?<![\\p{L}\\p{N}])${name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?![\\p{L}\\p{N}])`, "u").test(text)) continue;
    chosen.add(c.id);
    names.add(name);
  }
  drawPeoplePicker(kind);
}

function drawPeoplePicker(kind) {
  if (kind === "photo") drawFaceNote();
  const chosen = chosenPeople[kind];
  for (const id of chosen) if (!characters.some((c) => c.id === id)) chosen.delete(id);
  const chips = characters.map((c) => {
    const on = chosen.has(c.id);
    const chip = el("button", { type: "button", className: `person-chip${on ? " active" : ""}`, title: c.traits || c.name }, facePicture(c, "person-face"), el("span", { textContent: c.name }));
    chip.setAttribute("aria-pressed", String(on));
    const onlyOne = kind === "quick" && document.getElementById("video-mode").value === "swap";
    chip.disabled = !on && !onlyOne && chosen.size >= MAX_PEOPLE;
    chip.onclick = () => {
      if (onlyOne) chosen.clear();
      on ? chosen.delete(c.id) : chosen.add(c.id);
      drawPeoplePicker(kind);
      document.querySelectorAll(`#${kind}-people .person-chip`)[characters.indexOf(c)]?.focus();
    };
    if (removingPeople) goingChip(chip, c);
    return chip;
  });
  const add = el("button", { type: "button", className: "person-chip person-new", textContent: "+ New" });
  add.onclick = () => newPerson();
  document.getElementById(`${kind}-people`).replaceChildren(...chips, add, removeChip(() => drawPeoplePicker(kind)));
  if (kind === "director" || kind === "long") return;
  if (kind !== "quick") return drawQuality("photo");
  document.getElementById("photo-first-row").classList.toggle("hidden", chosen.size > 0 || document.getElementById("video-mode").value !== "t2v");
  drawSwapNote();
  drawQuality("video");
}

// A new clip starts from a photo of its scene, unless that is switched off or own reference photos are used.
function photoFirst() {
  const can = qualityChoices.photo.length && document.getElementById("video-mode").value === "t2v" && !referencePhotos.length;
  if (!can || !document.getElementById("photo-first").checked || chosenPeople.quick.size) return ""; // people are drawn from their own photos
  return activeQuality("video")?.id === "preview" ? "fast" : "best";
}

async function waitForJob(id) {
  for (;;) {
    const j = await api(`/api/jobs/${id}`).catch(() => null); // one missed answer is not a failed render
    if (j && !["queued", "running"].includes(j.state)) {
      if (j.state === "failed") throw new Error(j.error || "That did not work");
      return j;
    }
    await new Promise((done) => setTimeout(done, 1500));
  }
}

let editedCharacter = null;
const portraitsInWork = new Set();

async function makePortrait(c) {
  portraitsInWork.add(c.id);
  drawCharacterLibrary();
  try {
    const { job_id } = await api(`/api/personas/${c.id}/step`, { method: "POST", body: JSON.stringify({ step: "face", quality: "best" }) });
    await refreshJobs();
    await waitForJob(job_id);
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    portraitsInWork.delete(c.id);
    await refreshCharacters();
  }
}

function editCharacter(c) {
  editedCharacter = c;
  document.getElementById("character-form-title").textContent = c ? `Change ${c.name}` : "New character";
  document.getElementById("character-name").value = c?.name || "";
  document.getElementById("character-look").value = [c?.traits, c?.marks].filter(Boolean).join(", ");
  document.getElementById("character-wear").value = c?.wardrobe || "";
  document.getElementById("character-save").textContent = c ? "Save" : "Make this character";
  document.getElementById("character-own-photo").textContent = c ? "Use another photo" : "Use my own photo instead";
  document.getElementById("character-cancel").classList.toggle("hidden", !c);
  if (c) document.getElementById("character-name").focus();
}

function drawCharacterLibrary() {
  const grid = document.getElementById("character-grid");
  if (!characters.length) {
    grid.replaceChildren(el("p", { className: "muted", textContent: "No characters yet. Give one a name and say what they look like." }));
    return;
  }
  grid.replaceChildren(...characters.map((c) => {
    const making = portraitsInWork.has(c.id);
    const photo = el("div", { className: "character-photo" });
    if (making) photo.append(el("span", { className: "spinner" }), el("span", { className: "muted tiny", textContent: "Making the photo…" }));
    else if (c.face_url) {
      const open = el("button", { type: "button", ariaLabel: `See ${c.name} large` }, facePicture(c, "character-img"));
      open.onclick = () => openLightbox(c.face_url);
      photo.append(open);
    } else photo.append(el("span", { className: "muted tiny", textContent: "No photo yet" }));
    const use = el("button", { type: "button", className: "btn-primary btn-sm", textContent: "Use in a video" });
    use.onclick = () => {
      chosenPeople.quick = new Set([c.id]);
      setVideoMode("t2v");
      drawPeoplePicker("quick");
      switchView("quick");
      document.getElementById("quick-prompt-input").focus();
    };
    const again = el("button", { type: "button", className: "btn-secondary btn-sm", textContent: c.face_url ? "New photo" : "Make photo", disabled: making });
    again.onclick = () => {
      if (!c.face_url || confirm(`Make a new photo of ${c.name}? The face will be different from now on.`)) makePortrait(c);
    };
    const edit = el("button", { type: "button", className: "btn-secondary btn-sm", textContent: "Edit" });
    edit.onclick = () => editCharacter(c);
    const del = el("button", { type: "button", className: "btn-icon danger", innerHTML: ICO.trash, title: `Delete ${c.name}`, ariaLabel: `Delete ${c.name}` });
    del.onclick = () => removePerson(c);
    return el("article", { className: "card character-card" }, photo,
      el("div", { className: "character-text" }, el("h3", { textContent: c.name }), el("p", { className: "muted tiny", textContent: [c.traits, c.marks, c.wardrobe].filter(Boolean).join(", ") || "No description" })),
      el("div", { className: "row-gap" }, use, again, edit, del));
  }));
}

function initCharacters() {
  const val = (id) => document.getElementById(id).value.trim();
  const fields = () => ({ name: val("character-name"), traits: val("character-look"), marks: "", wardrobe: val("character-wear") });
  const save = () => api(editedCharacter ? `/api/personas/${editedCharacter.id}` : "/api/personas", { method: "POST", body: JSON.stringify(fields()) });
  document.getElementById("character-form").onsubmit = async (e) => {
    e.preventDefault();
    const isNew = !editedCharacter;
    const button = document.getElementById("character-save");
    button.disabled = true;
    try {
      const c = await save();
      editCharacter(null);
      await refreshCharacters();
      if (isNew) makePortrait(c);
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      button.disabled = false;
    }
  };
  document.getElementById("character-own-photo").onclick = () => {
    if (!document.getElementById("character-form").reportValidity()) return;
    pickPhoto(async (url) => {
      const c = await save();
      await api(`/api/personas/${c.id}/photo`, { method: "POST", body: JSON.stringify({ url }) });
      editCharacter(null);
      await refreshCharacters();
    });
  };
  document.getElementById("character-cancel").onclick = () => editCharacter(null);
  refreshCharacters().catch(console.error);
}

// Short Drama: 1. story, 2. a photo of every scene and then the clips, 3. one finished episode.
let drama = { series: null, episode: null, voices: [], sample: "", people: {}, timer: null, drawn: "", quality: localStorage.getItem("mf-quality-drama") || "preview" };
const $id = (id) => document.getElementById(id);

function showDramaPhone({ video, photo }) {
  const vid = $id("drama-phone-video");
  $id("drama-phone-empty").classList.toggle("hidden", Boolean(video || photo));
  vid.classList.toggle("hidden", !video && !photo);
  vid.controls = Boolean(video);
  vid.poster = photo || "";
  if (video) {
    if (vid.getAttribute("src") !== video) vid.src = video;
  } else {
    vid.removeAttribute("src");
    vid.load();
  }
}

async function refreshDramaSeries() {
  const { series } = await api("/api/drama/series");
  const sel = $id("drama-series-select");
  sel.replaceChildren(new Option("New series", ""), ...series.map((s) => new Option(s.title, s.id)));
  if (drama.series === null && series.length) drama.series = series[0].id;
  if (!series.some((s) => s.id === drama.series)) drama.series = "";
  await loadDramaSeries(drama.series);
}

async function loadDramaSeries(id, episodeId) {
  if (id !== drama.series) Object.assign(drama, { episode: null, people: {} });
  drama.series = id;
  $id("drama-series-select").value = id;
  $id("drama-new-series").classList.toggle("hidden", Boolean(id));
  const data = id ? await api(`/api/drama/series/${id}`) : { cast: [], episodes: [] };
  if (id !== drama.series) return; // another series was picked while this one loaded
  drama.data = data;
  const eps = drama.data.episodes || [];
  const epSel = $id("drama-episode-select");
  epSel.classList.toggle("hidden", !id);
  epSel.replaceChildren(new Option("New episode", ""), ...eps.map((e) => new Option(`${e.episode_number}. ${e.title}`, e.id)));
  const wanted = episodeId ?? drama.episode ?? eps[eps.length - 1]?.id ?? "";
  drawDramaPeople();
  await loadDramaEpisode(eps.some((e) => e.id === wanted) ? wanted : "");
}

async function loadDramaEpisode(id) {
  const changed = drama.episode !== id;
  drama.episode = id;
  $id("drama-episode-select").value = id;
  $id("drama-board").classList.toggle("hidden", !id);
  if (changed) {
    $id("drama-story").open = !id;
    $id("drama-export-links").classList.add("hidden");
    drama.drawn = "";
    showDramaPhone({});
  }
  if (!id) {
    $id("drama-finish").classList.add("hidden");
    $id("drama-story-note").textContent = "";
    return;
  }
  await drawDramaBoard();
}

async function drawDramaBoard() {
  const id = drama.episode;
  clearTimeout(drama.timer);
  if (!id) return; // "New series" or "New episode" is open
  const [ep, { jobs }] = await Promise.all([api(`/api/drama/episodes/${id}`), api("/api/jobs")]);
  if (id !== drama.episode || !onDramaPage()) return; // another episode or page was opened meanwhile
  const beats = ep.beats || [];
  const jobOf = (b) => jobs.find((j) => j.shot_id === b.shot_id);
  const working = beats.some((b) => ["queued", "running"].includes(jobOf(b)?.state));
  const photos = beats.filter((b) => b.photo_url).length;
  const clips = beats.filter((b) => b.media_url).length;
  $id("drama-story-note").textContent = `${ep.title}. Open to write a new version.`;
  $id("drama-render-status").textContent = `${photos} of ${beats.length} photos, ${clips} of ${beats.length} clips`;
  $id("drama-finish").classList.toggle("hidden", !beats.length || clips < beats.length);
  drama.beats = beats;
  drawDramaMake(clips === beats.length, working);

  const drawn = JSON.stringify(beats.map((b) => [b.shot_id, b.photo_url, b.media_url, jobOf(b)?.state, jobOf(b)?.error]));
  if (drawn !== drama.drawn || film?.id !== ep.project_id) { // only when something changed, so a playing clip is not restarted
    drama.drawn = drawn;
    if (activeProjectId !== ep.project_id) filmOpen = (beats.find((b) => b.media_url) || beats[0])?.shot_id || null;
    await selectProject(ep.project_id);
    if (ep.output_mp4_url && !working) showDramaPhone({ video: ep.output_mp4_url });
  }
  if (ep.output_mp4_url) {
    const link = (href, text) => el("a", { href, textContent: text, download: "" });
    const links = $id("drama-export-links");
    links.classList.remove("hidden");
    links.replaceChildren(link(ep.output_mp4_url, "Download the video"), ...(ep.output_srt_url ? [link(ep.output_srt_url, "Captions file")] : []), ...(ep.output_fcpxml_url ? [link(ep.output_fcpxml_url, "Timeline for DaVinci Resolve")] : []), binButton(ep.id, () => {
      links.classList.add("hidden");
      showDramaPhone({});
      return drawDramaBoard();
    }));
  }
  clearTimeout(drama.timer);
  if (working) drama.timer = setTimeout(() => drawDramaBoard().catch(() => (drama.timer = setTimeout(drawDramaBoard, 5000))), 2500);
}

async function dramaWork(button, work) {
  button.disabled = true;
  try {
    await work();
    await refreshJobs();
    if (drama.episode) await drawDramaBoard();
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    button.disabled = false;
  }
}

// Seconds a clip takes, from the measured times for 1 and 5 seconds.
const clipTime = (q, long) => q.seconds[0] + ((q.seconds[1] - q.seconds[0]) / 4) * (Math.max(1, long) - 1);

function drawDramaMake(allMade, working) {
  const list = qualityChoices.video;
  $id("drama-quality").replaceChildren(...list.map((q) => {
    const btn = el("button", { type: "button", className: `seg${q.id === drama.quality ? " active" : ""}`, textContent: q.label });
    btn.setAttribute("aria-pressed", String(q.id === drama.quality));
    btn.onclick = () => {
      localStorage.setItem("mf-quality-drama", (drama.quality = q.id));
      drawDramaMake(allMade, working);
      document.querySelectorAll("#drama-quality .seg")[list.indexOf(q)].focus();
    };
    return btn;
  }));
  $id("drama-quality").parentElement.classList.toggle("hidden", !list.length);
  const q = list.find((x) => x.id === drama.quality);
  const todo = (drama.beats || []).filter((b) => allMade || !b.media_url);
  const btn = $id("drama-render-all-btn");
  btn.textContent = allMade ? "Make all clips again" : todo.length === (drama.beats || []).length ? "Make the video" : "Make the missing clips";
  btn.className = allMade ? "btn-secondary" : "btn-primary lg";
  btn.dataset.again = allMade ? "1" : "";
  btn.disabled = working;
  $id("drama-photos-btn").disabled = working || !qualityChoices.photo.length || (drama.beats || []).every((b) => b.photo_url);
  const secs = q ? todo.reduce((sum, b) => sum + clipTime(q, b.duration_sec), 0) : 0;
  $id("drama-make-note").textContent = working ? "Working. You can leave this page, it goes on by itself." : q ? `${q.note}. About ${Math.max(1, Math.round(secs / 60))} min on an RTX 4080.` : "";
}

// Who speaks, read from the script; each one is a saved character or a new one with a look.
function drawDramaPeople() {
  const names = [];
  for (const line of $id("drama-script-input").value.split("\n")) {
    const name = line.match(/^\s*([A-Za-z][A-Za-z0-9 _'-]{0,28})(?:\s*\[[^\]]+\])?\s*:\s*\S/)?.[1].trim();
    if (name && !names.some((n) => n.toLowerCase() === name.toLowerCase())) names.push(name);
  }
  $id("drama-people-group").classList.toggle("hidden", !names.length);
  $id("drama-people").replaceChildren(...names.map((name) => {
    const key = name.toLowerCase();
    const known = (drama.data?.cast || []).find((c) => c.name.toLowerCase() === key);
    if (known) {
      const c = characters.find((x) => x.id === known.persona_id) || { name };
      return el("div", { className: "drama-person" }, facePicture(c, "person-face"), el("strong", { textContent: name }), el("span", { className: "muted tiny", textContent: "Already in this series" }));
    }
    const p = (drama.people[key] ??= { name, persona: characters.find((c) => c.name.toLowerCase() === key)?.id || "", look: "", voice: "" });
    const looks = characters.find((c) => c.id === p.persona);
    p.voice ||= /\b(man|male|boy|he|his|father|beard|moustache|mustache)\b/i.test(`${looks?.traits} ${looks?.marks} ${p.look}`) ? "male-deep" : "";
    const who = el("select", { ariaLabel: `Who plays ${name}` }, new Option("New person", ""), ...characters.map((c) => new Option(c.name, c.id)));
    who.value = p.persona;
    const look = el("input", { type: "text", value: p.look, maxLength: 400, placeholder: "Looks like: age, hair, clothes", ariaLabel: `What ${name} looks like` });
    look.classList.toggle("hidden", Boolean(p.persona));
    look.oninput = () => (p.look = look.value.trim());
    const face = el("span", { className: "person-slot" }, facePicture(characters.find((c) => c.id === p.persona) || { name }, "person-face"));
    who.onchange = () => {
      p.persona = who.value;
      p.voice = "";
      drawDramaPeople();
    };
    const voice = el("select", { ariaLabel: `Voice of ${name}` }, ...drama.voices.map((v) => new Option(v.label, v.id)));
    if (p.voice) voice.value = p.voice;
    p.voice = voice.value;
    voice.onchange = () => (p.voice = voice.value);
    return el("div", { className: "drama-person" }, face, el("strong", { textContent: name }), who, voice, look);
  }));
  return names;
}

async function planDrama() {
  const script = $id("drama-script-input").value.trim();
  if (!script) {
    $id("drama-script-input").focus();
    throw new Error("Write at least one line first, like: Maya: Hello.");
  }
  const post = (url, body) => api(url, { method: "POST", body: JSON.stringify(body) });
  const names = drawDramaPeople();
  if (!drama.series) {
    const s = await post("/api/drama/series", { title: $id("drama-series-title").value.trim() || "My drama", genre: $id("drama-series-genre").value });
    drama.series = s.id;
    drama.data = { cast: [], episodes: [] };
  }
  for (const name of names) {
    if (drama.data.cast.some((c) => c.name.toLowerCase() === name.toLowerCase())) continue;
    const p = drama.people[name.toLowerCase()];
    drama.data.cast.push(await post(`/api/drama/series/${drama.series}/cast`, { name, persona_id: p.persona || null, visual_traits: p.persona ? "" : p.look, voice_profile: p.voice }));
  }
  const number = Math.max(0, ...drama.data.episodes.map((e) => e.episode_number)) + 1;
  const ep = await post(`/api/drama/series/${drama.series}/episodes`, {
    episode_number: number, title: $id("drama-ep-title").value.trim() || `Episode ${number}`, location: $id("drama-ep-location").value.trim(), script,
  });
  await refreshCharacters();
  const { series } = await api("/api/drama/series");
  $id("drama-series-select").replaceChildren(new Option("New series", ""), ...series.map((s) => new Option(s.title, s.id)));
  await loadDramaSeries(drama.series, ep.id);
  if (qualityChoices.photo.length) await post(`/api/drama/episodes/${ep.id}/render-all`, { backend: "scene-photo", quality: drama.quality });
  else showToast("No photo model for the scene photos. You can still make the clips.", "info");
}

async function initShortDrama() {
  $id("drama-safezone-toggle").onchange = (e) => $id("drama-safezone-overlay").classList.toggle("hidden", !e.target.checked);
  const change = (load) => (e) => load(e.target.value).catch((err) => showToast(err.message, "error"));
  $id("drama-series-select").onchange = change((id) => loadDramaSeries(id));
  $id("drama-episode-select").onchange = change(loadDramaEpisode);
  $id("drama-script-input").oninput = drawDramaPeople;
  $id("drama-sample-btn").onclick = () => {
    const box = $id("drama-script-input");
    if (box.value.trim() && !confirm("Replace your text with the example?")) return;
    box.value = drama.sample;
    $id("drama-ep-title").value ||= "The Ledger";
    $id("drama-ep-location").value ||= "rainy rooftop at night, neon signs";
    drawDramaPeople();
  };
  $id("drama-plan-btn").onclick = (e) => dramaWork(e.currentTarget, planDrama);
  $id("drama-render-all-btn").onclick = (e) => {
    const again = Boolean(e.currentTarget.dataset.again);
    if (again && !confirm("Make every clip again? The ones you have stay in the project.")) return;
    dramaWork(e.currentTarget, () => api(`/api/drama/episodes/${drama.episode}/render-all`, { method: "POST", body: JSON.stringify({ quality: drama.quality, missing_only: !again }) }));
  };
  $id("drama-photos-btn").onclick = (e) => dramaWork(e.currentTarget, () => api(`/api/drama/episodes/${drama.episode}/render-all`, { method: "POST", body: JSON.stringify({ backend: "scene-photo", quality: drama.quality, missing_only: true }) }));
  $id("drama-export-btn").onclick = (e) => dramaWork(e.currentTarget, async () => {
    await api(`/api/drama/episodes/${drama.episode}/export`, {
      method: "POST", body: JSON.stringify({ look: $id("drama-look").value, burn_captions: $id("drama-burn-captions").checked, normalize_lufs: $id("drama-lufs").checked }),
    });
    drama.drawn = "";
    showToast("Episode ready", "ok");
  });
  const meta = await api("/api/drama/meta");
  drama.sample = meta.sample_script || "";
  drama.voices = meta.voice_profiles || [];
  await refreshDramaSeries();
}

// --- Director: an idea becomes a plan; the plan opens on the page that makes it ---
const KIND_WORDS = { photo: "Photo", clip: "Short clip", drama: "Short drama", film: "Film" };
const director = { kind: "", brief: null, seen: null, // seen: the reference video, { id, name, state, step, error, card }
  use: "better", quality: "preview", continuous: false, look: "Live-action, cinematic, natural colours", timer: null };
const isStory = (kind) => kind === "drama" || kind === "film";

function directorKeep() { // a plan can take minutes to write, so it survives a reload
  const { kind, brief, seen, use, quality, continuous, look, made } = director;
  try {
    localStorage.setItem("mf-director", JSON.stringify({ kind, brief, seen: seen?.id ? seen : null, use, quality, continuous, look, made, idea: $id("dr-idea").value, length: $id("dr-length").value, shape: $id("dr-shape").value, exact: $id("dr-exact").checked, people: [...chosenPeople.director] }));
  } catch {}
}

function directorKind(kind) {
  director.kind = kind;
  document.querySelectorAll("#dr-kind .seg").forEach((b) => {
    b.classList.toggle("active", b.dataset.kind === kind);
    b.setAttribute("aria-pressed", String(b.dataset.kind === kind));
  });
  $id("dr-shape").disabled = kind === "drama";
  $id("dr-length").disabled = kind === "photo";
}

async function directorPlan() {
  const idea = $id("dr-idea").value.trim();
  const card = director.seen?.state === "done" ? director.seen.card : null;
  if (!idea && !card) {
    $id("dr-idea").focus();
    return showToast("Write your idea first", "error");
  }
  if (director.brief?.edited && !confirm("Make a new plan? Your changes to this one are lost.")) return;
  pickNamed("director", idea);
  try {
    director.brief = await api("/api/director/brief", { method: "POST", body: JSON.stringify({ idea, kind: director.kind, seconds: Number($id("dr-length").value) || null, people: [...chosenPeople.director], exact: $id("dr-exact").checked, card }) });
    director.started = Date.now();
    director.use = "better";
    directorKeep();
    drawDirector();
    directorFollow();
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function directorFollow() {
  clearTimeout(director.timer);
  const id = director.brief?.id;
  if (director.brief?.state !== "working") return;
  try {
    const got = await api(`/api/director/brief/${id}`);
    if (director.brief?.id !== id) return;
    director.brief = got;
  } catch (err) {
    if (director.brief?.id !== id) return;
    if (/replaced|not found/i.test(err.message)) director.brief = { ...director.brief, state: "failed", error: "The plan was stopped because the app restarted. Press Make a plan again." };
  }
  if (director.brief.state === "working") director.timer = setTimeout(directorFollow, 1000);
  if (director.brief.state !== "working") {
    if (director.brief.card?.style && director.brief.state === "done") director.look = director.brief.card.style;
    directorKeep();
    drawDirector();
    if (director.brief.state === "done" && !$id("view-director").classList.contains("hidden")) {
      $id("dr-plan").scrollIntoView({ block: "start" });
      $id("dr-plan").focus({ preventScroll: true });
    }
  } else directorStatus();
}

function directorStatus() {
  const b = director.brief;
  const working = b?.state === "working";
  const spent = working && director.started ? `, ${Math.round((Date.now() - director.started) / 1000)} s` : "";
  $id("dr-status").textContent = working ? `${b.step}${spent}` : b?.state === "failed" ? b.error : "";
  $id("dr-status").classList.toggle("film-problem", b?.state === "failed");
  $id("dr-stop-btn").classList.toggle("hidden", !working);
  $id("dr-plan-btn").disabled = working || ["sending", "working"].includes(director.seen?.state);
  $id("dr-plan-btn").textContent = b?.state === "done" ? "Make a new plan" : "Make a plan";
  $id("dr-plan-btn").className = b?.state === "done" ? "btn-secondary lg" : "btn-primary lg";
}

// A reference video: read into a card the user corrects; the card and the words then make the plan.
async function directorWatch(file, link) {
  if (!file && !link) return;
  if (file?.size > 290e6) return showToast("That video is too big. Use one smaller than 290 MB.", "error");
  if (director.seen?.edited && !confirm("Read another video? Your changes to this card are lost.")) return;
  const seen = (director.seen = { name: file?.name || link, state: "sending" });
  drawSeen();
  $id("dr-video-stop").focus();
  try {
    const up = link ? { url: link } : await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: file.name, data_base64: await readFileAsBase64(file), kind: "video" }) });
    if (director.seen !== seen) return; // stopped while it was sent
    const got = await api("/api/director/watch", { method: "POST", body: JSON.stringify({ video: up.url }) });
    if (director.seen !== seen) return void api(`/api/director/watch/${got.id}/stop`, { method: "POST", body: "{}" }).catch(() => {});
    Object.assign(seen, got, { started: Date.now() });
    directorKeep();
    directorSeenFollow();
  } catch (err) {
    if (director.seen !== seen) return;
    Object.assign(seen, { state: "failed", error: err.message });
    drawSeen();
  }
}

async function directorSeenFollow() {
  const seen = director.seen;
  if (seen?.state !== "working") return;
  try {
    const got = await api(`/api/director/watch/${seen.id}`);
    if (director.seen !== seen) return;
    Object.assign(seen, got);
  } catch (err) {
    if (director.seen !== seen) return;
    if (/replaced|not found/i.test(err.message)) Object.assign(seen, { state: "failed", error: "Reading was stopped because the app restarted. Choose the video again." });
  }
  if (seen.state === "working") {
    setTimeout(directorSeenFollow, 1000);
    return drawSeenStatus();
  }
  if (seen.state === "done") {
    $id("dr-shape").value = seen.card.tall ? "9:16" : "16:9";
    if (["photo", "clip"].includes(director.kind)) directorKind("");
  }
  directorKeep();
  drawSeen();
  if (seen.state === "done" && !$id("view-director").classList.contains("hidden")) $id("dr-seen").focus();
}

function drawSeenStatus() {
  const seen = director.seen;
  const busy = ["sending", "working"].includes(seen?.state);
  const spent = busy && seen.started ? `, ${Math.round((Date.now() - seen.started) / 1000)} s` : "";
  $id("dr-video-status").textContent = seen?.state === "sending" ? "Opening your video" : busy ? `${seen.step}${spent}` : seen?.state === "failed" ? seen.error : seen ? seen.name || "" : "Optional. It takes the story, places, mood and how people look. Up to 5 minutes long.";
  $id("dr-video-status").classList.toggle("film-problem", seen?.state === "failed");
  $id("dr-video-btn").classList.toggle("hidden", busy);
  $id("dr-link-form").classList.toggle("hidden", busy);
  if (seen?.state === "done") $id("dr-link").value = "";
  if (!busy && document.activeElement === $id("dr-video-stop")) $id("dr-video-btn").focus();
  $id("dr-video-btn").textContent = seen?.state === "done" ? "Use another video" : "Start from a video";
  $id("dr-video-stop").classList.toggle("hidden", !busy);
  directorStatus();
}

// Pictures from the video: press one to put the people in it on the card, or in Characters with the same face.
function seenPictures(card, redraw) {
  const seen = director.seen;
  if (!seen.pictures?.length) return "";
  const keep = el("input", { type: "checkbox", id: "dr-keep-face", checked: Boolean(seen.keepFace) });
  keep.onchange = () => {
    seen.keepFace = keep.checked;
    directorKeep();
  };
  const status = el("p", { className: "muted", role: "status", textContent: "Press a picture to add the people in it. Take off anyone you do not want with ×." });
  const shots = seen.pictures.map((url, i) => {
    const b = el("button", { type: "button", className: "dr-pic", ariaLabel: `Add the people in picture ${i + 1}` }, el("img", { src: url, alt: "" }));
    b.onclick = async () => {
      if (b.getAttribute("aria-disabled") === "true") return;
      if (!seen.keepFace && card.people.length >= 6) return showToast("The card is full. Take somebody off first.", "error");
      if (seen.keepFace && chosenPeople.director.size >= MAX_PEOPLE) return showToast(`A story can have ${MAX_PEOPLE} saved people. Take somebody off first.`, "error");
      shots.forEach((x) => x.setAttribute("aria-disabled", "true"));
      b.classList.add("busy");
      status.textContent = `Looking at picture ${i + 1}…`;
      try {
        const got = await api("/api/director/people", { method: "POST", body: JSON.stringify({ picture: url, taken: card.people.map((p) => p.name), keep_face: Boolean(seen.keepFace) }) });
        if (got.persona) {
          chosenPeople.director.add(got.persona.id);
          await refreshCharacters();
          directorKeep();
          showToast(`${got.persona.name} is saved in Characters and picked for this story`, "success");
        } else if (director.seen === seen) {
          const more = got.people.slice(0, 6 - card.people.length);
          card.people.push(...more);
          showToast(`Added ${more.map((p) => p.name).join(" and ")}`, "success");
          return redraw(() => $id("dr-seen").querySelectorAll(".dr-pic")[i]);
        }
        status.textContent = "Press another picture to add more people.";
      } catch (err) {
        status.textContent = err.message;
      }
      shots.forEach((x) => x.removeAttribute("aria-disabled"));
      b.classList.remove("busy");
    };
    return b;
  });
  return el("div", {}, el("div", { className: "dock-label", textContent: "Pictures from the video" }), el("div", { className: "dr-pics" }, ...shots), status,
    el("label", { className: "dr-keep" }, keep, "Keep the same face. These people are AI-made, or agreed to this."));
}

function drawSeen() {
  drawSeenStatus();
  const box = $id("dr-seen");
  const card = director.seen?.state === "done" ? director.seen.card : null;
  box.classList.toggle("hidden", !card);
  $id("dr-idea-label").textContent = card ? "Your story, or what should be different (optional)" : "Your idea";
  $id("dr-idea").placeholder = card ? "The same feeling, but two brothers in a desert town." : director.ideaHint;
  for (const kind of ["photo", "clip"]) document.querySelector(`#dr-kind [data-kind="${kind}"]`).disabled = Boolean(card);
  $id("dr-exact").disabled = Boolean(card);
  if (!card) return box.replaceChildren();
  const input = (tag, props, get, set) => {
    const node = el(tag, { ...props, value: get() || "" });
    node.oninput = () => {
      set(node.value);
      director.seen.edited = true;
      directorKeep();
    };
    return node;
  };
  const field = (key, label, rows) => {
    const id = `dr-seen-${key}`;
    return el("div", {}, el("label", { className: "dock-label", htmlFor: id, textContent: label }), input(rows ? "textarea" : "input", { id, maxLength: rows ? 1500 : 600, ...(rows ? { rows } : { type: "text" }) }, () => card[key], (v) => (card[key] = v)));
  };
  const redraw = (focus) => {
    director.seen.edited = true;
    directorKeep();
    drawSeen();
    focus()?.focus();
  };
  const people = card.people.map((p, i) => {
    const part = (key, more) => input("input", { type: "text", ...more }, () => p[key], (v) => (p[key] = v));
    return el("div", { className: "dr-seen-person" },
      part("name", { maxLength: 40, ariaLabel: `New name of person ${i + 1}` }),
      part("role", { maxLength: 80, placeholder: "Who they are", ariaLabel: `Who person ${i + 1} is` }),
      part("look", { maxLength: 300, className: "dr-look", placeholder: "Looks like: age, hair, clothes", ariaLabel: `What person ${i + 1} looks like` }),
      el("button", { type: "button", className: "btn-secondary dr-x", textContent: "×", ariaLabel: `Take ${p.name} off the card`, title: `Take ${p.name} off the card`, onclick: () => {
        card.people.splice(i, 1);
        redraw(() => box.querySelectorAll(".dr-x")[Math.min(i, card.people.length - 1)] || box.querySelector(".btn-link"));
      } }));
  });
  const add = el("button", { type: "button", className: "btn-link", textContent: "+ Add person", disabled: card.people.length >= 6, onclick: () => {
    card.people.push({ name: `Person ${card.people.length + 1}`, role: "", look: "" });
    redraw(() => box.querySelector(".dr-seen-person:last-of-type input"));
  } });
  box.replaceChildren(
    el("div", { className: "row-between" }, el("h2", { id: "dr-seen-title", textContent: "What I saw" }), el("button", { type: "button", className: "btn-link", textContent: "Go on without the video", onclick: () => {
      if (director.seen.edited && !confirm("Remove this card? Your changes to it are lost.")) return;
      director.seen = null;
      directorKeep();
      drawSeen();
      $id("dr-video-btn").focus();
    } })),
    el("p", { className: "muted", textContent: "Correct what is wrong, colours above all. The people get new names, and new faces made from the words here, unless you keep a face below." }),
    seenPictures(card, redraw),
    el("div", {}, el("div", { className: "dock-label", textContent: "People" }), ...people, add),
    field("story", "Story", 3), field("places", "Places"),
    el("div", { className: "drama-fields" }, field("mood", "Mood"), field("camera", "How it is filmed")),
    field("style", "Look"));
}

const directorTime = (secs) => (secs < 90 ? `${Math.max(5, Math.round(secs / 5) * 5)} seconds` : secs < 5400 ? `${Math.round(secs / 60)} minutes` : `${(secs / 3600).toFixed(1)} hours`);

function drawDirector() {
  directorStatus();
  const box = $id("dr-plan");
  const b = director.brief;
  box.classList.toggle("hidden", b?.state !== "done");
  if (b?.state !== "done") return box.replaceChildren();
  const edited = () => {
    b.edited = true;
    directorKeep();
  };
  const field = (label, node) => el("div", {}, el("label", { className: "dock-label", htmlFor: node.id, textContent: label }), node);
  const kinds = el("select", { id: "dr-plan-kind" }, ...(isStory(b.kind) ? ["drama", "film"] : ["photo", "clip"]).map((k) => new Option(KIND_WORDS[k], k)));
  kinds.value = b.kind;
  kinds.onchange = () => {
    b.kind = kinds.value;
    if (b.kind === "clip") b.seconds ||= 5;
    edited();
    drawDirector();
  };
  const quality = el("select", { id: "dr-quality" });
  const list = qualityChoices[b.kind === "photo" ? "photo" : "video"];
  quality.append(...list.map((q) => new Option(q.label, q.id)));
  quality.value = list.some((q) => q.id === director.quality) ? director.quality : (list.find((q) => q.id === "fast") || list[0])?.id || "";
  const chosen = () => list.find((q) => q.id === quality.value);
  const time = el("p", { className: "muted dr-time" });
  const nothing = !list.length;
  const head = el("div", { className: "row-between" }, el("h2", { textContent: "The plan" }), el("span", { className: "muted tiny", textContent: `${KIND_WORDS[b.kind]}${b.why ? `, ${b.why}` : ""}` }));
  const note = b.note ? el("p", { className: "dr-note", textContent: b.note }) : "";

  if (!isStory(b.kind)) {
    const own = el("textarea", { id: "dr-own", rows: 5, value: b.idea });
    const better = el("textarea", { id: "dr-better", rows: 5, value: b.better || "" });
    const choice = (id, name, area) => {
      const pick = el("input", { type: "radio", name: "dr-use", checked: director.use === id });
      const use = () => {
        director.use = id;
        pick.checked = true;
        directorKeep();
      };
      pick.onchange = use;
      area.setAttribute("aria-label", name);
      area.oninput = () => {
        b[id === "own" ? "idea" : "better"] = area.value;
        use();
        edited();
      };
      return el("div", { className: "dr-choice" }, el("label", {}, pick, name), area);
    };
    if (!b.better) director.use = "own";
    const secs = el("select", { id: "dr-secs" }, ...[...new Set([3, 5, 8, 10, 15, Number(b.seconds)])].filter(Boolean).sort((x, y) => x - y).map((n) => new Option(`${n} seconds`, n)));
    secs.value = b.seconds;
    secs.onchange = () => {
      b.seconds = Number(secs.value);
      edited();
      drawTime();
    };
    const drawTime = () => {
      const q = chosen();
      time.textContent = nothing ? "No model for this is ready. Open Models first." : `Takes about ${directorTime(b.kind === "photo" ? q.seconds[0] : clipTime(q, b.seconds))}.`;
    };
    quality.onchange = () => {
      director.quality = quality.value;
      directorKeep();
      drawTime();
    };
    const make = el("button", { type: "button", className: "btn-primary lg", textContent: b.kind === "photo" ? "Make the photo" : "Make the clip", disabled: nothing });
    make.onclick = () => directorMakeOne(make, (director.use === "own" ? own : better).value.trim(), quality.value);
    drawTime();
    return box.replaceChildren(head, note, el("div", { className: "dr-words" }, choice("own", "Your words", own), b.better ? choice("better", "Improved", better) : ""),
      el("div", { className: "dr-row" }, field("Make a", kinds), b.kind === "clip" ? field("Length", secs) : "", field("Quality", quality)), el("div", { className: "row-gap dr-go" }, make, time));
  }

  const plan = b.plan;
  const title = el("input", { id: "dr-title", type: "text", maxLength: 80, value: plan.title || "", placeholder: b.kind === "drama" ? "My drama" : "My film" });
  title.oninput = () => {
    plan.title = title.value;
    edited();
  };
  const look = el("input", { id: "dr-look", type: "text", maxLength: 300, value: director.look });
  look.setAttribute("list", "film-style-ideas");
  look.oninput = () => {
    director.look = look.value;
    edited();
  };
  const small = (text, label, onclick) => el("button", { type: "button", className: "btn-secondary dr-x", textContent: text, ariaLabel: label, title: label, onclick });
  const people = plan.people.map((p, i) => {
    const same = characters.filter((c) => c.name.toLowerCase() === p.name.trim().toLowerCase());
    p.persona_id ??= (same.find((c) => chosenPeople.director.has(c.id)) || same[0])?.id || "";
    if (p.persona_id && !characters.some((c) => c.id === p.persona_id)) p.persona_id = "";
    const name = el("input", { type: "text", value: p.name, maxLength: 40, ariaLabel: `Name of person ${i + 1}` });
    name.onchange = () => {
      const to = name.value.trim();
      if (!to) return (name.value = p.name);
      const old = new RegExp(`(?<!\\w)${p.name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?!\\w)`, "g");
      for (const s of plan.shots) {
        s.what = s.what.replace(old, () => to);
        s.line = s.line.replace(old, () => to);
        if (s.speaker === p.name) s.speaker = to;
      }
      p.name = to;
      edited();
      drawDirector();
    };
    const who = el("select", { ariaLabel: `Who plays ${p.name}` }, new Option("New person", ""), ...characters.map((c) => new Option(c.name, c.id)));
    who.value = p.persona_id;
    who.onchange = () => {
      p.persona_id = who.value;
      edited();
      drawDirector();
    };
    const looks = el("input", { type: "text", className: "dr-look", value: p.look || "", maxLength: 300, placeholder: "Looks like: age, hair, clothes", ariaLabel: `What ${p.name} looks like` });
    looks.classList.toggle("hidden", Boolean(p.persona_id));
    looks.oninput = () => {
      p.look = looks.value;
      edited();
    };
    return el("div", { className: "dr-person" }, el("span", { className: "person-slot" }, facePicture(characters.find((c) => c.id === p.persona_id) || { name: p.name }, "person-face")), name, who, p.persona_id ? el("span", { className: "muted tiny dr-look", textContent: "Uses the saved face" }) : looks,
      small("×", `Take ${p.name} off the list`, () => {
        plan.people.splice(i, 1);
        edited();
        drawDirector();
      }));
  });
  const addPerson = el("button", { type: "button", className: "btn-link", textContent: "+ Add person" });
  addPerson.onclick = () => {
    plan.people.push({ name: `Person ${plan.people.length + 1}`, look: "" });
    edited();
    drawDirector();
    box.querySelectorAll(".dr-person input")[(plan.people.length - 1) * 2]?.select();
  };

  const total = el("span", { className: "muted tiny" });
  const drawTime = () => {
    const long = plan.shots.reduce((n, s) => n + Number(s.seconds), 0);
    total.textContent = `${plan.shots.length} ${plan.shots.length === 1 ? "shot" : "shots"}, ${Math.round(long)} seconds`;
    const q = chosen();
    time.textContent = nothing ? "No video model is ready. Open Models first." : `All clips take about ${directorTime(plan.shots.reduce((n, s) => n + clipTime(q, s.seconds), 0))}. You can leave the page, they are made one by one.`;
  };
  const shots = el("ol", { className: "dr-shots" }, ...plan.shots.map((s, i) => {
    const what = el("textarea", { rows: 2, value: s.what, ariaLabel: `Shot ${i + 1}: what happens` });
    what.oninput = () => {
      s.what = what.value;
      edited();
    };
    const who = el("select", { ariaLabel: `Shot ${i + 1}: who speaks` }, new Option("Nobody speaks", ""), ...plan.people.map((p) => new Option(`${p.name} says`, p.name)));
    who.value = plan.people.some((p) => p.name === s.speaker) ? s.speaker : "";
    const line = el("input", { type: "text", className: "dr-line", value: s.line, maxLength: 300, placeholder: "What they say", ariaLabel: `Shot ${i + 1}: what they say`, disabled: !who.value });
    who.onchange = () => {
      s.speaker = who.value;
      line.disabled = !who.value;
      edited();
      if (who.value) line.focus();
    };
    line.oninput = () => {
      s.line = line.value;
      edited();
    };
    const place = el("input", { type: "text", className: "dr-place", value: s.place, maxLength: 200, placeholder: "Where, and the light", ariaLabel: `Shot ${i + 1}: where` });
    place.oninput = () => {
      s.place = place.value;
      edited();
    };
    const secs = el("select", { ariaLabel: `Shot ${i + 1}: length` }, ...[...new Set([2, 3, 4, 5, 6, 8, 10, 12, 15, Number(s.seconds)])].sort((x, y) => x - y).map((n) => new Option(`${n} s`, n)));
    secs.value = s.seconds;
    secs.onchange = () => {
      s.seconds = Number(secs.value);
      edited();
      drawTime();
    };
    return el("li", { className: "dr-shot" }, el("span", { className: "dr-shot-n", textContent: i + 1 }), el("div", { className: "dr-shot-fields" }, what, who, line, place, secs),
      small("×", `Delete shot ${i + 1}`, () => {
        plan.shots.splice(i, 1);
        edited();
        drawDirector();
      }));
  }));
  const addShot = el("button", { type: "button", className: "btn-secondary btn-sm", textContent: "+ Add shot" });
  addShot.onclick = () => {
    plan.shots.push({ title: `Shot ${plan.shots.length + 1}`, place: plan.shots[plan.shots.length - 1]?.place || "", what: "", speaker: "", line: "", seconds: 4 });
    edited();
    drawDirector();
    box.querySelector(".dr-shot:last-child textarea").focus();
  };
  const joined = el("input", { type: "checkbox", checked: director.continuous });
  joined.onchange = () => {
    director.continuous = joined.checked;
    directorKeep();
  };
  quality.onchange = () => {
    director.quality = quality.value;
    directorKeep();
    drawTime();
  };
  const go = (text, cls, first) => {
    const btn = el("button", { type: "button", className: `${cls} lg`, textContent: text, disabled: nothing || !plan.shots.length });
    btn.onclick = () => directorMakeStory(btn, quality.value, first);
    return btn;
  };
  const photos = qualityChoices.photo.length > 0;
  const back = director.made?.brief === director.brief.id && el("button", { type: "button", className: "btn-secondary lg", textContent: "Open what I made" });
  if (back) back.onclick = () => openFilm(director.made).catch((err) => showToast(err.message, "error"));
  drawTime();
  const pics = el("div", { id: "dr-made" });
  box.replaceChildren(head, note,
    el("div", { className: "dr-row" }, field("Make a", kinds), field("Quality", quality)),
    el("div", { className: "drama-fields" }, field("Title", title), field("One look for every shot", look)),
    el("div", {}, el("div", { className: "dock-label", textContent: "People" }), ...people, addPerson),
    el("div", {}, el("div", { className: "row-between" }, el("h3", { textContent: "Shots" }), total), shots, addShot),
    el("label", { className: "switch-row" }, joined, el("span", { textContent: "One unbroken take: every shot goes on from the end of the last one. For one place and one moment." })),
    el("div", { className: "row-gap dr-go" }, photos ? go("Photos first, so I can check", "btn-primary", "photos") : "", go("Make all clips now", photos ? "btn-secondary" : "btn-primary", "clips"), back || go("Only open it", "btn-secondary", "")), time, pics);
  drawMade();
}

async function directorMakeOne(button, prompt, quality) {
  if (!prompt) return showToast("There are no words yet", "error");
  const b = director.brief;
  const photo = b.kind === "photo";
  const shape = $id("dr-shape").value;
  const people = [...chosenPeople.director];
  switchView(photo ? "photo" : "quick");
  $id(photo ? "photo-prompt-input" : "quick-prompt-input").value = prompt; // ready for another try there
  const chosen = chosenPeople[photo ? "photo" : "quick"];
  chosen.clear();
  people.forEach((id) => chosen.add(id));
  drawPeoplePicker(photo ? "photo" : "quick");
  document.querySelector(`#view-${photo ? "photo" : "quick"} [data-aspect="${shape}"]`)?.click();
  const body = { task: photo ? "t2i" : "t2v", prompt, style: "", aspect: shape, resolution: photo ? "1080p" : "720p", quality, characters: people, ...(photo ? {} : { duration_sec: Number(b.seconds) || 5 }) };
  if (photo && !isPro()) return callSimple("photo", "run", body);
  if (photo) return createFrom(button, () => body, "photo", "photo-rendering", "photo-empty", (take) => take?.media_url && showPhotoOnStage(take, prompt));
  return createFrom(button, () => body, "quick", "stage-rendering", "stage-empty", (take) => take?.media_url && showVideoOnStage(take));
}

// The photos of the plan that was made, right under it. Pressing one opens the film.
async function drawMade() {
  const made = director.made;
  if (!$id("dr-made") || !made || made.brief !== director.brief?.id) return;
  const proj = await api(`/api/projects/${made.project_id}`).catch(() => null);
  const box = $id("dr-made");
  if (!box || director.made !== made) return;
  const ready = (proj?.shots || []).map((s, i) => [s.photo_url, i + 1]).filter(([url]) => url);
  if (!ready.length) return box.replaceChildren();
  const held = box.contains(document.activeElement) && [...box.querySelectorAll(".dr-pic")].indexOf(document.activeElement);
  const pics = ready.map(([url, n]) => el("button", { type: "button", className: "dr-pic", ariaLabel: `Open shot ${n} in the film`, onclick: () => openFilm(made).catch((err) => showToast(err.message, "error")) }, el("img", { src: url, alt: "" })));
  box.replaceChildren(el("div", { className: "dock-label", textContent: `Your photos: ${ready.length} of ${proj.shots.length} ready` }), el("div", { className: "dr-pics" }, ...pics));
  if (held !== false) pics[held]?.focus();
}

// The page with the shots, photos and clips of a film or a drama episode.
async function openFilm({ project_id, series_id, episode_id }) {
  if (episode_id) {
    Object.assign(drama, { series: series_id, episode: episode_id, drawn: "" });
    return switchView("drama");
  }
  await selectProject(project_id);
  switchView("shots");
}

async function directorMakeStory(button, quality, first) {
  const b = director.brief;
  button.disabled = true;
  try {
    const post = (url, body) => api(url, { method: "POST", body: JSON.stringify(body) });
    const made = await post("/api/director/make", { ...b.plan, kind: b.kind, look: director.look, shape: $id("dr-shape").value, continuous: director.continuous });
    await refreshCharacters();
    await refreshProjects();
    filmOpen = null;
    director.made = { ...made, brief: b.id };
    directorKeep();
    drawDirector();
    if (first) await post(`/api/projects/${made.project_id}/generate-all`, { quality, ...(first === "photos" ? { backend: "scene-photo" } : {}) });
    if (b.kind === "drama") localStorage.setItem("mf-quality-drama", (drama.quality = quality));
    else $id("film-quality").value = quality;
    await openFilm(made);
    await refreshJobs();
    showToast(first ? `${made.shots} ${first} are being made` : "Ready. Nothing is being made yet.", "ok");
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    button.disabled = false;
  }
}

// --- Reference, on every page that makes something: pictures from the user's own photos and videos.
// Press a picture, then take its people, its place or its look. Every <div class="ref-box" data-ref="photo"> shows the same box.
const REF_WORDS = { photo: "photo-prompt-input", quick: "quick-prompt-input", director: "dr-idea", long: "long-story", drama: "drama-script-input" };
const REF_MOST = 24;
const refs = Object.fromEntries(Object.keys(REF_WORDS).map((k) => [k, { pictures: [], places: {}, names: [], on: 0, keep: false, busy: false, note: "" }]));

function refWrite(kind, text, between = "") {
  const words = $id(REF_WORDS[kind]), old = words.value.trimEnd();
  if (old.includes(text.trim())) return false;
  words.value = `${old}${old ? between || (/[.!?]$/.test(old) ? " " : ". ") : ""}${text}`;
  words.dispatchEvent(new Event("input", { bubbles: true }));
  return true;
}

async function refAdd(kind, files) {
  const st = refs[kind];
  if (st.busy || !files.length) return;
  st.busy = true;
  try {
    for (const file of files) {
      if (st.pictures.length >= REF_MOST) throw new Error(`${REF_MOST} pictures are the most. Press Clear to start again.`);
      const video = file.type.startsWith("video/");
      if (file.size > 290e6) throw new Error("That file is too big. Use one smaller than 290 MB.");
      st.note = video ? `Taking pictures from ${file.name}…` : `Opening ${file.name}…`;
      drawRef(kind);
      const up = await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: file.name, data_base64: await readFileAsBase64(file), kind: video ? "video" : "image" }) });
      const got = await api("/api/references/pictures", { method: "POST", body: JSON.stringify({ url: up.url }) });
      st.on = st.pictures.length;
      st.pictures.push(...got.pictures.slice(0, REF_MOST - st.pictures.length));
    }
    st.note = "Press a picture, then choose what to take from it.";
  } catch (err) {
    st.note = err.message;
  }
  st.busy = false;
  drawRef(kind);
}

async function refPeople(kind, picture) {
  const st = refs[kind], cast = kind === "drama" ? [...Object.values(drama.people), ...(drama.data?.cast || [])].map((p) => p.name) : [];
  if (st.keep && kind !== "drama" && chosenPeople[kind].size >= MAX_PEOPLE) throw new Error(`You can pick ${MAX_PEOPLE} saved people. Take somebody off first.`);
  const got = await api("/api/director/people", { method: "POST", body: JSON.stringify({ picture, taken: [...st.names, ...cast].slice(-20), keep_face: st.keep }) });
  const people = got.persona ? [{ name: got.persona.name, look: "" }] : got.people;
  const names = people.map((p) => p.name).join(" and ");
  st.names.push(...people.map((p) => p.name));
  if (got.persona) {
    if (kind !== "drama") chosenPeople[kind].add(got.persona.id);
    await refreshCharacters();
    if (kind === "director") directorKeep();
  }
  if (kind === "drama") {
    for (const p of people) drama.people[p.name.toLowerCase()] = { name: p.name, persona: got.persona?.id || "", look: p.look, voice: "" };
    refWrite(kind, people.map((p) => `${p.name}: `).join("\n"), "\n");
    return `Added ${names}. Write what they say after the name.`;
  }
  if (got.persona) return `${names} is saved in Characters and picked here, with this face.`;
  const looks = people.map((p) => (kind === "photo" || kind === "quick" ? p.look : `${p.name} (${p.look})`)).join(" and ");
  refWrite(kind, `${looks[0].toUpperCase()}${looks.slice(1)}.`);
  return "Added to your words. The face will be a new one.";
}

async function refPlace(kind, picture, part) {
  const st = refs[kind];
  const got = (st.places[picture] ??= await api("/api/references/place", { method: "POST", body: JSON.stringify({ picture }) }));
  const text = got[part];
  if (!text) throw new Error("Nothing clear to take from this picture. Try another one.");
  if (kind === "drama") {
    const place = $id("drama-ep-location");
    if (!place.value.includes(text)) place.value = [place.value.trim(), text].filter(Boolean).join(", ").slice(0, 200);
    return "Added to Where it happens.";
  }
  if (kind === "long" && part === "look") {
    document.querySelector('#long-look [data-v="own"]').click();
    $id("long-own-look").value = text.slice(0, 200);
    return "Set as the look, in step 3.";
  }
  if (kind === "director" && part === "look") director.look = text.slice(0, 300);
  return refWrite(kind, part === "look" ? `The look is ${text[0].toLowerCase()}${text.slice(1)}.` : `${text[0].toUpperCase()}${text.slice(1)}.`) ? "Added to your words. Change them as you like." : "That is already in your words.";
}

function refThing(picture) {
  if (modelChoices.length && !modelChoices.some((c) => (c.blocker || "").includes("reference photos"))) throw new Error("This needs MiniMax H3's reference model. You can get it under Models.");
  if (referencePhotos.length >= 4) throw new Error("4 things are the most. Take one off first.");
  referencePhotos.push({ path: picture, name: "" });
  drawReferences();
  return "Say below what it is, and use the same name in your words.";
}

function drawRef(kind) {
  const st = refs[kind], picture = st.pictures[st.on];
  const take = async (work) => {
    if (st.busy) return;
    st.busy = true;
    st.note = "Looking at the picture…";
    drawRef(kind);
    try {
      st.note = await work();
    } catch (err) {
      st.note = err.message;
    }
    st.busy = false;
    drawRef(kind);
  };
  for (const box of document.querySelectorAll(`.ref-box[data-ref="${kind}"]`)) {
    const held = box.contains(document.activeElement) && document.activeElement.dataset.k;
    const press = (k, text, onclick, cls = "btn-secondary btn-sm") => {
      const b = el("button", { type: "button", className: cls, textContent: text, onclick: () => !st.busy && onclick() });
      b.dataset.k = k;
      if (st.busy) b.setAttribute("aria-disabled", "true");
      return b;
    };
    const add = press("add", st.pictures.length ? "Add more" : "Add photos or a video", () => {
      const input = el("input", { type: "file", accept: ".png,.jpg,.jpeg,.webp,video/*", multiple: true });
      input.onchange = () => refAdd(kind, [...input.files]);
      input.click();
    });
    const parts = [el("div", { className: "dock-label" }, "Reference ", el("span", { className: "muted", textContent: "(optional)" }))];
    if (picture) {
      const pics = st.pictures.map((url, i) => {
        const b = press(`pic${i}`, "", () => {
          st.on = i;
          drawRef(kind);
        }, "dr-pic");
        b.setAttribute("aria-label", `Picture ${i + 1}`);
        b.setAttribute("aria-pressed", String(i === st.on));
        b.append(el("img", { src: url, alt: "" }));
        return b;
      });
      const keep = el("input", { type: "checkbox", checked: st.keep });
      keep.dataset.k = "keep";
      keep.onchange = () => {
        st.keep = keep.checked;
        drawRef(kind);
      };
      parts.push(el("div", { className: "dr-pics" }, ...pics),
        el("div", { className: "row-gap dr-go" }, press("people", st.keep ? "Keep this person" : "Take the people", () => take(() => refPeople(kind, picture))),
          press("place", "Take the place", () => take(() => refPlace(kind, picture, "place"))), press("look", "Take the look", () => take(() => refPlace(kind, picture, "look"))),
          kind === "quick" ? press("thing", "Keep a thing the same", () => take(async () => refThing(picture))) : ""),
        el("label", { className: "dr-keep" }, keep, "Keep the same face. This person is AI-made, or agreed to this."));
    }
    const clear = picture ? press("clear", "Clear", () => {
      Object.assign(st, { pictures: [], places: {}, on: 0, note: "" });
      drawRef(kind);
      box.querySelector('[data-k="add"]').focus();
    }, "btn-link") : "";
    parts.push(el("div", { className: "row-gap dr-go" }, add, clear), el("p", { className: "muted tiny", role: "status", textContent: st.note || "Take the people, the place or the look from your own photos or a video." }));
    box.replaceChildren(...parts);
    if (held) box.querySelector(`[data-k="${held}"]`)?.focus();
  }
}

// What an agent made with mf_reference: shown once, and never over changes the user made.
async function directorSent() {
  const sent = await api("/api/director/sent").catch(() => ({}));
  const mark = sent.brief?.id || sent.seen?.id;
  if (!mark || localStorage.getItem("mf-director-sent") === mark) return;
  if (director.seen?.edited || director.brief?.edited || [director.seen?.state, director.brief?.state].some((s) => s === "sending" || s === "working")) return;
  localStorage.setItem("mf-director-sent", mark);
  director.seen = sent.seen;
  director.brief = sent.brief;
  directorKind(sent.brief?.kind || "");
  $id("dr-idea").value = sent.brief?.idea || "";
  $id("dr-shape").value = sent.seen.card.tall ? "9:16" : "16:9";
  if (sent.brief && sent.seen.card.style) director.look = sent.seen.card.style;
  directorKeep();
  drawDirector();
  drawSeen();
  showToast(sent.brief ? "Your agent made a plan from a video" : "Your agent read a video for you", "success");
}

function initDirector() {
  let kept = {};
  try {
    kept = JSON.parse(localStorage.getItem("mf-director")) || {};
  } catch {}
  for (const k of ["brief", "seen", "use", "quality", "continuous", "look", "made"]) if (kept[k] !== undefined) director[k] = kept[k];
  director.ideaHint = $id("dr-idea").placeholder;
  $id("dr-idea").value = kept.idea || "";
  $id("dr-length").value = kept.length || "";
  $id("dr-shape").value = kept.shape || "16:9";
  $id("dr-exact").checked = Boolean(kept.exact);
  chosenPeople.director = new Set(kept.people || []);
  directorKind(kept.kind || "");
  document.querySelectorAll("#dr-kind .seg").forEach((b) => (b.onclick = () => {
    directorKind(b.dataset.kind);
    directorKeep();
  }));
  $id("view-director").addEventListener("change", directorKeep);
  $id("dr-idea").oninput = directorKeep;
  $id("dr-idea").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !$id("dr-plan-btn").disabled) directorPlan();
  });
  $id("dr-plan-btn").onclick = directorPlan;
  $id("dr-video-btn").onclick = () => $id("dr-video-file").click();
  $id("dr-link-form").onsubmit = (e) => {
    e.preventDefault();
    const link = $id("dr-link").value.trim();
    if (/^https?:\/\/\S+$/i.test(link)) return void directorWatch(null, link);
    $id("dr-link").focus();
    showToast("Paste the whole link, starting with https://", "error");
  };
  $id("dr-video-file").onchange = (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    directorWatch(file);
  };
  $id("dr-video-stop").onclick = () => {
    const id = director.seen?.id;
    director.seen = null;
    directorKeep();
    drawSeen();
    $id("dr-video-btn").focus();
    if (id) api(`/api/director/watch/${id}/stop`, { method: "POST", body: "{}" }).catch(() => {});
  };
  $id("dr-stop-btn").onclick = async () => {
    const id = director.brief?.id;
    clearTimeout(director.timer);
    director.brief = null;
    directorKeep();
    drawDirector();
    if (id) await api(`/api/director/brief/${id}/stop`, { method: "POST", body: "{}" }).catch(() => {});
  };
  document.querySelectorAll("[data-direct]").forEach((b) => (b.onclick = () => {
    directorKind(b.dataset.direct);
    switchView("director");
    $id("dr-idea").focus();
  }));
  drawDirector();
  directorFollow();
  drawSeen();
  directorSeenFollow();
}

function setModelsTab(tab) {
  document.querySelectorAll("#models-tabs .seg").forEach((b) => {
    b.classList.toggle("active", b.dataset.mtab === tab);
    b.setAttribute("aria-pressed", String(b.dataset.mtab === tab));
  });
  document.querySelectorAll("[data-mpart]").forEach((part) => part.classList.toggle("mpart-off", part.dataset.mpart !== tab));
}
document.querySelectorAll("#models-tabs .seg").forEach((b) => (b.onclick = () => setModelsTab(b.dataset.mtab)));
setModelsTab("mine");

// --- Film: story to shots ---
function initDirectorStudio() {
  const bpGrid = document.getElementById("dir-blueprint-grid");
  const storyEl = document.getElementById("dir-story-input");
  const castEl = document.getElementById("dir-cast-input");
  const locEl = document.getElementById("dir-location-input");
  const modelEl = document.getElementById("dir-model-select");
  const aspectEl = document.getElementById("dir-aspect-select");
  const resEl = document.getElementById("dir-res-select");
  const sampleBtn = document.getElementById("dir-sample-btn");
  const planBtn = document.getElementById("dir-plan-btn");
  const addBeatBtn = document.getElementById("dir-add-beat-btn");
  const shootBtn = document.getElementById("dir-shoot-btn");
  const openFilmBtn = document.getElementById("dir-open-film-btn");
  const beatsList = document.getElementById("dir-beats-list");
  const summaryEl = document.getElementById("dir-beats-summary");
  if (!bpGrid || !beatsList) return;

  let meta = { blueprints: [], roles: [], cameras: [], lenses: [], lighting: [] };
  let activeBpId = "noir_thriller";
  let beats = [];
  let lastProjectId = null;

  const renderBlueprints = () => {
    bpGrid.textContent = "";
    for (const bp of meta.blueprints || []) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "dir-bp-card" + (bp.id === activeBpId ? " active" : "");
      const title = document.createElement("strong");
      title.className = "tiny";
      title.textContent = bp.name;
      const sub = document.createElement("span");
      sub.className = "tiny muted";
      sub.textContent = bp.tagline;
      card.append(title, sub);
      card.onclick = () => {
        activeBpId = bp.id;
        if (aspectEl && bp.default_aspect) aspectEl.value = bp.default_aspect;
        renderBlueprints();
      };
      bpGrid.appendChild(card);
    }
  };

  const renderBeats = () => {
    beatsList.textContent = "";
    const totalDur = beats.reduce((acc, b) => acc + Number(b.duration_sec || 0), 0);
    if (summaryEl) summaryEl.textContent = beats.length ? `${beats.length} shot${beats.length === 1 ? "" : "s"}, ${Math.round(totalDur)} seconds` : "Nothing yet";
    shootBtn.classList.toggle("hidden", !beats.length);
    planBtn.className = beats.length ? "btn-secondary" : "btn-primary";
    if (!beats.length) {
      const empty = document.createElement("div");
      empty.className = "tiny muted";
      empty.textContent = "Write what happens on the left, then press Split into shots.";
      beatsList.appendChild(empty);
      return;
    }

    const mkSelect = (opts, val, onChange) => {
      const s = document.createElement("select");
      for (const o of opts) {
        const opt = document.createElement("option");
        opt.value = o;
        opt.textContent = o;
        s.appendChild(opt);
      }
      if (val && !opts.includes(val)) {
        const extra = document.createElement("option");
        extra.value = val;
        extra.textContent = val;
        s.appendChild(extra);
      }
      s.value = val || opts[0] || "";
      s.onchange = () => onChange(s.value);
      return s;
    };

    beats.forEach((b, idx) => {
      const card = document.createElement("div");
      card.className = "dir-beat-card";

      const top = document.createElement("div");
      top.className = "row-between";
      const left = document.createElement("div");
      left.className = "row-gap";
      const badge = document.createElement("span");
      badge.className = "badge-status";
      badge.textContent = `${idx + 1}. ${b.role}`;
      const titleIn = document.createElement("input");
      titleIn.type = "text";
      titleIn.value = b.title || "";
      titleIn.style.width = "160px";
      titleIn.oninput = () => { b.title = titleIn.value; };
      left.append(badge, titleIn);

      const actBtns = document.createElement("div");
      actBtns.className = "row-gap";
      const upBtn = document.createElement("button");
      upBtn.type = "button";
      upBtn.className = "btn-secondary btn-sm";
      upBtn.textContent = "↑";
      upBtn.disabled = idx === 0;
      upBtn.onclick = () => {
        [beats[idx - 1], beats[idx]] = [beats[idx], beats[idx - 1]];
        renderBeats();
      };
      const dnBtn = document.createElement("button");
      dnBtn.type = "button";
      dnBtn.className = "btn-secondary btn-sm";
      dnBtn.textContent = "↓";
      dnBtn.disabled = idx === beats.length - 1;
      dnBtn.onclick = () => {
        [beats[idx + 1], beats[idx]] = [beats[idx], beats[idx + 1]];
        renderBeats();
      };
      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "btn-secondary btn-sm";
      rmBtn.textContent = "×";
      rmBtn.onclick = () => {
        beats.splice(idx, 1);
        renderBeats();
      };
      actBtns.append(upBtn, dnBtn, rmBtn);
      top.append(left, actBtns);

      const actIn = document.createElement("input");
      actIn.type = "text";
      actIn.value = b.action || "";
      actIn.placeholder = "What happens in this shot";
      actIn.oninput = () => { b.action = actIn.value; };

      const grid = document.createElement("div");
      grid.className = "dir-beat-controls";
      grid.append(
        mkSelect(meta.roles.length ? meta.roles : ["HOOK", "ESTABLISHING", "DIALOGUE", "ACTION", "INSERT", "CLIFFHANGER", "OUTRO"], b.role, (v) => {
          b.role = v;
          badge.textContent = `${idx + 1}. ${v}`;
        }),
        mkSelect(meta.cameras, b.camera, (v) => { b.camera = v; }),
        mkSelect(meta.lenses, b.lens, (v) => { b.lens = v; }),
        mkSelect(meta.lighting, b.lighting, (v) => { b.lighting = v; })
      );

      card.append(top, actIn, grid);
      beatsList.appendChild(card);
    });
  };

  const loadMeta = async () => {
    try {
      meta = await api("/api/director/blueprints");
      if (meta.blueprints?.length) {
        activeBpId = meta.blueprints[0].id;
      }
      renderBlueprints();
      renderBeats();
    } catch {
      // ignore if endpoint not ready yet
    }
  };
  loadMeta();

  if (sampleBtn) {
    sampleBtn.onclick = () => {
      const bp = (meta.blueprints || []).find((x) => x.id === activeBpId) || meta.blueprints?.[0];
      if (!bp) return;
      if (storyEl) storyEl.value = bp.sample_story || "";
      if (aspectEl && bp.default_aspect) aspectEl.value = bp.default_aspect;
      showToast(`Loaded ${bp.name} sample brief`, "info");
    };
  }

  if (planBtn) {
    planBtn.onclick = async () => {
      planBtn.disabled = true;
      try {
        const res = await api("/api/director/plan", {
          method: "POST",
          body: JSON.stringify({
            story: storyEl?.value.trim() || "",
            blueprint_id: activeBpId,
            model: modelEl?.value || "auto",
            cast: castEl?.value.trim() || "",
            location: locEl?.value.trim() || "",
            aspect: aspectEl?.value || "16:9",
          }),
        });
        beats = res.beats || [];
        if (castEl && !castEl.value.trim() && res.cast_list?.length) castEl.value = res.cast_list.join(", ");
        renderBeats();
        showToast(`Split into ${beats.length} shots`, "ok");
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        planBtn.disabled = false;
      }
    };
  }

  if (addBeatBtn) {
    addBeatBtn.onclick = () => {
      beats.push({
        role: "ACTION",
        title: `Shot ${beats.length + 1}`,
        action: "",
        camera: meta.cameras?.[0] || "slow dolly push-in",
        lens: meta.lenses?.[1] || "35mm cinema",
        lighting: meta.lighting?.[0] || "soft overcast window light",
        mood: "cinematic",
        duration_sec: 3.0,
      });
      renderBeats();
    };
  }

  if (shootBtn) {
    shootBtn.onclick = async () => {
      shootBtn.disabled = true;
      try {
        const res = await api("/api/director/shoot", {
          method: "POST",
          body: JSON.stringify({
            title: `${(meta.blueprints || []).find((x) => x.id === activeBpId)?.name || "Director"} Cut`,
            story: storyEl?.value.trim() || "",
            blueprint_id: activeBpId,
            beats: beats.length ? beats : null,
            model: modelEl?.value || "auto",
            cast: castEl?.value.trim() || "",
            location: locEl?.value.trim() || "",
            aspect: aspectEl?.value || "16:9",
            continuous: document.getElementById("dir-continuous").checked,
            auto_queue: false,
          }),
        });
        lastProjectId = res.project_id;
        const quality = resEl?.value || "good";
        document.getElementById("film-quality").value = quality;
        const { queued_count } = await api(`/api/projects/${res.project_id}/generate-all`, { method: "POST", body: JSON.stringify({ backend: qualityChoices.photo.length ? "scene-photo" : "auto", quality }) });
        if (openFilmBtn) openFilmBtn.classList.remove("hidden");
        if (typeof refreshProjects === "function") await refreshProjects();
        await selectProject(res.project_id);
        await refreshJobs();
        switchView("shots");
        showToast(`${queued_count} shots are being made`, "ok");
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        shootBtn.disabled = false;
      }
    };
  }

  if (openFilmBtn) {
    openFilmBtn.onclick = async () => {
      if (lastProjectId && typeof selectProject === "function") {
        await selectProject(lastProjectId);
      }
      const shotsBtn = document.querySelector('#film-stepper-bar [data-film-view="shots"]');
      if (shotsBtn) shotsBtn.click();
    };
  }
}

// --- Model-Aware Prompt Optimizer (official H3 layout / LTX / Wan / FLUX) ---
function initPromptOptimizer() {
  const btn = document.getElementById("video-compile-prompt-btn");
  const menu = document.getElementById("video-optimize-menu");
  const preview = document.getElementById("video-compiled-preview");
  const textEl = document.getElementById("video-compiled-text");
  const famEl = document.getElementById("video-compiled-family");
  const applyBtn = document.getElementById("video-apply-compiled-btn");
  if (!btn || !preview || !textEl) return;

  const runCompileForModel = async (modelOverride) => {
    const story = document.getElementById("quick-prompt-input").value.trim();
    const chosenModel = modelOverride || document.getElementById("video-model").value || "auto";
    if (!story) {
      showToast(`Selected ${chosenModel} — write a story or @tag prompt first`, "info");
      return;
    }
    btn.disabled = true;
    const btnLabel = btn.textContent;
    btn.textContent = "Writing prompt… (about 20 s)";
    try {
      const res = await api("/api/prompts/compile", {
        method: "POST",
        body: JSON.stringify({
          story,
          use_local_llm: true,
          model: chosenModel,
          task: document.getElementById("video-mode").value === "i2v" ? "i2v" : "t2v",
          duration_sec: Number(document.getElementById("quick-duration").value || 5),
          style: document.getElementById("quick-style").value || "",
        }),
      });
      famEl.textContent = `${res.family} · ${res.notes}`;
      textEl.textContent = res.compiled_prompt;
      preview.classList.remove("hidden");
      if (res.enhanced) showToast(`Compiled for ${res.family}`, "ok");
      else showToast(`Prompt model unavailable or unreliable: used your own text for ${res.family}`, "info");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = btnLabel;
    }
  };

  const closeMenu = () => {
    if (menu) menu.classList.add("hidden");
  };

  const populateMenu = () => {
    if (!menu) return;
    const sel = document.getElementById("video-model");
    const curVal = sel?.value || "auto";
    const curOpt = sel?.selectedOptions?.[0];
    const curLabel = curOpt ? curOpt.textContent.trim() : curVal;

    menu.textContent = "";
    const topBtn = document.createElement("button");
    topBtn.type = "button";
    topBtn.className = "opt-smart-item primary";
    topBtn.setAttribute("role", "menuitem");
    topBtn.textContent = `Optimize with Active (${curLabel})`;
    topBtn.onclick = () => {
      closeMenu();
      runCompileForModel(curVal);
    };
    menu.appendChild(topBtn);

    const sec = document.createElement("div");
    sec.className = "opt-smart-section";
    sec.textContent = "Switch Model & Optimize";
    menu.appendChild(sec);

    const seen = new Set();
    const candidates = [];
    if (sel) {
      for (const opt of sel.options) {
        if (seen.has(opt.value)) continue;
        seen.add(opt.value);
        candidates.push({ value: opt.value, label: opt.textContent.trim() });
      }
    }
    const extras = [
      { value: "minimax-h3", label: "MiniMax H3 (official layout)" },
      { value: "ltx-2.5", label: "LTX 2.5 (Cinematic)" },
      { value: "wan-2.2", label: "Wan 2.2 (Motion-First)" },
      { value: "flux-1-dev", label: "FLUX / Z-Image (Keyframe)" },
    ];
    for (const ex of extras) {
      if (!seen.has(ex.value)) {
        seen.add(ex.value);
        candidates.push(ex);
      }
    }

    for (const item of candidates) {
      const itBtn = document.createElement("button");
      itBtn.type = "button";
      itBtn.className = "opt-smart-item" + (item.value === curVal ? " active" : "");
      itBtn.setAttribute("role", "menuitem");
      const nameSpan = document.createElement("span");
      nameSpan.textContent = item.label;
      itBtn.appendChild(nameSpan);
      if (item.value === curVal) {
        const mark = document.createElement("span");
        mark.className = "tiny";
        mark.textContent = "active";
        itBtn.appendChild(mark);
      }
      itBtn.onclick = () => {
        if (sel) {
          if (![...sel.options].some((o) => o.value === item.value)) {
            const added = document.createElement("option");
            added.value = item.value;
            added.textContent = item.label;
            sel.appendChild(added);
          }
          sel.value = item.value;
          updateAdvSummaries();
        }
        btn.title = `Target model: ${item.label} — click to switch or optimize`;
        closeMenu();
        runCompileForModel(item.value);
      };
      menu.appendChild(itBtn);
    }
  };

  btn.onclick = (ev) => {
    ev.stopPropagation();
    if (!menu) {
      runCompileForModel();
      return;
    }
    if (menu.classList.contains("hidden")) {
      populateMenu();
      menu.classList.remove("hidden");
    } else {
      closeMenu();
    }
  };

  document.addEventListener("click", (ev) => {
    if (!menu || menu.classList.contains("hidden")) return;
    if (!menu.contains(ev.target) && ev.target !== btn) closeMenu();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") closeMenu();
  });

  if (applyBtn) {
    applyBtn.onclick = () => {
      const inp = document.getElementById("quick-prompt-input");
      inp.value = textEl.textContent || inp.value;
      document.getElementById("prompt-char-count").textContent = `${inp.value.length} chars`;
      showToast("Applied compiled prompt", "ok");
    };
  }
}

// --- Standalone AI Creator / Instagram Realistic Studio ---
let activeCreatorId = null;
let creatorPollTimer = null;

function setCreatorSubtab(tab) {
  document.querySelectorAll("#creator-subtab-pills .seg").forEach((b) => b.classList.toggle("active", b.dataset.ctab === tab));
  ["identity", "studio", "calendar"].forEach((t) => {
    const el = document.getElementById(`creator-tab-${t}`);
    if (el) el.classList.toggle("hidden", t !== tab);
  });
}

async function refreshCreatorProfiles() {
  const sel = document.getElementById("creator-profile-select");
  if (!sel) return;
  const { profiles } = await api("/api/creator/profiles");
  sel.innerHTML =
    `<option value="">People you saved</option>` +
    (profiles || []).map((p) => `<option value="${p.id}">${esc(p.name)} · ${esc(p.niche)}</option>`).join("");
  if (activeCreatorId && (profiles || []).some((p) => p.id === activeCreatorId)) {
    sel.value = activeCreatorId;
    await loadCreatorProfile(activeCreatorId);
  } else if ((profiles || []).length) {
    activeCreatorId = profiles[0].id;
    sel.value = activeCreatorId;
    await loadCreatorProfile(activeCreatorId);
  } else {
    renderCreatorDossier(null);
  }
}

let creatorQcFilter = "all";
let creatorWeekFilter = "1";
let selectedCalendarDayId = null;
let lastCreatorProfile = null;

function _fmtThumbClass(fmt) {
  const f = String(fmt || "").toLowerCase();
  if (f.includes("reel")) return "t-reel";
  if (f.includes("carousel")) return "t-carousel";
  if (f.includes("story")) return "t-story";
  return "t-feed";
}

function renderCalendarInspector(prof, item) {
  const insp = document.getElementById("cal-inspector");
  if (!insp) return;
  if (!item) {
    insp.innerHTML = `<div class="muted tiny">Your days show up here once a month is planned.</div>`;
    return;
  }
  const wk = Math.min(4, Math.ceil(Number(item.day_num) / 7));
  insp.innerHTML = "";
  const preview = document.createElement("div");
  preview.className = "cal-insp-preview";
  if (item.media_url) {
    const img = document.createElement("img");
    img.src = item.media_url;
    img.alt = item.hook || "";
    img.onclick = () => openLightbox(item.media_url);
    preview.appendChild(img);
  } else {
    preview.textContent = `${item.format || "4:5 Feed"} · Not rendered yet`;
  }
  insp.appendChild(preview);

  const head = document.createElement("div");
  head.className = "row-between";
  head.innerHTML = `<strong>Day ${item.day_num} <span class="muted tiny">· Week ${wk}</span></strong><span class="badge-status ${_fmtBadgeClass(item.format)}">${item.format}</span>`;
  insp.appendChild(head);

  const hookEl = document.createElement("div");
  hookEl.style.cssText = "font-size:14px;font-weight:700;line-height:1.3";
  hookEl.textContent = item.hook || "";
  insp.appendChild(hookEl);

  const field = (label, value, rows) => {
    const box = rows ? el("textarea", { rows, value: value || "" }) : el("input", { type: "text", value: value || "" });
    insp.appendChild(el("label", { className: "day-field" }, label, box));
    return box;
  };
  const day = { scene: field("What happens", item.scene, 3), location: field("Where", item.location), wardrobe: field("Clothes", item.wardrobe), caption: field("Words under the post", item.caption, 3) };
  const saveDay = async () => {
    const words = Object.fromEntries(Object.entries(day).map(([k, box]) => [k, box.value.trim()]));
    if (Object.keys(words).some((k) => words[k] !== (item[k] || "").trim())) Object.assign(item, await api(`/api/creator/items/${item.id}`, { method: "POST", body: JSON.stringify(words) }));
  };
  for (const box of Object.values(day)) box.onchange = () => saveDay().then(() => showToast(`Day ${item.day_num} saved`, "ok"), (err) => showToast(err.message, "error"));
  const chips = document.createElement("div");
  chips.className = "creator-chips";
  if (item.published_at) chips.append(el("span", { className: "badge-status status-done", textContent: "Posted" }));
  insp.appendChild(chips);

  const btns = document.createElement("div");
  btns.className = "row-gap";
  btns.style.flexWrap = "wrap";
  const qBtn = document.createElement("button");
  qBtn.type = "button";
  qBtn.className = "btn-primary btn-sm";
  qBtn.textContent = item.media_url ? "Make it again" : "Make this photo";
  qBtn.onclick = async () => {
    await saveDay();
    await api(`/api/creator/items/${item.id}/queue`, { method: "POST", body: JSON.stringify({ quality: "good", model_name: creatorModel }) });
    showToast(`Queued Day ${item.day_num}`, "info");
    pollCreatorProfile(prof.id);
  };
  const cpBtn = document.createElement("button");
  cpBtn.type = "button";
  cpBtn.className = "btn-secondary btn-sm";
  cpBtn.textContent = "Copy Caption";
  cpBtn.onclick = () => {
    navigator.clipboard?.writeText(item.caption || "").catch(() => {});
    showToast("Caption copied", "ok");
  };
  const stBtn = document.createElement("button");
  stBtn.type = "button";
  stBtn.className = "btn-secondary btn-sm";
  stBtn.textContent = "Open in Studio →";
  stBtn.onclick = () => {
    const isReel = String(item.format || "").toLowerCase().includes("reel");
    switchView(isReel ? "quick" : "photo");
    const inp = document.getElementById(isReel ? "quick-prompt-input" : "photo-prompt-input");
    if (inp && item.prompt) inp.value = item.prompt;
    showToast(`Loaded Day ${item.day_num} into ${isReel ? "Video" : "Photo"} Studio`, "info");
  };
  btns.appendChild(qBtn);
  btns.appendChild(cpBtn);
  btns.appendChild(stBtn);
  if (item.media_url) btns.appendChild(binButton(item.media_url, () => loadCreatorProfile(prof.id)));
  insp.appendChild(btns);
}

function _fmtBadgeClass(fmt) {
  const f = String(fmt || "").toLowerCase();
  if (f.includes("reel")) return "fmt-reel";
  if (f.includes("carousel")) return "fmt-carousel";
  if (f.includes("story")) return "fmt-story";
  return "fmt-feed";
}

function renderCreatorDossier(prof) {
  const card = document.getElementById("creator-dossier-card");
  if (!card) return;
  const p = prof || {
    name: document.getElementById("creator-name")?.value.trim() || "Maya",
    persona_id: document.getElementById("creator-persona")?.value || null,
    niche: document.getElementById("creator-niche")?.value || "Lifestyle / Travel",
    age: document.getElementById("creator-age")?.value || 25,
    city: document.getElementById("creator-city")?.value.trim() || "Austin, TX",
    personality: document.getElementById("creator-personality")?.value.trim() || "",
    look: {
      hair: document.getElementById("creator-hair")?.value.trim() || "",
      eyes: document.getElementById("creator-eyes")?.value.trim() || "",
      skin: document.getElementById("creator-skin")?.value.trim() || "",
      marks: document.getElementById("creator-marks")?.value.trim() || "",
    },
    wardrobe: (document.getElementById("creator-wardrobe")?.value || "").split(",").map((s) => s.trim()).filter(Boolean),
    rooms: (document.getElementById("creator-rooms")?.value || "").split(",").map((s) => s.trim()).filter(Boolean),
  };
  const face = characters.find((c) => c.id === p.persona_id)?.face_url;
  const initials = String(p.name || "C").trim().slice(0, 2).toUpperCase();
  const traits = [p.look?.hair, p.look?.eyes, p.look?.skin, p.look?.marks].filter(Boolean);
  const outfits = Array.isArray(p.wardrobe) ? p.wardrobe : [];
  const rooms = Array.isArray(p.rooms) ? p.rooms : [];
  card.innerHTML = "";
  const head = document.createElement("div");
  head.className = "creator-dossier-head";
  const left = document.createElement("div");
  left.className = "row-gap";
  left.style.gap = "12px";
  left.innerHTML = `${face ? `<img class="creator-avatar" src="${face}" alt="" />` : `<div class="creator-avatar">${initials}</div>`}<div><strong style="font-size:15px">${esc(p.name || "Untitled Creator")}</strong> <span class="muted tiny">· ${p.age || 25} · ${esc(p.city || "Any city")}</span><div class="tiny muted">${esc(p.niche || "")}${p.personality ? ` · ${esc(p.personality)}` : ""}</div></div>`;
  const goBtn = document.createElement("button");
  goBtn.type = "button";
  goBtn.className = "btn-secondary btn-sm";
  goBtn.textContent = "Make photos of them →";
  goBtn.onclick = () => setCreatorSubtab("studio");
  head.appendChild(left);
  head.appendChild(goBtn);
  card.appendChild(head);

  const chipRow = document.createElement("div");
  chipRow.className = "creator-chips";
  for (const t of traits) {
    const c = document.createElement("span");
    c.className = "creator-chip";
    c.textContent = t;
    chipRow.appendChild(c);
  }
  for (const w of outfits.slice(0, 4)) {
    const c = document.createElement("span");
    c.className = "creator-chip";
    c.textContent = `Outfit: ${w}`;
    chipRow.appendChild(c);
  }
  for (const r of rooms.slice(0, 3)) {
    const c = document.createElement("span");
    c.className = "creator-chip";
    c.textContent = `Room: ${r}`;
    chipRow.appendChild(c);
  }
  if (!chipRow.children.length) {
    const c = document.createElement("span");
    c.className = "muted tiny";
    c.textContent = p.persona_id ? "The same face as in Characters." : "Fill in the form, or press Surprise me.";
    chipRow.appendChild(c);
  }
  card.appendChild(chipRow);
}

function renderCreatorGalleryAndCalendar(prof) {
  if (!prof) return;
  const items = prof.items || [];

  // Gallery (day_num === 0) with QC filter + single-reflow DocumentFragment
  const gallery = document.getElementById("creator-gallery-grid");
  const qcBadge = document.getElementById("creator-qc-summary");
  const allStudio = items.filter((it) => !it.day_num || it.day_num === 0);
  const keptCount = allStudio.filter((it) => it.kept).length;
  if (qcBadge) qcBadge.textContent = `${keptCount}/${allStudio.length} kept`;
  const studioItems = allStudio.filter((it) => {
    if (creatorQcFilter === "kept") return !!it.kept;
    if (creatorQcFilter === "dropped") return !it.kept;
    return true;
  });
  if (gallery) {
    gallery.innerHTML = "";
    if (!studioItems.length) {
      gallery.innerHTML = `<div class="muted tiny">${allStudio.length ? "No shots match this QC filter." : "No shots yet. Pick a pack above and click Generate Multi-Shot Pack."}</div>`;
    } else {
      const frag = document.createDocumentFragment();
      for (const it of studioItems) {
        const card = document.createElement("div");
        card.className = `ds-card ${it.kept ? "" : "dropped"}`;
        const media = it.media_url
          ? `<img src="${it.media_url}" alt="${esc(it.hook)}" loading="lazy" decoding="async" />`
          : `<div class="step-thumb"><span class="spinner"></span></div>`;
        card.innerHTML = `${media}<div class="ds-body"><div class="row-between"><strong class="tiny">${esc(it.hook || it.format)}</strong><span class="badge-status ${it.kept ? "status-done" : "status-failed"}">${it.kept ? "keep" : "drop"}</span></div><div class="ds-caption">${esc(it.caption)}</div></div>`;
        const img = card.querySelector("img");
        if (img) img.onclick = () => openLightbox(it.media_url);
        const actions = document.createElement("div");
        actions.className = "row-gap";
        const toggle = document.createElement("button");
        toggle.type = "button";
        toggle.className = "btn-secondary btn-sm";
        toggle.textContent = it.kept ? "Drop" : "Keep";
        toggle.onclick = async () => {
          await api(`/api/creator/items/${it.id}/keep`, { method: "POST", body: JSON.stringify({ kept: !it.kept }) });
          await loadCreatorProfile(prof.id);
        };
        actions.appendChild(toggle);
        if (it.media_url) {
          const reelBtn = document.createElement("button");
          reelBtn.type = "button";
          reelBtn.className = "btn-secondary btn-sm";
          reelBtn.textContent = "Reel →";
          reelBtn.onclick = () => {
            setStartFrame(it.media_url, it.scene || `Handheld 9:16 smartphone video of ${prof.name}`);
            switchView("quick");
            showToast("Loaded into Video Studio (i2v)", "info");
          };
          actions.appendChild(reelBtn);
          actions.appendChild(binButton(it.media_url, () => loadCreatorProfile(prof.id)));
        }
        card.querySelector(".ds-body").appendChild(actions);
        frag.appendChild(card);
      }
      gallery.appendChild(frag);
    }
  }

  // 30-day calendar (day_num > 0) — visual weekly tiles + sticky right-hand Day Inspector
  const calGrid = document.getElementById("creator-calendar-grid");
  const allCal = items.filter((it) => it.day_num > 0);
  const calItems = allCal.filter((it) => {
    if (creatorWeekFilter === "all") return true;
    const wk = Math.min(4, Math.ceil(Number(it.day_num) / 7));
    return String(wk) === String(creatorWeekFilter);
  });
  if (calGrid) {
    calGrid.innerHTML = "";
    if (!calItems.length) {
      calGrid.innerHTML = `<div class="muted tiny">No days yet. Press Plan 30 days, or write your own idea for the month.</div>`;
      renderCalendarInspector(prof, null);
    } else {
      let activeItem = calItems.find((x) => x.id === selectedCalendarDayId) || calItems[0];
      selectedCalendarDayId = activeItem.id;
      const frag = document.createDocumentFragment();
      for (const it of calItems) {
        const card = document.createElement("div");
        card.className = `cal-card ${it.id === activeItem.id ? "active" : ""}`;
        card.dataset.calId = it.id;
        card.innerHTML =
          `<div class="cal-tile-thumb ${_fmtThumbClass(it.format)}">` +
          (it.media_url ? `<img src="${it.media_url}" alt="Day ${it.day_num}" loading="lazy" decoding="async" />` : "") +
          `<div class="cal-thumb-scrim"><strong class="tiny" style="text-shadow:0 1px 4px rgba(0,0,0,0.8)">Day ${it.day_num}</strong><span class="badge-status ${_fmtBadgeClass(it.format)}">${it.format}</span></div>` +
          `</div>` +
          `<div class="cal-tile-body">` +
          `<div class="cal-tile-hook">${esc(it.hook)}</div>` +
          (it.published_at ? `<span class="badge-status status-done" style="width:fit-content;font-size:13px">Published ✓</span>` : "") +
          `</div>`;
        card.onclick = () => {
          selectedCalendarDayId = it.id;
          calGrid.querySelectorAll(".cal-card").forEach((el) => el.classList.toggle("active", el === card));
          renderCalendarInspector(prof, it);
        };
        frag.appendChild(card);
      }
      calGrid.appendChild(frag);
      renderCalendarInspector(prof, activeItem);
    }
  }
}

async function loadCreatorProfile(profileId) {
  activeCreatorId = profileId;
  const prof = await api(`/api/creator/profiles/${profileId}`);
  lastCreatorProfile = prof;
  renderCreatorDossier(prof);
  renderCreatorGalleryAndCalendar(prof);
}

// Which model makes a creator's photos. Only these two can look at the saved face; the others go by the words.
const FACE_MODELS = { "qwen-image": "Most real", sensenova: "Smoother skin" };
let creatorModel = "auto";
function drawCreatorModels() {
  const sel = document.getElementById("creator-model");
  const mine = modelChoices.filter((c) => c.kind === "photo" && !c.blocker);
  const group = (label, list) => {
    const og = document.createElement("optgroup");
    og.label = label;
    og.append(...list.map((c) => new Option(FACE_MODELS[c.architecture] ? `${friendlyModel(c.name)}: ${FACE_MODELS[c.architecture].toLowerCase()}` : friendlyModel(c.name), c.model_id)));
    return list.length ? [og] : [];
  };
  sel.replaceChildren(
    new Option("Auto", "auto"),
    ...group("Same face in every photo", mine.filter((c) => FACE_MODELS[c.architecture]).sort((a, b) => (a.architecture > b.architecture ? 1 : -1))),
    ...group("New face every time", mine.filter((c) => !FACE_MODELS[c.architecture])),
  );
  sel.value = mine.some((c) => c.model_id === creatorModel) ? creatorModel : "auto";
  const c = mine.find((x) => x.model_id === sel.value);
  const real = mine.find((x) => x.architecture === "qwen-image");
  document.getElementById("creator-model-note").textContent =
    c?.architecture === "qwen-image" ? "Looks most like a real phone photo and keeps the face best. About 20 seconds a photo on an RTX 4080. It has no adult filter; the app always asks for clothed photos here."
    : c && !FACE_MODELS[c.architecture] ? "This model cannot look at a saved face, so each photo shows a different person who fits the words."
    : `Quick and keeps the face, with smoother skin. About 20 seconds a photo on an RTX 4080.${real ? " For the most real look, pick Qwen-Image." : ""}`;
}

const ownIdeas = () => document.getElementById("creator-ideas").value.split("\n").map((x) => x.trim()).filter(Boolean);

function pollCreatorProfile(profileId) {
  if (creatorPollTimer) clearInterval(creatorPollTimer);
  creatorPollTimer = setInterval(async () => {
    await loadCreatorProfile(profileId);
    const { jobs } = await api("/api/jobs");
    const active = jobs.some((j) => j.state === "queued" || j.state === "running");
    if (!active) {
      clearInterval(creatorPollTimer);
      creatorPollTimer = null;
      const st = document.getElementById("creator-pack-status");
      if (st) st.textContent = "All shots ready";
      showToast("Instagram pack ready", "ok");
    }
  }, 2000);
}

async function initCreatorStudio() {
  document.querySelectorAll("#creator-subtab-pills .seg").forEach((b) => {
    b.onclick = () => {
      const who = document.getElementById("creator-persona").value;
      // Someone else was picked and not saved yet: save first, or the photos would be of the person before.
      if (b.dataset.ctab !== "identity" && who && who !== lastCreatorProfile?.persona_id) document.getElementById("creator-save-btn").onclick().then(() => setCreatorSubtab(b.dataset.ctab)).catch((err) => showToast(err.message, "error"));
      else setCreatorSubtab(b.dataset.ctab);
    };
  });
  document.querySelectorAll("#creator-qc-filter .seg").forEach((b) => {
    b.onclick = () => {
      creatorQcFilter = b.dataset.qcf || "all";
      document.querySelectorAll("#creator-qc-filter .seg").forEach((x) => x.classList.toggle("active", x === b));
      renderCreatorGalleryAndCalendar(lastCreatorProfile);
    };
  });
  document.querySelectorAll("#creator-week-filter .seg").forEach((b) => {
    b.onclick = () => {
      creatorWeekFilter = b.dataset.week || "all";
      document.querySelectorAll("#creator-week-filter .seg").forEach((x) => x.classList.toggle("active", x === b));
      renderCreatorGalleryAndCalendar(lastCreatorProfile);
    };
  });
  const csvBtn = document.getElementById("creator-export-csv-btn");
  if (csvBtn) {
    csvBtn.onclick = () => {
      const cal = (lastCreatorProfile?.items || []).filter((it) => it.day_num > 0);
      if (!cal.length) {
        showToast("Generate the 30-day calendar first", "error");
        return;
      }
      const escCsv = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
      const lines = ["Day,Week,Format,Hook,Scene,Caption"];
      for (const it of cal) {
        const wk = Math.min(4, Math.ceil(Number(it.day_num) / 7));
        lines.push([it.day_num, wk, it.format, it.hook, it.scene, it.caption].map(escCsv).join(","));
      }
      const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${(lastCreatorProfile?.name || "creator").toLowerCase().replace(/\s+/g, "_")}_30_day_calendar.csv`;
      a.click();
      URL.revokeObjectURL(url);
      showToast("Exported 30-day calendar CSV", "ok");
    };
  }
  for (const id of [
    "creator-name", "creator-niche", "creator-age", "creator-city", "creator-personality",
    "creator-hair", "creator-eyes", "creator-skin", "creator-marks", "creator-wardrobe", "creator-rooms",
  ]) {
    const el = document.getElementById(id);
    if (el) el.addEventListener("input", () => renderCreatorDossier(null));
  }

  try {
    const meta = await api("/api/creator/meta");
    const fill = (id, items, valFn, lblFn) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.innerHTML = items.map((x) => `<option value="${esc(valFn(x))}">${esc(lblFn(x))}</option>`).join("");
    };
    creatorModel = meta.model;
    drawCreatorModels();
    document.getElementById("creator-model").onchange = (e) => {
      creatorModel = e.target.value;
      drawCreatorModels();
    };
    fill("creator-niche", meta.niches, (x) => x, (x) => x);
    fill("creator-format", meta.formats, (x) => x.id, (x) => x.label);
    fill("creator-pack", [...meta.packs, { id: "own", label: "My own photos: I describe them" }], (x) => x.id, (x) => x.label);
    fill("creator-camera", ["", ...meta.cameras], (x) => x, (x) => x || "Auto (Pack default)");
    fill("creator-lighting", ["", ...meta.lighting], (x) => x, (x) => x || "Auto (Pack default)");
    fill("creator-expression", ["", ...meta.expressions], (x) => x, (x) => x || "Auto (Pack default)");
    fill("creator-room-list", meta.rooms, (x) => x, (x) => x);
    fill("creator-outfits", meta.wardrobes, (x) => x, (x) => x);
    const own = () => {
      const on = document.getElementById("creator-pack").value === "own";
      document.getElementById("creator-own").classList.toggle("hidden", !on);
      for (const [id, usual] of [["creator-studio-room", "This person's usual place"], ["creator-outfit", "This person's usual outfit"]]) document.getElementById(id).placeholder = on ? "The same for all, or leave empty" : usual;
      for (const id of ["creator-camera", "creator-lighting", "creator-expression"]) document.getElementById(id).options[0].textContent = on ? "As I describe it" : "Auto (Pack default)";
      const n = ownIdeas().length;
      document.getElementById("creator-generate-pack-btn").textContent = !on ? "Make the photos" : n > 1 ? `Make ${n} photos` : "Make the photo";
    };
    document.getElementById("creator-pack").onchange = own;
    document.getElementById("creator-ideas").oninput = own;
  } catch {
    // ignore
  }

  const faceSel = document.getElementById("creator-persona");
  faceSel.onchange = () => {
    const who = characters.find((c) => c.id === faceSel.value);
    if (who) document.getElementById("creator-name").value = who.name;
    document.getElementById("creator-looks").classList.toggle("hidden", Boolean(who)); // the character already has a look
    api("/api/creator/profiles").then(({ profiles }) => {
      const saved = who && profiles.find((p) => p.persona_id === who.id);
      if (saved && faceSel.value === who.id) return loadCreatorProfile((sel.value = saved.id));
    }).catch(console.error);
    renderCreatorDossier(null);
  };

  const sel = document.getElementById("creator-profile-select");
  if (sel) sel.onchange = () => { if (sel.value) loadCreatorProfile(sel.value).catch(console.error); };

  const randBtn = document.getElementById("creator-randomize-btn");
  if (randBtn) {
    randBtn.onclick = async () => {
      const niche = document.getElementById("creator-niche").value;
      const r = await api("/api/creator/randomize", { method: "POST", body: JSON.stringify({ niche }) });
      document.getElementById("creator-persona").value = ""; // the surprise is a new face
      document.getElementById("creator-looks").classList.remove("hidden");
      document.getElementById("creator-more").open = true;
      document.getElementById("creator-name").value = r.name;
      document.getElementById("creator-age").value = String(r.age);
      document.getElementById("creator-city").value = r.city;
      document.getElementById("creator-personality").value = r.personality;
      document.getElementById("creator-interests").value = r.interests;
      document.getElementById("creator-hair").value = r.look.hair;
      document.getElementById("creator-eyes").value = r.look.eyes;
      document.getElementById("creator-skin").value = r.look.skin;
      document.getElementById("creator-marks").value = r.look.marks;
      document.getElementById("creator-wardrobe").value = r.wardrobe.join(", ");
      document.getElementById("creator-rooms").value = r.rooms.join(", ");
      renderCreatorDossier(r);
      showToast(`Randomized ${r.name} (${r.niche})`, "info");
    };
  }

  const saveBtn = document.getElementById("creator-save-btn");
  if (saveBtn) {
    saveBtn.onclick = async () => {
      const personaId = document.getElementById("creator-persona").value;
      const name = document.getElementById("creator-name").value.trim() || "Maya";
      const prof = await api("/api/creator/profiles", {
        method: "POST",
        body: JSON.stringify({
          name,
          persona_id: personaId || null,
          niche: document.getElementById("creator-niche").value,
          age: Number(document.getElementById("creator-age").value || 25),
          city: document.getElementById("creator-city").value.trim(),
          personality: document.getElementById("creator-personality").value.trim(),
          interests: document.getElementById("creator-interests").value.trim(),
          look: {
            hair: document.getElementById("creator-hair").value.trim(),
            eyes: document.getElementById("creator-eyes").value.trim(),
            skin: document.getElementById("creator-skin").value.trim(),
            marks: document.getElementById("creator-marks").value.trim(),
          },
          wardrobe: document.getElementById("creator-wardrobe").value.split(",").map((s) => s.trim()).filter(Boolean),
          rooms: document.getElementById("creator-rooms").value.split(",").map((s) => s.trim()).filter(Boolean),
        }),
      });
      activeCreatorId = prof.id;
      await refreshCreatorProfiles();
      setCreatorSubtab("studio");
      showToast(`Created creator ${prof.name}`, "ok");
    };
  }

  const genBtn = document.getElementById("creator-generate-pack-btn");
  if (genBtn) {
    genBtn.onclick = async () => {
      if (!activeCreatorId) {
        showToast("Create or select a creator profile first", "error");
        return;
      }
      const own = document.getElementById("creator-pack").value === "own";
      if (own && !ownIdeas().length) {
        showToast("Describe at least one photo", "error");
        document.getElementById("creator-ideas").focus();
        return;
      }
      const res = await api(`/api/creator/profiles/${activeCreatorId}/generate-pack`, {
        method: "POST",
        body: JSON.stringify({
          pack_id: document.getElementById("creator-pack").value,
          fmt_id: document.getElementById("creator-format").value,
          camera: document.getElementById("creator-camera").value,
          lighting: document.getElementById("creator-lighting").value,
          expression: document.getElementById("creator-expression").value,
          location: document.getElementById("creator-studio-room").value,
          wardrobe: document.getElementById("creator-outfit").value,
          ideas: own ? ownIdeas() : null,
          model_name: creatorModel,
          quality: "good",
        }),
      });
      document.getElementById("creator-pack-status").textContent = `Queued ${res.queued_count} shots…`;
      showToast(`Queued ${res.queued_count} Instagram shots`, "info");
      pollCreatorProfile(activeCreatorId);
    };
  }

  const calBtn = document.getElementById("creator-calendar-btn");
  if (calBtn) {
    calBtn.onclick = async () => {
      if (!activeCreatorId) {
        showToast("Create or select a creator profile first", "error");
        return;
      }
      const pace = document.getElementById("creator-pace").value;
      const res = await api(`/api/creator/profiles/${activeCreatorId}/calendar`, {
        method: "POST",
        body: JSON.stringify({ pace }),
      });
      await loadCreatorProfile(activeCreatorId);
      showToast(`Generated ${res.count}-day content calendar`, "ok");
    };
  }

  const expBtn = document.getElementById("creator-export-btn");
  if (expBtn) {
    expBtn.onclick = async () => {
      if (!activeCreatorId) {
        showToast("Create or select a creator profile first", "error");
        return;
      }
      try {
        const res = await api(`/api/creator/profiles/${activeCreatorId}/export`, { method: "POST", body: "{}" });
        const box = document.getElementById("creator-export-box");
        box.innerHTML = `Exported <strong>${res.slide_count} slide(s)</strong> (${Math.round(res.bytes / 1024)} KB) — <a href="${res.zip_url}" download>Download Carousel .zip</a>`;
        box.classList.remove("hidden");
        showToast("Carousel .zip ready", "ok");
      } catch (err) {
        showToast(err.message, "error");
      }
    };
  }

  refreshCreatorProfiles().catch(() => {});
  initAutopilot();
}

let activeAutopilotRuleId = null;

async function refreshAutopilot() {
  const pill = document.getElementById("ap-status-pill");
  const summary = document.getElementById("ap-runs-summary");
  const tSel = document.getElementById("ap-target-type");
  const tInp = document.getElementById("ap-target-input");
  const sSel = document.getElementById("ap-schedule");
  const enCb = document.getElementById("ap-enabled");
  if (!pill || !summary || !tSel || !tInp) return;
  try {
    const data = await api("/api/autopilot");
    const rules = data.rules || [];
    const runs = (data.runs || []).filter((r) => r.profile_id === activeCreatorId);
    const match = rules.find((r) => r.profile_id === activeCreatorId) || null;
    if (match) {
      activeAutopilotRuleId = match.id;
      tSel.value = match.target_type || "n8n_webhook";
      tInp.value =
        match.target_type === "local_folder"
          ? match.export_dir || ""
          : match.target_type === "instagram_graph"
            ? match.ig_user_id || ""
            : match.webhook_url || "";
      if (sSel) sSel.value = String(match.schedule_minutes || 0);
      if (enCb) enCb.checked = !!match.enabled;
      const mins = Number(match.schedule_minutes || 0);
      pill.textContent = mins > 0 && match.enabled ? `Auto · Every ${Math.round(mins / 60)}h` : "Saved · Manual";
      pill.className = mins > 0 && match.enabled ? "badge-status status-done" : "badge-status";
    } else {
      activeAutopilotRuleId = null;
      tInp.value = ""; // not the last person's address
      if (sSel) sSel.value = "0";
      pill.textContent = "Manual";
      pill.className = "badge-status";
    }
    if (runs.length) {
      const r0 = runs[0];
      summary.textContent = `Last: Day ${r0.day_num} (${r0.status}) · ${r0.detail}`;
    } else {
      summary.textContent = "No autopilot runs yet";
    }
  } catch {
    // ignore
  }
}

function initAutopilot() {
  const tSel = document.getElementById("ap-target-type");
  const tInp = document.getElementById("ap-target-input");
  const sSel = document.getElementById("ap-schedule");
  const enCb = document.getElementById("ap-enabled");
  const saveBtn = document.getElementById("ap-save-btn");
  const runBtn = document.getElementById("ap-run-now-btn");
  const expBtn = document.getElementById("ap-export-n8n-btn");
  const toggleCfgBtn = document.getElementById("ap-toggle-config-btn");
  const cfgDrawer = document.getElementById("ap-config-drawer");
  if (toggleCfgBtn && cfgDrawer) {
    toggleCfgBtn.onclick = () => {
      cfgDrawer.classList.toggle("hidden");
      toggleCfgBtn.textContent = cfgDrawer.classList.contains("hidden") ? "Configure ▾" : "Hide ▴";
    };
  }
  if (!tSel || !saveBtn || !runBtn) return;

  tSel.onchange = () => {
    if (tSel.value === "local_folder") tInp.placeholder = "D:\\AutoPost\\Instagram";
    else if (tSel.value === "instagram_graph") tInp.placeholder = "Instagram Business User ID (token via IG_ACCESS_TOKEN)";
    else tInp.placeholder = "https://your-n8n/webhook/mythicframe-autopost";
  };

  const buildPayload = () => {
    const t = tSel.value;
    const v = tInp.value.trim();
    return {
      id: activeAutopilotRuleId || undefined,
      name: `${lastCreatorProfile?.name || "Creator"} Autopilot`,
      profile_id: activeCreatorId,
      target_type: t,
      webhook_url: t === "n8n_webhook" ? v : "",
      export_dir: t === "local_folder" ? v : "",
      ig_user_id: t === "instagram_graph" ? v : "",
      schedule_minutes: Number(sSel?.value || 0),
      enabled: !!enCb?.checked,
    };
  };

  saveBtn.onclick = async () => {
    if (!activeCreatorId) {
      showToast("Select or create a creator profile first", "error");
      return;
    }
    try {
      const rule = await api("/api/autopilot/rules", { method: "POST", body: JSON.stringify(buildPayload()) });
      activeAutopilotRuleId = rule.id;
      showToast("Autopilot rule saved", "ok");
      await refreshAutopilot();
    } catch (err) {
      showToast(err.message, "error");
    }
  };

  runBtn.onclick = async () => {
    if (!activeCreatorId) {
      showToast("Select or create a creator profile first", "error");
      return;
    }
    runBtn.disabled = true;
    runBtn.textContent = "Running…";
    try {
      if (!activeAutopilotRuleId) {
        const rule = await api("/api/autopilot/rules", { method: "POST", body: JSON.stringify(buildPayload()) });
        activeAutopilotRuleId = rule.id;
      }
      const res = await api(`/api/autopilot/rules/${activeAutopilotRuleId}/run`, { method: "POST", body: "{}" });
      showToast(`Day ${res.day_num} published (${res.detail})`, "ok");
      await refreshAutopilot();
      await loadCreatorProfile(activeCreatorId);
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = "Auto-Run Next Day →";
    }
  };

  if (expBtn) {
    expBtn.onclick = async () => {
      try {
        const tpl = await api("/api/autopilot/n8n-template");
        const blob = new Blob([JSON.stringify(tpl, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "mythicframe_n8n_autopost.json";
        a.click();
        URL.revokeObjectURL(url);
        showToast("Exported n8n workflow .json", "ok");
      } catch (err) {
        showToast(err.message, "error");
      }
    };
  }

  refreshAutopilot();
}

// Which model writes the words and the plans. The same row stands on both Models pages.
function writerRow() {
  const sel = el("select", {}), note = el("p", { className: "step-hint", role: "status" });
  const box = el("div", { className: "writer-row" }, el("label", {}, el("span", { textContent: "Writer: improves your words and plans stories" }), sel), note);
  const good = { "Qwen3.5-4B (Unsloth)": "fastest", "huihui_ai/gemma-4-abliterated:e4b": "tested, best plans", "huihui_ai/gemma-4-abliterated:E4b-qat": "tested, smaller and faster", "hermes3:8b": "tested, starts faster", "llama3.2:3b": "small and quick" };
  box.draw = async () => {
    const w = await api("/api/director/writer").catch(() => ({ models: [] }));
    sel.replaceChildren(...w.models.map((m) => new Option(good[m] ? `${m}: ${good[m]}` : m, m)));
    sel.disabled = !w.models.length;
    if (w.model) sel.value = w.model;
    note.textContent = w.models.length ? "The Unsloth model uses the graphics card for a few seconds, then leaves it. The others run on your processor." : "No writer was found. Start Ollama and open this page again.";
  };
  sel.onchange = async () => {
    try {
      await api("/api/director/writer", { method: "POST", body: JSON.stringify({ model: sel.value }) });
      showToast(`${sel.value} writes from now on`, "success");
    } catch (err) {
      showToast(err.message, "error");
      box.draw();
    }
  };
  return box;
}
const proWriter = writerRow();
document.querySelector("#view-drop .page-head").after(proWriter);

// Every description box of the page gets the same button.
{
  const old = $id("photo-compile-prompt-btn");
  old.replaceWith(improveButton($id("photo-prompt-input"), photoWordsKind, () => [...chosenPeople.photo]));
  $id("video-compile-prompt-btn").closest(".row-gap").prepend(improveButton($id("quick-prompt-input"), "clip", () => [...chosenPeople.quick]));
  $id("long-story").after(improveButton($id("long-story"), "story", () => [...chosenPeople.long]));
  $id("creator-ideas").after(improveButton($id("creator-ideas"), "lines"));
  $id("character-look").after(improveButton($id("character-look"), "person"));
  $id("asset-subject").after(improveButton($id("asset-subject"), () => ({ location: "place", scene: "photo" })[assetKind] || "outfit"));
}

Object.keys(refs).forEach(drawRef);
