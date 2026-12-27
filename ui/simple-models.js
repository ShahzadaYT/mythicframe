// Simple pages "Edit a Clip" and "Models". See simple.js for the building blocks.
(() => {
  // --- Edit a Clip ---
  const MAX_UPLOAD = 290e6; // the engine takes 400 MB of base64, which is a third larger than the file
  const cleanUrl = (url) => String(url || "").split(/[?#]/)[0];
  const secondsText = (s) => (s ? `${Number(s).toFixed(1).replace(/\.0$/, "")} s` : "");
  const doneCopies = (() => { try { return JSON.parse(localStorage.getItem("mf-edits")) || []; } catch { return []; } })(); // the engine keeps no list of new copies
  const keepCopies = () => localStorage.setItem("mf-edits", JSON.stringify(doneCopies.splice(0, doneCopies.length, ...doneCopies.slice(0, 12))));
  let clips = [], clip = null, copy = null, allClips = false, busy = false;

  const clipWall = el("div", { className: "e-wall" });
  const moreClips = textButton("Show more clips", () => { allClips = true; drawClips(); clipWall.querySelectorAll(".e-open")[6]?.focus(); });
  const fileBox = el("input", { type: "file", accept: "video/*", className: "hidden", onchange: uploadClip });
  const ownClip = textButton("Choose a video from my PC", () => fileBox.click());
  const picks = {
    sharp: choiceRow("Sharper and bigger", [{ v: "", text: "Leave it" }, { v: "rtx_1080p", text: "Full HD", note: "1080p" }, { v: "rtx_4k", text: "4K" }, { v: "upscale", text: "Double size" }], "", drawGo),
    smooth: choiceRow("Smoother", [{ v: "", text: "Leave it" }, { v: "fps_boost", text: "60 pictures a second" }], "", drawGo),
    light: choiceRow("New light", [{ v: "", text: "Leave it" }, { v: "relight_golden", text: "Warm sun" }, { v: "relight_neon", text: "Neon night" }, { v: "relight_noir", text: "Black and white" }], "", drawGo),
    color: choiceRow("New colours", [{ v: "", text: "Leave it" }, { v: "color_cinematic", text: "Cinema" }, { v: "color_warm", text: "Soft amber" }], "", drawGo),
    sound: choiceRow("Sound", [{ v: "", text: "Leave it" }, { v: "stabilize_lufs", text: "Even loudness" }], "", drawGo),
  };
  const PLAIN = { rtx_1080p: "Full HD", rtx_4k: "4K", upscale: "double size", fps_boost: "60 pictures a second", relight_golden: "warm sun", relight_neon: "neon night", relight_noir: "black and white", color_cinematic: "cinema colours", color_warm: "soft amber", stabilize_lufs: "even sound" };
  const goEdit = textButton("Make the new copy", makeCopy, "btn-primary lg full");
  const goHint = hint();
  const working = el("div", { className: "card s-work hidden" });
  working.setAttribute("role", "status");
  const editOut = el("div", { className: "s-out" });
  const chosenOps = () => Object.values(picks).map((p) => p.value).filter(Boolean);

  function drawGo() {
    const ops = chosenOps();
    goEdit.disabled = busy;
    goHint.textContent = !clip ? "Pick a clip first."
      : !ops.length ? "Now pick at least one thing to change."
      : `You get a new copy with ${ops.map((o) => PLAIN[o]).join(", ")}. Your clip stays as it is.${ops.includes("fps_boost") ? ` Smoother is slow: about 15 seconds for each second of Full HD video${clip.duration_sec ? `, so up to ${Math.max(1, Math.round((clip.duration_sec * 15) / 60))} min here` : ""}.` : ""}`;
  }

  function drawClips() {
    const list = clip && !clips.some((c) => c.media_url === clip.media_url) ? [clip, ...clips] : clips;
    clipWall.replaceChildren(...list.slice(0, allClips ? 40 : 6).map((c) => {
      const on = clip?.media_url === c.media_url;
      const name = c.project_name || "Clip";
      const open = el("button", { type: "button", className: `e-open${on ? " active" : ""}`, title: name, onclick: () => chooseClip(c) },
        el("video", { src: `${c.media_url}#t=0.5`, preload: "metadata", muted: true, tabIndex: -1 }),
        el("span", { textContent: `${name}${c.duration_sec ? ` · ${secondsText(c.duration_sec)}` : ""}` }));
      open.dataset.url = c.media_url;
      open.setAttribute("aria-pressed", String(on));
      return c.take_id ? withBin(open, c.take_id, async () => { if (clip === c) clip = null; await loadClips(); drawEdit(); ownClip.focus(); }) : el("div", { className: "bin-wrap" }, open);
    }));
    if (!list.length) clipWall.append(hint("No clips yet. Make one on the Video page, or choose a video from your PC."));
    moreClips.classList.toggle("hidden", allClips || list.length <= 6);
  }

  function chooseClip(c) {
    const had = clipWall.contains(document.activeElement);
    clip = c;
    copy = null;
    drawEdit();
    if (had) [...clipWall.querySelectorAll(".e-open")].find((b) => b.dataset.url === c.media_url)?.focus();
  }

  async function loadClips() {
    clips = (await api("/api/edit-room/recent")).clips || [];
    clip = clips.find((c) => c.media_url === clip?.media_url) || clip || clips[0] || null;
  }

  async function uploadClip() {
    const file = fileBox.files?.[0];
    fileBox.value = "";
    if (!file) return;
    if (file.size > MAX_UPLOAD) return showToast("That video is too big. Use one smaller than 290 MB.", "error");
    ownClip.disabled = true;
    ownClip.textContent = "Opening your video…";
    try {
      const res = await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: file.name, data_base64: await readFileAsBase64(file), kind: "video" }) });
      chooseClip({ media_url: res.url, project_name: file.name, duration_sec: res.probe?.duration_sec });
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      ownClip.disabled = false;
      ownClip.textContent = "Choose a video from my PC";
      ownClip.focus();
    }
  }

  const film = (title, url) => {
    const video = el("video", { src: url, controls: true, preload: "metadata" });
    video.setAttribute("aria-label", title);
    return el("figure", {}, el("figcaption", { textContent: title }), video, textButton("See it large", () => playVideo(url)));
  };

  function drawResult() {
    if (!clip && !copy) return editOut.replaceChildren(el("p", { className: "s-empty", textContent: "Your clip shows up here. The new copy comes next to it." }));
    const before = copy ? copy.from : clip.media_url;
    const pair = el("div", { className: `e-pair${copy ? "" : " one"}` }, film("Original", before), ...(copy ? [film("New copy", copy.url)] : []));
    const now = copy;
    const strip = doneCopies.length > 1 || (doneCopies.length && !copy) ? el("div", { className: "s-field" }, el("div", { className: "dock-label", textContent: "New copies you made" }),
      el("div", { className: "e-wall" }, ...doneCopies.map((d) => {
        const b = el("button", { type: "button", className: `e-open${d === copy ? " active" : ""}`, title: d.label, onclick: () => { copy = d; drawResult(); [...editOut.querySelectorAll(".e-open")][doneCopies.indexOf(d)]?.focus(); } },
          el("video", { src: `${d.url}#t=0.5`, preload: "metadata", muted: true, tabIndex: -1, onerror: () => { doneCopies.splice(doneCopies.indexOf(d), 1); keepCopies(); b.remove(); } }), el("span", { textContent: d.label }));
        b.setAttribute("aria-pressed", String(d === copy));
        return b;
      }))) : "";
    editOut.replaceChildren(pair, now ? hint(`Changed: ${now.label}.`) : "", now ? actionRow(
      textButton("Play both", () => editOut.querySelectorAll(".e-pair video").forEach((v, i) => { v.currentTime = 0; v.muted = i === 0; v.play().catch(() => {}); })),
      saveLink(now.url),
      textButton("Change it more", () => { chooseClip({ media_url: now.url, project_name: "New copy" }); Object.values(picks).forEach((p) => (p.value = "")); drawGo(); picks.sharp.querySelector("button").focus(); }),
      textButton("Delete", async () => {
        editOut.querySelectorAll("video").forEach((v) => v.pause());
        if (!(await askDelete([now.url]))) return;
        doneCopies.splice(doneCopies.indexOf(now), 1);
        keepCopies();
        copy = null;
        drawResult();
        goEdit.focus();
      }, "btn-secondary danger-text")) : "", strip);
  }
  const drawEdit = () => { drawClips(); drawResult(); drawGo(); };

  async function makeCopy() {
    const ops = chosenOps(), from = clip;
    if (busy) return;
    if (!from || !ops.length) {
      showToast(from ? "Pick at least one thing to change" : "Pick a clip first", "error");
      return (from ? picks.sharp.querySelector("button") : ownClip).focus();
    }
    busy = true;
    drawGo();
    const text = el("p"), began = Date.now(), bar = el("progress");
    bar.setAttribute("aria-label", "Working");
    // The engine does this in one go and does not say how far it is, so the time is shown instead of a percentage.
    const clock = el("span", { ariaHidden: "true" });
    const tick = () => (clock.textContent = ` ${fmtClock(Date.now() - began)}`);
    text.append("Making the new copy", clock);
    tick();
    const timer = setInterval(tick, 1000);
    working.replaceChildren(text, bar, hint("You can use other pages while you wait. It stops by itself after 15 minutes."));
    working.classList.remove("hidden");
    if (innerWidth <= 1040) working.scrollIntoView({ block: "center" });
    try {
      const res = await api("/api/edit-room/process", { method: "POST", body: JSON.stringify({ media_url: from.media_url, operations: ops }) });
      copy = { url: res.output_url, from: from.media_url, label: ops.map((o) => PLAIN[o]).join(", ") };
      doneCopies.unshift(copy);
      keepCopies();
      drawResult();
      showToast("The new copy is ready", "ok");
    } catch (err) {
      showToast(err.message, "error");
      editOut.prepend(el("p", { className: "warn-text e-fail", textContent: `That did not work: ${err.message} Your clip is safe. Pick something else, or try again.` }));
    } finally {
      clearInterval(timer);
      working.classList.add("hidden");
      busy = false;
      drawGo();
    }
  }
  const fmtClock = (ms) => `${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, "0")}`;

  simplePage("editing", "Edit a Clip", "Make a finished clip better. You always get a new copy, and the original stays.", {
    async show() {
      drawEdit();
      await loadClips();
      drawEdit();
    },
  }, el("div", { className: "make-grid" }, el("div", { className: "steps-col long-form" },
    stepRow(1, "Which clip?", clipWall, el("div", { className: "s-start" }, ownClip, moreClips, fileBox)),
    stepRow(2, "What should change? Pick one or more",
      labelled("Sharper and bigger", picks.sharp), hint("Full HD and 4K need an NVIDIA RTX card. 4K is for clips of 540p or more. Double size works on any PC."),
      labelled("Smoother", picks.smooth), hint("Draws the pictures in between, so movement looks softer."),
      labelled("New light", picks.light), labelled("New colours", picks.color),
      labelled("Sound", picks.sound), hint("Removes a little picture noise and sets the sound as loud as YouTube wants it."),
      el("div", { className: "s-field" }, el("div", { className: "dock-label", textContent: "Another person" }), el("div", {}, textButton("Put someone else into this clip", () => {
        if (clip) setSwapClip(clip.media_url, clip.project_name || "Clip from Edit");
        switchView("quick");
        setVideoMode("swap");
      })), hint("Opens the Video page with this clip. The movement stays, the person is one of yours."))),
    el("div", {}, goEdit, goHint)), el("div", { className: "stage-column s-result" }, working, editOut)));

  // Every "Edit this clip" button calls openInEditor (app.js sets it when the page is ready, before this runs).
  document.addEventListener("DOMContentLoaded", () => {
    const older = openInEditor;
    openInEditor = (take) => {
      clip = { media_url: cleanUrl(take.media_url), project_name: "The clip you picked", duration_sec: take.duration_sec };
      copy = null;
      older(take); // also fills the Pro page and opens the view
    };
  });

  // --- Models ---
  const fileName = (path) => String(path || "").split(/[\\/]/).pop().replace(/\.(safetensors|gguf)$/i, "");
  const gb = (bytes) => (bytes ? (bytes >= 1e8 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1e6))} MB`) : "");
  const post = (url, body = {}) => api(url, { method: "POST", body: JSON.stringify(body) });
  const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
  const search = (label, oninput) => el("input", { type: "search", placeholder: label, ariaLabel: label, className: "m-search", oninput });
  let pipe = { stacks: [], components: {}, manager: {} }, allFiles = [];

  // One request at a time per button, with its words changed while it works.
  async function during(button, words, work) {
    const text = button.textContent, hadFocus = document.activeElement === button;
    button.disabled = true;
    button.textContent = words;
    try {
      return await work();
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      button.disabled = false;
      button.textContent = text;
      if (hadFocus && button.isConnected && document.activeElement === document.body) button.focus();
    }
  }

  async function loadAll() {
    const [status, list] = await Promise.all([api("/api/pipeline/status"), api("/api/models"), refreshModels()]);
    pipe = status;
    allFiles = list.models;
  }
  async function reload() {
    await loadAll();
    drawMine();
    await drawParts();
  }

  // 1. On this PC
  const found = hint("Looks in ComfyUI folders on every drive, in Downloads, and in folders you added before. Finds models, VAEs, text encoders, sound parts and LoRAs.");
  found.setAttribute("role", "status");
  const find = textButton("Find my models", () => during(find, "Searching your drives…", async () => {
    const r = await post("/api/models/scan-all");
    await reload();
    found.textContent = `Found ${plural(r.total, "file")} in ${plural(r.folders.length, "folder")}. ${r.new} new. ${plural(r.ready.length, "model")} ready.${r.removed.length ? ` ${r.removed.length} no longer on your disk, so taken off the list.` : ""}`;
  }), "btn-primary lg");
  const folder = textButton("Choose a folder", () => during(folder, "Choosing…", async () => {
    const r = await post("/api/dialog/pick-folder");
    if (r.path) await scan(r.path);
  }));
  const address = el("input", { type: "text", placeholder: "D:\\Models or D:\\Models\\my_file.safetensors", spellcheck: false, onkeydown: (e) => e.key === "Enter" && add.click() });
  const add = textButton("Add", () => {
    const path = address.value.trim().replace(/^["']|["']$/g, "");
    if (!path) {
      showToast("Type or paste where the file or folder is", "error");
      return address.focus();
    }
    return during(add, "Adding…", async () => {
      if (!/\.(safetensors|gguf|sft|ckpt|pth?|bin)$/i.test(path)) return scan(path);
      const m = await post("/api/models/import", { path });
      await reload();
      found.textContent = `Added ${m.name}.`;
      address.value = "";
    });
  });
  async function scan(path) {
    found.textContent = `Looking in ${path}…`;
    try {
      const r = await post("/api/models/scan-folder", { path, recursive: true });
      await reload();
      const c = r.counts_by_role || {};
      const parts = [["diffusion", "model"], ["vae", "VAE"], ["text_encoder", "text encoder"], ["lora", "LoRA"], ["audio", "sound part"], ["vision", "vision encoder"]].filter(([k]) => c[k]).map(([k, w]) => plural(c[k], w));
      found.textContent = r.scanned_count ? `Added ${plural(r.scanned_count, "file")} from ${path}${parts.length ? `: ${parts.join(", ")}` : ""}.` : r.duplicate_count ? `Everything in ${path} was already on the list.` : `No model files in ${path}. They end in .safetensors or .gguf.`;
    } catch (err) {
      found.textContent = `Could not look in ${path}: ${err.message}`;
    }
  }

  const readyBox = el("div", { className: "m-cols" }), cannot = el("details", { className: "m-more" }), files = el("details", { className: "m-more" });
  const fileList = el("div", { className: "m-list m-scroll" }), fileSearch = search("Filter by name or kind", drawFiles), fileCount = el("summary");
  files.append(fileCount, fileSearch, fileList);
  const card = hint(), free = textButton("Free the graphics card", () => during(free, "Freeing…", async () => {
    const r = await post("/api/pipeline/unload");
    showToast(r.unloaded ? "The graphics card is free" : "It was already free", "ok");
    await loadAll();
    drawMine();
  }));
  const gathered = hint("Puts every file in the app's own folder. On the same drive this takes no extra space. Files on another drive are copied, which takes minutes. The originals stay where they are.");
  gathered.setAttribute("role", "status");
  const gather = textButton("Gather in one folder", () => during(gather, "Gathering…", async () => {
    const r = await post("/api/models/gather");
    await reload();
    gathered.textContent = `Your folder: ${r.path}. ${r.linked} linked, ${r.copied} copied.${r.skipped.length ? ` Left where they are: ${r.skipped.map((s) => `${s.name} (${s.reason})`).join("; ")}` : ""}`;
  }));

  const kindWord = { vae: "VAE", lora: "LoRA", "text-encoder": "Text encoder", unknown: "Other" };
  function drawFiles() {
    const q = fileSearch.value.trim().toLowerCase();
    const list = allFiles.map((m) => ({ m, kind: kindWord[m.architecture] || FAMILY[m.architecture]?.[0] || m.architecture })).filter(({ m, kind }) => `${m.name} ${kind}`.toLowerCase().includes(q));
    fileCount.textContent = `All files on this PC (${allFiles.length})`;
    fileList.replaceChildren(...(list.length ? list.map(({ m, kind }) => el("div", { className: "m-row", title: m.path }, el("div", {}, el("b", { textContent: m.name }), el("small", { textContent: [kind, gb(m.size_bytes)].filter(Boolean).join(" · ") })))) : [hint("No file has that in its name.")]));
  }

  // Sets the model on the Photo or Video page and goes there.
  function useModel(c) {
    useOwnModel(c.kind, c.model_id);
    switchView(c.kind === "photo" ? "photo" : "quick");
    if (c.kind === "photo") callSimple("photo", "own");
  }

  function drawMine() {
    const ready = modelChoices.filter((c) => !c.blocker);
    readyBox.replaceChildren(...["photo", "video"].map((kind) => {
      const list = ready.filter((c) => c.kind === kind);
      return el("div", { className: "m-list" }, el("h3", { textContent: kind === "photo" ? "For photos" : "For videos" }), ...(list.length ? list.map((c) => {
        const title = el("b", { textContent: familyName(c) });
        if (autoModels[kind] === c.model_id) title.append(el("span", { className: "m-tag", textContent: "The app's choice" }));
        const n = (loraChoices[c.model_id] || []).length;
        const use = textButton(`Use for ${kind}s`, () => useModel(c));
        const parts = textButton("Parts and LoRAs", () => { tabs.value = "parts"; openTab("parts"); chooseModel(c.model_id); tabs.querySelector('[data-v="parts"]').focus(); });
        use.setAttribute("aria-label", `Use for ${kind}s: ${c.name}`);
        parts.setAttribute("aria-label", `Parts and LoRAs of ${c.name}`);
        return el("div", { className: "m-card" }, title, el("small", { textContent: c.name }), el("p", { textContent: `${goodFor(c)}${n ? ` ${plural(n, "LoRA")} fit${n === 1 ? "s" : ""}.` : ""}`.trim() }), actionRow(use, parts));
      }) : [hint(`No ${kind} model is ready yet. Press "Find my models", or get one under Download.`)]));
    }));
    const blocked = modelChoices.filter((c) => c.blocker), models = blocked.filter((c) => !c.helper), helpers = blocked.filter((c) => c.helper);
    cannot.classList.toggle("hidden", !blocked.length);
    cannot.replaceChildren(el("summary", { textContent: `Files that cannot make pictures (${blocked.length})` }), el("div", { className: "m-list" },
      ...models.map((c) => {
        const missing = pipe.stacks.find((s) => s.model_id === c.model_id)?.missing_roles || [];
        return el("div", { className: "m-row" }, el("div", {}, el("b", { textContent: c.name }), el("small", { textContent: `${c.blocker[0].toUpperCase()}${c.blocker.slice(1)}.${missing.length ? ` Missing: ${missing.map(roleWord).join(", ")}.` : ""}` })));
      })), ...(helpers.length ? [hint(`Helper files. Nothing is wrong with them, they only help other models: ${helpers.map((c) => c.name).join(", ")}`)] : []));
    const m = pipe.manager || {};
    card.textContent = m.state === "loaded" && m.active_model ? `In use now: ${m.active_model}. Free it before a game or another heavy program.` : "The graphics card is free now.";
    drawFiles();
  }
  const roleWord = (r) => (r.startsWith("text_encoder:") ? `text encoder (${r.slice(13)})` : r.startsWith("vae") ? "VAE" : r);

  // 2. Parts and LoRAs
  // Which kinds of model use a part (the "optional" lists in engine/pipeline.py). list: name in /api/pipeline/status.
  const PARTS = [
    { id: "vae_path", name: "VAE", what: "Turns the result into a picture you can see.", list: "vaes" },
    { id: "enc0", name: "Text encoder 1", what: "Reads your words.", list: "text_encoders" },
    { id: "enc1", name: "Text encoder 2", what: "A second reader. Only some models have one.", list: "text_encoders" },
    { id: "audio_vae_path", name: "Audio VAE", what: "Makes the sound.", list: "audio_vaes", uses: (a) => ["ltx", "minimax-h3"].includes(a) },
    { id: "audio_encoder_path", name: "Audio encoder", what: "Listens to sound you give it.", list: "audio_encoders", uses: (a) => !["sensenova", "qwen-image", "sdxl", "z-image", "flux"].includes(a) },
    { id: "vision_encoder_path", name: "Vision encoder", what: "Looks at photos you give it.", list: "vision_encoders", uses: (a) => !["sensenova", "qwen-image"].includes(a) },
    { id: "vocoder_path", name: "Vocoder", what: "Makes voices clear.", list: "vocoders", uses: (a) => a === "ltx" },
  ];
  let modelId = "", stack = null, slots = [], auto = {}, loras = [], seq = 0, others = false, saved = "";
  const which = el("div", { className: "m-which" }), partsBox = el("div", { className: "m-parts" }), verdict = el("div", { className: "m-verdict" }), loraHead = el("h2"), loraList = el("div", { className: "m-list m-scroll" }), loraOn = hint();
  verdict.setAttribute("role", "status");
  const loraKinds = el("div"), loraSearch = search("Filter LoRAs by name", drawLoraList);
  let loraKind = "";
  const makeUsual = el("input", { type: "checkbox" });
  const showOthers = textButton("Show models that cannot run yet", () => {
    others = !others;
    showOthers.textContent = others ? "Hide models that cannot run yet" : "Show models that cannot run yet";
    drawWhich();
  });
  const save = textButton("Save", () => during(save, "Saving…", () => savePairing()), "btn-primary");
  const load = textButton("Load now", () => during(load, "Loading…", async () => {
    if (payloadText() !== saved || makeUsual.checked) await savePairing(true);
    const r = await post("/api/pipeline/switch", { model_ref: modelId });
    showToast(`${r.stack.name} is next on the graphics card`, "ok");
    await loadAll();
    drawMine();
  }));
  const useNow = textButton("Use for videos", () => during(useNow, "Saving…", async () => {
    if (payloadText() !== saved || makeUsual.checked) await savePairing(true);
    useModel(modelChoices.find((c) => c.model_id === modelId));
  }));
  const back = textButton("Back to automatic", () => during(back, "Going back…", async () => {
    for (const s of partsBox.querySelectorAll("select")) s.value = "";
    makeUsual.checked = false;
    await post("/api/pipeline/override", { model_id: modelId, automatic: true });
    await loadAll();
    drawMine();
    await drawParts();
    showToast("The app picks the parts of this model again", "ok");
  }));
  const last = textButton("Use what worked last", () => during(last, "Loading…", async () => {
    const r = await post("/api/pipeline/use-last-working");
    modelId = r.stack?.model_id || modelId;
    await reload();
    showToast(`Back to ${r.stack?.name || "the last one that worked"}`, "ok");
  }));

  const withParts = () => modelChoices.filter((c) => !c.blocker || (others && !c.helper)).sort((a, b) => Boolean(a.blocker) - Boolean(b.blocker) || (b.kind === "video") - (a.kind === "video"));
  function drawWhich() {
    const list = withParts();
    if (!list.some((c) => c.model_id === modelId)) modelId = autoModels.video && list.some((c) => c.model_id === autoModels.video) ? autoModels.video : list[0]?.model_id || "";
    which.replaceChildren(list.length ? choiceRow("Main model", list.map((c) => ({ v: c.model_id, text: familyName(c), note: `${c.kind === "photo" ? "Photo" : c.kind === "video" ? "Video" : "Other"} · ${c.name}` })), modelId, chooseModel) : hint("No model on this PC yet. Open the tab On this PC and press \"Find my models\"."));
  }
  function chooseModel(id) {
    modelId = id;
    which.querySelector(".choice-box") && (which.querySelector(".choice-box").value = id);
    return drawParts();
  }

  async function drawParts() {
    const mine = ++seq;
    drawWhich();
    stack = pipe.stacks.find((s) => s.model_id === modelId) || null;
    const empty = !stack;
    [partsBox, verdict, save, load, back, useNow, makeUsual.parentElement].forEach((n) => n?.classList.toggle("hidden", empty));
    const lastName = pipe.last_working_pairing?.name;
    last.classList.toggle("hidden", !lastName);
    last.title = lastName || "";
    loras = [...(stack?.lora_paths || [])];
    if (empty) return drawLoras();
    const plain = await post("/api/pipeline/validate", { model_id: modelId }); // only the model: the answer is what the engine picks by itself
    if (mine !== seq) return;
    const encoders = plain.effective_text_encoders || {};
    slots = [...Object.keys(encoders), ...(plain.missing_roles || []).filter((r) => r.startsWith("text_encoder:")).map((r) => r.slice(13))];
    const arch = stack.architecture, comps = pipe.components;
    const audio = (comps.audio_vaes || []).map((x) => x.path), hintFor = { "minimax-h3": /minimax.?h3/i, ltx: /ltx.?2\.?5/i }[arch];
    auto = {
      vae_path: plain.effective_vae, enc0: encoders[slots[0]], enc1: encoders[slots[1]],
      audio_vae_path: audio.find((p) => hintFor?.test(fileName(p))) || audio[0],
      audio_encoder_path: comps.audio_encoders?.[0]?.path, vision_encoder_path: comps.vision_encoders?.[0]?.path, vocoder_path: comps.vocoders?.[0]?.path,
    };
    partsBox.replaceChildren(...PARTS.map((p) => {
      const files = comps[p.list] || [];
      const builtIn = (p.id === "vae_path" && stack.self_contained) || (p.id === "enc0" && !slots.length && stack.ready);
      const off = builtIn ? "Built into the model" : p.id === "enc1" && slots.length < 2 ? "Not needed by this model" : p.uses && !p.uses(arch) ? "Not used by this model" : !files.length ? "None on this PC" : "";
      const sel = el("select", { disabled: Boolean(off), onchange: check });
      sel.dataset.part = p.id;
      sel.setAttribute("aria-label", p.name);
      sel.add(new Option(off || (auto[p.id] ? `Automatic: ${fileName(auto[p.id])}` : "Automatic: none found"), ""));
      if (!off) {
        const kind = files.find((f) => f.path === auto[p.id])?.component_type;
        const same = files.filter((f) => f.component_type === kind), rest = files.filter((f) => f.component_type !== kind);
        for (const [label, list] of [["Same kind as the automatic one", same], [kind ? "Other files, may not fit" : "Files on this PC", rest]]) {
          if (list.length) sel.append(el("optgroup", { label }));
          for (const f of list) sel.lastElementChild.append(new Option(`${f.name}${f.size_bytes ? ` (${gb(f.size_bytes)})` : ""}`, f.path));
        }
        const now = p.id === "enc0" ? stack.text_encoders?.[slots[0]] : p.id === "enc1" ? stack.text_encoders?.[slots[1]] : stack[p.id];
        sel.value = now && now !== auto[p.id] ? now : "";
        if (sel.selectedIndex < 0) sel.value = "";
      }
      sel.title = sel.selectedOptions[0].text;
      return el("div", { className: "m-part" }, el("div", {}, el("b", { textContent: p.name }), el("small", { textContent: p.what })), sel, el("span", { className: "m-fit" }));
    }));
    const c = modelChoices.find((x) => x.model_id === modelId);
    useNow.textContent = c?.kind === "photo" ? "Use for photos" : "Use for videos";
    useNow.disabled = Boolean(c?.blocker);
    makeUsual.disabled = Boolean(c?.blocker);
    makeUsual.checked = false;
    saved = payloadText();
    drawLoras();
    await check();
  }

  const partValue = (id) => partsBox.querySelector(`[data-part="${id}"]`)?.value || "";
  function payload() {
    const text_encoders = {};
    if (partValue("enc0")) text_encoders[slots[0] || "primary"] = partValue("enc0");
    if (partValue("enc1")) text_encoders[slots[1] || "secondary"] = partValue("enc1");
    return {
      model_id: modelId, text_encoders, lora_paths: loras,
      ...Object.fromEntries(PARTS.filter((p) => !p.id.startsWith("enc")).map((p) => [p.id, partValue(p.id) || null])),
    };
  }
  const payloadText = () => JSON.stringify(payload());

  async function check() {
    const mine = seq, body = payload(), sent = JSON.stringify(body);
    for (const s of partsBox.querySelectorAll("select")) s.title = s.selectedOptions[0].text;
    const v = await post("/api/pipeline/validate", body).catch((err) => ({ failed: err.message }));
    if (mine !== seq || sent !== payloadText()) return; // something newer is on its way
    if (v.failed) return verdict.replaceChildren(el("p", { className: "warn-text", textContent: `Could not check the parts: ${v.failed}` }));
    const really = { vae_path: v.effective_vae, enc0: v.effective_text_encoders?.[slots[0]], enc1: v.effective_text_encoders?.[slots[1]] };
    let bad = 0;
    for (const s of partsBox.querySelectorAll("select")) {
      const id = s.dataset.part, note = s.parentElement.querySelector(".m-fit");
      const wrong = Boolean(s.value && id in really && really[id] !== s.value);
      bad += wrong;
      note.textContent = s.disabled ? "" : wrong ? "Does not fit" : s.value || auto[id] ? (id in really ? "✓ Fits" : s.value ? "Chosen" : "✓") : "";
      note.classList.toggle("warn-text", wrong);
    }
    const missing = v.missing_roles || [], notes = [...new Set([...(v.compatibility?.warnings || []), ...(v.compatibility?.adaptations || [])])];
    verdict.replaceChildren(
      el("p", { className: missing.length || bad || notes.length ? "warn-text" : "m-ok", textContent: missing.length ? `Still missing: ${missing.map(roleWord).join(", ")}. The model cannot run without it.` : bad ? "One part does not fit. The app uses its own choice there, so nothing breaks." : notes.length ? "The app changed something so that it works:" : "✓ These parts fit together." }),
      ...notes.map((n) => hint(n)),
      ...(sent !== saved ? [el("p", { textContent: "Not saved yet." })] : []));
  }

  async function savePairing(quiet) {
    await post("/api/pipeline/override", { ...payload(), set_default: makeUsual.checked });
    const kind = stack.kind, newLoras = JSON.stringify(loras) !== JSON.stringify(stack.lora_paths || []);
    await loadAll();
    drawMine();
    await drawParts();
    // The page that has this model open takes the new LoRAs now.
    if (newLoras && $id(`${kind}-model`)?.value === modelId) (kind === "photo" ? photoLoras : videoLoras)?.set([...loras]);
    if (!quiet) showToast("Saved for this model", "ok");
  }

  const loraRow = (l, fits) => {
    const ref = loras.find((r) => splitLora(r)[0] === l.path);
    const box = el("input", { type: "checkbox", checked: Boolean(ref), disabled: !fits }), num = el("input", { type: "number", min: "0", max: "2", step: "0.05", value: ref ? splitLora(ref)[1] : "1", disabled: !ref });
    const row = el("div", { className: `m-row m-lora${ref ? " active" : ""}` });
    const set = () => {
      const at = loras.findIndex((r) => splitLora(r)[0] === l.path);
      const [ref] = box.checked ? joinLora(l.path, String(Math.min(2, Math.max(0, Number(num.value) || 0)))) : [];
      if (ref) at < 0 ? loras.push(ref) : (loras[at] = ref);
      else if (at >= 0) loras.splice(at, 1);
      num.disabled = !box.checked;
      row.classList.toggle("active", box.checked);
      drawLoraOn();
      check();
    };
    box.onchange = set;
    num.onchange = () => { num.value = Math.min(2, Math.max(0, Number(num.value) || 0)); set(); };
    num.setAttribute("aria-label", `Strength of ${l.name}`);
    row.append(el("label", {}, box, el("span", {}, el("b", { textContent: l.name }), el("small", { textContent: l.words }))), ...(fits ? [num] : []));
    return row;
  };
  // Every LoRA file with the models it fits.
  function allLoras() {
    const by = new Map((pipe.components.loras || []).map((f) => [f.path, { path: f.path, name: f.name, fits: [] }]));
    for (const c of modelChoices) for (const l of loraChoices[c.model_id] || []) by.get(l.path)?.fits.push(familyName(c));
    return [...by.values()].map((l) => ({ ...l, words: l.fits.length ? `Fits ${[...new Set(l.fits)].join(", ")}` : "Fits no model that is ready here" })).sort((a, b) => !a.fits.length - !b.fits.length || a.name.localeCompare(b.name));
  }
  function drawLoras() {
    const fits = loraChoices[modelId] || [], c = modelChoices.find((x) => x.model_id === modelId), every = pipe.components.loras?.length || 0;
    loraHead.textContent = c ? `LoRAs for ${familyName(c)}` : "LoRAs";
    const kinds = [...new Set(fits.map((l) => l.purpose))].sort((a, b) => (a === "Other") - (b === "Other") || a.localeCompare(b));
    if (loraKind !== "every" && !kinds.includes(loraKind)) loraKind = "";
    loraKinds.replaceChildren(choiceRow("Kind of LoRA", [{ v: "", text: `Fits (${fits.length})` }, ...(kinds.length > 1 ? kinds.map((k) => ({ v: k, text: k.replace(/ \(.*/, "") })) : []), { v: "every", text: `All on this PC (${every})` }], loraKind, (v) => { loraKind = v; drawLoraList(); }));
    drawLoraOn();
    drawLoraList();
  }
  function drawLoraOn() {
    loraOn.textContent = loras.length ? `On now: ${loras.map((r) => `${fileName(splitLora(r)[0])} at ${splitLora(r)[1]}`).join(", ")}` : "None is on.";
  }
  function drawLoraList() {
    const q = loraSearch.value.trim().toLowerCase(), on = (l) => loras.some((r) => splitLora(r)[0] === l.path);
    const fits = (loraChoices[modelId] || []).map((l) => ({ ...l, words: [l.purpose, l.steps && `${l.steps} steps`, l.note && `may not suit: ${l.note}`].filter(Boolean).join(" · ") }));
    const list = (loraKind === "every" ? allLoras() : fits.filter((l) => !loraKind || l.purpose === loraKind).sort((a, b) => on(b) - on(a) || Boolean(a.note) - Boolean(b.note))).filter((l) => `${l.name} ${l.words}`.toLowerCase().includes(q));
    loraList.replaceChildren(...(list.length ? list.map((l) => loraRow(l, fits.some((f) => f.path === l.path))) : [hint(q ? "No LoRA has that in its name." : "No LoRA on this PC fits this model.")]));
  }

  // 3. Workflows
  let recipe = null;
  const wfFile = el("input", { type: "file", accept: ".json", className: "hidden", onchange: () => { const f = wfFile.files?.[0]; wfFile.value = ""; readWorkflow(f); } });
  const drop = el("div", { className: "m-drop" }, el("b", { textContent: "Drop a workflow file here" }), hint("A .json file from ComfyUI. ComfyUI itself is not needed."), el("div", { className: "video-actions" }, textButton("Choose a file", () => wfFile.click()), textButton("Try a sample", () => compile(SAMPLE, "Sample workflow"))), wfFile);
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); readWorkflow(e.dataTransfer?.files?.[0]); };
  // The same small workflow as "Try Sample" on the Pro page.
  const SAMPLE = {
    1: { class_type: "UNETLoader", inputs: { unet_name: "ltx_25_distilled.safetensors" } },
    2: { class_type: "LoraLoaderModelOnly", inputs: { lora_name: "cinematic_turbo.safetensors", strength_model: 0.75 } },
    3: { class_type: "CLIPTextEncode", inputs: { text: "Calm aerial reveal over sunlit coastal cliffs" } },
    4: { class_type: "EmptyLTXVLatentVideo", inputs: { width: 960, height: 544, length: 121 } },
    5: { class_type: "KSampler", inputs: { steps: 8, cfg: 1.5, seed: 42, positive: ["3", 0] } },
    6: { class_type: "SaveVideo", inputs: {} },
  };
  const wfOut = el("div", { className: "m-list" }, hint("Nothing yet. Drop a file above, or try the sample.")), wfName = el("input", { type: "text", maxLength: 120, ariaLabel: "Name of the preset" });
  wfOut.setAttribute("role", "status");
  const wfSave = textButton("Save as a preset", () => during(wfSave, "Saving…", async () => {
    const name = wfName.value.trim() || `${recipe.task === "t2i" ? "Photo" : "Video"} ${recipe.width}x${recipe.height}`;
    await post("/api/recipes", { name, recipe, source: "compiled" });
    await refreshRecipes();
    drawPresets();
    showToast(`Saved: ${name}`, "ok");
  }), "btn-primary");
  const wfActions = el("div", { className: "hidden s-field" }, labelled("Name", wfName), actionRow(wfSave, textButton("Use it once", () => usePreset({ name: wfName.value || "Workflow", recipe }))));

  async function readWorkflow(file) {
    if (!file) return;
    let wf;
    try {
      wf = JSON.parse(await file.text());
    } catch {
      return showToast(`${file.name} is not a workflow file. It must be a .json saved from ComfyUI.`, "error");
    }
    return compile(wf, file.name);
  }
  async function compile(workflow, name) {
    try {
      recipe = await post("/api/workflows/compile", { workflow });
    } catch (err) {
      return showToast(`Could not read ${name}: ${err.message}`, "error");
    }
    showCompiledRecipe(recipe, name); // the Pro page shows the same one
    wfName.value = name.replace(/\.json$/i, "");
    const line = (what, value, ok, note) => el("div", { className: "m-row" }, el("div", {}, el("b", { textContent: what }), el("small", { textContent: value })), el("span", { className: ok ? "m-ok" : "warn-text", textContent: note || (ok ? "✓ On this PC" : "Not ready") }));
    const okLora = (l) => recipe.lora_paths.some((p) => fileName(splitLora(p)[0]).toLowerCase() === fileName(l.name).toLowerCase());
    wfOut.replaceChildren(
      line("Model", fileName(recipe.model) || "None named", Boolean(recipe.model_id)),
      ...(recipe.loras || []).map((l) => line("LoRA", `${fileName(l.name)}, strength ${l.strength}`, okLora(l))),
      line("Makes", `${recipe.task === "t2i" ? "A photo" : recipe.task === "i2v" ? "A video from a photo" : "A video from words"}, ${recipe.width} × ${recipe.height}, ${recipe.steps} steps`, true, "✓ Read"),
      ...(recipe.prompt ? [line("Words", recipe.prompt, true, "✓ Read")] : []),
      ...[...(recipe.problems || []), ...(recipe.warnings || [])].map((t) => el("p", { className: "warn-text", textContent: t })),
      ...((recipe.problems || []).length ? [] : [el("p", { className: "m-ok", textContent: "✓ Everything it needs is here." })]));
    wfActions.classList.remove("hidden");
  }

  function usePreset(r) {
    const photo = r.recipe?.task === "t2i";
    if (!r.recipe?.task) return showToast("This preset is empty. Delete it and save a new one.", "error");
    applyRecipe(r);
    switchView(photo ? "photo" : "quick");
    if (photo) callSimple("photo", "own");
  }
  const presetSearch = search("Filter presets", drawPresets), presets = el("div", { className: "m-list m-scroll" });
  function drawPresets() {
    const q = presetSearch.value.trim().toLowerCase(), list = savedRecipes.filter((r) => r.name.toLowerCase().includes(q));
    presetSearch.classList.toggle("hidden", savedRecipes.length < 6);
    presets.replaceChildren(...(list.length ? list.map((r) => {
      const c = r.recipe || {};
      const use = textButton("Use", () => usePreset(r)), bin = textButton("Delete", async () => {
        if (!bin.dataset.sure) {
          bin.dataset.sure = "1";
          bin.textContent = "Yes, delete";
          return;
        }
        await during(bin, "Deleting…", async () => { await api(`/api/recipes/${r.id}`, { method: "DELETE" }); await refreshRecipes(); });
        drawPresets();
        (presets.querySelector("button") || drop.querySelector("button")).focus();
      }, "btn-secondary danger-text");
      bin.onblur = () => { delete bin.dataset.sure; bin.textContent = "Delete"; };
      use.setAttribute("aria-label", `Use ${r.name}`);
      bin.title = `Delete ${r.name}`;
      return el("div", { className: "m-row" }, el("div", {}, el("b", { textContent: r.name }), el("small", { textContent: c.task ? `${c.task === "t2i" ? "Photo" : "Video"}${c.width ? ` · ${c.width} × ${c.height}` : ""}${c.steps ? ` · ${c.steps} steps` : ""}` : "Empty" })), el("div", { className: "video-actions" }, use, bin));
    }) : [hint(q ? "No preset has that name." : "No presets yet. Read a workflow and save it.")]));
  }

  const target = el("select", {}, new Option("MiniMax H3 (video)", "minimax-h3"), new Option("LTX 2.5 (video)", "ltx-2.5"), new Option("Wan 2.2 (video)", "wan-2.2"), new Option("FLUX or Z-Image (photo)", "flux-1-dev"));
  const story = el("textarea", { rows: 3, maxLength: 6000, placeholder: "Maya walks into a small café and waves at the waiter" }), spoken = el("input", { type: "text", maxLength: 600, placeholder: "Hello, is this seat free?" });
  const written = el("pre", { className: "m-written hidden", tabIndex: 0 }), copyWords = textButton("Copy", async () => {
    try {
      await navigator.clipboard.writeText(written.textContent);
      showToast("Copied", "ok");
    } catch {
      showToast("Could not copy. Select the text and press Ctrl+C.", "error");
    }
  }, "btn-secondary hidden");
  const write = textButton("Write it", () => {
    if (!story.value.trim()) {
      showToast("Say what happens first", "error");
      return story.focus();
    }
    return during(write, "Writing…", async () => {
      written.textContent = (await post("/api/prompts/compile", { story: story.value.trim(), model: target.value, dialogue: spoken.value.trim() })).compiled_prompt;
      written.classList.remove("hidden");
      copyWords.classList.remove("hidden");
    });
  });

  // 4. Download
  const WORDS = {
    "wan-2.1-t2v-1.3b": "Short videos from words. Small enough for most cards.",
    "ltx-video-2b": "Videos from words or from a photo. Quick for its quality.",
    "flux-1-schnell": "Photos in a few seconds. Needs a free Hugging Face account that has accepted its terms.",
    "z-image-turbo": "Photos, light and fast. Also good as the first picture of a video.",
  };
  const starters = el("div", { className: "m-shop" });
  let shopTimer;
  async function drawShop() {
    clearTimeout(shopTimer);
    let data;
    try {
      data = await api("/api/models/starter-catalog");
    } catch (err) {
      return starters.replaceChildren(hint(`Could not load the list: ${err.message}`), actionRow(textButton("Try again", drawShop)));
    }
    const downloads = data.downloads || {}, focused = document.activeElement?.closest?.(".m-shop .m-card")?.dataset.id;
    starters.replaceChildren(...data.models.map((m) => {
      const st = downloads[m.id] || {}, act = [];
      if (st.state === "downloading") {
        const bar = el("progress", { max: 1, value: st.progress || 0 });
        bar.setAttribute("aria-label", `Download of ${m.name}`);
        act.push(el("p", { textContent: `Downloading · ${Math.round((st.progress || 0) * 100)}%` }), bar, textButton("Stop", async () => { await post(`/api/models/downloads/${m.id}/cancel`).catch((err) => showToast(err.message, "error")); drawShop(); }));
      } else if (st.state === "done") act.push(el("p", { className: "m-ok", textContent: "✓ Ready" }));
      else {
        const b = textButton(`Download ${m.size_gb} GB`, () => during(b, "Starting…", async () => { await post("/api/models/download", { model_id: m.id }); showToast(`Downloading ${m.name}`, "ok"); await drawShop(); }));
        b.setAttribute("aria-label", `Download ${m.name}, ${m.size_gb} GB`);
        act.push(b);
        if (st.state === "failed") act.push(el("p", { className: "warn-text", textContent: `The download stopped: ${st.error || "unknown reason"} Press Download to try again.` }));
      }
      const c = el("div", { className: "m-card" }, el("b", { textContent: m.name }), el("p", { textContent: WORDS[m.id] || m.notes }), el("small", { textContent: `For ${m.kind}s · ${m.size_gb} GB on disk · needs about ${m.vram_gb} GB on the graphics card · ${m.license}` }), ...act);
      c.dataset.id = m.id;
      return c;
    }));
    if (focused) starters.querySelector(`[data-id="${CSS.escape(focused)}"] button`)?.focus();
    const running = Object.values(downloads).some((d) => d.state === "downloading");
    if (drawShop.running && !running) reload().catch((err) => showToast(err.message, "error")); // a new model may be ready
    drawShop.running = running;
    if (running && currentView === "drop" && !isPro()) shopTimer = setTimeout(drawShop, 3000);
  }

  const pro = () => textButton("All settings (Pro)", () => setPro(true), "btn-link");
  const panes = {
    mine: el("div", { className: "long-form" },
      stepRow(1, "Find or add files", el("div", { className: "s-start" }, find, folder), found, labelled("Add one file or a folder by its address", el("div", { className: "m-inline" }, address, add))),
      stepRow(2, "Ready to use", readyBox),
      stepRow(3, "Everything else on this PC", cannot, files),
      stepRow(4, "Tidy up", el("div", { className: "m-cols" }, el("div", { className: "s-field" }, el("div", {}, free), card), el("div", { className: "s-field" }, el("div", {}, gather), gathered))),
      el("div", {}, hint("A speed test for saving video, and details of your graphics card:"), pro())),
    parts: el("div", { className: "make-grid" }, el("div", { className: "steps-col long-form" },
      stepRow(1, "Which main model?", which, el("div", {}, showOthers)),
      stepRow(2, "Its parts", hint("The app picks every part by itself. Change one only if you want to try another file."), partsBox, verdict,
        el("label", { className: "m-check" }, makeUsual, el("span", { textContent: "Also use this model when I let the app choose" })),
        actionRow(save, load, useNow, back, last),
        hint("Save keeps your choice for this model. Load now also makes it the next one on the graphics card."))),
      el("div", { className: "stage-column card m-loras" }, loraHead, hint("Small add-on files for a look, skin, camera or speed. Tick what you want, set how strong (1 is full), then press Save. The Quality buttons on the Photo and Video pages pick a speed LoRA by themselves."), loraOn, loraKinds, loraSearch, loraList)),
    flows: el("div", { className: "make-grid" }, el("div", { className: "steps-col long-form" },
      stepRow(1, "Read a ComfyUI workflow", drop),
      stepRow(2, "What it needs", wfOut, wfActions),
      stepRow(3, "Prompt writer", hint("Turns a plain sentence into the long description a model likes best."), labelled("For which model?", target), labelled("What happens?", story), labelled("What is said (optional)", spoken), actionRow(write, copyWords), written)),
      el("div", { className: "stage-column card m-loras" }, el("h2", { textContent: "Your presets" }), hint("Saved workflows. Use puts the model, size and steps on the Video or Photo page."), presetSearch, presets, el("div", {}, hint("To add a workflow to a film as a shot:"), pro()))),
    get: el("div", { className: "long-form" }, hint("Good models to start with. They are saved in the app's own folder. You can go on working while one downloads."), starters),
  };
  function openTab(name) {
    for (const [k, p] of Object.entries(panes)) p.classList.toggle("hidden", k !== name);
    if (name === "get") drawShop();
    if (name === "flows") drawPresets();
  }
  const tabs = choiceRow("Part of the Models page", [{ v: "mine", text: "On this PC" }, { v: "parts", text: "Parts and LoRAs" }, { v: "flows", text: "Workflows" }, { v: "get", text: "Download" }], "mine", openTab);
  openTab("mine");
  const simpleWriter = writerRow();

  simplePage("drop", "Models", "The AI files that make your pictures and videos. The app matches the parts, and you can change every one.", {
    async show() {
      const now = tabs.value;
      openTab(now);
      simpleWriter.draw();
      drawMine();
      await refreshRecipes().catch(() => {});
      if (now === "flows") drawPresets();
      if (stack && payloadText() !== saved) return; // do not throw away choices that are not saved yet
      await reload();
    },
  }, el("div", { className: "m-tabs" }, tabs), simpleWriter, ...Object.values(panes));
})();
