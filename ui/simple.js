// Simple design: one short page per tool. Pro shows the older page with every setting (index.html).
// Loaded after app.js and shares its globals (api, el, $id, showToast, askDelete, waitForJob, characters, ...).
// A page is made with simplePage("photo", ...). It shows instead of #view-photo when Simple is on.
const simplePages = {}; // view name -> { box, show(), people() , ... }

function simplePage(view, title, subtitle, hooks = {}, ...nodes) {
  const box = el("section", { className: "view hidden simple", id: `view-s-${view}` },
    el("div", { className: "page-head" }, el("div", {}, el("h1", { textContent: title }), el("p", { className: "subtitle", textContent: subtitle }))), ...nodes);
  document.querySelector(".workspace").append(box);
  return (simplePages[view] = { box, ...hooks });
}

// Called by switchView (show) and refreshCharacters (people) in app.js.
const callSimple = (view, hook, ...args) => Promise.resolve(simplePages[view]?.[hook]?.(...args)).catch((err) => showToast(err.message, "error"));

// A numbered step with a heading.
const stepRow = (n, title, ...nodes) =>
  el("section", { className: "step-row" }, Object.assign(el("span", { className: "step-num", textContent: n }), { ariaHidden: "true" }), el("div", { className: "step-body" }, el("h2", { textContent: title }), ...nodes));

const hint = (text = "") => el("p", { className: "step-hint", textContent: text });
const textButton = (text, onclick, cls = "btn-secondary") => el("button", { type: "button", className: cls, textContent: text, onclick });
const labelled = (label, node) => {
  if (/INPUT|TEXTAREA|SELECT/.test(node.tagName)) return el("label", { className: "s-field" }, el("span", { className: "dock-label", textContent: label }), node);
  node.setAttribute("aria-label", label);
  return el("div", { className: "s-field" }, el("div", { className: "dock-label", textContent: label }), node);
};

// Buttons of which one is lit. options: ["Wide"] or [{ v, text, note }]. own: placeholder of a "My own words" box.
// .value reads and sets it (own words are the text itself). onPick(value) runs after a click.
function choiceRow(label, options, value, onPick, own) {
  const list = options.map((o) => (typeof o === "string" ? { v: o, text: o } : o));
  const words = own && el("input", { type: "text", maxLength: 300, className: "hidden", placeholder: own, oninput: () => onPick?.(box.value) });
  const row = el("div", { className: "choices", role: "group" });
  const box = el("div", { className: "choice-box" }, row, ...(own ? [words] : []));
  row.setAttribute("aria-label", label);
  words?.setAttribute("aria-label", `${label} in your own words`);
  let now;
  const light = (v) => {
    now = v;
    for (const b of row.children) {
      b.classList.toggle("active", b.dataset.v === String(v));
      b.setAttribute("aria-pressed", String(b.dataset.v === String(v)));
    }
    words?.classList.toggle("hidden", v !== "__own");
  };
  for (const o of [...list, ...(own ? [{ v: "__own", text: "My own words" }] : [])]) {
    const b = textButton(o.text, () => {
      light(o.v);
      if (o.v === "__own") words.focus();
      onPick?.(box.value);
    }, "choice");
    b.dataset.v = o.v;
    if (o.note) b.append(el("small", { textContent: o.note }));
    row.append(b);
  }
  Object.defineProperty(box, "value", {
    get: () => (now === "__own" ? words.value.trim() : now),
    set: (v) => {
      if (!own || list.some((o) => String(o.v) === String(v))) return light(v);
      words.value = v;
      light("__own");
    },
  });
  box.value = value;
  return box;
}

// Saved people to pick. chosen: a Set of ids that is kept in step. Call .draw() when the people changed.
function peopleRow(chosen, { max = MAX_PEOPLE, onChange } = {}) {
  const box = el("div", { className: "people-picker" });
  box.draw = () => {
    for (const id of chosen) if (!characters.some((c) => c.id === id)) chosen.delete(id);
    box.replaceChildren(...characters.map((c, i) => {
      const on = chosen.has(c.id);
      const chip = el("button", { type: "button", className: `person-chip${on ? " active" : ""}`, title: c.traits || c.name, disabled: !on && max > 1 && chosen.size >= max }, facePicture(c, "person-face"), el("span", { textContent: c.name }));
      chip.setAttribute("aria-pressed", String(on));
      chip.onclick = () => {
        if (max === 1) chosen.clear();
        on ? chosen.delete(c.id) : chosen.add(c.id);
        box.draw();
        box.children[i]?.focus();
        onChange?.();
      };
      if (removingPeople) goingChip(chip, c);
      return chip;
    }), textButton("+ New", newPerson, "person-chip person-new"), removeChip(box.draw));
  };
  box.draw();
  return box;
}

// What each kind of model is, in plain words.
const FAMILY = {
  "minimax-h3": ["MiniMax H3", "Best faces. People speak and there is sound."],
  ltx: ["LTX 2.5", "Quick and sharp, with sound."],
  wan: ["Wan 2.2", "Small and simple. No sound."],
  "qwen-image": ["Qwen-Image", "Real-looking people. Keeps a saved face. Not for commercial use."],
  sensenova: ["SenseNova", "Quick, smooth skin. Keeps a saved face and can change a photo you have."],
  "z-image": ["Z-Image", "Fast. Cannot use saved faces."],
  sdxl: ["SDXL", "Older and small."],
  flux: ["FLUX", "Follows long descriptions well."],
  hunyuan: ["Hunyuan", "Video model."],
};
const ADULT = /nsfw|uncensored|pinkcherry|qwen-image-2\.1-omni/i; // same names as ADULT_ONLY in engine/pipeline.py
const familyName = (c) => (c.architecture === "ltx" && !/2\.?5/.test(c.name) ? "LTX" : c.architecture === "wan" && !/2[._]2/.test(c.name) ? "Wan" : FAMILY[c.architecture]?.[0] || c.name);
const goodFor = (c) => `${/dreamshaper/i.test(c.name) ? "Older and small. Drawn and fantasy looks." : /realvis/i.test(c.name) ? "Older and small. Photo look." : FAMILY[c.architecture]?.[1] || ""}${ADULT.test(c.name) ? " Also made for adult pictures, so the app never picks it by itself." : ""}`;

// The user's own model for photos or videos, with the steps that kind was made for. LoRAs of the model before are taken off.
function useOwnModel(kind, id) {
  const sel = $id(`${kind}-model`), c = modelChoices.find((x) => x.model_id === id);
  sel.value = id;
  sel.dispatchEvent(new Event("change", { bubbles: true }));
  qualityPanel(kind).picker.set([]);
  $id(`${kind}-steps`).value = { sdxl: /lightning/i.test(c.name) ? 8 : 30, "z-image": 9, "qwen-image": 12, sensenova: 50, "minimax-h3": 14, wan: 30, ltx: 8, flux: 20 }[c.architecture] || 20;
  if (kind === "photo") $id("photo-resolution").value = "1080p";
  updateAdvSummaries();
}

// "Which model?" on the Photo and Video pages. The model behind the Quality buttons is the app's own choice, so it is not listed twice.
function modelRow(kind, { onOwn, onAuto, warn }) {
  const sel = el("select", {}), note = hint(), box = el("div", { className: "s-field" }, labelled("Model", sel), note);
  note.setAttribute("aria-live", "polite");
  box.picked = () => sel.value;
  const usual = () => qualityChoices[kind][0]?.model_id || autoModels[kind];
  box.draw = () => {
    const app = modelChoices.find((c) => c.model_id === usual()), now = $id(`${kind}-model`).value;
    const list = modelChoices.filter((c) => c.kind === kind && !c.blocker && c !== app);
    const twice = (c) => list.filter((x) => familyName(x) === familyName(c)).length > 1 || familyName(c) === (app && familyName(app));
    sel.replaceChildren(new Option(`Let the app choose${app ? ` (${familyName(app)})` : ""}`, ""), ...list.map((c) => new Option(twice(c) ? `${familyName(c)}: ${c.name}` : familyName(c), c.model_id)));
    sel.value = list.some((c) => c.model_id === now) ? now : "";
    const c = list.find((x) => x.model_id === sel.value) || app;
    note.textContent = c ? [goodFor(c), warn?.(c)].filter(Boolean).join(" ") : "";
  };
  sel.onchange = () => {
    if (sel.value) useOwnModel(kind, sel.value);
    sel.value ? onOwn() : onAuto();
    box.draw();
  };
  return box;
}

// Where every "+ New" person button goes, in both designs.
function newPerson() {
  switchView("assets");
  if (!isPro() && simplePages.assets) return callSimple("assets", "newPerson");
  document.querySelector('#asset-kind-pills [data-kind="library"]').click();
  $id("character-name").focus();
}

// The right side of a page: what is being made and the results.
// panel.follow(jobs) shows progress and Stop, one after the other; onDone(take, i) runs per finished job. panel.show(...nodes) puts anything there.
function resultPanel(empty) {
  const box = el("div", { className: "stage-column s-result" });
  const out = el("div", { className: "s-out" }, el("p", { className: "s-empty", textContent: empty }));
  box.append(out);
  box.show = (...nodes) => out.replaceChildren(...(nodes.length ? nodes : [el("p", { className: "s-empty", textContent: empty })]));
  box.follow = async (jobs, onDone, what = "photo") => {
    const work = el("div", { className: "card s-work" }); // one card for each order, so a second one can wait behind the first
    work.setAttribute("role", "status");
    const text = el("p"), bar = el("progress", { max: 1, value: 0 });
    bar.setAttribute("aria-label", "How far it is");
    let stopped = false;
    work.replaceChildren(text, bar, textButton("Stop", async () => {
      stopped = true;
      await Promise.all(jobs.map((j) => api(`/api/jobs/${j.id}/cancel`, { method: "POST", body: "{}" }).catch(() => {})));
    }));
    if (out.parentNode) out.before(work);
    else box.append(work); // the 30 days show their photos somewhere else
    refreshJobs().catch(() => {});
    try {
      for (const [i, job] of jobs.entries()) {
        for (;;) {
          const j = await api(`/api/jobs/${job.id}`).catch(() => null); // one missed answer is not a failed render
          if (j) {
            const which = jobs.length > 1 ? ` ${i + 1} of ${jobs.length}` : "";
            text.textContent = j.admission?.status === "waiting" ? `Waiting: ${j.admission.reasons[0]}` : j.state === "queued" ? "Waiting for its turn" : `Making ${what}${which} · ${Math.round(j.progress * 100)}%`;
            bar.value = (i + (j.progress || 0)) / jobs.length;
            if (j.state === "failed") throw new Error(j.error || "That did not work");
            if (j.state === "cancelled") break;
            if (j.state === "done") {
              const p = await api(`/api/projects/${j.project_id || job.project_id}`).catch(() => null);
              await onDone(p?.takes.find((t) => t.id === j.take_id), i, j);
              break;
            }
          }
          await new Promise((done) => setTimeout(done, 1000));
        }
        if (stopped) break;
      }
      if (stopped) showToast("Stopped");
      return !stopped;
    } catch (err) {
      showToast(err.message, "error");
      return false;
    } finally {
      work.remove();
      refreshJobs().catch(() => {});
    }
  };
  return box;
}

const saveLink = (url, text = "Save") => el("a", { className: "btn-secondary", href: url, download: "", textContent: text });
const actionRow = (...nodes) => el("div", { className: "video-actions" }, ...nodes);

// --- Photo. It writes into the fields of the Pro page, so both designs always hold the same photo. ---
(() => {
  const pro = (id) => $id(`photo-${id}`);
  const words = el("textarea", { rows: 4, maxLength: 6000, placeholder: "A baker holds a fresh loaf in a small warm kitchen, morning light" });
  words.setAttribute("aria-label", "What is in the picture");
  const eta = hint(), start = el("div", { className: "s-start" });
  const ref = el("div", { className: "ref-box dock-group" }); // the same box as on the Pro page
  ref.dataset.ref = "photo";
  const shown = []; // photos of this visit, newest first
  let who, look, shape, count, quality;
  // A model or preset chosen on the Models page: the settings then come from the Pro page, until the user lets the app choose again.
  let mine = false;
  const mineRow = el("div", { className: "s-start hidden" });
  function setMine(on) {
    mine = on;
    mineRow.classList.toggle("hidden", !on);
    qualityBox.classList.toggle("hidden", on);
    if (on) mineRow.replaceChildren(el("div", {}, hint(`Made with your own choice: ${pro("adv-summary").textContent}`), textButton("Let the app choose", () => { appChooses(); models.querySelector("select").focus(); })));
    drawEta();
    models.draw();
  }
  const appChooses = () => { document.querySelector("#view-photo .pro-auto")?.click(); setMine(false); };
  const models = modelRow("photo", {
    onOwn: () => setMine(true), onAuto: appChooses,
    warn: (c) => (["qwen-image", "sensenova"].includes(c.architecture) ? "" : selectedEditPhoto ? "It cannot change a photo you have. Pick Qwen-Image or SenseNova for that." : ""),
  });
  const go = textButton("Make 1 photo", make, "btn-primary lg full");
  const panel = resultPanel("Your photo shows up here.");

  words.oninput = () => {
    pro("prompt-input").value = words.value;
    pro("char-count").textContent = `${words.value.length} chars`;
  };
  pro("prompt-input").addEventListener("input", (e) => e.isTrusted || (words.value = pro("prompt-input").value));
  words.onkeydown = (e) => { if (e.ctrlKey && e.key === "Enter") make(); };

  const source = el("div", { className: "face-source" });
  source.setAttribute("role", "status");
  function drawEta() {
    fillFaceSource(source, () => { appChooses(); who.querySelector(".active")?.focus(); });
    const people = chosenPeople.photo.size && !selectedEditPhoto;
    models.draw(); // its note depends on the people and the photo
    if (mine) {
      go.textContent = selectedEditPhoto ? "Change the photo" : `Make ${count.value} photo${count.value === "1" ? "" : "s"}`;
      const own = modelChoices.find((c) => c.model_id === pro("model").value), secs = own?.seconds, n = Number(count.value);
      eta.textContent = secs ? `About ${secs[0] * n} seconds${secs[1] > secs[0] * 1.3 ? `, or ${secs[1] + secs[0] * (n - 1)} when the model has to load first` : ""}. Taken from your last photos.` : "The time depends on the model you chose.";
      if (own?.far) eta.textContent += " This file is on a network drive, so it starts slowly.";
      return;
    }
    const q = qualityChoices.photo.find((x) => x.id === (people ? "fast" : quality.value)) || qualityChoices.photo[0];
    const n = Number(count.value);
    go.textContent = `${selectedEditPhoto ? "Change the photo" : `Make ${n} photo${n > 1 ? "s" : ""}`}`;
    const secs = q ? (q.seconds[0] + (people ? 3 : 0)) * (selectedEditPhoto ? 1 : n) + 10 : 0;
    eta.textContent = q ? `About ${secs < 90 ? `${Math.ceil(secs / 5) * 5} seconds` : `${Math.round(secs / 60)} minutes`} on an RTX 4080.${people ? " Photos with a saved person always use the quick setting: it keeps the face best." : ""}` : "No photo model is ready yet. Open Models to add one.";
  }

  function drawStart() {
    start.replaceChildren(...(selectedEditPhoto
      ? [el("img", { src: selectedEditPhoto, alt: "The photo to change" }), el("div", {}, hint("Write above what to change and what to keep."), textButton("Do not use this photo", () => setStart(null)))]
      : [textButton("Change a photo I have", () => pickPhoto(setStart)), improveButton(words, photoWordsKind, () => [...chosenPeople.photo], "btn-secondary")]));
    drawEta();
  }
  function setStart(url) {
    selectedEditPhoto = url;
    drawFramePhoto("edit");
    drawStart();
  }

  async function make() {
    if (!words.value.trim()) {
      showToast("Say what is in the picture first", "error");
      return words.focus();
    }
    const body = mine ? photoPayload() : { task: "t2i", prompt: words.value.trim(), style: look.value, aspect: shape.value, resolution: "1080p", quality: quality.value, start_image: selectedEditPhoto, characters: selectedEditPhoto ? null : [...chosenPeople.photo] };
    return run(body, selectedEditPhoto ? 1 : Number(count.value));
  }

  async function run(body, n = 1) {
    go.disabled = true;
    try {
      const res = await api(n > 1 ? "/api/quick-create/batch" : "/api/quick-create", { method: "POST", body: JSON.stringify(n > 1 ? { ...body, count: n } : body) });
      if (innerWidth <= 1040) panel.scrollIntoView({ block: "start" });
      panel.follow((res.jobs || [res.job]).map((j) => ({ ...j, project_id: res.project_id })), (take) => take?.media_url && showTake(take, body.prompt)); // not awaited: the next photo can be ordered now
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      go.disabled = false;
    }
  }

  function showTake(take, prompt = "") {
    const old = shown.findIndex((x) => x.take.id === take.id);
    if (old >= 0) shown.splice(old, 1);
    shown.unshift({ take, prompt });
    drawResult(0);
  }

  function drawResult(i) {
    const now = shown[i];
    if (!now) return panel.show();
    const url = now.take.media_url;
    const big = el("button", { type: "button", className: "s-big", title: "See it large", onclick: () => openLightbox(url) }, el("img", { src: url, alt: now.prompt || "Your photo" }));
    const strip = shown.length > 1 ? el("div", { className: "s-strip" }, ...shown.slice(0, 12).map((x, k) => {
      const b = textButton("", () => { drawResult(k); panel.querySelectorAll(".s-strip button")[k]?.focus(); }, k === i ? "active" : "");
      b.append(el("img", { src: x.take.media_url, alt: `Photo ${k + 1}` }));
      return b;
    })) : "";
    const made = now.take.provenance;
    panel.show(big, made ? hint(made.characters?.length ? `Made from the saved picture of ${made.characters.join(" and ")}.` : "Made without a saved person.") : "", actionRow(
      textButton("Change this photo", () => { setStart(url.split("?")[0]); words.value = ""; words.oninput(); words.focus(); }),
      textButton("Make it move", () => { setStartFrame(url, now.prompt); switchView("quick"); }),
      saveLink(url),
      textButton("Delete", async () => {
        if (!(await askDelete([now.take.id]))) return;
        shown.splice(shown.indexOf(now), 1);
        drawResult(0);
      }, "btn-secondary danger-text")), strip);
  }

  function setLook(v) {
    const card = document.querySelector(`#photo-style-cards [data-style="${CSS.escape(v)}"]`);
    if (card) return card.click();
    document.querySelectorAll("#photo-style-cards .style-card").forEach((c) => c.classList.remove("active"));
    pro("own-style").value = pro("style").value = v;
    setPhotoOwnStyle(true);
  }

  who = peopleRow(chosenPeople.photo, { onChange: () => { drawPeoplePicker("photo"); drawEta(); } });
  look = choiceRow("Look", [
    { v: "Photoreal", text: "Real life" }, { v: "Cinematic film still", text: "Cinema" }, { v: "Editorial", text: "Magazine" }, { v: "Product", text: "Product" }, { v: "Social media phone photo", text: "Phone photo" },
    { v: "Anime drawing", text: "Anime" }, { v: "3D cartoon", text: "3D cartoon" }, { v: "Concept Art", text: "Painting" }, { v: "Black and white photo", text: "Black and white" }], "Photoreal", setLook, "Old polaroid, faded colours, flash");
  shape = choiceRow("Shape", [{ v: "1:1", text: "Square" }, { v: "16:9", text: "Wide" }, { v: "9:16", text: "Tall" }, { v: "4:3", text: "Classic 4:3" }], "1:1", (v) => document.querySelector(`#photo-aspect-pills [data-aspect="${v}"]`).click());
  count = choiceRow("How many versions?", ["1", "2", "3", "4"], "1", drawEta);
  quality = choiceRow("Quality", [{ v: "fast", text: "Quick" }, { v: "best", text: "Best" }], "best", drawEta);
  const qualityBox = labelled("Quality", quality);

  simplePage("photo", "Photo", "Say what is in the picture, or change a photo you have.", {
    show() {
      words.value = pro("prompt-input").value;
      shape.value = pro("aspect").value;
      look.value = pro("style").value;
      this.people();
      drawStart();
      if (models.picked() && !mine) setMine(true); // picked on the Pro page
    },
    people: () => { who.draw(); drawEta(); },
    own: () => setMine(true),
    showTake,
    run,
  }, el("div", { className: "make-grid" }, el("div", { className: "steps-col long-form" },
    stepRow(1, "What is in the picture?", words, start, ref),
    stepRow(2, "Who is in it?", who, source, hint("Same face every time. Pick nobody for a photo without a saved person.")),
    stepRow(3, "How should it look?", look, el("div", { className: "dock-row-2" }, labelled("Shape", shape), models), qualityBox, mineRow, labelled("How many versions?", count)),
    el("div", {}, go, eta)), panel));
  drawRef("photo");
})();

// --- Video: the same page in both designs, so only the model list is added for Simple. ---
{
  const models = modelRow("video", {
    onOwn: () => {}, onAuto: () => document.querySelector(".pro-box .pro-auto")?.click(),
    warn: (c) => (c.architecture !== "minimax-h3" && chosenPeople.quick.size ? "The person you picked will not look the same." : ""),
  });
  models.classList.add("not-swap", "simple-only");
  $id("video-quality-group").before(models);
  simplePages.quick = { show: models.draw, people: models.draw };
  for (const id of ["quick-people", "video-quality"]) $id(id).addEventListener("click", models.draw);
}
