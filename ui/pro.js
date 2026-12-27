// Extras for the older pages (Pro): a plain sentence at every technical setting, "My own words" in fixed lists,
// "Back to automatic", and drawers that stay as you left them. Loaded after app.js.

// --- What a setting does, in one sentence. Key: id of the field (or something inside its group). ---
const PRO_HELP = {
  "photo-model": "The program that draws. Auto takes the best one for the job.",
  "photo-loras": "Small add-ons that change the style or speed. The list only shows ones that fit the model.",
  "photo-resolution": "How large the picture is. Larger takes longer.",
  "photo-steps": "How often the picture is refined. The Quality buttons set a tested number.",
  "photo-accel-pills": "Quality takes more care, speed is quicker.",
  "photo-seed-input": "Same number and same words give the same picture. Empty: a new one every time.",
  "photo-recipe": "Settings you saved earlier, all at once.",
  "photo-neg-input": "Things you do not want to see.",
  "photo-aspect-pills": "1:1 square, 16:9 wide, 9:16 tall for phones.",
  "asset-model": "The program that draws. Auto takes the best one for the job.",
  "asset-steps": "How often the picture is refined. More takes longer.",
  "sheet-preset-select": "A ready choice of sides. You can still switch each one on or off.",
  "sheet-panel-height": "How large each side is drawn.",
  "scene-char-select": "People saved in the story of your film.",
  "scene-loc-select": "Places saved in the story of your film.",
  "creator-model": "The program that makes the photos.",
  "creator-format": "The shape for the place you post it.",
  "creator-pack": "A ready set, or your own photos described one per line.",
  "dir-model-select": "The program that makes the clips. Auto takes the best one.",
  "dir-res-select": "Fast is good for most clips, Best takes the longest.",
  "cut-transition": "How one clip changes into the next.",
  "cut-music-path": "A music file on this PC.",
  "creator-pace": "How many days are clips, carousels or stories.",
};
for (const [id, text] of Object.entries(PRO_HELP)) {
  const field = $id(id);
  const label = document.querySelector(`label[for="${id}"]`) || field?.closest(".dock-group")?.querySelector(".dock-label");
  if (!field || !label) continue;
  const note = el("p", { className: "pro-help", id: `${id}-help`, textContent: text });
  (label.closest(".dock-label-row") || label).after(note);
  field.setAttribute("aria-describedby", note.id);
}

// --- "My own words" as the last choice of a fixed list. The select's value is then the text itself. ---
function ownWords(id, example) {
  const select = $id(id);
  if (!select) return;
  const base = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value");
  const mine = new Option("My own words…", "__own");
  const box = el("input", { type: "text", maxLength: 200, className: "own-words hidden", placeholder: example });
  box.setAttribute("aria-label", `${document.querySelector(`label[for="${id}"]`)?.firstChild?.textContent.trim() || "This"} in your own words`);
  select.after(box);
  const add = () => {
    if (mine.parentNode === select) return;
    if (!box.value) mine.selected = false; // the browser picks it by itself while the list is still empty
    select.append(mine);
    if (!box.value && mine.selected) select.selectedIndex = 0;
    show();
  };
  const show = () => box.classList.toggle("hidden", !mine.selected);
  new MutationObserver(add).observe(select, { childList: true }); // the lists are filled later
  add();
  Object.defineProperty(select, "value", {
    get: () => (mine.selected ? box.value.trim() : base.get.call(select)),
    set: (v) => {
      base.set.call(select, v);
      if (v && select.selectedIndex < 0) {
        mine.selected = true;
        box.value = v;
      }
      show();
    },
  });
  select.addEventListener("change", () => {
    show();
    if (mine.selected) box.focus();
  });
}
ownWords("creator-niche", "Street food, vintage cars, gardening");
ownWords("creator-camera", "Old compact camera with flash");
ownWords("creator-lighting", "Candles on a dark table");
ownWords("creator-expression", "Laughing with closed eyes");
ownWords("scene-camera-select", "From far above, looking straight down");
ownWords("scene-lighting-select", "Red sunset through smoke");
ownWords("persona-body-preset", "Tall and slim, relaxed posture");
ownWords("drama-series-genre", "Office comedy");

// --- Headings in the long list of settings. ---
for (const [id, title] of [["photo-neg-input", "Look"], ["photo-model", "Model and LoRA"], ["photo-resolution", "Size and steps"], ["photo-seed-input", "Extra"], ["video-model", "Model and LoRA"], ["video-resolution", "Size and steps"], ["quick-recipe", "Extra"]]) {
  let group = $id(id)?.closest(".dock-group");
  if (group?.parentElement.classList.contains("dock-row-2")) group = group.parentElement;
  group?.before(el("h3", { className: "pro-part", textContent: title }));
}

// --- Characters: three faces to choose from. ---
(() => {
  const box = $id("face-choice");
  const go = el("button", { type: "button", className: "btn-secondary", id: "character-faces", textContent: "Show me 3 faces" });
  $id("character-save").after(go);
  let round = 0;
  go.onclick = async () => {
    if (!$id("character-form").reportValidity()) return;
    if (!$id("character-look").value.trim()) {
      showToast("Say what the person looks like first", "error");
      return $id("character-look").focus();
    }
    const mine = ++round, who = editedCharacter;
    go.disabled = true;
    const tiles = el("div", { className: "face-tiles" }), note = el("p", { className: "muted", textContent: "Three people who fit your words are being made. Click the one you like." });
    box.replaceChildren(note, tiles);
    box.classList.remove("hidden");
    try {
      const { jobs, project_id } = await api("/api/personas/faces", { method: "POST", body: JSON.stringify({ name: $id("character-name").value.trim(), traits: $id("character-look").value.trim(), wardrobe: $id("character-wear").value.trim(), count: 3 }) });
      refreshJobs();
      await Promise.all(jobs.map(async (job, i) => {
        const tile = el("div", { className: "face-tile" }, el("span", { className: "spinner" }));
        tiles.append(tile);
        try {
          const done = await waitForJob(job.id);
          const take = (await api(`/api/projects/${project_id}`)).takes.find((t) => t.id === done.take_id);
          if (!take?.media_url) throw new Error("Stopped");
          if (mine !== round) return;
          const pick = el("button", { type: "button", ariaLabel: `Take face ${i + 1}` }, el("img", { src: take.media_url, alt: "" }));
          pick.onclick = async () => {
            if (who !== editedCharacter) return showToast("You are changing somebody else now. Ask for new faces first.", "error");
            pick.disabled = true;
            try {
              const c = await api(who ? `/api/personas/${who.id}` : "/api/personas", { method: "POST", body: JSON.stringify({ name: $id("character-name").value.trim(), traits: $id("character-look").value.trim(), marks: "", wardrobe: $id("character-wear").value.trim() }) });
              await api(`/api/personas/${c.id}/photo`, { method: "POST", body: JSON.stringify({ url: take.media_url }) });
              round += 1;
              box.classList.add("hidden");
              editCharacter(null);
              await refreshCharacters();
              showToast(`${c.name} is saved with this face`, "ok");
              $id("character-name").focus();
            } catch (err) {
              pick.disabled = false;
              showToast(err.message, "error");
            }
          };
          tile.replaceChildren(pick, binButton(take.id, () => tile.remove()));
        } catch (err) {
          tile.replaceChildren(el("p", { className: "muted", textContent: err.message }));
        }
      }));
      if (mine === round) note.textContent = "Click the face you like. It is saved with the name and words above.";
    } catch (err) {
      box.classList.add("hidden");
      showToast(err.message, "error");
    } finally {
      go.disabled = false;
    }
  };
})();

// --- Social Creator: the app writes the details from one idea, for a photo set or for the whole month. ---
async function writePosts(button, note, brief, count, onPart) {
  const label = button.textContent, posts = [];
  button.disabled = true;
  try {
    while (posts.length < count) {
      note.textContent = `Writing ${posts.length + 1} of ${count}, about ${Math.ceil(((count - posts.length) * 13) / 60)} min left`;
      const { photos } = await api("/api/creator/plan-photos", { method: "POST", body: JSON.stringify({ brief, count: Math.min(4, count - posts.length), details: true, done: posts.map((p) => p.what) }) });
      if (!photos.length) throw new Error("The writer gave nothing back. Try again.");
      posts.push(...photos.slice(0, count - posts.length));
      onPart?.(posts);
    }
    note.textContent = "";
    return posts;
  } catch (err) {
    note.textContent = err.message;
    return null;
  } finally {
    button.disabled = false;
    button.textContent = label;
  }
}
function ideaRow(id, label, placeholder, action, extra = "") {
  const input = el("input", { type: "text", id, maxLength: 1000, placeholder });
  const go = el("button", { type: "button", className: "btn-secondary", textContent: action });
  const note = el("p", { className: "pro-help" });
  note.setAttribute("role", "status");
  const row = el("div", { className: "dock-group idea-row" }, el("label", { className: "dock-label", htmlFor: id, textContent: label }), el("div", { className: "row-gap" }, input, extra, go), note);
  return { row, input, go, note };
}
{
  const many = el("select", { ariaLabel: "How many photos" }, ...[1, 2, 4, 6, 9, 12].map((n) => new Option(`${n} photo${n > 1 ? "s" : ""}`, n)));
  many.value = "4";
  const a = ideaRow("creator-brief", "One idea, and the app writes the photos", "A rainy weekend in Lisbon with an old camera", "Write the details", many);
  $id("creator-own").prepend(a.row);
  a.go.onclick = async () => {
    if (!a.input.value.trim()) return a.input.focus();
    const area = $id("creator-ideas"), before = area.value.trim();
    await writePosts(a.go, a.note, a.input.value.trim(), Number(many.value), (posts) => {
      area.value = [before, ...posts.map((p) => ["what", "place", "outfit", "light", "face", "how"].map((k) => String(p[k] || "").trim().replace(/[.\n]+$/, "")).filter(Boolean).join(". "))].filter(Boolean).join("\n");
      area.dispatchEvent(new Event("input"));
    });
  };
  const m = ideaRow("creator-month-idea", "Your own idea for the month (optional)", "I open a small bakery, from empty shop to first customers", "Plan 30 days from this");
  $id("creator-autopilot-box").before(m.row);
  m.go.onclick = async () => {
    if (!activeCreatorId) return showToast("Make or pick a person first", "error");
    if (!m.input.value.trim()) return m.input.focus();
    if ($id("creator-calendar-grid").querySelector(".cal-card") && !confirm("Plan the month again? The days you have now are replaced. Photos already made stay.")) return;
    const who = activeCreatorId;
    const posts = await writePosts(m.go, m.note, m.input.value.trim(), 30);
    if (!posts) return;
    try {
      await api(`/api/creator/profiles/${who}/calendar`, { method: "POST", body: JSON.stringify({ pace: $id("creator-pace").value, posts }) });
      if (activeCreatorId === who) await loadCreatorProfile(who);
      showToast("30 days from your idea are ready", "ok");
    } catch (err) {
      showToast(err.message, "error");
    }
  };
}

// --- Back to automatic: the tested settings of the chosen quality, and nothing typed in. ---
for (const kind of ["photo", "video"]) {
  const box = document.querySelector(kind === "photo" ? "#view-photo details.adv-drawer .adv-body" : ".pro-box .adv-body");
  if (!box) continue;
  box.prepend(el("button", { type: "button", className: "btn-secondary btn-sm pro-auto", textContent: "Back to automatic", onclick: () => {
    for (const id of kind === "photo" ? ["photo-neg-input", "photo-seed-input", "photo-recipe"] : ["quick-recipe"]) if ($id(id)) $id(id).value = "";
    const list = qualityChoices[kind];
    const q = list.find((x) => x.id === localStorage.getItem(`mf-quality-${kind}`)) || list.find((x) => x.id === (kind === "photo" ? "best" : "preview")) || list[0];
    if (q) setQuality(kind, q);
    else $id(`${kind}-model`).value = "auto";
    drawQuality(kind);
    showToast("The app chooses again", "ok");
  } }));
}

// --- Drawers stay open or closed the way they were left. ---
document.querySelectorAll("details.adv-drawer").forEach((d, i) => {
  const key = `mf-open-${d.id || `${d.closest(".view")?.id}-${i}`}`;
  if (localStorage.getItem(key)) d.open = localStorage.getItem(key) === "1";
  d.addEventListener("toggle", () => localStorage.setItem(key, d.open ? "1" : "0"));
});
