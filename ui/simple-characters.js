// Simple page "Characters": my characters, character sheet, place sheet, scene picture, training photos.
// See simple.js for the building blocks. Sheets are worked out by /api/sheets/compile and made with /api/quick-create,
// because that one also takes saved people (so the face is right) and the Quick / Best setting.
(() => {
  const post = (url, body = {}) => api(url, { method: "POST", body: JSON.stringify(body) });
  const plural = (n, one) => `${n} ${one}${n === 1 ? "" : "s"}`;
  const lookOf = (c) => [c.traits, c.marks].filter(Boolean).join(", ");
  const link = (text, onclick, label) => {
    const b = textButton(text, onclick, "sc-link");
    if (label) b.setAttribute("aria-label", label);
    return b;
  };
  const field = (tag, props) => el(tag, { ...(tag === "input" ? { type: "text" } : {}), ...props });
  const note = () => Object.assign(hint(), { role: "status" });
  const proLink = (kind) => link("All settings (Pro)", () => {
    document.querySelector(`#asset-kind-pills [data-kind="${kind}"]`).click();
    setPro(true);
  });

  // Redraw without losing the keyboard's place.
  function redraw(box, draw) {
    const nodes = () => [...box.querySelectorAll("button, a, input")];
    const at = box.contains(document.activeElement) ? nodes().indexOf(document.activeElement) : -1;
    draw();
    if (at >= 0) (nodes()[at] || nodes().at(-1))?.focus();
  }

  const jobNow = (id) => api(`/api/jobs/${id}`).catch(() => null);
  // panel.follow stops at the first failure; the other jobs of a batch still run, so keep following those.
  // Returns "" when all went well, or a sentence for the page.
  async function followAll(panel, jobs, onDone, what) {
    let left = jobs, why = "", stopped = false;
    while (left.length && !(await panel.follow(left, onDone, what))) {
      const now = await Promise.all(left.map((j) => jobNow(j.id)));
      why ||= now.find((j) => j?.state === "failed")?.error || "";
      stopped ||= now.some((j) => j?.state === "cancelled");
      left = left.filter((_, i) => ["queued", "running"].includes(now[i]?.state));
    }
    if (why) return `${jobs.length > 1 ? "Not all of them worked" : "That did not work"}: ${why.slice(0, 200).replace(/\.?$/, ".")} Nothing is lost. Press the button to try again.`;
    return stopped ? "Stopped. Nothing is lost. Press the button to go on." : "";
  }

  // Runs work() with the button off, and says on the page what went wrong.
  async function busy(button, say, work) {
    if (button.disabled) return;
    button.disabled = true;
    say.textContent = "";
    try {
      say.textContent = (await work()) || "";
    } catch (err) {
      say.textContent = `${err.message.replace(/\.?$/, ".")} Your words are still here.`;
      showToast(err.message, "error");
    } finally {
      button.disabled = false;
    }
  }

  function about(n, { person, best, size = 1 } = {}) {
    const q = qualityChoices.photo.find((x) => x.id === (person || !best ? "fast" : "best")) || qualityChoices.photo[0];
    if (!q) return "No photo model is ready yet. Open Models to add one.";
    const secs = (q.seconds[0] + (person ? 3 : 0)) * n * Math.max(1, size) + 10;
    return `About ${secs < 90 ? `${Math.ceil(secs / 5) * 5} seconds` : plural(Math.round(secs / 60), "minute")} on an RTX 4080.`;
  }

  const bringUp = (panel) => innerWidth <= 1040 && panel.scrollIntoView({ block: "start" });

  function useIn(where, c) {
    chosenPeople[where].clear();
    chosenPeople[where].add(c.id);
    if (where === "quick") setVideoMode("t2v");
    else {
      selectedEditPhoto = null;
      drawFramePhoto("edit");
    }
    drawPeoplePicker(where);
    switchView(where);
  }
  function changeInPhoto(url) {
    selectedEditPhoto = url;
    drawFramePhoto("edit");
    switchView("photo");
  }

  // The film that is open on the Pro film pages, or a new one.
  async function addToFilm(send) {
    if (!activeProjectId) activeProjectId = (await post("/api/projects", { name: "My Film" })).id;
    const film = activeProjectId;
    await send(film);
    const { projects } = await api("/api/projects");
    showToast(`Added to the film "${projects.find((p) => p.id === film)?.name || "My Film"}"`, "ok");
    await refreshProjects();
    await selectProject(film);
  }

  // Several buttons can be lit. .value is the list of lit ones, plus the user's own words.
  function manyRow(label, options, value, own, onPick) {
    let lit = new Set(value);
    const words = field("input", { maxLength: 200, className: "hidden", placeholder: own, oninput: () => onPick() });
    words.setAttribute("aria-label", `${label} in your own words`);
    const row = el("div", { className: "choices", role: "group", ariaLabel: label });
    const box = el("div", { className: "choice-box" }, row, words);
    const light = () => {
      for (const b of row.children) {
        b.classList.toggle("active", lit.has(b.dataset.v));
        b.setAttribute("aria-pressed", String(lit.has(b.dataset.v)));
      }
      words.classList.toggle("hidden", !lit.has("__own"));
    };
    for (const [v, text] of [...options.map((o) => [o.v, o.text]), ["__own", "My own words"]]) {
      const b = textButton(text, () => {
        lit.has(v) ? lit.delete(v) : lit.add(v);
        light();
        if (v === "__own" && lit.has(v)) words.focus();
        onPick();
      }, "choice");
      b.dataset.v = v;
      row.append(b);
    }
    Object.defineProperty(box, "value", {
      get: () => [...options.map((o) => o.v).filter((v) => lit.has(v)), ...(lit.has("__own") && words.value.trim() ? [words.value.trim()] : [])],
      set: (v) => { lit = new Set(v); light(); },
    });
    light();
    return box;
  }

  // Finished pictures of one tab, newest first. extra(item) gives the buttons only this tab has.
  function gallery(panel, extra) {
    const shown = [];
    const draw = (i = 0) => {
      const now = shown[i];
      if (!now) return panel.show();
      const url = now.take.media_url;
      const big = el("button", { type: "button", className: "s-big", title: "See it large", onclick: () => openLightbox(url) }, el("img", { src: url, alt: now.words || "Your picture" }));
      const strip = shown.length > 1 ? el("div", { className: "s-strip" }, ...shown.slice(0, 12).map((x, k) => {
        const b = textButton("", () => { draw(k); panel.querySelectorAll(".s-strip button")[k]?.focus(); }, k === i ? "active" : "");
        b.append(el("img", { src: x.take.media_url, alt: `Picture ${k + 1}` }));
        return b;
      })) : "";
      panel.show(big, actionRow(
        ...extra(now),
        textButton("Make it move", () => { setStartFrame(url, now.words); switchView("quick"); }),
        textButton("Change it in Photo", () => changeInPhoto(url)),
        saveLink(url),
        textButton("Delete", async () => {
          if (!(await askDelete([now.take.id]))) return;
          shown.splice(shown.indexOf(now), 1);
          draw();
          (panel.querySelector(".s-big") || panel).focus();
        }, "btn-secondary danger-text")), strip);
    };
    panel.tabIndex = -1;
    return { add(item) { shown.unshift(item); draw(); } };
  }

  // One sheet or scene picture. ask: what /api/sheets/compile takes. people: ids of saved people.
  async function makePicture(panel, ask, people, quality, onTake) {
    const plan = await post("/api/sheets/compile", ask);
    const res = await post("/api/quick-create", {
      task: "t2i", prompt: plan.prompt, style: "", resolution: "custom", width: plan.width, height: plan.height, quality,
      characters: people.length ? people : null, project_name: "Asset Sheets",
    });
    bringUp(panel);
    return followAll(panel, [{ ...res.job, project_id: res.project_id }], (take) => take?.media_url && onTake(take, plan), "the picture");
  }
  const once = (text, work) => textButton(text, async (e) => {
    const b = e.currentTarget;
    b.disabled = true;
    try {
      await work();
      b.textContent = "Done ✓";
    } catch (err) {
      b.disabled = false;
      showToast(err.message, "error");
    }
  });

  const qualityRow = (onPick) => choiceRow("Quality", [{ v: "fast", text: "Quick" }, { v: "best", text: "Best" }], "best", onPick);
  const sizeRow = (onPick) => choiceRow("Size", [{ v: "768", text: "Normal" }, { v: "1120", text: "Large" }], "1120", onPick);

  // --- 1. My characters ---
  const my = (() => {
    const name = field("input", { maxLength: 60, placeholder: "Maya", autocomplete: "off" });
    const look = field("textarea", { rows: 3, maxLength: 400, placeholder: "Short black hair, brown eyes, round face, warm smile" });
    const wear = field("input", { maxLength: 200, placeholder: "Brown leather jacket" });
    const age = field("input", { type: "number", min: 1, max: 120, placeholder: "30" });
    const marks = field("input", { maxLength: 200, placeholder: "Small scar on the chin, freckles" });
    const body = choiceRow("Build and style", [{ v: "Editorial Neutral", text: "Neutral" }, { v: "Athletic", text: "Athletic" }, { v: "Casual Everyday", text: "Everyday" }, { v: "Business / Formal", text: "Business" }, { v: "Techwear / Street", text: "Street" }], "Editorial Neutral", null, "Tall and thin, always a bit scruffy");
    const word = field("input", { maxLength: 40, placeholder: "Made from the name if you leave it empty" });
    const onlyNew = el("div", { className: "sc-more" }, labelled("Build and style (for the full body and training photos)", body), labelled("Training word (the word that calls this person in other apps)", word));
    const more = el("details", { className: "sc-details" }, el("summary", { textContent: "Age, special marks and more (optional)" }),
      el("div", { className: "sc-more" }, el("div", { className: "dock-row-2" }, labelled("Age", age), labelled("Special marks", marks)), onlyNew));

    const panel = resultPanel("Three people who fit your words show up here. You pick the one you like.");
    panel.classList.add("sc-faces-panel");
    const say = note(), cost = hint(), under = el("div", { className: "sc-under" });
    const title = el("h2");
    const step1 = stepRow(1, "Describe the person");
    step1.querySelector("h2").replaceWith(title);
    const list = el("div", { className: "sc-people" });
    const total = el("h2");

    let editing = null; // the saved person in the form
    let faces = []; // [{ url, id }], id: the result it came from, none for the user's own photo
    let picked = null, waiting = 0, batch = [];

    const go = textButton("Show me 3 faces", showFaces, "btn-primary lg");
    const save = textButton("Save", () => busy(save, say, () => keep()), "btn-primary lg");
    const oneFace = textButton("Quick: make one face", () => {
      if (editing && !confirm(`Make a new photo of ${editing.name}? The face will be different from now on.`)) return;
      return busy(oneFace, say, () => keep(true));
    });
    const own = textButton("Use my own photo", () => valid() && pickPhoto((url) => {
      faces.unshift((picked = { url }));
      drawFaces();
      save.focus();
    }));
    const stop = link("Stop changing", () => { edit(null); name.focus(); });

    function valid(needLook) {
      const missing = !name.value.trim() ? [name, "Give the person a name first"] : needLook && !look.value.trim() ? [look, "Say what the person looks like first"] : !age.checkValidity() ? [age, "The age is a number from 1 to 120"] : null;
      if (!missing) return true;
      if (missing[0] === age) more.open = true;
      showToast(missing[1], "error");
      missing[0].focus();
      return false;
    }
    const fields = () => ({ name: name.value.trim(), traits: [age.value && `${age.value} years old`, look.value.trim()].filter(Boolean).join(", "), marks: marks.value.trim(), wardrobe: wear.value.trim() });

    async function showFaces() {
      if (!valid(true)) return;
      busy(go, say, async () => {
        const { name: n, traits, marks: m, wardrobe } = fields();
        const res = await post("/api/personas/faces", { name: n, traits, marks: m, wardrobe, count: 3 });
        const mine = (batch = res.jobs);
        waiting = mine.length;
        drawFaces();
        panel.scrollIntoView({ block: "nearest" });
        const why = await followAll(panel, mine.map((j) => ({ ...j, project_id: res.project_id })), (take) => {
          if (batch !== mine || !take?.media_url) return; // saved or left meanwhile
          waiting -= 1;
          faces.push({ url: take.media_url, id: take.id });
          drawFaces();
        }, "face");
        if (batch !== mine) return;
        waiting = 0;
        batch = [];
        drawFaces();
        return why;
      });
    }

    function drawFaces() {
      redraw(panel, () => {
        if (!faces.length && !waiting) return panel.show();
        const tiles = faces.map((f, i) => {
          const b = el("button", { type: "button", className: `sc-face${f === picked ? " active" : ""}`, ariaLabel: `Pick face ${i + 1}`, onclick: () => { picked = f; drawFaces(); } }, el("img", { src: f.url, alt: "" }));
          b.setAttribute("aria-pressed", String(f === picked));
          return b;
        });
        for (let i = 0; i < waiting; i++) tiles.push(el("div", { className: "sc-face sc-wait" }, el("span", { className: "spinner" }), el("span", { textContent: "Coming" })));
        const now = picked;
        panel.show(el("div", { className: "sc-faces", role: "group", ariaLabel: "Faces to pick from" }, ...tiles), now ? actionRow(
          textButton("See it large", () => openLightbox(now.url)), saveLink(now.url, "Save the picture"),
          now.id ? textButton("Delete", async () => {
            if (!(await askDelete([now.id]))) return;
            faces = faces.filter((f) => f !== now);
            picked = null;
            drawFaces();
            (panel.querySelector(".sc-face") || go).focus();
          }, "btn-secondary danger-text") : "") : hint(faces.length ? "Click the face you like." : ""));
      });
      drawButtons();
    }

    function drawButtons() {
      const who = name.value.trim() || "this person";
      title.textContent = editing ? `Change ${editing.name}` : "Describe the person";
      go.textContent = faces.length ? "Show 3 more" : editing ? "Show me 3 new faces" : "Show me 3 faces";
      const canSave = Boolean(editing || picked);
      go.className = canSave ? "btn-secondary" : "btn-primary lg";
      save.textContent = `Save ${who}`;
      save.classList.toggle("hidden", !canSave);
      oneFace.textContent = editing ? "Make one new face" : "Quick: make one face";
      stop.classList.toggle("hidden", !editing);
      onlyNew.classList.toggle("hidden", Boolean(editing)); // the engine sets these once, when the person is made
      cost.textContent = about(3, { best: true });
    }

    async function keep(makeFace) {
      if (!valid(makeFace)) return;
      const isNew = !editing;
      const c = await post(editing ? `/api/personas/${editing.id}` : "/api/personas", { ...fields(), ...(isNew ? { body_preset: body.value || "Editorial Neutral", trigger_word: word.value.trim() } : {}) });
      editing = c; // if the photo fails now, trying again must not make a second person
      if (picked && !makeFace) await post(`/api/personas/${c.id}/photo`, { url: picked.url });
      const others = faces.filter((f) => f !== picked && f.id).map((f) => f.id);
      edit(null);
      await refreshCharacters();
      const saved = characters.find((x) => x.id === c.id) || c;
      const done = el("p", { textContent: `${saved.name} is saved.${makeFace ? " The face is being made, you see it under Your people." : ""}` });
      if (makeFace) portrait(saved).then(() => (done.textContent = `${saved.name} is saved.`));
      const box = el("div", { className: "sc-saved" }, done,
        actionRow(textButton("Use in a photo", () => useIn("photo", saved)), textButton("Use in a video", () => useIn("quick", saved)),
          others.length ? textButton(others.length === 1 ? "Delete the other face" : `Delete the ${others.length} other faces`, async (e) => {
            const b = e.currentTarget;
            if (!(await askDelete(others))) return;
            b.remove();
            name.focus();
          }, "btn-secondary danger-text") : ""));
      panel.show(box);
      box.querySelector("button").focus({ preventScroll: true });
      box.scrollIntoView({ block: "center" });
    }

    function edit(c) {
      for (const j of batch) post(`/api/jobs/${j.id}/cancel`).catch(() => {}); // nobody is waiting for these faces any more
      editing = c;
      faces = [];
      batch = [];
      picked = null;
      waiting = 0;
      const [, years, rest] = (c?.traits || "").match(/^(\d{1,3}) years old,?\s*(.*)$/s) || [null, "", c?.traits || ""];
      name.value = c?.name || "";
      age.value = years;
      look.value = rest;
      marks.value = c?.marks || "";
      wear.value = c?.wardrobe || "";
      word.value = "";
      body.value = "Editorial Neutral";
      more.open = Boolean(c && (years || c.marks));
      say.textContent = "";
      drawFaces();
    }

    async function portrait(c) {
      const work = makePortrait(c); // shared with the Pro page: shows the toast and refreshes everybody
      drawPeople();
      await work;
      drawPeople();
    }

    function drawPeople() {
      total.textContent = characters.length ? `Your people (${characters.length})` : "Your people";
      redraw(list, () => list.replaceChildren(...(characters.length ? characters.map((c) => {
        const making = portraitsInWork.has(c.id);
        const top = making ? el("div", { className: "sc-photo" }, el("span", { className: "spinner" }), el("span", { textContent: "Making the face" }))
          : c.face_url ? el("button", { type: "button", className: "sc-photo", ariaLabel: `See ${c.name} large`, onclick: () => openLightbox(c.face_url) }, facePicture(c, ""))
          : el("div", { className: "sc-photo" }, el("span", { className: "sc-letter", textContent: c.name.slice(0, 1).toUpperCase(), ariaHidden: "true" }), el("span", { textContent: "No face yet" }));
        const act = (text, fn, label) => link(text, fn, `${label}: ${c.name}`);
        const del = act("Delete", async () => (await removePerson(c)) && editing?.id === c.id && edit(null), "Delete");
        del.classList.add("danger-text");
        return el("article", { className: "sc-card" }, top, el("div", { className: "sc-text" },
          el("h3", { textContent: c.name, title: c.name }), el("p", { textContent: [lookOf(c), c.wardrobe].filter(Boolean).join(", ") || "No description" }),
          el("div", { className: "sc-links" },
            making || c.face_url ? "" : act("Make the face", () => portrait(c), "Make the face"),
            act("Photo", () => useIn("photo", c), "Use in a photo"), act("Video", () => useIn("quick", c), "Use in a video"),
            act("Sheet", () => { setTab("character"); sheet.pick(c.id); }, "Make a character sheet"),
            act("Change", () => { edit(c); name.focus(); title.scrollIntoView({ block: "center" }); }, "Change"), del)));
      }) : [el("p", { className: "s-empty", textContent: "Nobody yet. Describe a person, pick a face, and they show up here for every photo and video." })])));
    }

    const any = (a) => a[Math.floor(Math.random() * a.length)];
    const surprise = textButton("Surprise me", () => {
      name.value ||= any(["Iris", "Noah", "Zara", "Leo", "Mina", "Theo", "Sofia", "Kofi", "Elif", "Hugo"]);
      age.value = 22 + Math.floor(Math.random() * 45);
      look.value = `${any(["Short curly", "Long straight", "Shoulder-length wavy", "Tied back"])} ${any(["black", "dark brown", "red", "light blond", "grey"])} hair, ${any(["brown", "green", "blue", "hazel"])} eyes, ${any(["warm brown", "pale", "olive", "deep brown", "light tan"])} skin, ${any(["round face", "sharp cheekbones", "soft jaw", "full brows"])}`;
      wear.value = any(["Green wool coat", "White shirt", "Denim jacket", "Black turtleneck", "Yellow raincoat", "Grey knitted jumper"]);
      marks.value = any(["", "a few freckles", "small scar on the left brow", "round glasses"]);
      drawButtons();
    });
    name.oninput = drawButtons;
    name.onkeydown = look.onkeydown = wear.onkeydown = (e) => { if (e.key === "Enter" && (e.ctrlKey || e.target !== look)) { e.preventDefault(); (editing || picked ? save : go).click(); } };
    step1.querySelector(".step-body").append(labelled("Name", name), labelled("What they look like", look), improveButton(look, "person"), labelled("Usually wears", wear), more, el("div", { className: "s-start" }, surprise, own, stop));
    under.append(go, oneFace);
    const box = el("div", { className: "make-grid" }, el("div", { className: "steps-col long-form" }, step1, stepRow(2, "Pick the face you like", panel, under, cost), el("div", { className: "sc-save" }, save, say)),
      el("div", { className: "sc-side" }, total, list));
    edit(null);
    return { box, people: () => { drawButtons(); drawPeople(); }, start() { if (editing) edit(null); name.focus(); } };
  })();

  // --- 2 and 3. Sheets: one person or one place from several sides ---
  const SIDES = {
    character: {
      views: [["front", "Front"], ["left_side", "Left side"], ["right_side", "Right side"], ["back", "Back"], ["portrait", "Face"], ["left_portrait", "Face, turned"], ["expressions", "Three moods"], ["hands", "Hands"], ["footwear", "Shoes"]],
      sets: [["turn", "Turn around", ["front", "left_side", "back"]], ["face", "Face and body", ["portrait", "front", "left_side", "back"]], ["all", "Most detail", ["portrait", "left_portrait", "front", "left_side", "back", "hands", "footwear"]]],
      own: "Sitting on a chair, seen from the front",
    },
    location: {
      views: [["establishing_wide", "Wide view"], ["mid_interior", "In the middle"], ["reverse_angle", "Looking back"], ["overhead_plan", "From above"], ["detail_texture", "Close details"], ["day_night", "At night"]],
      sets: [["three", "Three sides", ["establishing_wide", "mid_interior", "reverse_angle"]], ["light", "Day and night", ["establishing_wide", "detail_texture", "day_night"]], ["all", "Everything", ["establishing_wide", "mid_interior", "reverse_angle", "overhead_plan", "detail_texture", "day_night"]]],
      own: "Seen from outside through the window",
    },
  };
  // One view of our own: the engine has no "right side" but draws any words it gets.
  const EXTRA = { right_side: "full-body right side profile view" };

  function sidesPicker(kind, onPick) {
    const { views, sets, own } = SIDES[kind];
    const set = choiceRow("Ready-made sets", sets.map(([v, text]) => ({ v, text })), sets[0][0], (v) => { many.value = sets.find((s) => s[0] === v)[2]; onPick(); });
    const many = manyRow("Views", views.map(([v, text]) => ({ v, text })), sets[0][2], own, () => {
      const now = many.value.join();
      set.value = sets.find((s) => views.map((v) => v[0]).filter((v) => s[2].includes(v)).join() === now)?.[0] || "";
      onPick();
    });
    return { nodes: [labelled("Quick pick", set), labelled("Views", many)], get value() { return many.value; } };
  }
  // The same sum the engine does, only to guess the time.
  const sheetSize = (kind, n, h) => {
    const cols = n <= 4 ? n : n <= 6 ? 3 : Math.ceil(n / 2);
    return (Math.min(3840, cols * h * (kind === "character" ? 0.56 : 1.15)) * (n <= 4 ? h : h * 1.15)) / 2.07e6;
  };

  function sheetTab(kind, { step1, subject, people = () => [], extra, words, button, empty }) {
    const panel = resultPanel(empty);
    const results = gallery(panel, extra);
    const eta = hint(), say = note();
    const drawEta = () => {
      const n = sides.value.length, person = people().length > 0;
      eta.textContent = `${plural(n, "view")} in one picture. ${about(1, { person, best: quality.value === "best", size: sheetSize(kind, Math.max(1, n), Number(size.value)) })}${person ? " A saved person always uses the quick setting: it keeps the face best." : ""}`;
    };
    const sides = sidesPicker(kind, () => drawEta());
    const size = sizeRow(() => drawEta()), quality = qualityRow(() => drawEta());
    const go = textButton(button, () => {
      const whole = subject();
      if (!whole) return;
      const views = sides.value;
      if (!views.length) return showToast("Pick at least one view", "error");
      const item = { words: words(), about: whole };
      busy(go, say, () => makePicture(panel, { kind, subject: whole, views, panel_height: Number(size.value), part_prompts: EXTRA }, people(), quality.value, (take) => results.add({ ...item, take })));
    }, "btn-primary lg full");
    const box = el("div", { className: "make-grid" }, el("div", { className: "steps-col long-form" }, step1,
      stepRow(2, "Which views?", ...sides.nodes), stepRow(3, "Size and quality", el("div", { className: "dock-row-2" }, labelled("Size", size), labelled("Quality", quality))),
      el("div", {}, go, eta, say, proLink(kind))), panel);
    return { box, panel, drawEta };
  }

  const sheet = (() => {
    const chosen = new Set();
    const words = field("textarea", { rows: 3, maxLength: 1000 });
    const label = el("span", { className: "dock-label" });
    const person = () => characters.find((c) => chosen.has(c.id));
    const drawLabel = () => {
      label.textContent = person() ? "Other clothes for this sheet (optional)" : "Or describe somebody new";
      words.placeholder = person() ? person().wardrobe || "Red winter coat and brown boots" : "Courier in a short teal jacket, silver bob hair, heavy black boots";
    };
    const row = peopleRow(chosen, { max: 1, onChange: () => { drawLabel(); tab.drawEta(); } });
    const tab = sheetTab("character", {
      step1: stepRow(1, "Whose sheet?", row, el("label", { className: "s-field" }, label, words), improveButton(words, () => (person() ? "clothes" : "outfit"))),
      people: () => [...chosen],
      words: () => person()?.name || words.value.trim(),
      subject() {
        const c = person(), own = words.value.trim();
        if (c) return [c.name, lookOf(c), own || c.wardrobe ? `wearing ${own || c.wardrobe}` : ""].filter(Boolean).join(", ");
        if (own) return own;
        showToast("Pick a person, or describe somebody new", "error");
        words.focus();
      },
      extra: (item) => [once("Add to my film", () => addToFilm((film) => post(`/api/projects/${film}/bible`, { kind: "character", name: item.about.split(",")[0].slice(0, 32).trim(), description: item.about, ref_media: item.take.media_url })))],
      button: "Make the character sheet",
      empty: "One person from several sides, in one picture. It shows up here.",
    });
    const people = () => { row.draw(); drawLabel(); tab.drawEta(); };
    return { box: tab.box, people, pick(id) { chosen.clear(); chosen.add(id); people(); row.querySelector(".active")?.focus(); } };
  })();

  // --- Places. The engine keeps places in a film, and puts every place of a film into all its pictures.
  // So the kept ones get a film of their own; "Persona: " keeps it out of the film list on the Pro pages.
  const PLACES = "Persona: Places";
  let places = [];
  async function loadPlaces() {
    const { projects } = await api("/api/projects");
    const home = projects.find((p) => p.name === PLACES)?.id;
    const ids = [home, activeProjectId].filter((x, i, all) => x && all.indexOf(x) === i);
    const lists = await Promise.all(ids.map((id) => api(`/api/projects/${id}/bible`).then((r) => r.entries.map((e) => ({ ...e, mine: id === home })), () => [])));
    places = lists.flat().filter((e) => e.kind === "location");
    drawPlaces();
  }
  let drawPlaces = () => {};

  const place = (() => {
    const name = field("input", { maxLength: 60, placeholder: "Lena's kitchen" });
    const words = field("textarea", { rows: 4, maxLength: 1000, placeholder: "Small old kitchen, wooden shelves, copper pots, one big window, morning light" });
    const nameOf = (item) => item.name || item.about.split(",")[0].slice(0, 40).trim();
    const tab = sheetTab("location", {
      step1: stepRow(1, "Which place?", labelled("Name", name), labelled("What it looks like", words), improveButton(words, "place")),
      words: () => words.value.trim(),
      subject() {
        if (words.value.trim()) return words.value.trim();
        showToast("Say what the place looks like first", "error");
        words.focus();
      },
      extra(item) {
        item.name ??= name.value.trim();
        const entry = () => ({ kind: "location", name: nameOf(item), description: item.about, ref_media: item.take.media_url });
        return [once("Keep this place", async () => {
          const { projects } = await api("/api/projects");
          const home = projects.find((p) => p.name === PLACES) || (await post("/api/projects", { name: PLACES, description: "Places kept on the Characters page." }));
          await post(`/api/projects/${home.id}/bible`, entry());
          await loadPlaces();
          showToast(`${nameOf(item)} is kept. You can pick it under Scene picture.`, "ok");
        }), once("Add to my film", () => addToFilm((film) => post(`/api/projects/${film}/bible`, entry())))];
      },
      button: "Make the place sheet",
      empty: "One place from several sides, in one picture. It shows up here.",
    });
    const list = el("div", { className: "sc-places" });
    const side = el("div", { className: "sc-placebox hidden" }, el("h2", { textContent: "Your places" }), hint("Pick one under Scene picture. The app draws it again from your words, so small things can differ."), list);
    const box = el("div", { className: "long-form" }, tab.box, side);
    function draw() {
      const mine = places.filter((p) => p.mine);
      side.classList.toggle("hidden", !mine.length);
      redraw(list, () => list.replaceChildren(...mine.map((p) => {
        const pic = p.ref_media ? el("button", { type: "button", className: "sc-photo", ariaLabel: `See ${p.name} large`, onclick: () => openLightbox(p.ref_media) }, el("img", { src: p.ref_media, alt: "", loading: "lazy", onerror: () => pic.replaceWith(el("div", { className: "sc-photo", textContent: "Picture deleted" })) }))
          : el("div", { className: "sc-photo", textContent: "No picture" });
        const del = link("Delete", async () => {
          if (!confirm(`Delete the place ${p.name}? Its picture stays on the Home page.`)) return;
          try {
            await api(`/api/bible/${p.id}`, { method: "DELETE" });
            await loadPlaces();
          } catch (err) {
            showToast(err.message, "error");
          }
        }, `Delete ${p.name}`);
        del.classList.add("danger-text");
        return el("article", { className: "sc-card" }, pic, el("div", { className: "sc-text" }, el("h3", { textContent: p.name, title: p.name }), el("p", { textContent: p.description }),
          el("div", { className: "sc-links" }, link("Use in a scene", () => { setTab("scene"); scene.pickPlace(p.id); }, `Use ${p.name} in a scene`), del)));
      })));
    }
    return { box, draw, show: () => tab.drawEta() };
  })();

  // --- 4. Scene picture ---
  const scene = (() => {
    const chosen = new Set();
    const words = field("textarea", { rows: 4, maxLength: 2000, placeholder: "Lena opens a drawer and finds an old letter" });
    const panel = resultPanel("Your scene shows up here.");
    const eta = hint(), say = note();
    const row = peopleRow(chosen, { onChange: () => drawEta() });
    const where = el("div");
    let spot;
    const drawWhere = () => {
      if (where.contains(document.activeElement) && document.activeElement.tagName === "INPUT") return; // never take away what is being written
      let was = spot?.value || "";
      if (was.startsWith("bib_") && !places.some((p) => p.id === was)) was = ""; // that place was deleted
      spot = choiceRow("Where", [{ v: "", text: "Not a saved place" }, ...places.map((p) => ({ v: p.id, text: p.name }))], was, null, "Empty train station at night, wet floor");
      redraw(where, () => where.replaceChildren(spot));
    };
    const camera = choiceRow("Camera", [{ v: "wide", text: "Wide" }, { v: "medium", text: "Waist up" }, { v: "close_up", text: "Close up" }, { v: "over_shoulder", text: "Over the shoulder" }, { v: "low_angle", text: "From below" }, { v: "dutch", text: "Tilted" }], "medium", null, "From the ceiling, looking straight down");
    const light = choiceRow("Light", [{ v: "Golden Hour", text: "Golden evening" }, { v: "Blue Hour", text: "Blue evening" }, { v: "Moody Rim", text: "Moody" }, { v: "Clean Studio", text: "Clean studio" }, { v: "Neon Rain", text: "Neon rain" }], "Golden Hour", null, "One candle, everything else dark");
    const mode = choiceRow("How many moments", [{ v: "single", text: "One picture" }, { v: "board-4", text: "Four moments in one picture" }], "single");
    const quality = qualityRow(() => drawEta());
    const drawEta = () => (eta.textContent = `${about(1, { person: chosen.size > 0, best: quality.value === "best" })}${chosen.size ? " Saved people always use the quick setting: it keeps the faces best." : ""}`);
    const results = gallery(panel, (item) => [once("Add to my film", () => addToFilm((film) => post(`/api/projects/${film}/shots`, { title: item.words.slice(0, 32), prompt: item.prompt, task: "i2v", duration_sec: 2, width: 640, height: 360 })))]);
    const go = textButton("Make the scene picture", () => {
      for (const [box, what] of [[camera, "the camera"], [light, "the light"]]) {
        if (box.value) continue;
        showToast(`Write your own words for ${what}, or pick a button`, "error");
        return box.querySelector("input").focus();
      }
      const text = words.value.trim();
      if (!text) {
        showToast("Say what happens first", "error");
        return words.focus();
      }
      const cast = characters.filter((c) => chosen.has(c.id));
      const spotted = places.find((p) => p.id === spot.value);
      const ask = {
        kind: "scene", subject: text, camera: camera.value, lighting: light.value, scene_mode: mode.value,
        character_desc: cast.map((c) => `${c.name}: ${[lookOf(c), c.wardrobe && `wearing ${c.wardrobe}`].filter(Boolean).join(", ")}`).join("; "),
        location_desc: spotted ? `${spotted.name}: ${spotted.description}` : spot.value,
      };
      busy(go, say, () => makePicture(panel, ask, [...chosen], quality.value, (take, plan) => results.add({ take, words: text, prompt: plan.prompt })));
    }, "btn-primary lg full");
    const box = el("div", { className: "make-grid" }, el("div", { className: "steps-col long-form" },
      stepRow(1, "Who and where?", row, labelled("Where", where), hint("Keep a place under Place sheet and you can pick it here.")),
      stepRow(2, "What happens?", words, improveButton(words, "photo", () => [...chosen])),
      stepRow(3, "Camera and light", labelled("Camera", camera), labelled("Light", light), el("div", { className: "dock-row-2" }, labelled("Pictures", mode), labelled("Quality", quality))),
      el("div", {}, go, eta, say, proLink("scene"))), panel);
    drawWhere();
    return { box, drawWhere, people: () => { row.draw(); drawEta(); }, pickPlace(id) { spot.value = id; where.querySelector(".active")?.focus(); } };
  })();
  drawPlaces = () => { place.draw(); scene.drawWhere(); };

  // --- 5. Training photos ---
  const training = (() => {
    const chosen = new Set();
    let person = null, working = false;
    const row = peopleRow(chosen, { max: 1, onChange: () => load() });
    const call = hint(), bases = el("div", { className: "sc-bases" }), say = note(), eta = hint(), doubles = hint();
    const count = choiceRow("How many photos", [{ v: "starter-4", text: "4", note: "quick test" }, { v: "lifestyle-8", text: "8", note: "daily life" }, { v: "editorial-12", text: "12", note: "best result" }], "editorial-12", () => draw());
    const own = field("textarea", { rows: 2, maxLength: 2000, placeholder: "Riding a bike in the rain\nCooking at home, laughing", oninput: () => draw() });
    const scenes = () => own.value.split("\n").map((x) => x.trim()).filter(Boolean);
    const howMany = () => ({ "starter-4": 4, "lifestyle-8": 8, "editorial-12": 12 })[count.value] + scenes().length;
    const panel = resultPanel("The training photos show up here. Then you leave out the bad ones.");
    const go = textButton("Make 12 photos", make, "btn-primary lg full");

    async function load() {
      const id = [...chosen][0];
      if (!id) {
        person = null;
        return draw();
      }
      const got = await api(`/api/personas/${id}`);
      if (chosen.has(id)) {
        person = got;
        draw();
        carryOn().catch((err) => showToast(err.message, "error"));
      }
    }
    const reload = (id) => (chosen.has(id) ? load() : undefined);

    // Photos still being made, also after the page was opened again.
    async function carryOn() {
      if (working || !person?.items.some((it) => !it.media_url)) return;
      const id = person.id, { jobs } = await api("/api/jobs");
      const open = jobs.filter((j) => ["queued", "running"].includes(j.state) && person?.items.some((it) => !it.media_url && it.job_id === j.id)).sort((a, b) => (a.created_at < b.created_at ? -1 : 1));
      if (open.length) say.textContent = (await work(id, open)) || "";
    }
    async function work(id, jobs, what = "photo") {
      if (working) return;
      working = go.disabled = true;
      draw();
      try {
        return await followAll(panel, jobs, () => reload(id), what);
      } finally {
        working = go.disabled = false;
        await refreshCharacters().catch(() => {}); // runs load() through people()
      }
    }

    async function step(what, label) {
      if (what === "face" && person.face_url && !confirm(`Make a new face for ${person.name}? The face will be different from now on.`)) return;
      busy(go, say, async () => {
        const res = await post(`/api/personas/${person.id}/step`, { step: what, quality: "best" });
        return work(res.persona_id, [{ id: res.job_id, project_id: res.project_id }], label);
      });
    }

    function make() {
      if (!person) {
        showToast("Pick a person first", "error");
        return row.querySelector("button")?.focus();
      }
      busy(go, say, async () => {
        const id = person.id;
        const res = await post(`/api/personas/${id}/dataset`, { pack_id: count.value, custom_scenes: scenes(), quality: "best" });
        bringUp(panel);
        return work(id, res.items.map((it) => ({ id: it.job_id })));
      });
    }

    const zip = textButton("Save as .zip", async () => {
      zip.disabled = true;
      try {
        const res = await post(`/api/personas/${person.id}/export`);
        const a = saveLink(res.zip_url, `Save it again (${plural(res.image_count, "photo")}, ${(res.bytes / 1048576).toFixed(1)} MB)`);
        zipBox.replaceChildren(zip, a);
        a.click();
        showToast(`${plural(res.image_count, "photo")} with their descriptions are in the .zip`, "ok");
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        zip.disabled = false;
        zip.focus();
      }
    });
    const zipBox = actionRow(zip);
    let zipFor = "";

    function draw() {
      const n = howMany();
      go.textContent = `Make ${plural(n, "photo")}`;
      eta.textContent = about(n, { person: true });
      const items = (person?.items || []).filter((it) => it.media_url); // one without a picture was stopped, or is still coming
      doubles.textContent = items.length ? "More photos of the same scenes come out differently from the ones you have." : "";
      call.textContent = person ? `In a training app, the word "${person.trigger_word}" calls ${person.name}.` : "";
      redraw(bases, () => bases.replaceChildren(...[["face", "Face"], ["body", "Full body"], ["sheet", "Sheet"]].map(([key, text]) => {
        const url = person?.[`${key}_url`];
        const pic = url ? el("button", { type: "button", className: "sc-photo", ariaLabel: `See ${text.toLowerCase()} large`, onclick: () => openLightbox(url) }, el("img", { src: url, alt: "" })) : el("div", { className: "sc-photo", textContent: "Not made" });
        const again = link(url ? "Make again" : "Make it", () => step(key, text.toLowerCase()), `${url ? "Make again" : "Make"}: ${text}`);
        again.disabled = !person || working;
        return el("article", { className: "sc-card" }, pic, el("div", { className: "sc-text" }, el("h3", { textContent: text }),
          el("div", { className: "sc-links" }, again, url ? el("a", { className: "sc-link", href: url, download: "", textContent: "Save", ariaLabel: `Save: ${text}` }) : "")));
      })));
      if (!items.length) return panel.show();
      const kept = items.filter((it) => it.kept).length;
      zip.disabled = !kept;
      const key = person.id + items.map((it) => it.id + it.kept).join(); // the finished .zip belongs to exactly these photos
      if (key !== zipFor) zipBox.replaceChildren(zip);
      zipFor = key;
      redraw(panel, () => panel.show(
        el("div", {}, el("h2", { textContent: `${kept} of ${plural(items.length, "photo")} will be used` }), hint("Leave out every photo where the face looks wrong.")), zipBox,
        el("div", { className: "sc-shots" }, ...items.map((it) => {
          const keep = textButton(it.kept ? "Leave out" : "Use again", async () => {
            try {
              await post(`/api/dataset-items/${it.id}/keep`, { kept: !it.kept });
              it.kept = it.kept ? 0 : 1;
              draw();
            } catch (err) {
              showToast(err.message, "error");
            }
          });
          const del = textButton("Delete", async () => {
            if (!(await askDelete([it.media_url]))) return;
            await reload(person.id);
            (panel.querySelector(".sc-shots button") || go).focus();
          }, "btn-secondary danger-text");
          return el("article", { className: `sc-card${it.kept ? "" : " sc-out"}` },
            el("button", { type: "button", className: "sc-photo", ariaLabel: `See ${it.label} large`, onclick: () => openLightbox(it.media_url) }, el("img", { src: it.media_url, alt: "", loading: "lazy" })),
            el("div", { className: "sc-text" }, el("h3", { textContent: it.label }), el("p", { textContent: it.caption, title: it.caption }), el("div", { className: "sc-links" }, keep, saveLink(it.media_url), del)));
        }))));
    }

    const box = el("div", { className: "make-grid" }, el("div", { className: "steps-col long-form" },
      stepRow(1, "Who do you want to train?", hint("Training photos teach a picture model this one person, so other apps can draw them too. This app does not need them: a saved person already works here."), row, call),
      stepRow(2, "The pictures it starts from", bases, hint("All training photos are made from the face. The full body and the sheet are for you, to check the look.")),
      stepRow(3, "How many training photos?", count, labelled("Scenes of your own, one on each line (optional)", own), improveButton(own, "lines"), doubles),
      el("div", {}, go, eta, say, proLink("persona"))), panel);
    return {
      box,
      people() {
        if (!chosen.size && characters.length) chosen.add(characters[0].id);
        row.draw();
        return load();
      },
    };
  })();

  // --- The page ---
  const tabs = { library: my, character: sheet, location: place, scene, persona: training };
  let tab = "library";
  const pick = choiceRow("Part of this page", [{ v: "library", text: "My characters" }, { v: "character", text: "Character sheet" }, { v: "location", text: "Place sheet" }, { v: "scene", text: "Scene picture" }, { v: "persona", text: "Training photos" }], tab, (v) => setTab(v));
  function setTab(v) {
    tab = v;
    pick.value = v;
    for (const [k, t] of Object.entries(tabs)) t.box.classList.toggle("hidden", k !== v);
    people();
  }
  const people = () => Promise.resolve((tabs[tab].people || tabs[tab].show)()).catch((err) => showToast(err.message, "error"));

  simplePage("assets", "Characters", "Make a person or a place once. Then use it on any page and it stays the same.", {
    show() {
      people();
      loadPlaces().catch((err) => showToast(err.message, "error"));
    },
    people,
    newPerson() {
      setTab("library");
      my.start();
    },
  }, pick, ...Object.values(tabs).map((t) => t.box));
  for (const [k, t] of Object.entries(tabs)) t.box.classList.toggle("hidden", k !== tab);
})();
