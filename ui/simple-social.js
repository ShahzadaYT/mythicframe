// Simple page "Social Creator". See simple.js for the building blocks.
// A creator (engine: creator profile) belongs to a saved person and holds their photos (day_num 0) and their 30 days.
(() => {
  const KEY = "mf-social", MAX = 12, PER_PHOTO = 13; // seconds the writer needs for one planned photo on the processor
  const PARTS = ["what", "place", "outfit", "light", "face", "how", "caption"];
  // The unfinished idea and plan. Kept in the browser, so leaving the page loses nothing.
  const draft = { tab: "photos", who: null, sets: {}, way: "idea", idea: "", count: 4, posts: [], style: "phone", shape: "feed-4x5", pack: "daily-trio", set: {}, monthIdea: "", pace: "steady", month: [], week: "1" };
  try { Object.assign(draft, JSON.parse(localStorage.getItem(KEY) || "{}")); } catch {}
  const keep = () => { try { localStorage.setItem(KEY, JSON.stringify(draft)); } catch {} };
  const chosen = new Set();
  let prof = null, meta = null, loading = 0, day = null, filter = "all", big = null, rules = { rules: [], runs: [] };
  const making = new Set(); // jobs in work
  const person = () => characters.find((c) => chosen.has(c.id));
  const send = (url, body = {}) => api(url, { method: "POST", body: JSON.stringify(body) });
  const seconds = (s) => (s < 90 ? `${Math.max(5, Math.ceil(s / 5) * 5)} seconds` : `${Math.round(s / 60)} minutes`);
  const list = (text) => text.split(/[,\n]/).map((x) => x.trim()).filter(Boolean);
  const narrow = () => innerWidth <= 1040;

  // Fixed suggestions under a text field: pick one or write your own words.
  const lists = el("div", { hidden: true });
  const setList = (id, items) => { (document.getElementById(id) || lists.appendChild(el("datalist", { id }))).replaceChildren(...items.map((v) => el("option", { value: v }))); };
  function field(label, value, onInput, { rows, suggest, ...props } = {}) {
    const input = el(rows ? "textarea" : "input", { ...(rows ? { rows } : { type: "text" }), maxLength: 600, autocomplete: "off", ...props, value: value ?? "" });
    if (suggest) input.setAttribute("list", suggest);
    if (onInput) input.oninput = () => onInput(input.value);
    return Object.assign(labelled(label, input), { input });
  }
  // Draw again without losing the place of the keyboard. Buttons that come back carry the same data-k.
  function redraw(box, ...nodes) {
    const k = box.contains(document.activeElement) && document.activeElement.dataset.k;
    box.replaceChildren(...nodes);
    if (k) (box.querySelector(`[data-k="${CSS.escape(k)}"]`) || box.querySelector("button"))?.focus({ preventScroll: true });
  }
  const keyed = (node, k) => { node.dataset.k = k; return node; };
  function downloadText(text, type, name) {
    const url = URL.createObjectURL(new Blob([text], { type }));
    el("a", { href: url, download: name }).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function needPerson() {
    if (person()) return true;
    showToast("Pick who posts first", "error");
    who.querySelector("button").focus();
  }

  // --- The creator behind the picked person ---
  async function load() {
    const mine = ++loading, c = person();
    if (!c) prof = null;
    else {
      const all = (await api("/api/creator/profiles")).profiles.filter((p) => p.persona_id === c.id);
      const pick = all.find((p) => p.id === draft.sets[c.id]) || all.sort((a, b) => b.item_count - a.item_count)[0];
      const full = pick ? await api(`/api/creator/profiles/${pick.id}`) : null;
      if (mine !== loading) return;
      prof = full;
      if (prof) activeCreatorId = prof.id; // Pro opens on the same person
      several.classList.toggle("hidden", all.length < 2);
      if (all.length > 1) {
        const sel = el("select", {}, ...all.map((p) => new Option(`${p.niche}, ${p.item_count} photos and days`, p.id)));
        sel.value = pick.id;
        sel.onchange = () => { draft.sets[c.id] = sel.value; keep(); formFor = null; load().then(() => several.querySelector("select")?.focus()); };
        several.replaceChildren(labelled(`${c.name} has ${all.length} sets of photos`, sel));
      }
    }
    if (!c) several.classList.add("hidden");
    drawGallery();
    drawMonth();
    drawPilot();
    if (formFor !== (c?.id || "")) fillForm();
    drawFace();
    resume();
  }
  const reload = async () => {
    const id = prof?.id, mine = loading;
    if (!id) return;
    const full = await api(`/api/creator/profiles/${id}`);
    if (mine !== loading || prof?.id !== id) return;
    prof = full;
    drawGallery();
    drawMonth();
    drawPilot();
  };
  // A saved person becomes a creator the first time something is made with them.
  async function ensure() {
    if (prof) return prof;
    const c = person();
    const made = await send("/api/creator/profiles", { persona_id: c.id, name: c.name, ...(formFor === c.id ? world() : { age: ageOf(c) }) });
    if (person()?.id === c.id) await load();
    return made;
  }

  // Follow jobs of this page until all are finished. One that fails does not stop the others.
  let following = false;
  async function follow(panel, jobs, note) {
    jobs.forEach((j) => making.add(j.id));
    if (following) return; // resume() picks these up afterwards
    following = true;
    note.textContent = "";
    let bad = 0, why = "", left = jobs;
    try {
      while (left.length) {
        await panel.follow(left, () => reload().catch(() => {}));
        const now = await Promise.all(left.map((j) => api(`/api/jobs/${j.id}`).catch(() => null)));
        for (const j of now) if (j?.state === "failed") { bad++; why = j.error || ""; }
        const ended = left.filter((j, i) => !["queued", "running"].includes(now[i]?.state));
        ended.forEach((j) => making.delete(j.id));
        left = left.filter((j) => !ended.includes(j));
      }
      if (bad) note.textContent = `${bad === 1 ? "One photo" : `${bad} photos`} did not work. ${why ? `The reason: ${why} ` : ""}Your words are still here: press the button again.`;
    } finally {
      following = false;
      await reload().catch(() => {});
      resume();
    }
  }
  // Photos that were in work when the page was opened, or that were added during another run.
  async function resume() {
    if (following || !prof) return;
    const open = prof.items.filter((it) => it.job_id && (!it.media_url || making.has(it.job_id)));
    if (!open.length) return;
    const { jobs } = await api("/api/jobs");
    const busy = new Set(jobs.filter((j) => ["queued", "running"].includes(j.state)).map((j) => j.id));
    const mine = open.filter((it) => busy.has(it.job_id));
    for (const it of open) if (!busy.has(it.job_id)) making.delete(it.job_id);
    if (!mine.length || following) return;
    const days = mine[0].day_num > 0;
    follow(days ? monthRun : gallery, mine.filter((it) => (it.day_num > 0) === days).map((it) => ({ id: it.job_id })), days ? monthNote : galleryNote);
    drawGallery();
    drawMonth();
  }

  // --- The writer: details for photos, a few at a time, with Stop. What is done stays when one part fails. ---
  let planning = false;
  async function plan({ box, brief, parts, done, words, onPart }) {
    if (planning) return showToast("The writer is still busy with the other plan", "error");
    planning = true;
    const back = document.activeElement;
    let stopIt, stopped = false;
    const stop = new Promise((r) => (stopIt = r));
    const text = el("p"), bar = el("progress", { max: 1, value: 0 }), total = parts.reduce((a, b) => a + b, 0);
    bar.setAttribute("aria-label", "How far the plan is");
    const button = textButton("Stop", () => { stopped = true; stopIt(null); });
    box.replaceChildren(text, bar, button);
    box.classList.remove("hidden");
    lock();
    button.focus({ preventScroll: true });
    let have = 0, began = Date.now(), i = 0;
    const tick = () => {
      const s = (Date.now() - began) / 1000, part = parts[i] * PER_PHOTO;
      bar.value = (have + parts[i] * Math.min(0.95, s / part)) / total;
      const left = (total - have) * PER_PHOTO - s;
      const line = `${words(i, have)} · ${left > 5 ? `about ${seconds(left)} left` : "nearly there"}`;
      if (text.textContent !== line) text.textContent = line;
    };
    const timer = setInterval(tick, 1000);
    try {
      for (; i < parts.length && !stopped; i++) {
        began = Date.now();
        tick();
        const res = await Promise.race([send("/api/creator/plan-photos", { brief, count: parts[i], details: true, done: done() }), stop]);
        if (stopped) break;
        onPart(res.photos.slice(0, parts[i]).map((p) => Object.fromEntries(PARTS.map((k) => [k, String(p[k] || "")]))));
        have += parts[i];
      }
      if (!stopped) box.classList.add("hidden");
      else box.replaceChildren(el("p", { textContent: "Stopped. What was planned is kept." }));
      return !stopped;
    } catch (err) {
      box.replaceChildren(el("p", { className: "warn-text", textContent: `${err.message} What was planned before is kept.` }));
      return false;
    } finally {
      clearInterval(timer);
      planning = false;
      lock();
      if (box.contains(document.activeElement) || document.activeElement === document.body) back.focus({ preventScroll: true });
    }
  }

  // --- Tab 1: photos ---
  const idea = field("Your idea", draft.idea, (v) => { draft.idea = v; keep(); }, { rows: 4, maxLength: 1500, placeholder: "A rainy weekend in London: walking the dog, a coffee stop, dressing up for dinner" });
  const count = el("select", {}, ...Array.from({ length: MAX }, (_, i) => new Option(i ? `${i + 1} photos` : "1 photo", i + 1)));
  count.value = draft.count;
  count.onchange = () => { draft.count = Number(count.value); keep(); drawPlanBar(); };
  const planEta = hint(), planBox = el("div", { className: "card s-work hidden" });
  const planGo = textButton("Plan the photos", () => planPhotos(true), "btn-primary");
  const planMore = textButton("", () => planPhotos(false));
  const addOne = textButton("Add a photo", () => {
    draft.posts.push(Object.fromEntries(PARTS.map((k) => [k, ""])));
    keep();
    cards.append(postCard(draft.posts.at(-1)));
    drawPlanBar();
    cards.lastChild.querySelector("textarea").focus();
  });
  const clear = textButton("Clear the plan", () => {
    if (!confirm("Remove every planned photo? Photos you already made stay.")) return;
    draft.posts = [];
    keep();
    drawPosts();
    addOne.focus();
  }, "btn-secondary danger-text");
  const cards = el("div", { className: "so-posts" }), noPlan = hint("Press Plan the photos, or add a photo and write it yourself. You can change every detail before anything is made.");
  const go = textButton("Make the photos", () => (draft.way === "idea" ? makePosts(draft.posts) : makeSet()), "btn-primary lg full"), goEta = hint();
  const gallery = resultPanel("The photos show up here."), galleryNote = el("p", { className: "warn-text so-note", role: "alert" });
  planBox.setAttribute("role", "status");

  function lock() {
    for (const b of [planGo, planMore, monthGo, monthOn]) b.disabled = planning;
    root.querySelectorAll("[data-again]").forEach((b) => (b.disabled = planning));
  }
  async function planPhotos(fresh) {
    if (!draft.idea.trim()) {
      showToast("Write your idea first", "error");
      return idea.input.focus();
    }
    if (fresh && draft.posts.length && !confirm("Plan again? The new plan takes the place of this one. Photos you already made stay.")) return;
    const total = fresh ? draft.count : draft.count - draft.posts.length;
    if (total < 1) return;
    let first = fresh;
    const parts = [];
    for (let n = total; n > 0; n -= 4) parts.push(Math.min(4, n));
    await plan({
      box: planBox, brief: draft.idea.trim(), parts,
      done: () => (first ? [] : draft.posts.map((p) => p.what).filter(Boolean)),
      words: (i, have) => `Planned ${have} of ${total}. Writing the next ${parts[i] === 1 ? "one" : parts[i]}`,
      onPart(photos) {
        if (first) { draft.posts = []; cards.replaceChildren(); }
        first = false;
        photos = photos.slice(0, MAX - draft.posts.length);
        draft.posts.push(...photos);
        keep();
        cards.append(...photos.map(postCard));
        drawPlanBar();
      },
    });
    drawPlanBar();
  }

  function postCard(post) {
    const title = el("strong"), pic = el("div", { className: "so-thumb" }), box = el("article", { className: "card so-post" });
    const boxes = {};
    const set = (k) => (v) => { post[k] = v; keep(); if (k === "what") drawPlanBar(); };
    const f = (k, label, more) => (boxes[k] = field(label, post[k], set(k), more));
    const again = textButton("Another idea", async () => {
      if (!draft.idea.trim()) {
        showToast("Write your idea in step 2 first", "error");
        return idea.input.focus();
      }
      box.classList.add("busy");
      await plan({
        box: work, brief: draft.idea.trim(), parts: [1],
        done: () => [...draft.posts.filter((p) => p !== post), post].map((p) => p.what).filter(Boolean),
        words: () => "Writing another idea",
        onPart([p]) {
          if (!p) return;
          delete post.item;
          for (const k of PARTS) boxes[k].input.value = post[k] = p[k];
          keep();
          box.thumb();
          drawPlanBar();
        },
      });
      box.classList.remove("busy");
    });
    again.dataset.again = "";
    again.disabled = planning;
    const work = el("div", { className: "s-work so-inline hidden" });
    work.setAttribute("role", "status");
    const remove = textButton("Remove", () => {
      const i = draft.posts.indexOf(post), next = box.nextElementSibling || box.previousElementSibling;
      draft.posts.splice(i, 1);
      keep();
      box.remove();
      drawPlanBar();
      (next?.querySelector(".danger-text") || addOne).focus();
    }, "btn-secondary danger-text");
    box.append(
      el("div", { className: "so-post-head" }, pic, el("div", {}, title, f("what", "What happens", { rows: 2, placeholder: "Walking a small dog in the rain, looking away" }))),
      el("div", { className: "so-fields" },
        f("place", "Where", { placeholder: "Garden path" }), f("outfit", "Clothes", { placeholder: "Yellow raincoat" }), f("light", "Light", { placeholder: "Grey daylight" }),
        f("face", "Face", { placeholder: "Calm smile" }), f("how", "How it is framed", { suggest: "so-how", placeholder: "Waist up" }), f("caption", "Words under the post", { placeholder: "Rain or shine" })),
      actionRow(textButton("Make this one", () => makePosts([post])), again, remove), work);
    box.number = (n) => {
      title.textContent = `Photo ${n}`;
      remove.setAttribute("aria-label", `Remove photo ${n}`);
      box.setAttribute("aria-label", `Photo ${n}`);
    };
    box.thumb = () => {
      const it = post.item && prof?.items.find((x) => x.id === post.item);
      const url = it?.media_url;
      if (pic.dataset.url === (url || String(Boolean(it && making.has(it.job_id))))) return;
      pic.dataset.url = url || String(Boolean(it && making.has(it.job_id)));
      pic.replaceChildren(...(url ? [el("button", { type: "button", title: "See it large", onclick: () => openLightbox(url) }, el("img", { src: url, alt: post.what }))] : it && making.has(it.job_id) ? [el("span", { textContent: "Making" })] : []));
      pic.classList.toggle("hidden", !pic.childNodes.length);
    };
    box.thumb();
    return box;
  }
  const drawPosts = () => { cards.replaceChildren(...draft.posts.map(postCard)); drawPlanBar(); };
  function drawPlanBar() {
    [...cards.children].forEach((c, i) => c.number(i + 1));
    const n = draft.posts.length, ready = draft.posts.filter((p) => p.what.trim()).length, own = draft.way === "idea";
    const missing = draft.count - n;
    noPlan.classList.toggle("hidden", n > 0);
    clear.classList.toggle("hidden", !n);
    addOne.classList.toggle("hidden", n >= MAX);
    planMore.classList.toggle("hidden", !n || missing < 1);
    planMore.textContent = `Plan ${missing} more`;
    planGo.textContent = n ? "Plan again" : "Plan the photos";
    planGo.className = n ? "btn-secondary" : "btn-primary";
    planEta.textContent = `Planning takes about ${seconds(draft.count * PER_PHOTO)}. Nothing is made yet.`;
    const size = own ? ready : meta?.packs.find((p) => p.id === draft.pack)?.count || 0;
    go.textContent = size ? `Make ${size} photo${size > 1 ? "s" : ""}` : "Make the photos";
    goEta.textContent = size ? `About ${seconds(size * 20)} on an RTX 4080. Everyone is always fully dressed.` : "Plan or write at least one photo first.";
  }

  async function makePosts(posts) {
    if (!needPerson()) return;
    posts = posts.filter((p) => p.what.trim());
    if (!posts.length) {
      showToast("Say what happens in the photo first", "error");
      return (cards.querySelector("textarea") || (draft.idea.trim() ? planGo : idea.input)).focus();
    }
    const known = meta?.styles.some((s) => s.id === draft.style);
    if (!known && !draft.style) return showToast("Say how the photo is taken, or pick a button", "error");
    return start({ posts: posts.map((p) => Object.fromEntries(PARTS.map((k) => [k, p[k].trim()]))), style: known ? draft.style : "free", note: known ? "" : draft.style }, (items) => posts.forEach((p, i) => (p.item = items[i]?.id)));
  }
  function makeSet() {
    if (!needPerson()) return;
    const s = draft.set, get = (k) => (s[k] || "").trim();
    return start({ pack_id: draft.pack, camera: get("camera"), lighting: get("light"), expression: get("face"), location: get("place"), wardrobe: get("outfit") });
  }
  async function start(body, then) {
    go.disabled = true;
    try {
      const res = await send(`/api/creator/profiles/${(await ensure()).id}/generate-pack`, { ...body, fmt_id: draft.shape, model_name: creatorModel, quality: "good" });
      then?.(res.items);
      keep();
      const jobs = res.items.map((it) => ({ id: it.job_id }));
      jobs.forEach((j) => making.add(j.id));
      await reload();
      showToast(jobs.length === 1 ? "One photo is on its way" : `${jobs.length} photos are on their way`, "ok");
      if (narrow()) gallery.scrollIntoView({ block: "start" });
      follow(gallery, jobs, galleryNote).catch((err) => showToast(err.message, "error"));
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      const lost = document.activeElement === document.body;
      go.disabled = false;
      if (lost) go.focus({ preventScroll: true });
    }
  }

  async function setKept(it) {
    await send(`/api/creator/items/${it.id}/keep`, { kept: !it.kept });
    await reload();
  }
  const clip = (url, words) => { setStartFrame(url, words); switchView("quick"); };
  const wait = (n) => el("div", { className: "so-wait", textContent: n === 1 ? "One more is on its way" : `${n} more are on their way` });

  function drawGallery() {
    [...cards.children].forEach((c) => c.thumb());
    const mine = (prof?.items || []).filter((it) => !it.day_num), all = mine.filter((it) => it.media_url), coming = mine.filter((it) => !it.media_url && making.has(it.job_id)).length;
    galleryHead.classList.toggle("hidden", !all.length);
    if (!all.length) return coming ? gallery.show(wait(coming)) : gallery.show();
    const kept = all.filter((it) => it.kept).length;
    galleryName.textContent = `${prof.name}'s photos`;
    zip.disabled = !kept;
    zip.textContent = `Download ${kept} as .zip`;
    const shown = all.filter((it) => filter === "all" || it.kept === (filter === "kept"));
    const now = shown.find((it) => it.id === big) || shown[0];
    if (!now) return gallery.show(el("p", { className: "s-empty", textContent: filter === "kept" ? "You kept no photos." : "You dropped no photos." }));
    const url = now.media_url;
    const nodes = [
      keyed(el("button", { type: "button", className: "s-big", title: "See it large", onclick: () => openLightbox(url) }, el("img", { src: url, alt: now.hook })), "big"),
      el("div", { className: "so-words" }, el("p", { textContent: now.caption }), keyed(textButton("Copy the words", () => copyText(now.caption, "the words")), "copy")),
      actionRow(
        keyed(textButton(now.kept ? "Drop" : "Keep", () => setKept(now)), "keep"),
        saveLink(url),
        textButton("Make a clip", () => clip(url, now.scene)),
        textButton("Change this photo", () => { selectedEditPhoto = url; drawFramePhoto("edit"); switchView("photo"); }),
        keyed(textButton("Delete", async () => {
          const next = shown[shown.indexOf(now) + 1] || shown[shown.indexOf(now) - 1];
          if (!(await askDelete([url]))) return;
          big = next?.id;
          await reload();
          (gallery.querySelector('[data-k="del"]') || go).focus();
        }, "btn-secondary danger-text"), "del")),
      el("div", { className: "so-wall" }, ...shown.map((it) => {
        const b = keyed(el("button", { type: "button", className: `${it === now ? "active" : ""}${it.kept ? "" : " dropped"}`, title: it.hook, onclick: () => { big = it.id; drawGallery(); } },
          el("img", { src: it.media_url, alt: it.hook || "Photo", loading: "lazy", onerror: () => { it.media_url = null; drawGallery(); } }), ...(it.kept ? [] : [el("span", { textContent: "Dropped" })])), it.id);
        b.setAttribute("aria-pressed", String(it === now));
        return b;
      })),
    ];
    if (coming) nodes.unshift(wait(coming));
    const out = gallery.querySelector(".s-out");
    redraw(out, ...nodes);
  }
  const zip = textButton("Download as .zip", async () => {
    try {
      const res = await send(`/api/creator/profiles/${prof.id}/export`);
      el("a", { href: res.zip_url, download: `${prof.name}.zip` }).click();
      showToast(`${res.slide_count} photos with their words are in the .zip`, "ok");
    } catch (err) {
      showToast(err.message, "error");
    }
  });
  zip.title = "Every kept photo, also those of the 30 days, with the words for each post";
  const galleryName = el("h2"), galleryHead = el("div", { className: "so-head hidden" }, galleryName, choiceRow("Which photos to show", [{ v: "all", text: "All" }, { v: "kept", text: "Kept" }, { v: "dropped", text: "Dropped" }], "all", (v) => { filter = v; drawGallery(); }), zip);
  gallery.prepend(galleryNote, galleryHead);

  // --- Tab 2: 30 days ---
  const monthIdea = field("Your idea for the month (you may leave this empty)", draft.monthIdea, (v) => { draft.monthIdea = v; keep(); drawMonthBar(); }, { rows: 3, maxLength: 1500, placeholder: "Training for a first half marathon, with the good and the bad days" });
  const pace = choiceRow("What kind of posts", [{ v: "steady", text: "Slow start", note: "mostly photos" }, { v: "balanced", text: "Normal", note: "a mix" }, { v: "max-growth", text: "Grow fast", note: "mostly clips" }], draft.pace, (v) => { draft.pace = v; keep(); });
  const monthBox = el("div", { className: "card s-work hidden" }), monthEta = hint(), monthNote = el("p", { className: "warn-text so-note", role: "alert" });
  monthBox.setAttribute("role", "status");
  const monthGo = textButton("", () => planMonth(true), "btn-primary"), monthOn = textButton("", () => planMonth(false), "btn-primary");
  const monthUse = textButton("", () => saveMonth(), "btn-secondary");
  const days = el("div", { className: "so-days" }), dayBox = el("div", { className: "card so-day hidden" });
  const monthRun = resultPanel("");
  monthRun.querySelector(".s-out").remove();
  const weeks = choiceRow("Which days to show", [...[1, 2, 3, 4].map((w) => ({ v: String(w), text: `Week ${w}` })), { v: "all", text: "All 30" }], draft.week, (v) => { draft.week = v; keep(); day = null; drawMonth(); });
  const csv = textButton("Save as a table (CSV)", () => {
    const cell = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const rows = month().map((it) => [it.day_num, weekOf(it), it.format, it.hook, it.scene, it.location, it.wardrobe, it.caption].map(cell).join(","));
    downloadText("\ufeff" + ["Day,Week,Format,Hook,Scene,Where,Clothes,Caption", ...rows].join("\n"), "text/csv;charset=utf-8", `${prof.name.toLowerCase().replace(/\s+/g, "_")}_30_days.csv`);
  });
  const month = () => (prof?.items || []).filter((it) => it.day_num > 0);
  const weekOf = (it) => Math.min(4, Math.ceil(it.day_num / 7));
  const WEEKS = [7, 7, 7, 9];
  const KIND = [[/reel/i, "Clip"], [/story/i, "Story"], [/carousel/i, "Swipe post"], [/./, "Photo"]];
  const kindOf = (it) => KIND.find(([re]) => re.test(it.format))?.[1] || "Photo";

  function drawMonthBar() {
    const own = draft.monthIdea.trim(), half = draft.month.length;
    monthGo.textContent = half ? "Start over" : month().length ? "Plan 30 new days" : own ? "Plan 30 days from my idea" : "Plan the usual 30 days";
    monthGo.className = half || month().length ? "btn-secondary" : "btn-primary";
    monthOn.classList.toggle("hidden", !half);
    monthOn.textContent = half >= 30 ? "Save the 30 days" : `Go on from day ${half + 1}`;
    monthUse.classList.toggle("hidden", !half || half >= 30 || planning);
    monthUse.textContent = `Use these ${half} and the usual plan for the rest`;
    monthEta.textContent = half ? `${half} of 30 days are planned and kept here.` : own ? `The writer needs about ${seconds(30 * PER_PHOTO)}. You can leave this page, but keep the app open.` : "With no idea you get a ready plan in a second: hello, daily life, how it is made, questions and wins.";
  }
  const sure = () => !month().length || confirm(`${prof.name} already has 30 days. The new plan takes their place. Photos already made stay on Home, but no longer belong to a day.`);
  async function planMonth(fresh) {
    if (!needPerson()) return;
    if (fresh) {
      if (!sure()) return;
      draft.month = [];
      keep();
      if (!draft.monthIdea.trim()) return saveMonth(true);
    }
    if (draft.month.length < 30) {
      if (!draft.monthIdea.trim()) {
        showToast("Write the idea for the month first", "error");
        return monthIdea.input.focus();
      }
      // The parts that are still open: the rest of the week that was cut off, then the weeks after it.
      let at = draft.month.length, end = 0;
      const parts = [], names = [];
      WEEKS.forEach((n, w) => { end += n; if (end > at) { parts.push(end - at); names.push(w + 1); at = end; } });
      const ok = await plan({
        box: monthBox, brief: draft.monthIdea.trim(), parts,
        done: () => draft.month.map((p) => p.what),
        words: (i) => `Week ${names[i]} of 4`,
        onPart(photos) { draft.month.push(...photos); keep(); drawMonthBar(); },
      });
      drawMonthBar();
      if (!ok) return;
      if (draft.month.length < 30) return showToast("Some days are still missing. Press Go on.", "error");
    }
    await saveMonth(fresh);
  }
  async function saveMonth(asked) {
    if (!needPerson() || !(asked || sure())) return;
    try {
      const p = await ensure();
      await send(`/api/creator/profiles/${p.id}/calendar`, { pace: draft.pace, ...(draft.month.length ? { posts: draft.month } : {}) });
      draft.month = [];
      draft.week = weeks.value = "1";
      day = null;
      keep();
      monthBox.classList.add("hidden");
      await reload();
      showToast("Your 30 days are ready. Click a day to change it.", "ok");
      monthStep.scrollIntoView({ block: "nearest" });
      days.querySelector("button")?.focus({ preventScroll: true });
    } catch (err) {
      drawMonthBar();
      showToast(err.message, "error");
    }
  }

  const stateOf = (it) => (making.has(it.job_id) ? "Making" : it.published_at ? "Posted" : it.media_url ? (it.kept ? "Photo ready" : "Dropped") : "");
  function drawMonth() {
    drawMonthBar();
    const all = month(), shown = all.filter((it) => draft.week === "all" || String(weekOf(it)) === draft.week);
    monthStep.classList.toggle("hidden", !all.length);
    if (!all.length) return dayBox.classList.add("hidden");
    redraw(days, ...shown.map((it) => {
      const b = keyed(el("button", { type: "button", className: it.id === day ? "active" : "", onclick: () => openDay(it.id) },
        it.media_url ? el("img", { src: it.media_url, alt: "", loading: "lazy" }) : el("span", { className: "so-kind", textContent: kindOf(it) }),
        el("strong", { textContent: `Day ${it.day_num}` }), el("span", { className: "so-hook", textContent: it.hook }), el("small", { textContent: stateOf(it) })), it.id);
      b.setAttribute("aria-pressed", String(it.id === day));
      return b;
    }));
    drawDay();
  }
  function openDay(id) {
    day = id;
    drawMonth();
    dayBox.scrollIntoView({ block: "nearest" });
  }
  // The words of a day are drawn once when it is opened, so a photo that gets ready never takes away what is being typed.
  let dayWords = null;
  function drawDay() {
    const it = month().find((x) => x.id === day);
    dayBox.classList.toggle("hidden", !it);
    if (!it) return (dayWords = null);
    if (dayWords?.id !== it.id) {
      const name = el("h3"), saved = el("span", { className: "step-hint", role: "status" }), pic = el("div", { className: "so-day-pic" }), actions = el("div");
      const f = { scene: field("What happens", it.scene, null, { rows: 3 }), location: field("Where", it.location), wardrobe: field("Clothes", it.wardrobe), caption: field("Words under the post", it.caption, null, { rows: 3 }) };
      dayWords = { id: it.id, name, pic, actions, saved, f, last: Object.fromEntries(Object.keys(f).map((k) => [k, f[k].input.value.trim()])) };
      const mine = dayWords;
      mine.save = async () => {
        const words = Object.fromEntries(Object.entries(f).map(([k, x]) => [k, x.input.value.trim()]));
        if (Object.keys(words).every((k) => words[k] === mine.last[k])) return true;
        try {
          await send(`/api/creator/items/${mine.id}`, words);
          mine.last = words;
          saved.textContent = "Saved";
          const now = prof?.items.find((x) => x.id === mine.id);
          if (now) Object.assign(now, words);
          return true;
        } catch (err) {
          saved.textContent = "";
          showToast(err.message, "error");
        }
      };
      for (const x of Object.values(f)) {
        x.input.oninput = () => (saved.textContent = "");
        x.input.onchange = mine.save;
      }
      dayBox.replaceChildren(el("div", { className: "so-head" }, name, saved), el("div", { className: "so-day-body" }, pic, el("div", { className: "so-day-words" }, f.scene, el("div", { className: "so-fields two" }, f.location, f.wardrobe), f.caption, actions)));
    }
    const d = dayWords, url = it.media_url, busy = making.has(it.job_id);
    d.name.textContent = `Day ${it.day_num} · ${kindOf(it)}${stateOf(it) ? ` · ${stateOf(it)}` : ""}`;
    redraw(d.pic, url ? keyed(el("button", { type: "button", className: "s-big", title: "See it large", onclick: () => openLightbox(url) }, el("img", { src: url, alt: it.hook })), "big") : el("p", { className: "s-empty", textContent: busy ? "Making the photo" : "No photo yet" }));
    redraw(d.actions, actionRow(
      keyed(Object.assign(textButton(url ? "Make it again" : "Make this photo", () => makeDay(it, d), "btn-primary"), { disabled: busy }), "make"),
      keyed(textButton("Make a clip", async () => {
        if (!(await d.save())) return;
        const words = `Handheld phone video of ${prof.name}. ${d.last.scene}`;
        if (url) return clip(url, words);
        $id("quick-prompt-input").value = words;
        switchView("quick");
      }), "clip"),
      keyed(textButton("Copy the words", () => copyText(d.f.caption.input.value, "the words")), "copy"),
      ...(url ? [saveLink(url), keyed(textButton(it.kept ? "Drop" : "Keep", () => setKept(it)), "keep"), keyed(textButton("Delete the photo", async () => { if (await askDelete([url])) { await reload(); d.actions.querySelector("button").focus(); } }, "btn-secondary danger-text"), "del")] : [])));
  }
  async function makeDay(it, d) {
    if (!(await d.save())) return;
    try {
      const res = await send(`/api/creator/items/${it.id}/queue`, { quality: "good", model_name: creatorModel, fmt_id: it.format.includes("9:16") ? "story-9x16" : "feed-4x5" });
      making.add(res.job_id);
      await reload();
      showToast(`The photo of day ${it.day_num} is on its way`, "ok");
      follow(monthRun, [{ id: res.job_id }], monthNote).catch((err) => showToast(err.message, "error"));
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  // --- Autopilot ---
  const WHERE = {
    local_folder: { text: "Folder on this PC", key: "export_dir", label: "Which folder", placeholder: "D:\\AutoPost\\Instagram", note: "Each day gets its own folder with the photo and the words." },
    n8n_webhook: { text: "n8n or a website", key: "webhook_url", label: "Web address that takes the post", placeholder: "https://your-n8n/webhook/mythicframe-autopost", note: "n8n is a free tool that passes posts on to other apps. Get the n8n file below, open it in n8n and paste its web address here." },
    instagram_graph: { text: "Instagram", key: "ig_user_id", label: "Instagram business account number", placeholder: "17841400000000000", note: "Instagram only takes photos from a public web address, so photos on this PC cannot go straight to it. Use n8n for that." },
  };
  const EVERY = { 360: "every 6 hours", 720: "every 12 hours", 1440: "every day" };
  const pilot = el("section", { className: "card so-pilot" }), pilotState = el("span", { className: "so-badge" }), pilotLine = el("p", { className: "step-hint" }), pilotRuns = el("ul", { className: "so-runs" });
  const often = choiceRow("How often", [{ v: "0", text: "Only when I click" }, { v: "360", text: "Every 6 hours" }, { v: "720", text: "Every 12 hours" }, { v: "1440", text: "Every day" }], "0", () => drawPilotForm());
  const where = choiceRow("Where should it go?", Object.entries(WHERE).map(([v, w]) => ({ v, text: w.text })), "local_folder", () => drawPilotForm());
  const targets = { local_folder: "", n8n_webhook: "", instagram_graph: "" }; // what was typed for each place
  const target = field("Which folder", "", (v) => (targets[where.value] = v.trim())), whereNote = hint(), pilotWarn = hint();
  const pilotSave = textButton("Save", () => savePilot(null)), pilotSwitch = textButton("", () => savePilot(!rule()?.on));
  const pilotRun = textButton("Make the next day now", runPilot), pilotWork = el("div", { className: "s-work so-inline hidden" });
  pilotWork.setAttribute("role", "status");
  let pilotFor;
  const rule = () => {
    const r = prof && rules.rules.find((x) => x.profile_id === prof.id);
    return r && { ...r, on: Boolean(r.enabled && r.schedule_minutes > 0) };
  };
  const nextDay = () => month().find((it) => !it.published_at);

  async function drawPilot() {
    rules = await api("/api/autopilot").catch(() => rules);
    const r = rule();
    if (pilotFor !== (prof?.id || "")) { // another person: take what is saved, never overwrite what is being typed
      pilotFor = prof?.id || "";
      for (const k in targets) targets[k] = r?.[WHERE[k].key] || "";
      where.value = r?.target_type in WHERE ? r.target_type : "local_folder";
      often.value = String(r?.schedule_minutes || 0);
    }
    pilotState.textContent = r?.on ? `On, ${EVERY[r.schedule_minutes] || `every ${r.schedule_minutes} minutes`}` : "Off";
    pilotState.classList.toggle("on", Boolean(r?.on));
    pilotJump.textContent = `Autopilot: ${r?.on ? "on" : "off"}`;
    const next = nextDay();
    pilotLine.textContent = !month().length ? "Plan 30 days first. Then this makes the photo of the next day and hands it over with its words." : next ? `Next: day ${next.day_num}. It makes the photo, then hands it over with its words.` : "All 30 days are posted. Plan new days to go on.";
    const runs = rules.runs.filter((x) => x.profile_id === prof?.id).slice(0, 4);
    pilotRuns.replaceChildren(...(runs.length ? runs.map((x) => el("li", { className: x.status === "published" ? "" : "warn-text", textContent: `Day ${x.day_num} ${x.status === "published" ? "handed over" : "did not work"}, ${new Date(x.created_at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}. ${x.detail}` })) : [el("li", { textContent: "Not used yet." })]));
    drawPilotForm();
  }
  function drawPilotForm() {
    const w = WHERE[where.value], r = rule();
    target.firstChild.textContent = w.label;
    target.input.placeholder = w.placeholder;
    if (document.activeElement !== target.input) target.input.value = targets[where.value];
    whereNote.textContent = w.note + (where.value === "instagram_graph" ? ` The secret key is never typed here. ${r?.has_ig_token ? "A key is saved." : "It is read from IG_ACCESS_TOKEN on this computer."}` : "");
    pilotSwitch.classList.toggle("hidden", !r?.on && often.value === "0");
    pilotSwitch.textContent = r?.on ? "Turn it off" : "Turn it on";
    pilotWarn.textContent = !r?.on && often.value !== "0" ? "The first one is made right after you turn it on. The app has to stay open." : "";
  }
  function pilotReady(use) {
    const v = targets[where.value];
    // The engine only has a local address for a photo, so every try would fail after making the photo.
    if (use && where.value === "instagram_graph") return void showToast("Instagram cannot take a photo straight from this PC. Pick n8n or a folder.", "error");
    const wrong = !v ? `Fill in: ${WHERE[where.value].label.toLowerCase()}` : where.value === "n8n_webhook" && !/^https?:\/\/[^/\s]+/i.test(v) ? "The web address must start with https:// or http://" : "";
    if (!wrong) return true;
    showToast(wrong, "error");
    target.input.focus();
  }
  // on: true, false, or null to keep it as it is.
  async function savePilot(on, quiet) {
    if (!needPerson()) return;
    const r = rule(), minutes = Number(often.value), off = on === false || !minutes;
    if (on !== false && !pilotReady(on ?? rule()?.on)) return;
    if (on && !nextDay()) return showToast("Plan 30 days first", "error");
    try {
      const p = await ensure();
      const t = on === false && !targets[where.value] ? r.target_type : where.value;
      const saved = await send("/api/autopilot/rules", {
        id: r?.id, name: `${p.name} Autopilot`, profile_id: p.id, target_type: t,
        ...Object.fromEntries(Object.entries(WHERE).map(([k, w]) => [w.key, targets[k]])),
        schedule_minutes: minutes, enabled: !off && (on ?? Boolean(r?.on)),
      });
      await drawPilot();
      if (!quiet) showToast(on ? "Autopilot is on" : on === false ? "Autopilot is off" : "Saved", "ok");
      if (document.activeElement === document.body) pilotSave.focus({ preventScroll: true });
      return saved;
    } catch (err) {
      showToast(err.message, "error");
    }
  }
  async function runPilot() {
    if (!needPerson()) return;
    const next = nextDay();
    if (!next) return showToast("Plan 30 days first", "error");
    if (!pilotReady(true)) return;
    const saved = await savePilot(null, true);
    if (!saved) return;
    pilotRun.disabled = true;
    const text = el("p", { textContent: next.media_url ? `Handing over day ${next.day_num}` : `Making the photo of day ${next.day_num}, then handing it over. The bar at the top shows how far it is.` });
    pilotWork.replaceChildren(text, ...(next.media_url ? [] : [textButton("Stop", async () => {
      const now = (await api(`/api/creator/profiles/${saved.profile_id}`)).items.find((x) => x.id === next.id);
      if (now?.job_id) await send(`/api/jobs/${now.job_id}/cancel`);
    })]));
    pilotWork.classList.remove("hidden");
    setTimeout(() => refreshJobs().catch(() => {}), 1000);
    try {
      const res = await send(`/api/autopilot/rules/${saved.id}/run`);
      pilotWork.replaceChildren(el("p", { textContent: `Day ${res.day_num} is done. ${res.detail}` }));
    } catch (err) {
      pilotWork.replaceChildren(el("p", { className: "warn-text", textContent: `That did not work: ${err.message}` }));
    } finally {
      pilotRun.disabled = false;
      if (document.activeElement === document.body) pilotRun.focus({ preventScroll: true });
      await reload().catch(() => {});
    }
  }
  const pilotJump = textButton("Autopilot", () => { pilot.scrollIntoView({ block: "start" }); pilotRun.focus({ preventScroll: true }); }, "btn-secondary so-jump");
  pilot.append(el("div", { className: "so-head" }, el("h2", { textContent: "Autopilot" }), pilotState), pilotLine, actionRow(pilotRun), pilotWork,
    labelled("How often", often), labelled("Where should it go?", where), target, whereNote, pilotWarn,
    actionRow(pilotSwitch, pilotSave, textButton("Get the n8n file", async () => {
      downloadText(JSON.stringify(await api("/api/autopilot/n8n-template"), null, 2), "application/json", "mythicframe_n8n_autopost.json");
      showToast("Open this file in n8n", "ok");
    })), el("h3", { textContent: "Last times" }), pilotRuns);

  // --- Tab 3: the person ---
  let formFor = null; // id of the person in the form, "" for a new one
  const ageOf = (c) => Math.max(18, Number(c?.traits?.match(/(\d+) years? old/)?.[1]) || 25);
  const F = {
    name: field("Name", "", null, { maxLength: 80 }), age: field("Age", "", null, { type: "number", min: 18, max: 99 }), city: field("City", "", null, { placeholder: "London" }),
    looks: field("Hair, eyes and skin", "", null, { rows: 2, placeholder: "Long wavy dark brown hair, hazel eyes, warm olive skin" }), marks: field("Something you know them by", "", null, { placeholder: "A small mole on the cheek" }),
    personality: field("Character", "", null, { placeholder: "Warm, funny" }), interests: field("Interests", "", null, { placeholder: "Coffee, morning runs" }),
    wardrobe: field("Usual clothes, with commas between them", "", null, { rows: 2, placeholder: "Green top, black blazer" }), rooms: field("Usual places, with commas between them", "", null, { rows: 2, placeholder: "Gym, corner café" }),
  };
  const niche = el("div"), formGo = textButton("Save", saveForm, "btn-primary lg"), face = el("div", { className: "stage-column" });
  let nicheRow = choiceRow("Posts about", [], "", null, "Gardening on a balcony");
  niche.append(nicheRow);
  const formNote = hint();
  const val = (k) => F[k].input.value.trim();
  const world = () => ({ age: Math.max(18, Number(val("age")) || 25), niche: nicheRow.value || "Lifestyle / Travel", city: val("city"), personality: val("personality"), interests: val("interests"), wardrobe: list(val("wardrobe")), rooms: list(val("rooms")) });
  function putForm(v) {
    for (const k in F) if (v[k] !== undefined) F[k].input.value = Array.isArray(v[k]) ? v[k].join(", ") : v[k];
    if (v.niche !== undefined) nicheRow.value = v.niche;
  }
  function fillForm() {
    const c = person();
    formFor = c?.id || "";
    putForm({ name: c?.name || "", looks: c?.traits || "", marks: c?.marks || "", niche: prof?.niche || "Lifestyle / Travel", age: prof?.age || ageOf(c), city: prof?.city || "", personality: prof?.personality || "", interests: prof?.interests || "", wardrobe: prof?.wardrobe || list(c?.wardrobe || ""), rooms: prof?.rooms || [] });
  }
  function drawFace() {
    const c = person();
    formGo.textContent = c ? `Save ${c.name}` : "Save this new person";
    invent.classList.toggle("hidden", !c);
    formNote.textContent = c ? "Ready sets and the usual 30 days use these clothes and places. Your own ideas always come first. Changed looks count for a new face photo; the saved face stays as it is." : "Nobody is picked, so this makes a new person. Their face is made with the first photo and stays the same after that.";
    face.replaceChildren(c?.face_url
      ? el("button", { type: "button", className: "s-big", title: "See it large", onclick: () => openLightbox(c.face_url) }, el("img", { src: c.face_url, alt: `The face of ${c.name}` }))
      : el("p", { className: "s-empty", textContent: c ? `${c.name} has no face photo yet. The first photo makes one.` : "The new person's face shows up here after the first photo." }),
    ...(c ? [actionRow(textButton("Change the face photo", () => switchView("assets")))] : []));
  }
  const invent = textButton("Make a new person", () => { chosen.clear(); who.draw(); pick(); F.name.input.focus(); });
  async function surprise() {
    try {
      const c = person(), r = await send("/api/creator/randomize", { niche: c ? nicheRow.value : "" });
      putForm({ city: r.city.replace(/, [A-Z]{2,3}$/, ""), personality: r.personality, interests: r.interests, wardrobe: r.wardrobe, rooms: r.rooms, ...(c ? {} : { niche: r.niche, name: r.name, age: r.age, looks: [r.look.hair, r.look.eyes, r.look.skin].join(", "), marks: r.look.marks }) });
      showToast(c ? `New ideas for ${c.name}. Press Save to keep them.` : "Meet someone new. Press Save to keep them.", "ok");
    } catch (err) {
      showToast(err.message, "error");
    }
  }
  async function saveForm() {
    const c = person();
    if (!val("name")) {
      showToast("Give them a name first", "error");
      return F.name.input.focus();
    }
    if (!F.age.input.reportValidity()) return;
    if (!c && !val("looks")) {
      showToast("Say what they look like first", "error");
      return F.looks.input.focus();
    }
    formGo.disabled = true;
    try {
      const w = world(), old = /\d+ years? old/;
      let traits = val("looks");
      if (old.test(traits)) traits = traits.replace(old, `${w.age} years old`);
      else if (!c) traits = `${w.age} years old, ${traits}`;
      const looks = { name: val("name"), traits, marks: val("marks") };
      let saved = c;
      if (!c) saved = await send("/api/personas", { ...looks, wardrobe: w.wardrobe[0] || "" });
      else if (["name", "traits", "marks"].some((k) => looks[k] !== (c[k] || ""))) await send(`/api/personas/${c.id}`, looks);
      if (!c) { // from here on the person exists: a second try changes them and makes no twin
        chosen.clear();
        chosen.add(saved.id);
        draft.who = formFor = saved.id;
        keep();
        await refreshCharacters();
        prof = null;
      }
      // look: the saved person owns the looks, so an older copy in the creator must not say something else.
      if (prof) await send(`/api/creator/profiles/${prof.id}`, { name: looks.name, ...w, look: {} });
      else await send("/api/creator/profiles", { persona_id: saved.id, name: looks.name, ...w });
      await refreshCharacters();
      formFor = null;
      await load();
      showToast(`${looks.name} is saved`, "ok");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      const lost = document.activeElement === document.body;
      formGo.disabled = false;
      if (lost) formGo.focus({ preventScroll: true });
    }
  }

  // --- The page ---
  const who = peopleRow(chosen, { max: 1, onChange: () => pick() }), several = el("div", { className: "hidden" });
  function pick() {
    draft.who = person()?.id || "";
    keep();
    day = big = null;
    galleryNote.textContent = monthNote.textContent = "";
    pilotWork.classList.add("hidden");
    load().catch((err) => showToast(err.message, "error"));
  }
  const way = choiceRow("Where the photos come from", [{ v: "idea", text: "My own idea" }, { v: "set", text: "A ready set" }], draft.way, (v) => { draft.way = v; keep(); drawWay(); });
  const packs = el("div"), styles = el("div"), setF = (k, label, more) => field(label, draft.set[k], (v) => { draft.set[k] = v; keep(); }, more);
  const ideaPart = el("div", { className: "step-body" }, idea, el("div", { className: "so-plan-row" }, labelled("How many", count), planGo), planEta, planBox);
  const setPart = el("div", { className: "step-body" }, packs, hint("Leave these empty to let the set decide, pick a suggestion, or write your own words."),
    el("div", { className: "so-fields" }, setF("place", "Where", { suggest: "so-places", placeholder: "Their usual place" }), setF("outfit", "Clothes", { suggest: "so-outfits", placeholder: "Their usual clothes" }), setF("light", "Light", { suggest: "so-light", placeholder: "The set decides" }), setF("face", "Face", { suggest: "so-face", placeholder: "The set decides" }), setF("camera", "How it is framed", { suggest: "so-camera", placeholder: "The set decides" })));
  const planStep = stepRow(3, "The plan. Change anything you like", noPlan, cards, actionRow(addOne, planMore, clear));
  const model = el("select"), modelNote = hint(), lookStep = stepRow(4, "How should they look?", styles, el("div", { className: "dock-row-2" },
    labelled("Shape", choiceRow("Shape", [{ v: "feed-4x5", text: "Post", note: "4:5" }, { v: "square-1x1", text: "Square" }, { v: "story-9x16", text: "Story", note: "9:16" }], draft.shape, (v) => { draft.shape = v; keep(); })), labelled("Photo model", model)), modelNote);
  function drawWay() {
    const own = draft.way === "idea";
    ideaPart.classList.toggle("hidden", !own);
    setPart.classList.toggle("hidden", own);
    planStep.classList.toggle("hidden", !own);
    styles.classList.toggle("hidden", !own);
    lookStep.querySelector(".step-num").textContent = own ? 4 : 3;
    drawPlanBar();
  }
  // The list and the note of the Pro page, so both designs always use the same model.
  function drawModels() {
    const pro = $id("creator-model");
    model.replaceChildren(...[...pro.children].map((n) => n.cloneNode(true)));
    if (model.options[0]) model.options[0].textContent = "Let the app choose";
    model.value = pro.value;
    modelNote.textContent = $id("creator-model-note").textContent;
  }
  model.onchange = () => { const pro = $id("creator-model"); pro.value = model.value; pro.onchange?.({ target: pro }); drawModels(); };

  const PACK = { "daily-trio": "Daily three", "carousel-4": "Swipe post", "golden-editorial": "Evening sun", "travel-diary": "Travel diary", "lifestyle-6": "Lifestyle", "lora-12": "Every angle" };
  async function drawMeta() {
    if (meta) return;
    meta = await api("/api/creator/meta");
    packs.replaceChildren(choiceRow("Ready set", meta.packs.map((p) => ({ v: p.id, text: PACK[p.id] || p.label, note: `${p.count} photos` })), draft.pack, (v) => { draft.pack = v; keep(); drawPlanBar(); }));
    styles.replaceChildren(labelled("How it is taken", choiceRow("How it is taken", meta.styles.map((s) => ({ v: s.id, text: s.label })), draft.style, (v) => { draft.style = v; keep(); }, "Old polaroid, faded colours, flash")));
    const was = nicheRow.value;
    nicheRow = choiceRow("Posts about", meta.niches, was || "Lifestyle / Travel", null, "Gardening on a balcony");
    niche.replaceChildren(labelled("Posts about", nicheRow));
    for (const [id, items] of [["so-places", meta.rooms], ["so-outfits", meta.wardrobes], ["so-light", meta.lighting], ["so-face", meta.expressions], ["so-camera", meta.cameras], ["so-how", ["selfie", "mirror selfie", "close-up", "waist up", "full length", "from far away", "from the side", "from behind"]]]) setList(id, items);
    drawPlanBar();
  }

  const monthStep = stepRow(3, "The month. Click a day to change it", weeks, days, dayBox, monthRun, monthNote, actionRow(csv));
  const tabs = {
    photos: el("div", { className: "make-grid" }, el("div", { className: "steps-col long-form" },
      stepRow(2, "What photos do you want?", way, ideaPart, setPart), planStep, lookStep, el("div", {}, go, goEta)), gallery),
    month: el("div", { className: "make-grid so-month" }, el("div", { className: "steps-col long-form" },
      stepRow(2, "What is the month about?", monthIdea, labelled("What kind of posts", pace), actionRow(monthOn, monthGo, monthUse, pilotJump), monthEta, monthBox), monthStep), pilot),
    person: el("div", { className: "make-grid" }, el("div", { className: "steps-col long-form" },
      stepRow(2, "Who are they?", el("div", { className: "so-fields" }, F.name, F.age, F.city), F.looks, F.marks),
      stepRow(3, "Their world", niche, el("div", { className: "so-fields two" }, F.personality, F.interests, F.wardrobe, F.rooms), actionRow(formGo, textButton("Surprise me", surprise), invent), formNote)), face),
  };
  const tabRow = choiceRow("Part of this page", [{ v: "photos", text: "Photos" }, { v: "month", text: "30 days" }, { v: "person", text: "The person" }], draft.tab, (v) => { draft.tab = v; keep(); drawTab(); });
  const drawTab = () => { for (const k in tabs) tabs[k].classList.toggle("hidden", k !== draft.tab); };

  const { box: root } = simplePage("creator", "Social Creator", "One person, your ideas. The face stays the same in every post.", {
    async show() {
      drawModels();
      drawWay();
      this.people();
      await Promise.all([drawMeta(), load()]);
    },
    people() {
      const before = person()?.id;
      if (draft.who === null && characters.length) draft.who = characters[0].id;
      if (!chosen.size && characters.some((c) => c.id === draft.who)) chosen.add(draft.who);
      who.draw();
      drawModels();
      drawFace();
      if (person()?.id !== before) return load();
    },
  }, el("div", { className: "so-tabs" }, tabRow), el("div", { className: "so-who" }, stepRow(1, "Who posts?", who, several)), ...Object.values(tabs),
  el("div", { className: "so-foot" }, textButton("All settings (Pro)", () => setPro(true), "btn-link")), lists);
  if (!(draft.tab in tabs)) draft.tab = "photos";
  drawPosts();
  drawTab();
  drawMonthBar();
})();
