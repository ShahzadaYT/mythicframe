// MythicFrame Beta UI — core helpers, state, Smart Mix model recommender & router.
(() => {
  const Beta = (window.Beta = {
    view: localStorage.getItem("mf-beta-view") || "home",
    pages: {},
    state: {
      health: null,
      models: [],
      rawModels: [],
      loras: {},
      auto: {},
      personas: [],
      projects: [],
      providers: [],
      quality: { photo: [], video: [] },
      activeJobs: [],
    },
    pendingModel: { photo: "", video: "" },
    useModelIn(kind, modelId) {
      Beta.pendingModel[kind] = modelId;
      Beta.pendingStudioTab = kind === "photo" ? "photo" : "video";
      Beta.go("studio");
    },
  });

  Beta.$ = (sel, root = document) => root.querySelector(sel);
  Beta.$$ = (sel, root = document) => [...root.querySelectorAll(sel)];

  Beta.el = (tag, props = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (v === undefined || v === null) continue;
      if (k === "className") node.className = v;
      else if (k === "dataset") Object.assign(node.dataset, v);
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2).toLowerCase(), v);
      else if (k in node) node[k] = v;
      else node.setAttribute(k, String(v));
    }
    for (const c of children.flat()) {
      if (c === undefined || c === null || c === false) continue;
      node.append(typeof c === "string" || typeof c === "number" ? document.createTextNode(String(c)) : c);
    }
    return node;
  };

  Beta.api = async (url, opts = {}) => {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const text = await res.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch { data = { error: text }; }
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
    return data;
  };

  Beta.onThisPc = ["127.0.0.1", "localhost"].includes(location.hostname);

  // navigator.clipboard only exists on https and on the PC itself, not on http://192.168...
  Beta.copy = (text) => {
    const box = Beta.el("textarea", { value: text, readOnly: true, style: "position:fixed;top:0;opacity:0" });
    document.body.append(box);
    box.select();
    try { return document.execCommand("copy"); } finally { box.remove(); }
  };

  Beta.toast = (msg, kind = "") => {
    const box = Beta.$("#b-toasts");
    const t = Beta.el("div", { className: `b-toast ${kind}`, textContent: msg });
    box.append(t);
    setTimeout(() => t.remove(), 4500);
  };

  Beta.openLightbox = (url) => {
    Beta.$("#b-lightbox-img").src = url;
    Beta.$("#b-lightbox-dl").href = url;
    Beta.$("#b-lightbox").showModal();
  };

  Beta.openVideo = (url) => {
    const v = Beta.$("#b-player-video");
    v.src = url;
    Beta.$("#b-player-dl").href = url;
    Beta.$("#b-player").showModal();
    v.play().catch(() => {});
  };
  Beta.$("#b-player")?.addEventListener("close", () => {
    const v = Beta.$("#b-player-video");
    v.pause();
    v.removeAttribute("src");
  });

  Beta.fileToBase64 = (file) => new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result).split(",")[1] || "");
    r.onerror = () => reject(new Error("Could not read file"));
    r.readAsDataURL(file);
  });

  const FAMILY_META = {
    "minimax-h3": { label: "MiniMax H3", badge: "b-badge-h3", short: "H3", speed: "~90–240s", audio: true, face: true, bestFor: "Best faces, lip-sync & speech" },
    ltx: { label: "LTX 2.5", badge: "b-badge-ltx", short: "LTX", speed: "~35–60s (3.6× faster)", audio: true, face: false, bestFor: "Fast wide scenes, action & sound" },
    wan: { label: "Wan 2.2", badge: "b-badge-wan", short: "Wan", speed: "~50–70s", audio: false, face: false, bestFor: "Quick silent B-roll & cutaways" },
    "qwen-image": { label: "Qwen-Image 2.1", badge: "b-badge-h3", short: "Qwen", speed: "~25–35s", audio: false, face: true, bestFor: "Most realistic people & edits" },
    sensenova: { label: "SenseNova U1.6", badge: "b-badge-ltx", short: "SenseNova", speed: "~12–57s", audio: false, face: true, bestFor: "Fast face-locked photos & edits" },
    "z-image": { label: "Z-Image Turbo", badge: "b-badge-ok", short: "Z-Image", speed: "~6s", audio: false, face: false, bestFor: "Ultra-fast places & objects" },
    sdxl: { label: "SDXL", badge: "b-badge-warn", short: "SDXL", speed: "~10s", audio: false, face: false, bestFor: "Stylized & classic looks" },
  };

  // File names carry packing details nobody chooses by. "MOSS-Image-SFT-Q8_0" -> "MOSS Image SFT". The full name stays in the tooltip.
  const PACKING = /^(fp\d+|bf\d+|f\d\d|int\d+|q\d.*|e\d+m\d+.*|e\d+|k|m|s|xxs|kj|convrot|comfy|comfyui|scaled|pruned|gguf|safetensors|rank|\d{5,}|(?:step)?0{2,}\d+)$/i;
  Beta.niceName = (name) => {
    const words = String(name || "").replace(/q\d_(k(_[msl])?|\d)/i, "").replace(/fp16\b/i, "").replace(/wan2[._]([12])/i, "Wan 2.$1")
      .replace(/[-_ ]high[-_ ]?noise/i, "").replace(/minimax[-_ ]?h3/i, "H3").replace(/h3[-_ ]fl2va/i, "H3 original").replace(/\b(ti2v|i2v|t2v|lightx2v|720p)\b|_(ti2v|i2v|t2v|lightx2v|720p)(?=_)/gi, " ").replace(/(\d)step\b|(\d)step(?=_)/i, "$1$2-step")
      .split(/[_\s]+|-(?!step)/).filter((w) => w && !PACKING.test(w))
      .map((w) => (/^[a-z]+$/.test(w) ? w[0].toUpperCase() + w.slice(1) : w));
    return words.join(" ").replace(/([a-z])(XL)\b/g, "$1 $2") || String(name || "");
  };

  Beta.familyMeta = (arch) => FAMILY_META[arch] || { label: arch || "Auto", badge: "", short: arch || "Auto", speed: "", audio: false, face: false, bestFor: "" };

  Beta.isAdultModel = (m) => Boolean(m?.adult_only || /nsfw|uncensored|pinkcherry|qwen-image-2\.1-omni|unstablerevolution/i.test(m?.name || ""));
  Beta.nsfwEnabled = () => { try { return localStorage.getItem("mf-beta-nsfw") === "1"; } catch { return false; } };
  Beta.setNsfwEnabled = (on) => { try { localStorage.setItem("mf-beta-nsfw", on ? "1" : "0"); } catch {} };

  Beta.readyModels = (kind) => (Beta.state.models || []).filter((m) => m.kind === kind && !m.blocker && !m.helper);

  Beta.firstModelForArch = (kind, arch, allowNsfw = Beta.nsfwEnabled()) => {
    const list = Beta.readyModels(kind).filter((m) => m.architecture === arch);
    if (!list.length) return null;
    if (allowNsfw) return list.find((m) => Beta.isAdultModel(m)) || list[0];
    return list.find((m) => !Beta.isAdultModel(m)) || list[0];
  };

  // Smart Mix-and-Match recommender: picks H3 for speech/close-up faces, LTX for wide/action, Wan for silent cutaways.
  Beta.recommendShotModel = (shot) => {
    const text = `${shot.title || ""} ${shot.prompt || ""} ${shot.what || ""} ${shot.dialogue || ""}`.toLowerCase();
    const hasSpeech = Boolean((shot.speaker || "").trim() || (shot.line || "").trim() || (shot.dialogue || "").trim() || /"[^"]+"/.test(text) || /\bsays\b/.test(text));
    const hasChars = Boolean((shot.characters || []).length || (shot.options?.characters || []).length);
    const isClose = /\b(close[- ]?up|face|portrait|eyes|whisper|reacts?|speaks?)\b/.test(text);
    const isCutaway = /\b(hands?|object|door|key|letter|cup|clock|phone|insert|cutaway|b-roll)\b/.test(text) && !hasSpeech;

    const h3 = Beta.firstModelForArch("video", "minimax-h3");
    const ltx = Beta.firstModelForArch("video", "ltx");
    const wan = Beta.firstModelForArch("video", "wan");

    if ((hasSpeech || (hasChars && isClose)) && h3) {
      return { arch: "minimax-h3", model_id: h3.model_id, reason: hasSpeech ? "Speech & lip-sync" : "Character close-up" };
    }
    if (isCutaway && wan && !hasChars) {
      return { arch: "wan", model_id: wan.model_id, reason: "Fast silent cutaway" };
    }
    if (ltx && !hasSpeech) {
      return { arch: "ltx", model_id: ltx.model_id, reason: "3.6× faster motion/scene" };
    }
    if (h3) return { arch: "minimax-h3", model_id: h3.model_id, reason: "All-rounder" };
    if (ltx) return { arch: "ltx", model_id: ltx.model_id, reason: "Fast video" };
    if (wan) return { arch: "wan", model_id: wan.model_id, reason: "Lightweight video" };
    return { arch: "auto", model_id: "", reason: "Auto" };
  };

  Beta.pillGroup = (options, value, onChange) => {
    let current = value;
    const row = Beta.el("div", { className: "b-pills", role: "group" });
    const draw = () => {
      row.replaceChildren(...options.map((o) => {
        const opt = typeof o === "string" ? { v: o, text: o } : o;
        const on = String(opt.v) === String(current);
        return Beta.el("button", {
          type: "button",
          className: `b-choice${on ? " active" : ""}`,
          textContent: opt.text,
          "aria-pressed": String(on),
          onclick: () => { current = opt.v; draw(); onChange?.(current); },
        });
      }));
    };
    draw();
    Object.defineProperty(row, "value", {
      get: () => current,
      set: (v) => { current = v; draw(); },
    });
    return row;
  };

  // The model that writes: the same choice on every page.
  Beta.writerName = (m) => ({ "Tandemind · Auto (Free Cloud)": "Free cloud models (through Tandemind)", "Tandemind · Qwen4 35B (Local)": "Qwen4 35B in Tandemind (this PC)" }[m] || `${m} (this PC)`);
  Beta.writerPick = () => {
    const { el, api, toast } = Beta;
    const sel = el("select", { "aria-label": "Who writes the plan", style: "width:auto;max-width:100%;min-width:200px" }, new Option("Choose for me", ""));
    const note = el("span", { className: "tiny muted", role: "status" });
    let info = {};
    const tell = () => {
      const m = sel.value || info.model;
      note.textContent = !m ? "No writer is running. Open Tandemind, or your own words are used."
        : `${sel.value ? "" : `Now: ${Beta.writerName(m)}. `}${m.includes("Cloud") ? "Your words go to free cloud models. Private words stay on this PC." : "Your words stay on this PC."}${m.includes("Local") && info.asleep ? " Qwen is asleep, so the first plan takes about a minute." : ""}`;
    };
    // Asking takes seconds when no writer program runs, so the page does not wait for it.
    const ready = api("/api/director/writer").then((got) => {
      info = got;
      sel.append(...(info.models || []).map((m) => new Option(Beta.writerName(m), m)));
      sel.value = info.chosen || "";
      if (sel.selectedIndex < 0) sel.value = "";  // it was chosen before and is not running now
      tell();
      return info;
    }).catch(() => info);
    const pick = { sel, note, ready, saved: Promise.resolve() };  // saved: a plan waits for it, or the old choice would write it
    sel.onchange = () => {
      tell();
      pick.saved = api("/api/director/writer", { method: "POST", body: JSON.stringify({ model: sel.value }) })
        .then((got) => { info.model = got.model; tell(); }, (e) => toast(e.message, "error"));
    };
    return pick;
  };

  // Quality is the size it is drawn at; this is the size it is saved at (enlarged while saving).
  Beta.finishSelect = (kind, state) => {
    const sel = Beta.el("select", { "aria-label": "Finished size", style: "width:auto;min-width:150px" },
      ...[["720p", "720p"], ["1080p", "1080p (Full HD)"], ["1440p", "1440p (2K)"], ...(kind === "photo" ? [["2160p", "2160p (4K)"]] : [])].map(([v, text]) => new Option(text, v)));
    const [size, detail] = state.finish.split("+");
    sel.value = size;
    if (kind === "photo") {
      sel.onchange = () => { state.finish = sel.value; };
      return sel;
    }
    // "1080p+detail": the engine adds fine detail while enlarging (RelayVSR) instead of RTX.
    const how = Beta.el("select", { "aria-label": "How it is enlarged", title: "Natural stays closest to the clip. More detail adds skin, hair and cloth texture and takes longer.", style: "width:auto;min-width:130px" },
      new Option("Natural", ""), new Option("More detail", "+detail"));
    how.value = detail ? "+detail" : "";
    sel.onchange = how.onchange = () => { state.finish = sel.value + how.value; };
    return Beta.el("span", { className: "b-row", style: "gap:8px" }, sel, how);
  };

  Beta.lookPicker = (presets, initialValue, onChange, placeholder = "e.g. Warm 1970s film, soft light, muted colours") => {
    const isCustom = initialValue && !presets.includes(initialValue);
    let current = isCustom ? "__custom" : (initialValue || presets[0]);
    const wrap = Beta.el("div", { className: "b-stack", style: "gap:6px" });
    const inp = Beta.el("input", {
      type: "text",
      className: isCustom ? "" : "hidden",
      value: isCustom ? initialValue : "",
      placeholder,
      oninput: () => onChange?.(inp.value.trim()),
    });
    const pills = Beta.pillGroup([...presets, { v: "__custom", text: "Custom…" }], current, (v) => {
      current = v;
      inp.classList.toggle("hidden", v !== "__custom");
      if (v === "__custom") {
        inp.focus();
        onChange?.(inp.value.trim());
      } else {
        onChange?.(v);
      }
    });
    wrap.append(pills, inp);
    return wrap;
  };

  function getRecent(key) {
    try { return JSON.parse(localStorage.getItem(key) || "[]"); } catch { return []; }
  }
  function bumpRecent(key, id, limit = 12) {
    if (!id) return;
    const next = [id, ...getRecent(key).filter((x) => x !== id)].slice(0, limit);
    try { localStorage.setItem(key, JSON.stringify(next)); } catch {}
  }

  const JUNK_HEADING = /^(scene\s*\d*|location|sound\s*design|camera\s*angles?|lighting|physicality|final\s*shot|camera|audio|music|setting|mood|style|shot\s*\d*)$/i;

  // Last 3 recent + active real characters, excluding accidental script headings.
  Beta.peoplePicker = (selectedSet, { max = 4, onChange } = {}) => {
    const KEY = "mf-beta-recent-people";
    const box = Beta.el("div", { className: "b-people" });
    box.draw = () => {
      const list = (Beta.state.personas || []).filter((p) => !JUNK_HEADING.test((p.name || "").trim()));
      for (const id of selectedSet) if (!list.some((p) => p.id === id)) selectedSet.delete(id);
      const recent = getRecent(KEY);
      const rank = (p) => {
        if (selectedSet.has(p.id)) return -1000;
        const idx = recent.indexOf(p.id);
        if (idx >= 0) return idx;
        return (p.face_url || p.photo_url) ? 100 : 200;
      };
      const sorted = [...list].sort((a, b) => rank(a) - rank(b));
      const visible = sorted.filter((p, i) => selectedSet.has(p.id) || i < 3);
      const overflow = sorted.filter((p) => !visible.includes(p));

      const moreSel = overflow.length ? Beta.el("select", {
        style: "width:auto;padding:5px 10px;font-size:12.5px;border-radius:999px",
        "aria-label": "More characters",
        onchange: () => {
          const id = moreSel.value;
          if (!id) return;
          if (max === 1) selectedSet.clear();
          if (selectedSet.size < max) {
            selectedSet.add(id);
            bumpRecent(KEY, id);
          }
          box.draw();
          onChange?.();
        },
      }, new Option(`More characters (${overflow.length})…`, ""), ...overflow.map((p) => new Option(p.name, p.id))) : "";

      box.replaceChildren(
        ...visible.map((p) => {
          const on = selectedSet.has(p.id);
          const avatarUrl = p.face_url || p.photo_url;
          const initial = (p.name || "?")[0].toUpperCase();
          const avatar = avatarUrl
            ? Beta.el("img", {
                src: avatarUrl, alt: "", className: "b-person-avatar",
                onerror: (e) => { e.target.replaceWith(Beta.el("span", { className: "b-person-avatar", textContent: initial })); },
              })
            : Beta.el("span", { className: "b-person-avatar", textContent: initial });
          return Beta.el("button", {
            type: "button",
            className: `b-person-chip${on ? " active" : ""}`,
            title: p.traits || p.name,
            "aria-pressed": String(on),
            onclick: () => {
              if (max === 1) selectedSet.clear();
              if (on) selectedSet.delete(p.id);
              else if (selectedSet.size < max) {
                selectedSet.add(p.id);
                bumpRecent(KEY, p.id);
              }
              box.draw();
              onChange?.();
            },
          }, avatar, Beta.el("span", { textContent: p.name }));
        }),
        moreSel,
        Beta.el("button", {
          type: "button",
          className: "b-person-chip",
          textContent: "+ New character",
          onclick: () => Beta.go("characters"),
        })
      );
    };
    box.draw();
    return box;
  };

  // Clean LoRA dropdown + removable active pills.
  Beta.loraPicker = (getModelId, selectedSet, onChange) => {
    const KEY = "mf-beta-recent-loras";
    const wrap = Beta.el("div", { className: "b-stack", style: "gap:6px" });
    const sel = Beta.el("select", { "aria-label": "Select LoRA" });
    const activeRow = Beta.el("div", { className: "b-people hidden" });

    wrap.draw = () => {
      const mid = getModelId();
      const list = (mid && Beta.state.loras?.[mid]) || [];
      for (const path of [...selectedSet]) if (!list.some((l) => l.path === path)) selectedSet.delete(path);
      if (!list.length) {
        sel.replaceChildren(new Option("No LoRAs for this model", ""));
        sel.disabled = true;
        activeRow.classList.add("hidden");
        return;
      }
      sel.disabled = false;
      const available = list.filter((l) => !selectedSet.has(l.path));
      const shown = (l) => (list.filter((x) => Beta.niceName(x.name) === Beta.niceName(l.name)).length > 1 ? l.name : Beta.niceName(l.name));
      sel.replaceChildren(
        new Option(`Add a LoRA (${available.length} fit this model)…`, ""),
        // Grouped by what they do. Two files with the same short name keep their full one.
        ...[...new Set(available.map((l) => l.purpose || "Other"))].sort((a, b) => (a === "Other") - (b === "Other") || a.localeCompare(b)).map((purpose) =>
          Beta.el("optgroup", { label: purpose }, ...available.filter((l) => (l.purpose || "Other") === purpose).map((l) =>
            Object.assign(new Option(`${shown(l)}${l.adult_only ? " [18+]" : ""}${l.steps ? ` · ${l.steps} steps` : ""}${l.note ? ` · ${l.note}` : ""}`, l.path), { title: l.about ? `${l.name}: ${l.about}` : l.name }))))
      );
      sel.value = "";

      activeRow.classList.toggle("hidden", selectedSet.size === 0);
      activeRow.replaceChildren(...[...selectedSet].map((path) => {
        const info = list.find((l) => l.path === path);
        return Beta.el("button", {
          type: "button",
          className: "b-choice active",
          title: "Click to remove LoRA",
          onclick: () => { selectedSet.delete(path); wrap.draw(); onChange?.(); },
        }, `${info ? shown(info) : path.split(/[\\/]/).pop()} ×`);
      }));
    };
    sel.onchange = () => {
      const p = sel.value;
      if (!p) return;
      selectedSet.add(p);
      bumpRecent(KEY, p);
      wrap.draw();
      onChange?.();
    };
    wrap.replaceChildren(sel, activeRow);
    wrap.draw();
    return wrap;
  };

  // Local LLM Enhancer button (CPU/GPU writer) with instant Undo.
  Beta.enhanceBtn = (inputEl, kind, getPeople = () => []) => {
    let original = "";
    let lastEnhanced = "";
    const wrap = Beta.el("span", { className: "b-row", style: "gap:4px" });
    const undo = Beta.el("button", {
      type: "button", className: "b-btn-ghost b-btn-xs hidden", textContent: "Undo",
      onclick: () => { inputEl.value = original; undo.classList.add("hidden"); inputEl.dispatchEvent(new Event("input")); },
    });
    const btn = Beta.el("button", {
      type: "button", className: "b-btn-ghost b-btn-xs", textContent: "✨ Enhance",
      title: "Use local writer model to enrich this field",
      onclick: async () => {
        const cur = inputEl.value.trim();
        if (!cur) return Beta.toast("Write a few words first", "error");
        const idea = cur === lastEnhanced ? original : cur;
        if (cur !== lastEnhanced) original = cur;
        btn.disabled = true;
        btn.textContent = "Enhancing…";
        try {
          const res = await Beta.api("/api/prompts/improve", {
            method: "POST",
            body: JSON.stringify({ kind, idea, people: getPeople() }),
          });
          if (res.better) {
            lastEnhanced = res.better;
            inputEl.value = res.better;
            inputEl.dispatchEvent(new Event("input"));
            undo.classList.remove("hidden");
          } else {
            Beta.toast("Kept your words (writer had no safer improvement)");
          }
        } catch (err) {
          Beta.toast(err.message, "error");
        } finally {
          btn.disabled = false;
          btn.textContent = "✨ Enhance";
        }
      },
    });
    wrap.append(btn, undo);
    return wrap;
  };

  Beta.modelCardPicker = (kind, initialValue, onChange) => {
    let current = initialValue || "";
    const wrap = Beta.el("div", { className: "b-stack", style: "gap:5px" });
    const sel = Beta.el("select", { "aria-label": "Model" });
    const note = Beta.el("span", { className: "tiny muted" });

    const fire = (id) => {
      current = id || "";
      const found = Beta.readyModels(kind).find((m) => m.model_id === current);
      wrap.draw();
      onChange?.(current, found?.architecture || "auto");
    };
    sel.onchange = () => fire(sel.value);

    wrap.draw = () => {
      const ready = Beta.readyModels(kind);
      sel.replaceChildren(
        new Option("Auto Smart (Best installed model)", ""),
        ...ready.map((m) => {
          const meta = Beta.familyMeta(m.architecture);
          const prefix = m.model_id.startsWith("api:") ? "Cloud" : meta.label;
          const tags = m.model_id.startsWith("api:") ? "Cloud API" : `${meta.speed}${meta.audio ? " · Sound" : ""}${meta.face ? " · Face" : ""}`;
          const nsfwTag = Beta.isAdultModel(m) ? " [18+]" : "";
          // One file of its kind: the family name says it all. More than one: the file's own short name.
          const alone = ready.filter((x) => x.architecture === m.architecture).length === 1;
          const label = m.model_id.startsWith("api:") ? `${prefix}: ${m.name}` : (alone && FAMILY_META[m.architecture] ? meta.label : Beta.niceName(m.name)) + (m.starts ? ` · from ${m.starts === "text" ? "words" : "a photo"}` : "");
          const best = m.model_id.startsWith("api:") ? "" : meta.bestFor;
          return Object.assign(new Option(`${label}${nsfwTag}${best ? ` · ${best}` : ""}${tags ? ` (${tags})` : ""}`, m.model_id), { title: m.name });
        })
      );
      sel.value = ready.some((m) => m.model_id === current) ? current : "";
      const picked = ready.find((m) => m.model_id === sel.value);
      if (picked) {
        const meta = Beta.familyMeta(picked.architecture);
        const adultNote = Beta.isAdultModel(picked) ? " · 18+ / Uncensored" : "";
        note.textContent = picked.model_id.startsWith("api:") ? "Cloud API model" : `${picked.starts === "text" ? "Works from words only, so it cannot keep a person's face. " : picked.starts === "photo" ? "Starts from a photo; without one, a photo is made first. " : ""}${meta.bestFor}${meta.speed ? ` · ${meta.speed}` : ""}${adultNote}`;
      } else {
        note.textContent = "Automatically picks the best installed model for your prompt.";
      }
    };
    wrap.replaceChildren(sel, note);
    wrap.draw();
    Object.defineProperty(wrap, "value", { get: () => current, set: (v) => { current = v || ""; wrap.draw(); } });
    return wrap;
  };

  Beta.followJobs = async (jobs, statusBox, onDone, label = "item") => {
    const p = Beta.el("div", { className: "b-card" });
    const msg = Beta.el("div", { className: "tiny", textContent: "Starting…" });
    const bar = Beta.el("progress", { max: 1, value: 0 });
    const stop = Beta.el("button", {
      type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Stop",
      onclick: () => Promise.all(jobs.map((j) => Beta.api(`/api/jobs/${j.id}/cancel`, { method: "POST", body: "{}" }).catch(() => {}))),
    });
    p.append(Beta.el("div", { className: "b-between" }, msg, stop), bar);
    statusBox.replaceChildren(p);
    try {
      for (const [i, job] of jobs.entries()) {
        for (;;) {
          const j = await Beta.api(`/api/jobs/${job.id}`).catch(() => null);
          if (j) {
            msg.textContent = j.admission?.status === "waiting"
              ? `Waiting: ${j.admission.reasons?.[0] || "GPU busy"}`
              : j.state === "queued" ? `Queued (${i + 1}/${jobs.length})`
              : `Making ${label} ${jobs.length > 1 ? `${i + 1}/${jobs.length} ` : ""}· ${Math.round((j.progress || 0) * 100)}%`;
            bar.value = (i + (j.progress || 0)) / jobs.length;
            if (j.state === "failed") throw new Error(j.error || "Render failed");
            if (j.state === "cancelled") { Beta.toast("Stopped"); return; }
            if (j.state === "done") {
              const proj = await Beta.api(`/api/projects/${j.project_id || job.project_id}`).catch(() => null);
              const take = proj?.takes?.find((t) => t.id === j.take_id);
              await onDone?.(take, i, j);
              break;
            }
          }
          await new Promise((r) => setTimeout(r, 1100));
        }
      }
    } catch (err) {
      Beta.toast(err.message, "error");
    } finally {
      p.remove();
      Beta.refreshStatus();
    }
  };

  Beta.refreshState = async () => {
    const healthP = Beta.api("/api/health").then((h) => {
      if (h) {
        Beta.state.health = h;
        Beta.renderHeaderStatus();
      }
      return h;
    }).catch(() => null);
    const [health, modelsRes, personasRes, projectsRes, providersRes] = await Promise.all([
      healthP,
      Beta.api("/api/models").catch(() => ({ models: [], model_choices: [], quality_choices: {} })),
      Beta.api("/api/personas").catch(() => ({ personas: [] })),
      Beta.api("/api/projects").catch(() => ({ projects: [] })),
      Beta.api("/api/providers").catch(() => ({ providers: [] })),
    ]);
    Beta.state.health = health;
    Beta.state.models = modelsRes.choices || modelsRes.model_choices || [];
    Beta.state.rawModels = modelsRes.models || [];
    Beta.state.loras = modelsRes.loras || {};
    Beta.state.auto = modelsRes.auto || {};
    Beta.state.quality = modelsRes.quality || modelsRes.quality_choices || { photo: [], video: [] };
    Beta.state.personas = personasRes.personas || [];
    Beta.state.projects = projectsRes.projects || [];
    Beta.state.providers = providersRes.providers || [];
    Beta.renderHeaderStatus();
  };

  function fmtDur(sec) {
    const s = Math.max(0, Math.round(sec));
    if (s < 60) return `${s}s`;
    const m = Math.floor(s / 60);
    return `${m}m ${s % 60}s`;
  }

  Beta.renderHeaderStatus = () => {
    const h = Beta.state.health;
    const gpu = h?.hardware?.nvidia || h?.gpu || {};
    if (h?.version) Beta.$("#b-version").textContent = `v${h.version}`;
    const gpuName = (gpu.name || gpu.gpu_name || "").replace(/^NVIDIA GeForce /i, "");
    const totalMib = Number(gpu.vram_total_mib || 0);
    const freeMib = Number(gpu.vram_free_mib || 0);
    Beta.$("#b-gpu-badge").textContent = gpuName
      ? `${gpuName} · ${Math.round(freeMib / 1024)}/${Math.round(totalMib / 1024)} GB free`
      : "Local CPU / GPU";

    const vramWrap = Beta.$("#b-vram-wrap");
    const vramFill = Beta.$("#b-vram-fill");
    const vramText = Beta.$("#b-vram-text");
    if (totalMib > 0) {
      const usedMib = Math.max(0, totalMib - freeMib);
      const pct = Math.min(100, Math.round((usedMib / totalMib) * 100));
      vramFill.style.width = `${pct}%`;
      vramFill.className = pct >= 88 ? "bad" : pct >= 68 ? "warn" : "";
      vramText.textContent = `${(usedMib / 1024).toFixed(1)}/${(totalMib / 1024).toFixed(0)} GB (${pct}%)`;
      vramWrap.classList.remove("hidden");
    } else {
      vramWrap.classList.add("hidden");
    }

    const active = Beta.state.activeJobs || [];
    const dot = Beta.$("#b-live-dot");
    const txt = Beta.$("#b-status-text");
    const timeEl = Beta.$("#b-time-text");
    const stop = Beta.$("#b-stop-btn");
    const barWrap = Beta.$("#b-top-progress");
    const barFill = Beta.$("#b-top-progress-fill");

    if (!h) {
      dot.className = "b-dot off";
      txt.textContent = "Server offline";
      timeEl.classList.add("hidden");
      barWrap.classList.add("hidden");
      stop.classList.add("hidden");
    } else if (active.length) {
      dot.className = "b-dot busy";
      const run = active.find((j) => j.state === "running") || active[0];
      const pct = Math.round((run.progress || 0) * 100);
      const what = run.task === "t2i" ? "Making photo" : "Making video";
      const extra = active.length > 1 ? ` (+${active.length - 1})` : "";
      txt.textContent = `${what} · ${pct}%${extra}`;

      const startedMs = Date.parse(run.created_at);
      if (Number.isFinite(startedMs)) {
        const elapsedSec = Math.max(0, (Date.now() - startedMs) / 1000);
        if ((run.progress || 0) >= 0.03 && (run.progress || 0) < 1) {
          const leftSec = Math.round((elapsedSec * (1 - run.progress)) / run.progress);
          timeEl.textContent = `${fmtDur(elapsedSec)} elapsed · ~${fmtDur(leftSec)} left`;
        } else {
          timeEl.textContent = `${fmtDur(elapsedSec)} elapsed`;
        }
        timeEl.classList.remove("hidden");
      } else {
        timeEl.classList.add("hidden");
      }
      barFill.style.width = `${Math.max(2, pct)}%`;
      barWrap.classList.remove("hidden");
      stop.classList.remove("hidden");
    } else {
      dot.className = "b-dot";
      txt.textContent = "Ready";
      timeEl.classList.add("hidden");
      barWrap.classList.add("hidden");
      stop.classList.add("hidden");
    }
  };

  Beta.renderQueueDrawer = () => {
    const drawer = Beta.$("#b-queue-drawer");
    if (!drawer || drawer.classList.contains("hidden")) return;
    const jobs = Beta.state.activeJobs || [];
    drawer.replaceChildren(
      Beta.el("div", { className: "b-between" },
        Beta.el("strong", { textContent: `Render Queue (${jobs.length})` }),
        Beta.el("button", { type: "button", className: "b-btn-ghost b-btn-xs", textContent: "Close", onclick: () => drawer.classList.add("hidden") })
      ),
      ...(jobs.length ? jobs.map((j) => Beta.el("div", { className: "b-between", style: "padding:8px 10px;background:var(--surface-2);border-radius:6px" },
        Beta.el("div", {},
          Beta.el("div", { className: "tiny", style: "font-weight:600", textContent: `${j.task === "t2i" ? "Photo" : "Video"} · ${j.state}` }),
          Beta.el("div", { className: "tiny muted mono", textContent: `${Math.round((j.progress || 0) * 100)}%` })
        ),
        Beta.el("button", {
          type: "button", className: "b-btn b-btn-danger b-btn-xs", textContent: "Cancel",
          onclick: async () => {
            await Beta.api(`/api/jobs/${j.id}/cancel`, { method: "POST", body: "{}" }).catch(() => {});
            Beta.refreshStatus();
          },
        })
      )) : [Beta.el("p", { className: "tiny muted", style: "margin:0", textContent: "No active renders. GPU is idle." })])
    );
  };

  let jobsDone = null; // ids of the finished jobs at the last look
  Beta.refreshStatus = async () => {
    const [jobsRes, health] = await Promise.all([
      Beta.api("/api/jobs").catch(() => ({})),
      Beta.api("/api/health").catch(() => null),
    ]);
    if (health) Beta.state.health = health;
    Beta.state.activeJobs = (jobsRes.jobs || []).filter((j) => j.state === "queued" || j.state === "running");
    Beta.renderHeaderStatus();
    Beta.renderQueueDrawer();
    // Work can be started by an agent or another window: tell the open page when something is finished.
    if (jobsRes.jobs) {
      const done = new Set(jobsRes.jobs.filter((j) => j.state === "done").map((j) => j.id));
      if (jobsDone && [...done].some((id) => !jobsDone.has(id))) window.dispatchEvent(new Event("mf:finished"));
      jobsDone = done;
    }
  };

  Beta.$("#b-stop-btn")?.addEventListener("click", async (e) => {
    e.stopPropagation();
    await Promise.all((Beta.state.activeJobs || []).map((j) => Beta.api(`/api/jobs/${j.id}/cancel`, { method: "POST", body: "{}" }).catch(() => {})));
    Beta.refreshStatus();
  });

  const toggleQueue = (e) => {
    if (e.target.closest("#b-stop-btn")) return;
    const d = Beta.$("#b-queue-drawer");
    d.classList.toggle("hidden");
    Beta.renderQueueDrawer();
  };
  Beta.$("#b-job-pill")?.addEventListener("click", toggleQueue);
  Beta.$("#b-job-pill")?.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggleQueue(e); } });

  Beta.pendingModel = { photo: "", video: "" };
  Beta.pendingEditPhoto = null;
  Beta.editPhotoInStudio = (url, personaId = "", label = "") => {
    Beta.pendingEditPhoto = { url, personaId, label };
    Beta.pendingStudioTab = "photo";
    Beta.go("studio");
  };

  const VIEW_ALIASES = {
    photo: ["studio", "photo"],
    video: ["studio", "video"],
    edit: ["studio", "polish"],
    long: ["films", "cinema"],
    drama: ["films", "drama"],
    director: ["films", "director"],
    characters: ["cast", "people"],
    social: ["cast", "social"],
  };

  Beta.go = async (viewName) => {
    const mapped = VIEW_ALIASES[viewName];
    const target = mapped ? mapped[0] : viewName;
    if (mapped) {
      if (target === "studio") Beta.pendingStudioTab = mapped[1];
      if (target === "films") Beta.pendingFilmsTab = mapped[1];
      if (target === "cast") Beta.pendingCastTab = mapped[1];
    }
    if (Beta.view !== target) window.scrollTo(0, 0);  // a new page starts at its top
    Beta.view = target;
    localStorage.setItem("mf-beta-view", target);
    Beta.$$(".b-nav").forEach((b) => b.classList.toggle("active", b.dataset.view === target));
    // Each visit draws in its own box, so a slow page that finishes late cannot replace the page opened after it.
    const main = Beta.el("div");
    Beta.$("#beta-main").replaceChildren(main);
    main.replaceChildren(Beta.el("p", { className: "muted", textContent: "Loading…" }));
    const renderer = Beta.pages[target] || Beta.pages[viewName];
    if (renderer) await renderer(main);
    else main.replaceChildren(Beta.el("p", { className: "muted", textContent: "Unknown page" }));
  };

  Beta.$$(".b-nav[data-view]").forEach((b) => b.addEventListener("click", () => Beta.go(b.dataset.view)));
  Beta.$("#b-other-device").classList.toggle("hidden", !Beta.onThisPc);
  Beta.$("#b-other-device").addEventListener("click", () => Beta.openAppSettings());

  window.addEventListener("DOMContentLoaded", async () => {
    await Beta.refreshState();
    await Beta.refreshStatus();
    await Beta.go(Beta.view);
    setInterval(Beta.refreshStatus, 4000);
  });
})();
