// MythicFrame Beta UI — Home, Director, Photo, Video.
(() => {
  const { $, el, api, toast, openLightbox, openVideo, fileToBase64, pillGroup, lookPicker, peoplePicker, loraPicker, enhanceBtn, modelCardPicker, followJobs, recommendShotModel, familyMeta } = window.Beta;

  // --- HOME (Albums + Hover-Reveal Recent + Bulk Select) ---
  const hmState = { mode: "albums", filter: "", search: "", limit: 24, selectMode: false, selected: new Set(), projectFilter: "" };

  Beta.pages.home = async (main) => {
    const ideaInp = el("input", { type: "text", placeholder: "Type an idea and let Director plan it…" });
    const ideaForm = el("form", {
      className: "b-row",
      onsubmit: (e) => {
        e.preventDefault();
        if (!ideaInp.value.trim()) return Beta.go("director");
        Beta.pendingIdea = ideaInp.value.trim();
        Beta.go("director");
      },
    },
      el("div", { style: "flex:1;min-width:220px" }, ideaInp),
      el("button", { type: "submit", className: "b-btn b-btn-primary b-btn-sm", textContent: "Plan with Director →" }),
      el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "+ Photo", onclick: () => Beta.go("photo") }),
      el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "+ Video", onclick: () => Beta.go("video") }),
      el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "+ Long Video", onclick: () => Beta.go("long") }),
      el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "+ Short Drama", onclick: () => Beta.go("drama") })
    );

    const wall = el("div", { className: "b-grid-auto" });
    const moreBtn = el("button", { type: "button", className: "b-btn b-btn-secondary hidden", textContent: "Load more", onclick: () => { hmState.limit += 24; drawGallery(); } });
    const allBtn = el("button", { type: "button", className: "b-btn b-btn-secondary hidden", textContent: "Show all", onclick: () => { hmState.limit = 500; drawGallery(); } });
    const searchInp = el("input", { type: "search", placeholder: "Filter by name or model…", value: hmState.search, style: "width:210px;padding:6px 10px;font-size:13px" });
    searchInp.oninput = () => { hmState.search = searchInp.value; drawGallery(); };

    const modePills = pillGroup([
      { v: "albums", text: "Albums" },
      { v: "recent", text: "Recent" },
    ], hmState.mode, (v) => { hmState.mode = v; hmState.projectFilter = ""; drawGallery(); });

    const filterPills = pillGroup([
      { v: "", text: "All" },
      { v: "photo", text: "Photos" },
      { v: "video", text: "Videos" },
      { v: "long", text: "Films" },
    ], hmState.filter, (v) => { hmState.filter = v; hmState.limit = 24; drawGallery(); });

    const bulkDelBtn = el("button", {
      type: "button", className: "b-btn b-btn-danger b-btn-sm hidden", textContent: "Delete selected (0)",
      onclick: async () => {
        const ids = [...hmState.selected];
        if (!ids.length || !confirm(`Delete ${ids.length} selected item(s)?`)) return;
        await api("/api/results/delete", { method: "POST", body: JSON.stringify({ ids }) }).catch((e) => toast(e.message, "error"));
        hmState.selected.clear();
        loadItems();
      },
    });
    const selectBtn = el("button", {
      type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Select",
      onclick: () => {
        hmState.selectMode = !hmState.selectMode;
        if (!hmState.selectMode) hmState.selected.clear();
        selectBtn.textContent = hmState.selectMode ? "Done" : "Select";
        bulkDelBtn.classList.toggle("hidden", !hmState.selectMode);
        drawGallery();
      },
    });

    // Hide every photo and video on Home, for when somebody can see the screen. It stays hidden until shown again.
    let hidden = localStorage.getItem("mf-home-hidden") === "1";
    const hideBtn = el("button", {
      type: "button", className: "b-btn b-btn-secondary b-btn-sm",
      onclick: () => {
        hidden = !hidden;
        localStorage.setItem("mf-home-hidden", hidden ? "1" : "0");
        if (hidden && hmState.selectMode) selectBtn.click(); // nothing unseen stays selected for deleting
        drawGallery();
      },
    });

    let allItems = [];
    async function loadItems() {
      const res = await api("/api/recent?limit=300").catch(() => null);
      if (!res && allItems.length) return; // one missed answer does not empty the page
      allItems = res?.takes || res?.items || [];
      drawGallery();
    }

    function drawGallery() {
      hideBtn.textContent = hidden ? "Show" : "Hide";
      hideBtn.title = hidden ? "Show your photos and videos" : "Hide all photos and videos on this page";
      for (const x of [modePills, searchInp, selectBtn]) x.classList.toggle("hidden", hidden);
      if (hidden) {
        for (const x of [filterPills, moreBtn, allBtn]) x.classList.add("hidden");
        wall.replaceChildren(el("div", { className: "b-card" }, el("p", { className: "muted", textContent: "Your photos and videos are hidden. Press Show to see them again." })));
        return;
      }
      filterPills.classList.toggle("hidden", hmState.mode === "albums");
      bulkDelBtn.textContent = `Delete selected (${hmState.selected.size})`;
      bulkDelBtn.disabled = hmState.selected.size === 0;

      const q = hmState.search.trim().toLowerCase();
      const filtered = allItems.filter((it) => {
        if (hmState.projectFilter && (it.project_name || "Loose Creations") !== hmState.projectFilter) return false;
        if (hmState.mode !== "albums" && hmState.filter) {
          const isVid = it.kind === "video" || it.kind === "long" || /\.(mp4|webm|mov)$/i.test(it.media_url || "");
          if (hmState.filter === "photo" && isVid) return false;
          if (hmState.filter === "video" && (!isVid || it.kind === "long")) return false;
          if (hmState.filter === "long" && it.kind !== "long") return false;
        }
        if (q && !`${it.project_name || ""} ${it.title || ""} ${it.kind || ""} ${it.model_label || ""}`.toLowerCase().includes(q)) return false;
        return true;
      });

      if (!filtered.length) {
        moreBtn.classList.add("hidden");
        allBtn.classList.add("hidden");
        wall.replaceChildren(el("div", { className: "b-card" }, el("p", { className: "muted", textContent: "Nothing matches yet. Start a Photo, Video, or Film above." })));
        return;
      }

      if (hmState.mode === "albums") {
        moreBtn.classList.add("hidden");
        allBtn.classList.add("hidden");
        const groups = new Map();
        for (const it of filtered) {
          const key = it.project_name || (it.kind === "photo" ? "Loose Photos" : "Loose Videos");
          if (!groups.has(key)) groups.set(key, []);
          groups.get(key).push(it);
        }
        wall.replaceChildren(...[...groups.entries()].map(([name, list]) => {
          const cover = list[0];
          const isVideo = cover.kind === "video" || cover.kind === "long" || /\.(mp4|webm|mov)$/i.test(cover.media_url || "");
          const thumb = isVideo && !cover.poster_url
            ? el("video", { className: "b-media-thumb", src: `${cover.media_url}#t=0.5`, muted: true, preload: "metadata" })
            : el("img", { className: "b-media-thumb", src: cover.poster_url || cover.media_url, alt: name, loading: "lazy" });
          return el("button", {
            type: "button", className: "b-album-card",
            onclick: () => {
              hmState.mode = "recent";
              modePills.value = "recent";
              hmState.projectFilter = cover.project_name || "";
              drawGallery();
            },
          },
            thumb,
            el("div", { className: "b-media-body" },
              el("div", { className: "b-between" },
                el("strong", { textContent: name }),
                el("span", { className: "b-badge", textContent: `${list.length} item${list.length === 1 ? "" : "s"}` })
              ),
              el("span", { className: "tiny muted", textContent: "Click to open album →" })
            )
          );
        }));
        return;
      }

      const slice = filtered.slice(0, hmState.limit);
      const left = filtered.length - slice.length;
      moreBtn.classList.toggle("hidden", left <= 0);
      allBtn.classList.toggle("hidden", left <= 0);
      if (left > 0) moreBtn.textContent = `Load more (${left} left)`;

      wall.replaceChildren(...slice.map((it) => {
        const isVideo = it.kind === "video" || it.kind === "long" || /\.(mp4|webm|mov)$/i.test(it.media_url || "");
        const openItem = () => isVideo ? openVideo(it.media_url) : openLightbox(it.media_url);
        const thumb = isVideo && !it.poster_url
          ? el("video", { className: "b-media-thumb", src: `${it.media_url}#t=0.5`, muted: true, preload: "metadata", onclick: openItem })
          : el("img", { className: "b-media-thumb", src: it.poster_url || it.media_url, alt: it.title || "Item", loading: "lazy", onclick: openItem });

        const chk = hmState.selectMode ? el("input", {
          type: "checkbox", className: "b-home-chk", checked: hmState.selected.has(it.id),
          onchange: () => {
            chk.checked ? hmState.selected.add(it.id) : hmState.selected.delete(it.id);
            bulkDelBtn.textContent = `Delete selected (${hmState.selected.size})`;
            bulkDelBtn.disabled = hmState.selected.size === 0;
          },
        }) : "";

        const canDel = Boolean(it.id);
        const metaLine = [it.model_label, it.render_sec ? `${it.render_sec}s` : ""].filter(Boolean).join(" · ");
        const overlay = el("div", { className: "b-home-overlay" },
          el("div", { className: "tiny", style: "font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap", textContent: it.project_name || it.title || it.kind || "Media" }),
          metaLine ? el("div", { className: "tiny muted", style: "overflow:hidden;text-overflow:ellipsis;white-space:nowrap", textContent: metaLine }) : "",
          el("div", { className: "b-row" },
            el("button", { type: "button", className: "b-btn b-btn-primary b-btn-xs", textContent: isVideo ? "Play" : "View", onclick: openItem }),
            el("a", { href: it.media_url, download: "", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Save" }),
            canDel ? el("button", {
              type: "button", className: "b-btn b-btn-danger b-btn-xs", textContent: "Delete",
              onclick: async () => {
                if (!confirm("Delete this item?")) return;
                await api("/api/results/delete", { method: "POST", body: JSON.stringify({ ids: [it.id] }) }).catch((e) => toast(e.message, "error"));
                loadItems();
              },
            }) : ""
          )
        );

        const cornerTxt = `${isVideo ? "Video" : "Photo"}${it.model_label ? ` · ${it.model_label}` : ""}`;
        return el("div", { className: "b-home-card" },
          thumb,
          el("span", { className: "b-badge b-home-corner", textContent: cornerTxt, title: metaLine || cornerTxt }),
          chk,
          overlay
        );
      }));
    }

    main.replaceChildren(
      el("div", { className: "b-head" }, el("div", {}, el("h1", { textContent: "Home" }), el("p", { textContent: "Quick start an idea, or browse your albums cleanly." }))),
      ...((Beta.state.models || []).some((m) => !m.blocker && !m.helper) ? [] : [
        el("button", { type: "button", className: "b-btn b-btn-secondary", style: "width:100%;justify-content:flex-start;margin-bottom:18px;border-color:var(--accent)", textContent: "No model is ready yet. Find or download one first →", onclick: () => Beta.go("models") }),
      ]),
      el("div", { className: "b-card", style: "padding:14px 18px;margin-bottom:18px" }, ideaForm),
      el("div", { className: "b-between", style: "margin-bottom:14px" },
        el("div", { className: "b-row" }, modePills, filterPills),
        el("div", { className: "b-row" }, searchInp, hideBtn, selectBtn, bulkDelBtn)
      ),
      wall,
      el("div", { className: "b-row", style: "margin-top:16px;justify-content:center" }, moreBtn, allBtn)
    );
    loadItems();
    const onFinished = () => {
      if (!wall.isConnected) return window.removeEventListener("mf:finished", onFinished);
      loadItems();
    };
    window.addEventListener("mf:finished", onFinished);
  };

  Beta.renderDirectorDrawer = async (container) => {
    const tmp = el("div");
    await Beta.pages.director(tmp);
    const body = tmp.querySelector(".b-stack");
    container.replaceChildren(body || tmp);
  };

  // --- DIRECTOR ---
  const drState = { card: null, brief: null, pictures: [], kind: "", shape: "16:9", length: "", people: new Set(), exact: false };

  Beta.pages.director = async (main) => {
    const refInput = el("input", { type: "text", placeholder: "Paste YouTube link, or upload a video/photo below…" });
    const videoFile = el("input", { type: "file", accept: "video/*,image/*", className: "hidden" });
    const refStatus = el("span", { className: "tiny muted" });
    const framesBox = el("div", { className: "b-frames-grid" });
    const seenBox = el("div", { className: "b-card hidden" });
    const planBox = el("div", { className: "b-card hidden" });

    const ideaBox = el("textarea", { rows: 4, placeholder: "A 1 minute story. Lena finds a letter in a rainy cabin and goes to the lighthouse." });
    if (Beta.pendingIdea) { ideaBox.value = Beta.pendingIdea; Beta.pendingIdea = ""; }
    const kindPills = pillGroup([
      { v: "", text: "Choose for me" },
      { v: "photo", text: "Photo" },
      { v: "clip", text: "Short clip" },
      { v: "drama", text: "Short drama" },
      { v: "film", text: "Film" },
    ], drState.kind, (v) => { drState.kind = v; });
    const shapePills = pillGroup([
      { v: "16:9", text: "Wide 16:9" },
      { v: "9:16", text: "Tall 9:16" },
      { v: "1:1", text: "Square 1:1" },
    ], drState.shape, (v) => { drState.shape = v; });
    const lengthSel = el("select", {},
      ...[ ["", "From my words"], ["5", "5 seconds"], ["10", "10 seconds"], ["30", "30 seconds"], ["60", "1 minute"], ["120", "2 minutes"] ].map(([v, t]) => new Option(t, v))
    );
    lengthSel.value = drState.length;
    lengthSel.onchange = () => { drState.length = lengthSel.value; };
    const peoplePick = peoplePicker(drState.people);
    const exactCheck = el("input", { type: "checkbox", checked: drState.exact, onchange: () => { drState.exact = exactCheck.checked; } });
    const planBtn = el("button", { type: "button", className: "b-btn b-btn-primary b-btn-lg", textContent: "Make a Plan" });
    const planStatus = el("div", { className: "tiny muted", role: "status" });
    const engine = Beta.writerPick();

    async function watchVideo(videoPath) {
      refStatus.textContent = "Reading reference video (extracting frames & mood)…";
      try {
        const res = await api("/api/director/watch", { method: "POST", body: JSON.stringify({ video: videoPath }) });
        pollWatch(res.id);
      } catch (e) {
        refStatus.textContent = e.message;
        toast(e.message, "error");
      }
    }

    async function pollWatch(id) {
      for (;;) {
        const w = await api(`/api/director/watch/${id}`).catch(() => null);
        if (!w) break;
        if (w.state === "working") {
          refStatus.textContent = `${w.step || "Analyzing"}…`;
          await new Promise((r) => setTimeout(r, 1500));
          continue;
        }
        if (w.state === "failed") { refStatus.textContent = w.error || "Could not read video"; break; }
        drState.card = w.card;
        drState.pictures = w.pictures || [];
        refStatus.textContent = "Reference loaded — edit fields or click any frame to extract a character.";
        renderSeen();
        break;
      }
    }

    function renderSeen() {
      const card = drState.card;
      seenBox.classList.toggle("hidden", !card);
      if (!card) return;

      framesBox.replaceChildren(...(drState.pictures || []).map((pic, idx) => el("button", {
        type: "button", className: "b-frame-btn", title: "Click to detect & save a character from this frame",
        onclick: async () => {
          refStatus.textContent = `Detecting people in frame ${idx + 1}…`;
          try {
            const res = await api("/api/director/people", { method: "POST", body: JSON.stringify({ picture: pic, taken: Beta.state.personas.map((p) => p.name), keep_face: true }) });
            const created = res.persona;
            if (!created) return toast("No clear face found in that frame");
            await Beta.refreshState();
            drState.people.add(created.id);
            peoplePick.draw();
            toast(`Saved "${created.name}" to Characters`, "ok");
            refStatus.textContent = `Saved ${created.name} from frame ${idx + 1}.`;
          } catch (e) { toast(e.message, "error"); refStatus.textContent = e.message; }
        },
      }, el("img", { src: pic, alt: `Frame ${idx + 1}` }))));

      const makeField = (key, label, kind, rows = 0) => {
        const inp = el(rows ? "textarea" : "input", { ...(rows ? { rows } : { type: "text" }), value: card[key] || "" });
        inp.oninput = () => { card[key] = inp.value; };
        return el("div", { className: "b-field" },
          el("div", { className: "b-label-row" }, el("span", { className: "b-label", textContent: label }), enhanceBtn(inp, kind)),
          inp
        );
      };

      seenBox.replaceChildren(
        el("div", { className: "b-between" }, el("h2", { textContent: "What I Saw (Reference Breakdown)" }), el("button", { type: "button", className: "b-btn-ghost b-btn-xs", textContent: "Clear reference", onclick: () => { drState.card = null; renderSeen(); } })),
        drState.pictures.length ? el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Click any frame to extract & save a character" }), framesBox) : "",
        makeField("story", "Story", "story", 3),
        makeField("places", "Places", "place"),
        el("div", { className: "b-grid-2" }, makeField("mood", "Mood", "mood"), makeField("camera", "Camera", "camera")),
        makeField("style", "Look / Style", "style")
      );
    }

    // Says who really wrote it: a busy model is replaced by the next one.
    const writtenBy = (b) => el("div", { className: "tiny muted", textContent: [
      b.writer ? `Written by ${Beta.writerName(b.writer)}.` : "Your own words, split into shots.",
      b.writer && b.asked_writer && b.writer !== b.asked_writer ? `${Beta.writerName(b.asked_writer)} did not answer.` : "",
      b.note || "",
    ].filter(Boolean).join(" ") });

    function renderPlan() {
      const b = drState.brief;
      planBox.classList.toggle("hidden", b?.state !== "done");
      if (b?.state !== "done") return;

      if (b.kind === "photo" || b.kind === "clip") {
        const promptInp = el("textarea", { rows: 4, value: b.better || b.idea || "" });
        const makeBtn = el("button", {
          type: "button", className: "b-btn b-btn-primary", textContent: b.kind === "photo" ? "Open in Photo" : "Open in Video",
          onclick: () => {
            const state = b.kind === "photo" ? phState : vdState;
            state.aspect = drState.shape;
            state.people = new Set(drState.people);
            Beta.pendingWords = promptInp.value.trim();
            Beta.go(b.kind === "photo" ? "photo" : "video");
          },
        });
        planBox.replaceChildren(
          el("h2", { textContent: b.kind === "photo" ? "The Plan · Photo" : "The Plan · Short clip" }),
          writtenBy(b),
          promptInp,
          makeBtn
        );
        return;
      }

      const plan = b.plan;
      const shotsList = el("div", { className: "b-stack" }, ...(plan.shots || []).map((s, i) => {
        const rec = recommendShotModel(s);
        const meta = familyMeta(rec.arch);
        s._rec = rec;
        const what = el("textarea", { rows: 2, value: s.what || "" });
        what.oninput = () => { s.what = what.value; };
        return el("div", { className: "b-card", style: "padding:12px" },
          el("div", { className: "b-between" },
            el("strong", { textContent: `Shot ${i + 1} · ${s.title || "Scene"}` }),
            el("span", { className: `b-badge ${meta.badge}`, textContent: `${meta.short} · ${rec.reason}` })
          ),
          what,
          s.place && s.place !== plan.shots[i - 1]?.place ? el("div", { className: "tiny muted", textContent: s.place }) : "",
          s.line ? el("div", { className: "tiny muted", textContent: `${s.speaker || "Voice"}: "${s.line}"` }) : ""
        );
      }));

      const buildBtn = el("button", {
        type: "button", className: "b-btn b-btn-primary b-btn-lg", textContent: `Create ${b.kind === "drama" ? "Short Drama" : "My Film"} & Open Storyboard`,
        onclick: async () => {
          buildBtn.disabled = true;
          try {
            const res = await api("/api/director/make", {
              method: "POST",
              body: JSON.stringify({
                title: plan.title || "My Film",
                kind: b.kind,
                shape: drState.shape,
                quality: "good",
                look: drState.card?.style || "",
                people: plan.people || [],
                shots: plan.shots || [],
              }),
            });
            toast("Storyboard created", "ok");
            if (res.project_id) {
              localStorage.setItem("mf-beta-film", res.project_id);
              await Beta.refreshState();
              Beta.go("long");
            }
          } catch (e) { toast(e.message, "error"); }
          finally { buildBtn.disabled = false; }
        },
      });

      planBox.replaceChildren(
        el("div", { className: "b-between" }, el("h2", { textContent: `The Plan · ${plan.title || "Untitled"}` }), el("span", { className: "tiny muted", textContent: `${plan.shots?.length || 0} shots · Smart Mix ready` })),
        writtenBy(b),
        ...(plan.people || []).map((p) => el("div", { className: "tiny" }, el("strong", { textContent: p.name }), p.look ? `: ${p.look}` : "")),
        shotsList,
        buildBtn
      );
    }

    planBtn.onclick = async () => {
      if (!ideaBox.value.trim() && !drState.card) return toast("Write an idea or load a reference video first", "error");
      planBtn.disabled = true;
      planStatus.textContent = "Planning…";
      try {
        await engine.saved;
        const res = await api("/api/director/brief", {
          method: "POST",
          body: JSON.stringify({
            idea: ideaBox.value.trim(),
            kind: drState.kind,
            seconds: drState.length ? Number(drState.length) : null,
            people: [...drState.people],
            exact: drState.exact,
            card: drState.card,
          }),
        });
        for (;;) {
          const b = await api(`/api/director/brief/${res.id}`);
          if (b.state === "working") {
            planStatus.textContent = `${b.step || "Writing"}…`;
            await new Promise((r) => setTimeout(r, 1200));
            continue;
          }
          if (b.state === "failed") throw new Error(b.error || "Planning failed");
          drState.brief = b;
          planStatus.textContent = "Plan ready below.";
          renderPlan();
          break;
        }
      } catch (e) { toast(e.message, "error"); planStatus.textContent = e.message; }
      finally { planBtn.disabled = false; }
    };

    const readLinkBtn = el("button", {
      type: "button", className: "b-btn b-btn-secondary", textContent: "Read Link",
      onclick: async () => {
        if (!refInput.value.trim()) return toast("Paste a YouTube or video URL first", "error");
        watchVideo(refInput.value.trim());
      },
    });
    const uploadBtn = el("button", { type: "button", className: "b-btn b-btn-secondary", textContent: "Upload Video / Photo", onclick: () => videoFile.click() });
    videoFile.onchange = async () => {
      const f = videoFile.files?.[0];
      if (!f) return;
      refStatus.textContent = "Uploading reference…";
      try {
        const up = await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: f.name, data_base64: await fileToBase64(f), kind: f.type.startsWith("image/") ? "image" : "video" }) });
        if (f.type.startsWith("image/")) {
          const res = await api("/api/director/watch", { method: "POST", body: JSON.stringify({ video: "", photos: [up.url] }) });
          pollWatch(res.id);
        } else {
          watchVideo(up.url);
        }
      } catch (e) { toast(e.message, "error"); refStatus.textContent = e.message; }
    };

    main.replaceChildren(
      el("div", { className: "b-head" }, el("div", {}, el("h1", { textContent: "Director" }), el("p", { textContent: "One unified input: start from an idea, a video, or a photo. Enhance any part with the local writer." }))),
      el("div", { className: "b-stack" },
        el("div", { className: "b-card" },
          el("h2", { textContent: "1. Reference (Optional)" }),
          el("div", { className: "b-row" }, el("div", { style: "flex:1;min-width:240px" }, refInput), readLinkBtn, uploadBtn, videoFile),
          refStatus
        ),
        seenBox,
        el("div", { className: "b-card" },
          el("div", { className: "b-label-row" }, el("h2", { textContent: "2. Your Idea" }), enhanceBtn(ideaBox, "story", () => [...drState.people])),
          ideaBox,
          el("div", { className: "b-grid-2" },
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "What to make" }), kindPills),
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Shape" }), shapePills)
          ),
          el("div", { className: "b-grid-2" },
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Length" }), lengthSel),
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Saved people in it" }), peoplePick)
          ),
          el("label", { className: "b-row tiny" }, exactCheck, "Keep my words exact (only split into shots)"),
          el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Who writes the plan" }), engine.sel, engine.note),
          el("div", { className: "b-row" }, planBtn, planStatus)
        ),
        planBox
      )
    );
    renderSeen();
    renderPlan();
  };

  // --- PHOTO ---
  const phState = { people: new Set(), loras: new Set(), style: "Photoreal", aspect: "1:1", count: "1", finish: "1080p", model: "", editImage: null, results: [] };

  Beta.pages.photo = async (main) => {
    if (Beta.pendingModel.photo) { phState.model = Beta.pendingModel.photo; Beta.pendingModel.photo = ""; }
    if (Beta.pendingEditPhoto?.url) {
      phState.editImage = Beta.pendingEditPhoto.url;
      const picked = Beta.readyModels("photo").find((m) => m.model_id === phState.model);
      if (!picked || !["qwen-image", "sensenova"].includes(picked.architecture)) {
        const qwen = Beta.readyModels("photo").find((m) => m.architecture === "qwen-image");
        if (qwen) phState.model = qwen.model_id;
      }
      Beta.pendingEditPhoto = null;
    }
    const promptInp = el("textarea", { rows: 4, placeholder: "A baker holds a fresh loaf in a warm sunlit kitchen", value: Beta.pendingWords || "" });
    Beta.pendingWords = "";
    const stylePills = lookPicker(["Photoreal", "Cinematic film still", "Editorial", "Product", "Anime drawing", "3D cartoon"], phState.style, (v) => { phState.style = v; }, "Old polaroid, faded colours, flash");
    const aspectPills = pillGroup(["1:1", "16:9", "9:16", "4:3"], phState.aspect, (v) => { phState.aspect = v; });
    const countPills = pillGroup(["1", "2", "3", "4"], phState.count, (v) => { phState.count = v; });
    const warnBox = el("div", { className: "b-row tiny", style: "color:var(--warn)" });
    const loraPick = loraPicker(() => phState.model || Beta.state.auto?.photo, phState.loras);
    let models;
    function updatePhotoWarn() {
      const picked = Beta.readyModels("photo").find((m) => m.model_id === phState.model);
      if (phState.people.size && picked && !["sensenova", "qwen-image"].includes(picked.architecture)) {
        const qwen = Beta.readyModels("photo").find((m) => m.architecture === "qwen-image");
        warnBox.replaceChildren(
          el("span", { textContent: `Note: ${familyMeta(picked.architecture).label} uses text traits only (no face lock). Use Qwen-Image 2.1 [18+] or SenseNova for face lock.` }),
          qwen ? el("button", {
            type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Switch to Qwen-Image 2.1 [18+]",
            onclick: () => { phState.model = qwen.model_id; models.value = qwen.model_id; loraPick.draw(); updatePhotoWarn(); },
          }) : ""
        );
      } else {
        warnBox.replaceChildren();
      }
    }
    const peoplePick = peoplePicker(phState.people, { onChange: updatePhotoWarn });
    models = modelCardPicker("photo", phState.model, (id) => { phState.model = id; loraPick.draw(); updatePhotoWarn(); });
    updatePhotoWarn();
    const editFile = el("input", { type: "file", accept: "image/*", className: "hidden" });
    const editInfo = el("span", { className: "tiny muted", textContent: phState.editImage ? "Editing selected photo" : "" });
    const stage = el("div", { className: "b-stage" }, el("p", { className: "muted", textContent: "Your photo appears here." }));
    const jobArea = el("div");
    const strip = el("div", { className: "b-strip" });

    function resetStage() {
      stage.replaceChildren(el("p", { className: "muted", textContent: "Your photo appears here." }));
      strip.replaceChildren();
    }

    // The original stays; the larger copy is shown when it is ready.
    const enlargeButtons = (url) => {
      const buttons = [
        ["photo_natural", "Enlarge", "Twice as large, closest to the photo"],
        ["photo_cartoon", "Enlarge cartoon", "Crisp lines, for drawn pictures"],
        ["photo_repair", "Repair blurry", "Brings lost detail back. It guesses, so a face can change a little. 15 to 40 seconds"],
      ].map(([operation, text, title]) => el("button", {
        type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: text, title,
        onclick: async (e) => {
          buttons.forEach((b) => { b.disabled = true; });
          e.target.textContent = "Working…";
          try {
            const res = await api("/api/edit-room/process", { method: "POST", body: JSON.stringify({ media_url: url, operation }) });
            phState.results.unshift(res.output_url);
            toast(`${res.label} · ${res.width}×${res.height}`, res.not_done ? "error" : "ok");
            if (stage.contains(e.target)) drawStage(res.output_url);
          } catch (err) { toast(err.message, "error"); }
          finally { buttons.forEach((b) => { b.disabled = false; }); e.target.textContent = text; }
        },
      }));
      return buttons;
    };

    function drawStage(url) {
      if (!url) return resetStage();
      const img = el("img", {
        src: url,
        alt: "Generated photo",
        onclick: () => openLightbox(url),
        onerror: () => {
          phState.results = phState.results.filter((u) => u !== url);
          if (phState.editImage === url) { phState.editImage = null; editInfo.textContent = ""; }
          drawStage(phState.results[0]);
        },
      });
      stage.replaceChildren(
        img,
        el("div", { className: "b-row" },
          el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Edit this photo", onclick: () => { phState.editImage = url; editInfo.textContent = "Editing selected photo"; } }),
          ...enlargeButtons(url),
          el("a", { href: url, download: "", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Download" })
        )
      );
      strip.replaceChildren(...phState.results.slice(0, 10).map((u) => el("button", { type: "button", className: u === url ? "active" : "", onclick: () => drawStage(u) }, el("img", { src: u, alt: "" }))));
    }

    editFile.onchange = async () => {
      const f = editFile.files?.[0];
      if (!f) return;
      const up = await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: f.name, data_base64: await fileToBase64(f), kind: "image" }) });
      phState.editImage = up.url;
      editInfo.textContent = `Editing: ${f.name}`;
      drawStage(up.url);
    };

    const goBtn = el("button", {
      type: "button", className: "b-btn b-btn-primary b-btn-lg", textContent: "Make Photo",
      onclick: async () => {
        if (!promptInp.value.trim()) return toast("Describe the photo first", "error");
        goBtn.disabled = true;
        try {
          const n = phState.editImage ? 1 : Number(phState.count);
          const body = {
            task: "t2i", prompt: promptInp.value.trim(), style: phState.style, aspect: phState.aspect,
            finish: phState.finish, resolution: "1080p", quality: "best", model_name: phState.model || undefined,
            ...(phState.loras.size ? { lora_paths: [...phState.loras] } : {}),
            start_image: phState.editImage, characters: phState.editImage ? null : [...phState.people],
          };
          const res = await api(n > 1 ? "/api/quick-create/batch" : "/api/quick-create", { method: "POST", body: JSON.stringify(n > 1 ? { ...body, count: n } : body) });
          const jobs = (res.jobs || [res.job]).map((j) => ({ ...j, project_id: res.project_id }));
          await followJobs(jobs, jobArea, (take) => {
            if (take?.media_url) { phState.results.unshift(take.media_url); drawStage(take.media_url); }
          }, "photo");
        } catch (e) { toast(e.message, "error"); }
        finally { goBtn.disabled = false; }
      },
    });

    main.replaceChildren(
      el("div", { className: "b-head" }, el("div", {}, el("h1", { textContent: "Photo" }), el("p", { textContent: "Fast stills, face-locked portraits, or photo edits." }))),
      el("div", { className: "b-grid-2" },
        el("div", { className: "b-card" },
          el("div", { className: "b-label-row" }, el("span", { className: "b-label", textContent: "1. What is in it" }), enhanceBtn(promptInp, "photo", () => [...phState.people])),
          promptInp,
          el("div", { className: "b-row" },
            el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Edit a photo from PC", onclick: () => editFile.click() }),
            el("button", {
              type: "button", className: "b-btn-ghost b-btn-xs", textContent: "Clear photo",
              onclick: () => {
                phState.editImage = null;
                phState.results = [];
                editFile.value = "";
                editInfo.textContent = "";
                resetStage();
                toast("Photo cleared", "ok");
              },
            }),
            editFile, editInfo
          ),
          el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "2. Who is in it (face lock)" }), peoplePick),
          el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "3. Look" }), stylePills),
          el("div", { className: "b-grid-2" },
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Shape" }), aspectPills),
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Count" }), countPills)
          ),
          el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Finished size" }), Beta.finishSelect("photo", phState)),
          el("div", { className: "b-grid-2" },
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Model" }), models),
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "LoRAs (optional)" }), loraPick)
          ),
          warnBox,
          goBtn
        ),
        el("div", { className: "b-stack b-sticky" }, jobArea, stage, strip)
      )
    );
    if (phState.results[0]) {
      drawStage(phState.results[0]);
    } else if (phState.editImage) {
      stage.replaceChildren(
        el("img", { src: phState.editImage, alt: "Editing reference photo", onclick: () => openLightbox(phState.editImage) }),
        el("span", { className: "tiny muted", textContent: "Editing reference photo — describe the new scene, lighting, or outfit." })
      );
    }
  };

  // --- VIDEO ---
  const vdState = {
    mode: "t2v", people: new Set(), loras: new Set(), style: "Cinematic", aspect: "16:9", duration: "5",
    quality: "good", finish: "1080p", model: "", arch: "auto", startImage: null, endImage: null,
    sourceVideo: null, sourceStart: 0, whoReplaced: "", customSteps: false, steps: 14, results: [],
  };

  Beta.pages.video = async (main) => {
    if (Beta.pendingModel.video) {
      vdState.model = Beta.pendingModel.video;
      const found = Beta.state.models.find((m) => m.model_id === vdState.model);
      vdState.arch = found?.architecture || "auto";
      Beta.pendingModel.video = "";
    }
    const promptInp = el("textarea", { rows: 4, placeholder: "A woman walks into a quiet café, shakes rain off her coat and says \"You waited.\"", value: Beta.pendingWords || "" });
    Beta.pendingWords = "";
    const warnBox = el("div", { className: "tiny", style: "color:var(--warn)" });
    const startFile = el("input", { type: "file", accept: "image/*", className: "hidden" });
    const endFile = el("input", { type: "file", accept: "image/*", className: "hidden" });
    const swapFile = el("input", { type: "file", accept: "video/*", className: "hidden" });
    const startStatus = el("span", {
      className: "tiny muted",
      textContent: [vdState.startImage ? "Start photo loaded" : "", vdState.endImage ? "End photo loaded" : ""].filter(Boolean).join(" · "),
    });
    const swapStatus = el("span", {
      className: "tiny muted",
      textContent: vdState.sourceVideo ? "Video clip loaded" : "",
    });
    const startWrap = el("div", { className: `b-row${vdState.mode === "i2v" ? "" : " hidden"}` });
    const swapWrap = el("div", { className: `b-stack${vdState.mode === "swap" ? "" : " hidden"}`, style: "gap:8px;margin-top:6px" });
    const startSecInp = el("input", { type: "number", min: "0", step: "0.5", value: vdState.sourceStart, style: "width:100px", oninput: () => { vdState.sourceStart = Number(startSecInp.value || 0); } });
    const whoRepInp = el("input", { type: "text", placeholder: "Who gets replaced (e.g. the woman in the green coat)", value: vdState.whoReplaced, oninput: () => { vdState.whoReplaced = whoRepInp.value; } });

    const modePills = pillGroup([
      { v: "t2v", text: "From words" },
      { v: "i2v", text: "From a photo" },
      { v: "swap", text: "From a video" },
    ], vdState.mode, (v) => {
      vdState.mode = v;
      startWrap.classList.toggle("hidden", v !== "i2v");
      swapWrap.classList.toggle("hidden", v !== "swap");
    });

    const peoplePick = peoplePicker(vdState.people, { onChange: updateWarn });
    const stylePills = lookPicker(["Cinematic", "Realistic", "Anime", "3D cartoon", "Documentary", "Black and white"], vdState.style, (v) => { vdState.style = v; }, "1990s handheld camcorder, warm grain");
    const aspectPills = pillGroup(["16:9", "9:16", "1:1"], vdState.aspect, (v) => { vdState.aspect = v; });
    const durPills = pillGroup([{ v: "2", text: "2s" }, { v: "5", text: "5s" }, { v: "8", text: "8s" }, { v: "10", text: "10s" }], vdState.duration, (v) => { vdState.duration = v; });
    const qualPills = pillGroup([{ v: "preview", text: "Fast (480p)" }, { v: "good", text: "Good (576p)" }, { v: "best", text: "Best (720p)" }], vdState.quality, (v) => { vdState.quality = v; });

    const stepsChk = el("input", { type: "checkbox", checked: vdState.customSteps });
    const stepsOut = el("span", { className: "tiny mono", textContent: `${vdState.steps} steps` });
    const stepsSlider = el("input", { type: "range", min: "4", max: "30", step: "1", value: vdState.steps, disabled: !vdState.customSteps, style: "flex:1;accent-color:var(--accent)" });
    stepsChk.onchange = () => { vdState.customSteps = stepsChk.checked; stepsSlider.disabled = !vdState.customSteps; };
    stepsSlider.oninput = () => { vdState.steps = Number(stepsSlider.value); stepsOut.textContent = `${vdState.steps} steps`; };

    const loraPick = loraPicker(() => vdState.model || Beta.state.auto?.video, vdState.loras);
    const models = modelCardPicker("video", vdState.model, (id, arch) => { vdState.model = id; vdState.arch = arch; updateWarn(); loraPick.draw(); });
    const camSel = el("select", { style: "width:auto;padding:4px 8px;font-size:12px", "aria-label": "Insert camera move" },
      new Option("+ Camera move…", ""),
      new Option("Slow push-in", "Slow push-in."),
      new Option("Static tripod", "Static tripod shot."),
      new Option("Handheld close-up", "Handheld close-up."),
      new Option("Smooth tracking shot", "Smooth tracking shot."),
      new Option("Wide establishing shot", "Wide establishing shot."),
      new Option("Slow orbit", "Slow orbit around the subject.")
    );
    camSel.onchange = () => {
      if (!camSel.value) return;
      promptInp.value = promptInp.value.trim() ? `${promptInp.value.trim()} ${camSel.value}` : camSel.value;
      camSel.value = "";
    };

    const stage = el("div", { className: "b-stage" }, el("p", { className: "muted", textContent: "Your video clip appears here." }));
    const jobArea = el("div");
    const strip = el("div", { className: "b-strip" });

    function updateWarn() {
      const m = Beta.state.models.find((x) => x.model_id === vdState.model);
      const wanI2vLock = vdState.arch === "wan" && /i2v|a14b/i.test(m?.name || "");
      if (vdState.people.size && vdState.arch !== "auto" && vdState.arch !== "minimax-h3" && !wanI2vLock) {
        warnBox.textContent = `Note: ${familyMeta(vdState.arch).label} does not lock saved character faces — switch to MiniMax H3, Wan 2.2 A14B, or Auto Smart for face lock.`;
      } else {
        warnBox.textContent = "";
      }
    }

    function resetStage() {
      stage.replaceChildren(el("p", { className: "muted", textContent: "Your video clip appears here." }));
      strip.replaceChildren();
    }

    function drawStage(url) {
      if (!url) return resetStage();
      const vid = el("video", {
        src: url,
        controls: true,
        playsinline: true,
        onerror: () => {
          vdState.results = vdState.results.filter((u) => u !== url);
          drawStage(vdState.results[0]);
        },
      });
      stage.replaceChildren(
        vid,
        el("div", { className: "b-row" },
          el("a", { href: url, download: "", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Download Clip" }),
          el("button", { type: "button", className: "b-btn-ghost b-btn-xs", textContent: "Clear preview", onclick: () => { vdState.results = []; resetStage(); toast("Preview cleared", "ok"); } })
        )
      );
      strip.replaceChildren(...vdState.results.slice(0, 10).map((u) => el("button", { type: "button", className: u === url ? "active" : "", onclick: () => drawStage(u) }, el("video", { src: `${u}#t=0.5`, muted: true, preload: "metadata" }))));
    }

    startFile.onchange = async () => {
      const f = startFile.files?.[0];
      if (!f) return;
      const up = await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: f.name, data_base64: await fileToBase64(f), kind: "image" }) });
      vdState.startImage = up.url;
      startStatus.textContent = `Start: ${f.name}`;
      toast("Start photo loaded", "ok");
    };
    endFile.onchange = async () => {
      const f = endFile.files?.[0];
      if (!f) return;
      const up = await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: f.name, data_base64: await fileToBase64(f), kind: "image" }) });
      vdState.endImage = up.url;
      startStatus.textContent = `${startStatus.textContent ? `${startStatus.textContent} · ` : ""}End: ${f.name}`;
      toast("End photo loaded (MiniMax H3)", "ok");
    };
    swapFile.onchange = async () => {
      const f = swapFile.files?.[0];
      if (!f) return;
      swapStatus.textContent = "Uploading video…";
      const up = await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: f.name, data_base64: await fileToBase64(f), kind: "video" }) });
      vdState.sourceVideo = up.url;
      swapStatus.textContent = `Clip: ${f.name}`;
      toast("Video clip loaded", "ok");
    };

    startWrap.append(
      el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Choose Start Photo", onclick: () => startFile.click() }),
      el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Optional End Photo (H3)", onclick: () => endFile.click() }),
      el("button", {
        type: "button", className: "b-btn-ghost b-btn-xs", textContent: "Clear photo",
        onclick: () => {
          vdState.startImage = null;
          vdState.endImage = null;
          startFile.value = "";
          endFile.value = "";
          startStatus.textContent = "";
          toast("Start/end photo cleared", "ok");
        },
      }),
      startFile, endFile, startStatus
    );
    const analysisBox = el("div", { className: "b-card hidden", style: "padding:12px 14px;margin-top:8px;gap:8px" });
    const analyzeBtn = el("button", {
      type: "button", className: "b-btn b-btn-primary b-btn-sm", textContent: "Analyze & Recreate with Avatars",
      onclick: async () => {
        if (!vdState.sourceVideo) return toast("Upload a video clip first", "error");
        analyzeBtn.disabled = true;
        analyzeBtn.textContent = "Analyzing frames…";
        try {
          const res = await api("/api/studio/analyze-video", {
            method: "POST",
            body: JSON.stringify({
              video_url: vdState.sourceVideo,
              characters: [...vdState.people],
              instruction: promptInp.value.trim(),
            }),
          });
          analysisBox.classList.remove("hidden");
          const shots = Array.isArray(res.shots) ? res.shots : [];
          analysisBox.replaceChildren(
            el("div", { className: "b-between" },
              el("strong", { className: "tiny", textContent: `Synced Plan (${res.keyframes_analyzed || 0} frames · ${res.duration_sec}s · ${res.aspect}${res.has_audio ? " · Audio" : ""})` }),
              el("span", { className: "tiny muted", textContent: res.model_used || "" })
            ),
            el("p", { className: "tiny", textContent: res.summary || "" }),
            ...shots.map((s, idx) => el("div", { className: "tiny muted", style: "padding:6px 8px;border:1px solid var(--line);border-radius:8px" },
              el("strong", { textContent: `Shot ${idx + 1} (${s.start_sec}s · ${s.duration_sec}s · ${s.recommended_model || "Auto"}): ` }),
              el("span", { textContent: s.prompt || "" })
            )),
            el("div", { className: "b-row" },
              el("button", {
                type: "button", className: "b-btn b-btn-primary b-btn-xs", textContent: "Apply to Video",
                onclick: () => {
                  promptInp.value = res.combined_prompt || promptInp.value;
                  if (res.aspect) vdState.aspect = res.aspect;
                  if (res.style) vdState.style = res.style;
                  vdState.mode = "t2v";
                  startWrap.classList.add("hidden");
                  swapWrap.classList.add("hidden");
                  toast("Synced avatar prompt applied — click Make Video when ready", "ok");
                },
              }),
              el("button", {
                type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Open in Long Video",
                onclick: () => {
                  Beta.pendingIdea = shots.map((s, i) => `Shot ${i + 1} (${s.duration_sec}s): ${s.prompt}`).join("\n") || res.combined_prompt || "";
                  Beta.go("long");
                },
              })
            )
          );
          toast("Reference video analyzed", "ok");
        } catch (e) { toast(e.message, "error"); }
        finally {
          analyzeBtn.disabled = false;
          analyzeBtn.textContent = "Analyze & Recreate with Avatars";
        }
      },
    });

    swapWrap.append(
      el("div", { className: "b-row" },
        el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Choose Video Clip", onclick: () => swapFile.click() }),
        el("span", { className: "tiny muted", textContent: "Start at (s):" }), startSecInp,
        analyzeBtn,
        el("button", {
          type: "button", className: "b-btn-ghost b-btn-xs", textContent: "Clear video",
          onclick: () => {
            vdState.sourceVideo = null;
            swapFile.value = "";
            swapStatus.textContent = "";
            analysisBox.classList.add("hidden");
            toast("Video clip cleared", "ok");
          },
        }),
        swapFile, swapStatus
      ),
      whoRepInp,
      analysisBox
    );

    const goBtn = el("button", {
      type: "button", className: "b-btn b-btn-primary b-btn-lg", textContent: "Make Video",
      onclick: async () => {
        if (vdState.mode === "swap") {
          if (!vdState.sourceVideo) return toast("Upload a video clip first", "error");
          if (!vdState.whoReplaced.trim()) return toast("Say who gets replaced in the video", "error");
          if (!vdState.people.size) return toast("Pick a saved character to put into the video", "error");
        } else if (!promptInp.value.trim()) {
          return toast("Describe what happens first", "error");
        }
        goBtn.disabled = true;
        try {
          const payload = vdState.mode === "swap"
            ? {
                task: "t2v",
                prompt: vdState.whoReplaced.trim(),
                source_video: vdState.sourceVideo,
                source_start: Number(vdState.sourceStart || 0),
                duration_sec: Math.min(5, Number(vdState.duration)),
                characters: [...vdState.people],
                quality: vdState.quality, finish: vdState.finish,
                ...(vdState.customSteps ? { steps: Number(vdState.steps) } : {}),
              }
            : {
                task: vdState.mode, prompt: promptInp.value.trim(), style: vdState.style,
                aspect: vdState.aspect, duration_sec: Number(vdState.duration),
                quality: vdState.quality, finish: vdState.finish, model_name: vdState.model || undefined,
                ...(vdState.loras.size ? { lora_paths: [...vdState.loras] } : {}),
                start_image: vdState.mode === "i2v" ? vdState.startImage : null,
                end_image: vdState.mode === "i2v" ? vdState.endImage : null,
                characters: [...vdState.people],
                ...(vdState.customSteps ? { steps: Number(vdState.steps) } : {}),
              };
          const res = await api("/api/quick-create", { method: "POST", body: JSON.stringify(payload) });
          await followJobs([{ ...res.job, project_id: res.project_id }], jobArea, (take) => {
            if (take?.media_url) { vdState.results.unshift(take.media_url); drawStage(take.media_url); }
          }, "clip");
        } catch (e) { toast(e.message, "error"); }
        finally { goBtn.disabled = false; }
      },
    });

    main.replaceChildren(
      el("div", { className: "b-head" }, el("div", {}, el("h1", { textContent: "Video" }), el("p", { textContent: "Start from words, a photo, or swap a saved person into a video clip." }))),
      el("div", { className: "b-grid-2" },
        el("div", { className: "b-card" },
          el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "1. Start from" }), modePills, startWrap, swapWrap),
          el("div", { className: "b-label-row" },
            el("span", { className: "b-label", textContent: "2. What happens (quotes = spoken)" }),
            el("div", { className: "b-row" }, camSel, enhanceBtn(promptInp, "clip", () => [...vdState.people]))
          ),
          promptInp,
          el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "3. Who is in it" }), peoplePick),
          el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "4. Look" }), stylePills),
          el("div", { className: "b-grid-2" },
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Shape" }), aspectPills),
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Length" }), durPills)
          ),
          el("div", { className: "b-grid-2" },
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "5. Model (Smart Pick)" }), models),
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "LoRAs (optional)" }), loraPick)
          ),
          warnBox,
          el("div", { className: "b-field" },
            el("span", { className: "b-label", textContent: "Quality" }),
            qualPills,
            el("label", { className: "b-row tiny", style: "margin-top:6px" }, "Finished size", Beta.finishSelect("video", vdState)),
            el("div", { className: "b-row", style: "margin-top:6px" },
              el("label", { className: "b-row tiny" }, stepsChk, "Override steps"),
              stepsSlider, stepsOut
            )
          ),
          goBtn
        ),
        el("div", { className: "b-stack b-sticky" }, jobArea, stage, strip)
      )
    );
    if (vdState.results[0]) drawStage(vdState.results[0]);
  };

  // --- STUDIO (Unified Stage-First Single-Shot Canvas: Photo | Video | Polish) ---
  const stState = { tab: "photo" };

  Beta.pages.studio = async (main) => {
    if (Beta.pendingStudioTab) {
      stState.tab = Beta.pendingStudioTab;
      Beta.pendingStudioTab = "";
    }
    const modePills = pillGroup([
      { v: "photo", text: "Photo" },
      { v: "video", text: "Video" },
      { v: "polish", text: "Polish" },
    ], stState.tab, (v) => { stState.tab = v; drawStudio(); });

    const body = el("div");

    async function drawStudio() {
      const tmp = el("div");
      const pageKey = stState.tab === "polish" ? "edit" : stState.tab;
      await Beta.pages[pageKey](tmp);
      const grid = tmp.querySelector(".b-grid-2");
      if (!grid) { body.replaceChildren(tmp); return; }

      const card = grid.children[0];
      const stageCol = grid.children[1];
      card?.classList.add("b-inspector");
      stageCol?.classList.add("b-sticky");
      const stage = stageCol?.classList.contains("b-stage") ? stageCol : stageCol?.querySelector(".b-stage");
      stage?.classList.add("b-stage-hero");

      const continuity = el("div", { className: "b-row", style: "margin-top:8px" });
      if (stState.tab === "photo") {
        continuity.append(el("button", {
          type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Animate in Video →",
          onclick: () => {
            if (phState.results[0]) { vdState.mode = "i2v"; vdState.startImage = phState.results[0]; }
            stState.tab = "video";
            modePills.value = "video";
            drawStudio();
          },
        }));
      } else if (stState.tab === "video") {
        continuity.append(el("button", {
          type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Polish / 4K →",
          onclick: () => {
            stState.tab = "polish";
            modePills.value = "polish";
            drawStudio();
          },
        }));
      }

      const stageWrap = el("div", { className: "b-stack" }, stageCol, continuity);
      body.replaceChildren(el("div", { className: "b-studio-grid" }, stageWrap, card));
    }

    main.replaceChildren(
      el("div", { className: "b-head" },
        el("div", {}, el("h1", { textContent: "Studio" }), el("p", { textContent: "Stage-first canvas: create a photo, animate it into video, and polish to 4K in one place." })),
        modePills
      ),
      body
    );
    await drawStudio();
  };
})();
