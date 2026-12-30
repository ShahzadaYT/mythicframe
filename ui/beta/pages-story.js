// MythicFrame Beta UI — Long Video (My Film Storyboard + Smart Mix) & Short Drama (Clip Budget).
(() => {
  const { el, api, toast, openLightbox, openVideo, pillGroup, lookPicker, peoplePicker, loraPicker, enhanceBtn, modelCardPicker, recommendShotModel, familyMeta, readyModels } = window.Beta;

  // --- LONG VIDEO / MY FILM ---
  const lvState = {
    mode: "film", // "film" | "new"
    filter: "all",
    selected: new Set(),
    people: new Set(),
    loras: new Set(),
    model: "",
    kind: "",
    look: "Cinematic",
    shape: "16:9",
    quality: "good", finish: "1080p",
    length: "30",
    flow: "",
    photosFirst: false,
    briefId: null,
    timer: null,
  };

  Beta.pages.long = async (main) => {
    clearTimeout(lvState.timer);
    let activePid = localStorage.getItem("mf-beta-film") || (Beta.state.projects[0]?.id || "");
    if (!activePid && !lvState.briefId) lvState.mode = "new";

    const storyInp = el("textarea", { rows: 4, placeholder: "Lena finds an old letter in a kitchen drawer. She shows it to Omar. He knows who wrote it." });
    const kindPills = pillGroup([
      { v: "", text: "Story" },
      { v: "A tense thriller.", text: "Thriller" },
      { v: "A comedy.", text: "Comedy" },
      { v: "A film trailer.", text: "Trailer" },
      { v: "A documentary.", text: "Documentary" },
    ], lvState.kind, (v) => { lvState.kind = v; });
    const lookPills = lookPicker(["Cinematic", "Realistic", "Film noir", "Anime", "3D animated"], lvState.look, (v) => { lvState.look = v; }, "Warm 1970s film, soft light");
    const shapePills = pillGroup([{ v: "16:9", text: "Wide" }, { v: "9:16", text: "Tall" }, { v: "1:1", text: "Square" }], lvState.shape, (v) => { lvState.shape = v; });
    const qualPills = pillGroup([{ v: "preview", text: "Fast (480p)" }, { v: "good", text: "Good (576p)" }, { v: "best", text: "Best (720p)" }], lvState.quality, (v) => { lvState.quality = v; });
    const lenPills = pillGroup([{ v: "15", text: "15s" }, { v: "30", text: "30s" }, { v: "60", text: "1 min" }, { v: "120", text: "2 min" }], lvState.length, (v) => { lvState.length = v; });
    const flowPills = pillGroup([{ v: "", text: "Separate scenes (Recommended)" }, { v: "1", text: "One unbroken take" }], lvState.flow, (v) => { lvState.flow = v; });
    const photosCheck = el("input", { type: "checkbox", checked: lvState.photosFirst, onchange: () => { lvState.photosFirst = photosCheck.checked; } });
    const peoplePick = peoplePicker(lvState.people);
    const loraPick = loraPicker(() => lvState.model || Beta.state.auto?.video, lvState.loras);
    const modelPick = modelCardPicker("video", lvState.model, (id) => { lvState.model = id; loraPick.draw(); });

    const workspace = el("div", { className: "b-stack" });
    const projSel = el("select", { style: "width:auto;min-width:210px" }, new Option("Choose an existing film…", ""), ...Beta.state.projects.map((p) => new Option(p.name, p.id)));
    projSel.value = activePid;
    projSel.onchange = () => {
      activePid = projSel.value;
      lvState.selected.clear();
      localStorage.setItem("mf-beta-film", activePid);
      lvState.mode = activePid ? "film" : "new";
      drawWorkspace();
    };

    const deleteFilmBtn = el("button", {
      type: "button", className: "b-btn b-btn-danger b-btn-sm", textContent: "Delete Film",
      onclick: async () => {
        if (!activePid) return;
        const proj = Beta.state.projects.find((p) => p.id === activePid);
        if (!confirm(`Delete "${proj?.name || "this film"}" and all of its shots?`)) return;
        await api(`/api/projects/${activePid}`, { method: "DELETE" });
        lvState.selected.clear();
        await Beta.refreshState();
        activePid = Beta.state.projects[0]?.id || "";
        localStorage.setItem("mf-beta-film", activePid);
        if (!activePid) lvState.mode = "new";
        toast("Film deleted", "ok");
        Beta.go("long");
      },
    });

    const modePills = pillGroup([
      { v: "film", text: "My Film" },
      { v: "new", text: "+ New Film" },
    ], lvState.mode, (v) => { lvState.mode = v; drawWorkspace(); });

    const makeFilmBtn = el("button", {
      type: "button", className: "b-btn b-btn-primary b-btn-lg", textContent: "Plan & Build Film",
      onclick: async () => {
        if (!storyInp.value.trim()) return toast("Write your story first", "error");
        makeFilmBtn.disabled = true;
        try {
          const res = await api("/api/long-video", {
            method: "POST",
            body: JSON.stringify({
              story: `${lvState.kind ? `${lvState.kind} ` : ""}${storyInp.value.trim()}`,
              seconds: Number(lvState.length),
              people: [...lvState.people],
              shape: lvState.shape,
              quality: lvState.quality, finish: lvState.finish,
              look: lvState.look,
              photos_first: lvState.photosFirst,
              one_take: Boolean(lvState.flow),
            }),
          });
          lvState.briefId = res.id;
          lvState.mode = "film";
          modePills.value = "film";
          drawWorkspace();
        } catch (e) { toast(e.message, "error"); }
        finally { makeFilmBtn.disabled = false; }
      },
    });

    function renderNewWizard() {
      workspace.replaceChildren(
        el("div", { className: "b-card", style: "max-width:820px;margin:0 auto;width:100%" },
          el("h2", { textContent: "New Film Setup" }),
          el("div", { className: "b-label-row" }, el("span", { className: "b-label", textContent: "1. What is the story?" }), enhanceBtn(storyInp, "story", () => [...lvState.people])),
          storyInp,
          kindPills,
          el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "2. Who is in it?" }), peoplePick),
          el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "3. Look" }), lookPills),
          el("div", { className: "b-grid-2" },
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Shape" }), shapePills),
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Quality" }), qualPills, el("label", { className: "b-row tiny", style: "margin-top:6px" }, "Finished size", Beta.finishSelect("video", lvState)))
          ),
          el("div", { className: "b-grid-2" },
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "4. Length" }), lenPills),
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Flow" }), flowPills)
          ),
          el("label", { className: "b-row tiny" }, photosCheck, "Review scene photos before making video clips"),
          el("details", { className: "b-details" },
            el("summary", { textContent: "Optional: Default Model & LoRAs" }),
            el("div", { className: "b-stack", style: "margin-top:10px" },
              el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Model" }), modelPick),
              el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "LoRAs" }), loraPick)
            )
          ),
          makeFilmBtn
        )
      );
    }

    async function drawWorkspace() {
      clearTimeout(lvState.timer);
      deleteFilmBtn.classList.toggle("hidden", !activePid || lvState.mode !== "film");
      if (lvState.mode === "new") return renderNewWizard();

      if (lvState.briefId) {
        const b = await api(`/api/director/brief/${lvState.briefId}`).catch(() => ({ state: "failed", error: "Brief unavailable" }));
        if (b.state === "working") {
          workspace.replaceChildren(el("div", { className: "b-card" },
            el("h2", { textContent: "Writing scenes…" }),
            el("p", { className: "muted", textContent: `${b.step || "Working"}…` }),
            el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Stop", onclick: async () => { await api(`/api/director/brief/${b.id}/stop`, { method: "POST", body: "{}" }); lvState.briefId = null; drawWorkspace(); } })
          ));
          lvState.timer = setTimeout(drawWorkspace, 1500);
          return;
        }
        lvState.briefId = null;
        if (b.state === "done" && b.project_id) {
          activePid = b.project_id;
          localStorage.setItem("mf-beta-film", activePid);
          await Beta.refreshState();
          projSel.replaceChildren(new Option("Choose an existing film…", ""), ...Beta.state.projects.map((p) => new Option(p.name, p.id)));
          projSel.value = activePid;
        } else if (b.state === "failed") {
          toast(b.error || "Could not write scenes", "error");
        }
      }

      const proj = activePid ? await api(`/api/projects/${activePid}`).catch(() => null) : null;
      if (!proj?.shots?.length) {
        workspace.replaceChildren(el("div", { className: "b-card" },
          el("h2", { textContent: proj ? proj.name : "No Film Selected" }),
          el("p", { className: "muted", textContent: "Pick an existing film above or click + New Film to write a new story." })
        ));
        return;
      }

      const shots = proj.shots;
      const takes = proj.takes || [];
      const busy = shots.filter((s) => ["queued", "running"].includes(s.job?.state));
      const cut = proj.cuts?.[0];
      if (busy.length) lvState.timer = setTimeout(drawWorkspace, 2500);

      const readyCount = shots.filter((s) => Boolean(s.take_id)).length;
      const failedCount = shots.filter((s) => ["failed", "cancelled"].includes(s.job?.state)).length;
      const totalSec = Math.round(shots.reduce((acc, s) => acc + Number(s.duration_sec || 4), 0));
      const timeText = totalSec >= 60 ? `${Math.floor(totalSec / 60)}m ${totalSec % 60}s` : `${totalSec}s`;

      const videoModels = readyModels("video");
      const familyChoices = ["minimax-h3", "ltx", "wan"]
        .map((arch) => ({ arch, model: Beta.firstModelForArch("video", arch), meta: familyMeta(arch) }))
        .filter((x) => x.model);

      const smartMixBtn = el("button", {
        type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "✨ Apply Smart Mix (H3 + LTX + Wan)",
        onclick: async () => {
          smartMixBtn.disabled = true;
          try {
            await Promise.all(shots.map((s) => {
              const rec = recommendShotModel(s);
              return rec.model_id ? api(`/api/shots/${s.id}`, { method: "PATCH", body: JSON.stringify({ model_name: rec.model_id }) }) : null;
            }));
            toast("Smart Mix assigned per shot", "ok");
            drawWorkspace();
          } catch (e) { toast(e.message, "error"); }
          finally { smartMixBtn.disabled = false; }
        },
      });

      const renderMissingBtn = el("button", {
        type: "button", className: "b-btn b-btn-primary b-btn-sm", textContent: proj.auto_join === "photos" ? "Make Clips from Photos" : "Render Missing Clips",
        onclick: async () => {
          await api(`/api/projects/${proj.id}/long-video`, { method: "POST", body: JSON.stringify({ quality: lvState.quality, finish: lvState.finish, smart_mix: true, batch_by_model: true, allow_nsfw: Beta.nsfwEnabled() }) });
          toast("Queued missing clips (Smart Mix + Batched)", "ok");
          drawWorkspace();
        },
      });

      const joinBtn = el("button", {
        type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Join Final Film",
        onclick: async () => {
          await api(`/api/projects/${proj.id}/cut`, { method: "POST", body: JSON.stringify({ transition: "cut", look: "none", normalize_lufs: true, every_shot: true }) });
          toast("Joined final film", "ok");
          drawWorkspace();
        },
      });

      const filterPills = pillGroup([
        { v: "all", text: `All (${shots.length})` },
        { v: "ready", text: `Ready (${readyCount})` },
        { v: "pending", text: `Pending (${shots.length - readyCount - failedCount})` },
        { v: "failed", text: `Failed / Cancelled (${failedCount})` },
      ], lvState.filter, (v) => { lvState.filter = v; drawWorkspace(); });

      const bulkDelBtn = el("button", {
        type: "button", className: "b-btn b-btn-danger b-btn-sm",
        textContent: `Delete selected (${lvState.selected.size})`,
        disabled: lvState.selected.size === 0,
        onclick: async () => {
          const ids = [...lvState.selected];
          if (!ids.length || !confirm(`Delete ${ids.length} selected shot(s)?`)) return;
          await Promise.all(ids.map((id) => api(`/api/shots/${id}`, { method: "DELETE" })));
          lvState.selected.clear();
          toast(`Deleted ${ids.length} shot(s)`, "ok");
          drawWorkspace();
        },
      });

      const timelineStrip = el("div", { className: "b-timeline-strip" }, ...shots.map((s, idx) => {
        const take = takes.find((t) => t.id === s.take_id);
        const thumbUrl = take?.poster_url || s.photo_url || "";
        const curModel = videoModels.find((m) => m.model_id === s.model_name);
        const rec = recommendShotModel(s);
        const meta = familyMeta(curModel?.architecture || rec.arch);
        return el("button", {
          type: "button", className: "b-tl-tile",
          onclick: () => {
            const card = document.getElementById(`b-shot-${s.id}`);
            if (card) {
              card.scrollIntoView({ behavior: "smooth", block: "center" });
              card.classList.add("b-shot-highlight");
              setTimeout(() => card.classList.remove("b-shot-highlight"), 1400);
            }
          },
        },
          thumbUrl ? el("img", { src: thumbUrl, alt: "", className: "b-tl-thumb" }) : el("div", { className: "b-tl-thumb", textContent: `#${idx + 1}` }),
          el("div", { className: "b-between tiny" },
            el("strong", { textContent: `#${idx + 1} · ${Number(s.duration_sec || 4)}s` }),
            el("span", { className: `b-badge ${meta.badge}`, textContent: meta.short })
          )
        );
      }));

      const visibleShots = shots.filter((s) => {
        if (lvState.filter === "ready") return Boolean(s.take_id);
        if (lvState.filter === "failed") return ["failed", "cancelled"].includes(s.job?.state);
        if (lvState.filter === "pending") return !s.take_id && !["failed", "cancelled"].includes(s.job?.state);
        return true;
      });

      const shotCards = visibleShots.map((s) => {
        const idx = shots.indexOf(s);
        const take = takes.find((t) => t.id === s.take_id);
        const thumbUrl = take?.poster_url || s.photo_url || "";
        const rec = recommendShotModel(s);
        const curModel = videoModels.find((m) => m.model_id === s.model_name);
        const curArch = curModel?.architecture || "auto";
        const meta = familyMeta(curModel?.architecture || rec.arch);

        const chk = el("input", {
          type: "checkbox", checked: lvState.selected.has(s.id),
          onchange: () => { chk.checked ? lvState.selected.add(s.id) : lvState.selected.delete(s.id); bulkDelBtn.textContent = `Delete selected (${lvState.selected.size})`; bulkDelBtn.disabled = lvState.selected.size === 0; },
        });
        const titleInp = el("input", { type: "text", value: s.title || `Shot ${idx + 1}`, style: "padding:4px 8px;font-weight:600;font-size:13.5px" });
        titleInp.onchange = () => api(`/api/shots/${s.id}`, { method: "PATCH", body: JSON.stringify({ title: titleInp.value.trim() }) });

        const promptArea = el("textarea", { rows: 3, value: s.prompt || "" });
        promptArea.onchange = () => api(`/api/shots/${s.id}`, { method: "PATCH", body: JSON.stringify({ prompt: promptArea.value.trim() }) });

        const modelPills = el("div", { className: "b-pills" },
          el("button", {
            type: "button", className: `b-choice${!s.model_name || curArch === "auto" ? " active" : ""}`, textContent: `Auto (${familyMeta(rec.arch).short})`,
            onclick: async () => { await api(`/api/shots/${s.id}`, { method: "PATCH", body: JSON.stringify({ model_name: "auto" }) }); drawWorkspace(); },
          }),
          ...familyChoices.map(({ arch, model, meta: fm }) => el("button", {
            type: "button", className: `b-choice${curArch === arch ? " active" : ""}`, textContent: fm.short,
            onclick: async () => { await api(`/api/shots/${s.id}`, { method: "PATCH", body: JSON.stringify({ model_name: model.model_id }) }); toast(`Shot ${idx + 1} → ${fm.label}`, "ok"); drawWorkspace(); },
          }))
        );

        const thumbNode = thumbUrl
          ? el("img", { src: thumbUrl, alt: s.title, className: "b-shot-thumb-lg", onclick: () => take?.media_url ? openVideo(take.media_url) : openLightbox(thumbUrl) })
          : el("div", { className: "b-shot-thumb-lg", textContent: "No media" });

        return el("div", { className: "b-shot-card-v2", id: `b-shot-${s.id}` },
          el("div", { className: "b-between" },
            el("div", { className: "b-row", style: "flex:1;min-width:0" },
              chk,
              el("span", { className: "tiny muted mono", textContent: `#${idx + 1}` }),
              el("div", { style: "flex:1;min-width:120px" }, titleInp),
              el("span", { className: "tiny muted", textContent: `${Number(s.duration_sec || 4)}s` })
            ),
            el("div", { className: "b-row" },
              el("span", { className: `b-badge ${meta.badge}`, textContent: s.model_name ? meta.short : `Rec: ${meta.short}` }),
              el("span", { className: `b-badge ${take ? "b-badge-ok" : s.job?.state === "failed" ? "b-badge-bad" : ""}`, textContent: s.job?.state === "running" ? `${Math.round((s.job.progress || 0) * 100)}%` : take ? "Ready" : (s.job?.state || "Pending") }),
              el("button", {
                type: "button", className: "b-btn b-btn-danger b-btn-xs", textContent: "Delete",
                onclick: async () => {
                  if (!confirm(`Delete shot #${idx + 1}?`)) return;
                  await api(`/api/shots/${s.id}`, { method: "DELETE" });
                  lvState.selected.delete(s.id);
                  toast(`Shot #${idx + 1} deleted`, "ok");
                  drawWorkspace();
                },
              })
            )
          ),
          el("div", { className: "b-shot-media-row" },
            thumbNode,
            el("div", { className: "b-stack", style: "gap:4px" },
              el("div", { className: "b-label-row" }, el("span", { className: "tiny muted", textContent: "Prompt" }), enhanceBtn(promptArea, "clip")),
              promptArea
            )
          ),
          el("div", { className: "b-between" },
            el("div", { className: "b-stack", style: "gap:4px" }, modelPills, el("span", { className: "tiny muted", textContent: rec.reason })),
            el("div", { className: "b-row" },
              take?.media_url ? el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Play", onclick: () => openVideo(take.media_url) }) : "",
              el("button", {
                type: "button", className: "b-btn b-btn-primary b-btn-xs", textContent: take ? "Redo" : "Make",
                onclick: async () => {
                  await api(`/api/projects/${proj.id}/long-video`, { method: "POST", body: JSON.stringify({ quality: lvState.quality, finish: lvState.finish, shot_ids: [s.id] }) });
                  toast(`Queued shot #${idx + 1}`, "ok");
                  drawWorkspace();
                },
              })
            )
          )
        );
      });

      const nsfwMixToggle = el("label", { className: "b-row tiny", style: "cursor:pointer;gap:4px", title: "Include 18+ / Uncensored models when applying Smart Mix" },
        el("input", {
          type: "checkbox",
          checked: Beta.nsfwEnabled(),
          onchange: (e) => { Beta.setNsfwEnabled(e.target.checked); drawWorkspace(); },
        }),
        "18+ Mix"
      );

      workspace.replaceChildren(
        el("div", { className: "b-card" },
          el("div", { className: "b-between" },
            el("div", {}, el("h2", { textContent: proj.name }), el("span", { className: "tiny muted", textContent: `${shots.length} shots · ${timeText} total · ${readyCount} ready · ${failedCount} failed · ${busy.length} active` })),
            el("div", { className: "b-row" }, nsfwMixToggle, smartMixBtn, el("label", { className: "b-row tiny" }, "Finished size", Beta.finishSelect("video", lvState)), renderMissingBtn, joinBtn)
          ),
          cut ? el("div", { className: "b-stage", style: "min-height:auto;padding:12px" },
            el("video", { src: cut.cut_url, controls: true, preload: "metadata" }),
            el("div", { className: "b-row" },
              el("a", { href: cut.cut_url, download: "", className: "b-btn b-btn-primary b-btn-sm", textContent: "Download Film MP4" }),
              cut.fcpxml_url ? el("a", { href: cut.fcpxml_url, download: "", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Export Resolve FCPXML" }) : ""
            )
          ) : "",
          timelineStrip,
          el("div", { className: "b-between" },
            filterPills,
            el("div", { className: "b-row" },
              el("button", {
                type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Select failed/cancelled",
                onclick: () => {
                  shots.filter((s) => ["failed", "cancelled"].includes(s.job?.state)).forEach((s) => lvState.selected.add(s.id));
                  drawWorkspace();
                },
              }),
              lvState.selected.size ? el("button", { type: "button", className: "b-btn-ghost b-btn-xs", textContent: "Clear selection", onclick: () => { lvState.selected.clear(); drawWorkspace(); } }) : "",
              bulkDelBtn
            )
          )
        ),
        shotCards.length ? el("div", { className: "b-shots-grid" }, ...shotCards) : el("div", { className: "b-card" }, el("p", { className: "muted", textContent: "No shots match this filter." }))
      );
    }

    main.replaceChildren(
      el("div", { className: "b-head" },
        el("div", {}, el("h1", { textContent: "Long Video · My Film" }), el("p", { textContent: "Full-width storyboard: manage shots, delete failed takes, and mix MiniMax H3, LTX 2.5, and Wan 2.2." })),
        el("div", { className: "b-row" }, modePills, projSel, deleteFilmBtn)
      ),
      workspace
    );
    drawWorkspace();
  };

  // --- SHORT DRAMA ---
  const sdState = { mode: "", seriesId: "", episodeId: "", budget: "8", quality: "good", finish: "1080p", model: "", loras: new Set(), safezone: false, cast: new Set() };

  Beta.pages.drama = async (main) => {
    const meta = await api("/api/drama/meta").catch(() => ({ sample_script: "" }));
    const seriesRes = await api("/api/drama/series").catch(() => ({ series: [] }));
    const seriesList = seriesRes.series || [];
    if (!sdState.seriesId && seriesList[0]) sdState.seriesId = seriesList[0].id;

    let seriesDetail = sdState.seriesId ? await api(`/api/drama/series/${sdState.seriesId}`).catch(() => null) : null;
    let eps = seriesDetail?.episodes || [];
    if (!sdState.episodeId && eps[0]) sdState.episodeId = eps[0].id;
    if (!sdState.mode) sdState.mode = sdState.episodeId ? "board" : "new";

    const seriesSel = el("select", { style: "width:auto;min-width:190px" }, new Option("+ New Series", ""), ...seriesList.map((s) => new Option(`${s.title} (${s.genre})`, s.id)));
    seriesSel.value = sdState.seriesId;
    const epSel = el("select", { style: "width:auto;min-width:180px" });
    const modePills = pillGroup([
      { v: "board", text: "Episode Storyboard" },
      { v: "new", text: "+ New Episode" },
    ], sdState.mode, (v) => { sdState.mode = v; drawDrama(); });

    const seriesTitleInp = el("input", { type: "text", placeholder: "Series name (e.g. Rooftop Debt)" });
    const epTitleInp = el("input", { type: "text", placeholder: "Episode name (e.g. The Ledger)" });
    const locInp = el("input", { type: "text", placeholder: "Rainy rooftop at night, neon signs" });
    const castPick = peoplePicker(sdState.cast);
    const scriptInp = el("textarea", { rows: 7, placeholder: "Maya [whisper]: Don't turn around.\nKai [tense]: Only two people had the code." });
    const budgetPills = pillGroup([
      { v: "6", text: "Tight (6 clips)" },
      { v: "8", text: "Balanced (8 clips)" },
      { v: "10", text: "Standard (10 clips)" },
      { v: "0", text: "Every line" },
    ], sdState.budget, (v) => { sdState.budget = v; });
    const qualPills = pillGroup([{ v: "preview", text: "Fast (480p)" }, { v: "good", text: "Good (576p)" }, { v: "best", text: "Best (720p)" }], sdState.quality, (v) => { sdState.quality = v; });
    const sdLoraPick = loraPicker(() => sdState.model || Beta.state.auto?.video, sdState.loras);
    const modelPick = modelCardPicker("video", sdState.model, (id) => { sdState.model = id; sdLoraPick.draw(); });

    const workspace = el("div", { className: "b-stack" });

    function refreshEpSelect() {
      epSel.replaceChildren(
        new Option(eps.length ? "Choose episode…" : "No episodes yet", ""),
        ...eps.map((e) => new Option(`Ep ${e.episode_number}: ${e.title}`, e.id))
      );
      epSel.value = sdState.episodeId;
    }

    const buildEpBtn = el("button", {
      type: "button", className: "b-btn b-btn-primary b-btn-lg", textContent: "Build Grouped Storyboard",
      onclick: async () => {
        if (!scriptInp.value.trim()) return toast("Write or load a script first", "error");
        buildEpBtn.disabled = true;
        try {
          let sid = sdState.seriesId;
          if (!sid) {
            const s = await api("/api/drama/series", { method: "POST", body: JSON.stringify({ title: seriesTitleInp.value.trim() || "My Drama", genre: "Thriller" }) });
            sid = s.id;
            sdState.seriesId = sid;
          }
          const existingNames = new Set((seriesDetail?.cast || []).map((c) => c.persona_id || c.name.toLowerCase()));
          for (const pid of sdState.cast) {
            if (!existingNames.has(pid)) {
              await api(`/api/drama/series/${sid}/cast`, { method: "POST", body: JSON.stringify({ persona_id: pid }) }).catch(() => {});
            }
          }
          const ep = await api(`/api/drama/series/${sid}/episodes`, {
            method: "POST",
            body: JSON.stringify({
              episode_number: eps.length + 1,
              title: epTitleInp.value.trim() || `Episode ${eps.length + 1}`,
              location: locInp.value.trim(),
              script: scriptInp.value.trim(),
              resolution: "480p",
              model_name: sdState.model || undefined,
              max_clips: Number(sdState.budget) || null,
            }),
          });
          sdState.episodeId = ep.id;
          sdState.mode = "board";
          toast("Episode storyboard created", "ok");
          Beta.go("drama");
        } catch (e) { toast(e.message, "error"); }
        finally { buildEpBtn.disabled = false; }
      },
    });

    async function drawDrama() {
      refreshEpSelect();
      if (sdState.mode === "new") {
        workspace.replaceChildren(
          el("div", { className: "b-card", style: "max-width:820px;margin:0 auto;width:100%" },
            el("h2", { textContent: "New Episode Setup" }),
            !sdState.seriesId ? el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Series name" }), seriesTitleInp) : "",
            el("div", { className: "b-grid-2" },
              el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Episode name" }), epTitleInp),
              el("div", { className: "b-field" }, el("div", { className: "b-label-row" }, el("span", { className: "b-label", textContent: "Where it happens" }), enhanceBtn(locInp, "place")), locInp)
            ),
            el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Cast (saved people in this series)" }), castPick),
            el("div", { className: "b-field" },
              el("div", { className: "b-label-row" },
                el("span", { className: "b-label", textContent: "Script (Speaker [mood]: line)" }),
                el("div", { className: "b-row" },
                  el("button", { type: "button", className: "b-btn-ghost b-btn-xs", textContent: "Let Director write it", onclick: () => Beta.go("director") }),
                  el("button", { type: "button", className: "b-btn-ghost b-btn-xs", textContent: "Load sample", onclick: () => { scriptInp.value = meta.sample_script || ""; } })
                )
              ),
              scriptInp
            ),
            el("div", { className: "b-grid-2" },
              el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Clip Budget (groups lines automatically)" }), budgetPills),
              el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Quality" }), qualPills, el("label", { className: "b-row tiny", style: "margin-top:6px" }, "Finished size", Beta.finishSelect("video", sdState)))
            ),
            el("div", { className: "b-grid-2" },
              el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Default Video Model (can still mix per clip)" }), modelPick),
              el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "LoRAs (optional)" }), sdLoraPick)
            ),
            buildEpBtn
          )
        );
        return;
      }

      if (!sdState.episodeId) {
        workspace.replaceChildren(el("div", { className: "b-card" },
          el("h2", { textContent: "No Episode Selected" }),
          el("p", { className: "muted", textContent: "Pick an episode above or switch to + New Episode to build one." })
        ));
        return;
      }

      const ep = await api(`/api/drama/episodes/${sdState.episodeId}`).catch(() => null);
      if (!ep) return;
      const proj = ep.project_id ? await api(`/api/projects/${ep.project_id}`).catch(() => null) : null;
      const shots = proj?.shots || [];
      const takes = proj?.takes || [];
      const cut = proj?.cuts?.[0];
      const videoModels = readyModels("video");
      const familyChoices = ["minimax-h3", "ltx", "wan"]
        .map((arch) => ({ arch, model: Beta.firstModelForArch("video", arch), meta: familyMeta(arch) }))
        .filter((x) => x.model);

      const phoneVideo = el("video", { controls: true, playsinline: true, className: cut?.cut_url ? "" : "hidden", src: cut?.cut_url || "" });
      const phoneEmpty = el("span", { className: `tiny muted${cut?.cut_url ? " hidden" : ""}`, style: "padding:16px;text-align:center", textContent: "Join or click Play on any clip to preview in 9:16" });
      const safeOverlay = el("div", { className: `b-safezone${sdState.safezone ? "" : " hidden"}` });
      const safeCheck = el("input", { type: "checkbox", checked: sdState.safezone, onchange: () => { sdState.safezone = safeCheck.checked; safeOverlay.classList.toggle("hidden", !sdState.safezone); } });

      const smartMixBtn = el("button", {
        type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "✨ Apply Smart Mix (H3 + LTX + Wan)",
        onclick: async () => {
          smartMixBtn.disabled = true;
          try {
            await Promise.all(shots.map((sh) => {
              const rec = recommendShotModel(sh);
              return rec.model_id ? api(`/api/shots/${sh.id}`, { method: "PATCH", body: JSON.stringify({ model_name: rec.model_id }) }) : null;
            }));
            toast("Smart Mix assigned per clip", "ok");
            drawDrama();
          } catch (e) { toast(e.message, "error"); }
          finally { smartMixBtn.disabled = false; }
        },
      });

      const switchAllSel = el("select", { style: "width:auto;padding:6px 10px;font-size:12.5px" },
        new Option("Switch all clips to…", ""),
        new Option("Auto (best for each)", "auto"),
        ...videoModels.map((m) => new Option(`${familyMeta(m.architecture).short}: ${m.name}`, m.model_id))
      );
      switchAllSel.onchange = async () => {
        const val = switchAllSel.value;
        if (!val) return;
        switchAllSel.disabled = true;
        try {
          await Promise.all(shots.map((sh) => api(`/api/shots/${sh.id}`, { method: "PATCH", body: JSON.stringify({ model_name: val }) })));
          toast("Updated model for all clips", "ok");
          drawDrama();
        } catch (e) { toast(e.message, "error"); }
        finally { switchAllSel.disabled = false; switchAllSel.value = ""; }
      };

      const delEpBtn = el("button", {
        type: "button", className: "b-btn b-btn-danger b-btn-sm", textContent: "Delete Episode",
        onclick: async () => {
          if (!ep.project_id || !confirm(`Delete "${ep.title}" and all its clips?`)) return;
          await api(`/api/projects/${ep.project_id}`, { method: "DELETE" });
          sdState.episodeId = "";
          toast("Episode deleted", "ok");
          Beta.go("drama");
        },
      });

      const beatCards = shots.map((sh, i) => {
        const tk = takes.find((t) => t.id === sh.take_id);
        const thumbUrl = tk?.poster_url || sh.photo_url || "";
        const rec = recommendShotModel(sh);
        const curModel = videoModels.find((m) => m.model_id === sh.model_name);
        const curArch = curModel?.architecture || "auto";
        const metaF = familyMeta(curModel?.architecture || rec.arch);

        const promptArea = el("textarea", { rows: 2, value: sh.prompt || "" });
        promptArea.onchange = () => api(`/api/shots/${sh.id}`, { method: "PATCH", body: JSON.stringify({ prompt: promptArea.value.trim() }) });

        const modelPills = el("div", { className: "b-pills" },
          el("button", {
            type: "button", className: `b-choice${!sh.model_name || curArch === "auto" ? " active" : ""}`, textContent: `Auto (${familyMeta(rec.arch).short})`,
            onclick: async () => { await api(`/api/shots/${sh.id}`, { method: "PATCH", body: JSON.stringify({ model_name: "auto" }) }); drawDrama(); },
          }),
          ...familyChoices.map(({ arch, model, meta: fm }) => el("button", {
            type: "button", className: `b-choice${curArch === arch ? " active" : ""}`, textContent: fm.short,
            onclick: async () => { await api(`/api/shots/${sh.id}`, { method: "PATCH", body: JSON.stringify({ model_name: model.model_id }) }); toast(`Clip ${i + 1} → ${fm.label}`, "ok"); drawDrama(); },
          }))
        );

        const previewBeat = () => {
          if (tk?.media_url) {
            phoneVideo.src = tk.media_url;
            phoneVideo.classList.remove("hidden");
            phoneEmpty.classList.add("hidden");
            phoneVideo.play().catch(() => {});
          } else if (thumbUrl) {
            openLightbox(thumbUrl);
          }
        };

        return el("div", { className: "b-shot-card-v2" },
          el("div", { className: "b-between" },
            el("strong", { textContent: `${i + 1}. ${sh.title} (${Number(sh.duration_sec || 3)}s)` }),
            el("div", { className: "b-row" },
              el("span", { className: `b-badge ${metaF.badge}`, textContent: sh.model_name ? metaF.short : `Rec: ${metaF.short}` }),
              el("span", { className: `b-badge ${tk ? "b-badge-ok" : sh.job?.state === "failed" ? "b-badge-bad" : ""}`, textContent: tk ? "Ready" : (sh.job?.state || "Pending") }),
              el("button", {
                type: "button", className: "b-btn b-btn-danger b-btn-xs", textContent: "Delete",
                onclick: async () => {
                  if (!confirm(`Delete clip #${i + 1}?`)) return;
                  await api(`/api/shots/${sh.id}`, { method: "DELETE" });
                  toast(`Clip #${i + 1} deleted`, "ok");
                  drawDrama();
                },
              })
            )
          ),
          el("div", { className: "b-shot-media-row" },
            thumbUrl ? el("img", { src: thumbUrl, className: "b-shot-thumb-lg", onclick: previewBeat }) : el("div", { className: "b-shot-thumb-lg", textContent: `Clip ${i + 1}` }),
            el("div", { className: "b-stack", style: "gap:4px" },
              el("div", { className: "b-label-row" }, el("span", { className: "tiny muted", textContent: "Beat Prompt" }), enhanceBtn(promptArea, "clip")),
              promptArea
            )
          ),
          el("div", { className: "b-between" },
            el("div", { className: "b-stack", style: "gap:4px" }, modelPills, el("span", { className: "tiny muted", textContent: rec.reason })),
            el("div", { className: "b-row" },
              tk?.media_url ? el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Play in Phone", onclick: previewBeat }) : "",
              el("button", {
                type: "button", className: "b-btn b-btn-primary b-btn-xs", textContent: tk ? "Redo" : "Make",
                onclick: async () => {
                  await api(`/api/projects/${proj.id}/long-video`, { method: "POST", body: JSON.stringify({ quality: sdState.quality, finish: sdState.finish, shot_ids: [sh.id] }) });
                  toast(`Queued clip #${i + 1}`, "ok");
                  drawDrama();
                },
              })
            )
          )
        );
      });

      workspace.replaceChildren(
        el("div", { className: "b-drama-grid" },
          el("div", { className: "b-card" },
            el("div", { className: "b-between" },
              el("div", {}, el("h2", { textContent: ep.title }), el("span", { className: "tiny muted", textContent: `${shots.length} grouped clips · ${ep.location || "No location"}` })),
              el("div", { className: "b-row" },
                el("label", { className: "b-row tiny", style: "cursor:pointer;gap:4px", title: "Include 18+ / Uncensored models when applying Smart Mix" },
                  el("input", {
                    type: "checkbox",
                    checked: Beta.nsfwEnabled(),
                    onchange: (e) => { Beta.setNsfwEnabled(e.target.checked); drawDrama(); },
                  }),
                  "18+ Mix"
                ),
                smartMixBtn,
                switchAllSel,
                el("label", { className: "b-row tiny" }, "Finished size", Beta.finishSelect("video", sdState)),
                el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Make Photos", onclick: async () => { await api(`/api/drama/episodes/${ep.id}/render-all`, { method: "POST", body: JSON.stringify({ backend: "scene-photo", quality: sdState.quality, finish: sdState.finish, missing_only: true }) }); toast("Queued photos", "ok"); } }),
                el("button", { type: "button", className: "b-btn b-btn-primary b-btn-sm", textContent: "Make Video Clips", onclick: async () => { await api(`/api/drama/episodes/${ep.id}/render-all`, { method: "POST", body: JSON.stringify({ backend: "auto", quality: sdState.quality, finish: sdState.finish, missing_only: true, smart_mix: true, batch_by_model: true, allow_nsfw: Beta.nsfwEnabled() }) }); toast("Queued episode clips (Smart Mix + Batched)", "ok"); } }),
                el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Join Episode", onclick: async () => { const ex = await api(`/api/drama/episodes/${ep.id}/export`, { method: "POST", body: JSON.stringify({ look: "cinematic", burn_captions: true, normalize_lufs: true }) }); if (ex.mp4_path) toast("Episode joined!", "ok"); drawDrama(); } }),
                delEpBtn
              )
            ),
            beatCards.length ? el("div", { className: "b-stack" }, ...beatCards) : el("p", { className: "muted", textContent: "No clips left in this episode." })
          ),
          el("div", { className: "b-stack b-sticky", style: "align-items:center" },
            el("div", { className: "b-phone-frame" }, phoneEmpty, phoneVideo, safeOverlay),
            el("label", { className: "b-row tiny" }, safeCheck, "Show TikTok/Reels safe zone"),
            cut?.cut_url ? el("a", { href: cut.cut_url, download: "", className: "b-btn b-btn-primary b-btn-sm", textContent: "Download Episode MP4" }) : ""
          )
        )
      );
    }

    seriesSel.onchange = async () => {
      sdState.seriesId = seriesSel.value;
      sdState.episodeId = "";
      seriesDetail = sdState.seriesId ? await api(`/api/drama/series/${sdState.seriesId}`).catch(() => null) : null;
      eps = seriesDetail?.episodes || [];
      sdState.episodeId = eps[0]?.id || "";
      sdState.mode = sdState.episodeId ? "board" : "new";
      modePills.value = sdState.mode;
      drawDrama();
    };
    epSel.onchange = () => { sdState.episodeId = epSel.value; sdState.mode = sdState.episodeId ? "board" : "new"; modePills.value = sdState.mode; drawDrama(); };

    main.replaceChildren(
      el("div", { className: "b-head" },
        el("div", {}, el("h1", { textContent: "Short Drama" }), el("p", { textContent: "9:16 vertical episodes with grouped clip budgets, Smart Mix routing, and per-clip delete." })),
        el("div", { className: "b-row" }, modePills, seriesSel, epSel)
      ),
      workspace
    );
    drawDrama();
  };

  // --- FILMS (Unified Multi-Shot Pillar: Cinema 16:9 | Vertical Drama 9:16 + Director AI Drawer) ---
  const flState = { tab: "cinema", directorOpen: false };

  Beta.pages.films = async (main) => {
    if (Beta.pendingFilmsTab) {
      if (Beta.pendingFilmsTab === "director") flState.directorOpen = true;
      else flState.tab = Beta.pendingFilmsTab;
      Beta.pendingFilmsTab = "";
    }
    const formatPills = pillGroup([
      { v: "cinema", text: "Cinema 16:9 (Long Video)" },
      { v: "drama", text: "Vertical Drama 9:16" },
    ], flState.tab, (v) => { flState.tab = v; drawFilms(); });

    const dirDrawer = el("div", { className: flState.directorOpen ? "" : "hidden", style: "margin-bottom:18px" });
    const dirBtn = el("button", {
      type: "button", className: "b-btn b-btn-secondary b-btn-sm",
      textContent: flState.directorOpen ? "Hide Director AI" : "✨ Director AI",
      onclick: async () => {
        flState.directorOpen = !flState.directorOpen;
        dirBtn.textContent = flState.directorOpen ? "Hide Director AI" : "✨ Director AI";
        dirDrawer.classList.toggle("hidden", !flState.directorOpen);
        if (flState.directorOpen && !dirDrawer.children.length) await Beta.renderDirectorDrawer(dirDrawer);
      },
    });
    const body = el("div");

    async function drawFilms() {
      const tmp = el("div");
      await Beta.pages[flState.tab === "drama" ? "drama" : "long"](tmp);
      tmp.querySelector(".b-head h1")?.remove();
      tmp.querySelector(".b-head p")?.remove();
      body.replaceChildren(...tmp.children);
    }

    main.replaceChildren(
      el("div", { className: "b-head" },
        el("div", {}, el("h1", { textContent: "Films" }), el("p", { textContent: "Multi-shot storyboard studio: mix H3, LTX 2.5, and Wan 2.2 across Cinema or Vertical Drama." })),
        el("div", { className: "b-row" }, formatPills, dirBtn)
      ),
      dirDrawer,
      body
    );
    if (flState.directorOpen) await Beta.renderDirectorDrawer(dirDrawer);
    await drawFilms();
  };
})();
