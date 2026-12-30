// MythicFrame Beta UI — Characters, Social Creator, Edit a Clip, Models & Cloud.
(() => {
  const { el, api, toast, openLightbox, openVideo, fileToBase64, pillGroup, lookPicker, peoplePicker, loraPicker, modelCardPicker, enhanceBtn, followJobs, familyMeta } = window.Beta;

  // --- CHARACTERS (People + Import from Video/Photo, Detail Page, Places, Sheets) ---
  const chState = { tab: "people", activeId: "", charModel: "", selectMode: false, selected: new Set(), importTarget: "", updateDetails: true };

  Beta.pages.characters = async (main) => {
    const tabArea = el("div", { className: "b-stack" });
    const tabs = pillGroup([
      { v: "people", text: "1. People & Import" },
      { v: "places", text: "2. Places" },
      { v: "sheets", text: "3. Character Sheets" },
    ], chState.tab, (v) => { chState.tab = v; drawTab(); });

    async function drawTab() {
      if (chState.tab === "people") {
        const nameInp = el("input", { type: "text", placeholder: "Name (e.g. Maya)" });
        const lookInp = el("input", { type: "text", placeholder: "30 years old, short black hair, brown eyes, small chin scar" });
        const wearInp = el("input", { type: "text", placeholder: "Brown leather jacket" });
        const ownFile = el("input", { type: "file", accept: "image/*", className: "hidden" });
        const importFile = el("input", { type: "file", accept: "video/*,image/*", className: "hidden" });
        const importStatus = el("div", { className: "tiny muted" });
        const importFrames = el("div", { className: "b-frames-grid", style: "max-height:380px;overflow:auto;padding-right:4px" });

        ownFile.onchange = async () => {
          const f = ownFile.files?.[0];
          if (!f || !nameInp.value.trim()) return toast("Enter a name first", "error");
          const up = await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: f.name, data_base64: await fileToBase64(f), kind: "image" }) });
          const c = await api("/api/personas", { method: "POST", body: JSON.stringify({ name: nameInp.value.trim(), traits: lookInp.value.trim(), wardrobe: wearInp.value.trim() }) });
          await api(`/api/personas/${c.id}/photo`, { method: "POST", body: JSON.stringify({ url: up.url }) });
          await Beta.refreshState();
          toast(`Saved ${c.name}`, "ok");
          drawTab();
        };

        const targetSel = el("select", {
          "aria-label": "Save imported character to",
          onchange: () => { chState.importTarget = targetSel.value; },
        },
          new Option("Create new character (auto-name)", ""),
          ...(Beta.state.personas || []).map((p) => new Option(`Attach to existing: ${p.name}`, p.id))
        );
        if ([...targetSel.options].some((o) => o.value === chState.importTarget)) targetSel.value = chState.importTarget;
        const detailsChk = el("input", {
          type: "checkbox", checked: chState.updateDetails,
          onchange: () => { chState.updateDetails = detailsChk.checked; },
        });
        let importBusy = false;

        async function saveFrameToPersona(pic, label = "") {
          if (importBusy) return;
          importBusy = true;
          const targetId = targetSel.value;
          importStatus.textContent = targetId ? `Attaching${label ? ` ${label}` : ""} to character…` : `Detecting face${label ? ` in ${label}` : ""}…`;
          try {
            if (!targetId) {
              const res = await api("/api/director/people", { method: "POST", body: JSON.stringify({ picture: pic, taken: Beta.state.personas.map((p) => p.name), keep_face: true }) });
              const saved = res.persona;
              if (!saved) {
                importStatus.textContent = "No clear face detected.";
                return toast("No clear face in this frame");
              }
              chState.importTarget = saved.id;
              await Beta.refreshState();
              toast(`Saved ${saved.name}`, "ok");
              drawTab();
            } else {
              await api(`/api/personas/${targetId}/photo`, { method: "POST", body: JSON.stringify({ url: pic }) });
              const existing = (Beta.state.personas || []).find((p) => p.id === targetId);
              if (detailsChk.checked) {
                try {
                  const det = await api("/api/director/people", { method: "POST", body: JSON.stringify({ picture: pic, taken: [], keep_face: false }) });
                  const look = det.people?.[0]?.look;
                  if (look) {
                    const prev = (existing?.traits || "").trim();
                    const merged = prev ? `${prev}; ${look}` : look;
                    await api(`/api/personas/${targetId}`, { method: "POST", body: JSON.stringify({ traits: merged }) });
                  }
                } catch {}
              }
              await Beta.refreshState();
              toast(`Attached photo${detailsChk.checked ? " & details" : ""} to ${existing?.name || "character"}`, "ok");
              drawTab();
            }
          } catch (err) {
            importStatus.textContent = label ? "Click a frame to save or attach:" : err.message;
            toast(err.message, "error");
          } finally {
            importBusy = false;
          }
        }

        importFile.onchange = async () => {
          const f = importFile.files?.[0];
          if (!f) return;
          importStatus.textContent = "Uploading & scanning for frames…";
          importFrames.replaceChildren();
          try {
            const up = await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: f.name, data_base64: await fileToBase64(f), kind: f.type.startsWith("image/") ? "image" : "video" }) });
            const ref = await api("/api/references/pictures", { method: "POST", body: JSON.stringify({ url: up.url, max_frames: 24 }) });
            const pics = ref.pictures || [];
            if (!pics.length) {
              importStatus.textContent = "No frames could be extracted from that file.";
              return;
            }
            if (pics.length === 1) {
              await saveFrameToPersona(pics[0]);
            } else {
              importStatus.textContent = `Showing ${pics.length} frames across the video — click a frame to save or attach:`;
              importFrames.replaceChildren(...pics.map((pic, i) => el("button", {
                type: "button", className: "b-frame-btn",
                onclick: () => saveFrameToPersona(pic, `frame ${i + 1}`),
              }, el("img", { src: pic, alt: `Frame ${i + 1}` }))));
            }
          } catch (e) { toast(e.message, "error"); importStatus.textContent = e.message; }
          finally { importFile.value = ""; }
        };

        const createBtn = el("button", {
          type: "button", className: "b-btn b-btn-primary", textContent: "Save Character",
          onclick: async () => {
            if (!nameInp.value.trim()) return toast("Enter a name", "error");
            await api("/api/personas", { method: "POST", body: JSON.stringify({ name: nameInp.value.trim(), traits: lookInp.value.trim(), wardrobe: wearInp.value.trim() }) });
            await Beta.refreshState();
            toast("Character saved", "ok");
            drawTab();
          },
        });

        const jobArea = el("div");
        const personas = Beta.state.personas || [];
        for (const id of [...chState.selected]) if (!personas.some((p) => p.id === id)) chState.selected.delete(id);

        const bulkDelBtn = el("button", {
          type: "button", className: `b-btn b-btn-danger b-btn-sm${chState.selectMode ? "" : " hidden"}`,
          textContent: `Delete selected (${chState.selected.size})`,
          disabled: chState.selected.size === 0,
          onclick: async () => {
            const ids = [...chState.selected];
            if (!ids.length || !confirm(`Delete ${ids.length} selected character(s)?`)) return;
            await Promise.all(ids.map((id) => api(`/api/personas/${id}`, { method: "DELETE" })));
            chState.selected.clear();
            chState.selectMode = false;
            await Beta.refreshState();
            toast(`Deleted ${ids.length} character(s)`, "ok");
            drawTab();
          },
        });

        const mergeTargetSel = el("select", {
          className: chState.selectMode ? "" : "hidden",
          style: "width:auto;padding:5px 10px;font-size:12.5px",
          "aria-label": "Merge selected into",
          onchange: () => { mergeBtn.disabled = chState.selected.size === 0 || !mergeTargetSel.value; },
        },
          new Option("Merge into…", ""),
          ...personas.map((p) => new Option(p.name, p.id))
        );

        const mergeBtn = el("button", {
          type: "button", className: `b-btn b-btn-primary b-btn-sm${chState.selectMode ? "" : " hidden"}`,
          textContent: "Merge selected",
          disabled: true,
          onclick: async () => {
            const targetId = mergeTargetSel.value;
            if (!targetId) return toast("Choose which character to merge into", "error");
            const sources = [...chState.selected].filter((id) => id !== targetId);
            if (!sources.length) return toast("Select at least one other character to merge into it", "error");
            const targetName = personas.find((p) => p.id === targetId)?.name || "character";
            if (!confirm(`Link/merge ${sources.length} selected character(s) into "${targetName}"? Their photos & details will be combined.`)) return;
            await api(`/api/personas/${targetId}/merge`, { method: "POST", body: JSON.stringify({ source_ids: sources }) });
            chState.selected.clear();
            chState.selectMode = false;
            await Beta.refreshState();
            toast(`Merged ${sources.length} character(s) into ${targetName}`, "ok");
            drawTab();
          },
        });

        const selectToggleBtn = el("button", {
          type: "button", className: "b-btn b-btn-secondary b-btn-sm",
          textContent: chState.selectMode ? "Done selecting" : "Select",
          onclick: () => {
            chState.selectMode = !chState.selectMode;
            if (!chState.selectMode) chState.selected.clear();
            drawTab();
          },
        });

        async function renderCharacterDetail(personaId) {
          const p = await api(`/api/personas/${personaId}`).catch(() => null);
          if (!p) {
            chState.activeId = "";
            return drawTab();
          }
          const detailJobs = el("div");

          async function uploadForSlot(file, slot, label = "", caption = "") {
            const up = await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: file.name, data_base64: await fileToBase64(file), kind: "image" }) });
            await api(`/api/personas/${p.id}/photo`, { method: "POST", body: JSON.stringify({ url: up.url, slot, label, caption }) });
            await Beta.refreshState();
            toast(`Saved ${label || slot} photo for ${p.name}`, "ok");
            drawTab();
          }

          let dragged = null;  // {url, itemId?, slot?}: the photo that is being dragged on this page
          const drag = (node, what) => {
            node.draggable = true;
            node.addEventListener("dragstart", (e) => { dragged = what; e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", what.url); });
            node.addEventListener("dragend", () => { dragged = null; });
            node.querySelectorAll("img").forEach((i) => { i.draggable = false; });
            return node;
          };
          const dropZone = (node, takes, onPhoto, onFile) => {
            const fits = (e) => (dragged ? takes(dragged) : e.dataTransfer.types.includes("Files"));
            node.addEventListener("dragover", (e) => { if (fits(e)) { e.preventDefault(); node.classList.add("drop"); } });
            node.addEventListener("dragleave", (e) => { if (!node.contains(e.relatedTarget)) node.classList.remove("drop"); });
            node.addEventListener("drop", async (e) => {
              node.classList.remove("drop");
              if (!fits(e)) return;
              e.preventDefault();
              const what = dragged, file = e.dataTransfer.files[0];
              try {
                if (what) await onPhoto(what);
                else if (file?.type.startsWith("image/")) await onFile(file);
                else toast("Only photos can be dropped here", "error");
              } catch (err) { toast(err.message, "error"); }
            });
            return node;
          };
          const slotNames = { face: "Face", body: "Full Body", sheet: "Character Sheet" };
          /** Put a photo in Face, Full Body or Character Sheet. The photo that was there becomes an extra reference. */
          async function putInSlot(what, slot) {
            await api(`/api/personas/${p.id}/photo`, { method: "POST", body: JSON.stringify({ url: what.url, slot, item_id: what.itemId, preserve_previous: true }) });
            if (what.slot) await api(`/api/personas/${p.id}/photo`, { method: "POST", body: JSON.stringify({ slot: what.slot, clear: true }) });
            await Beta.refreshState();
            toast(`Now the ${slotNames[slot]} photo of ${p.name}`, "ok");
            drawTab();
          }
          async function slotToExtra(what) {
            await api(`/api/personas/${p.id}/photo`, { method: "POST", body: JSON.stringify({ url: what.url, slot: "reference", label: { face: "Face Close-up", body: "Full Body", sheet: "Character Sheet" }[what.slot] }) });
            await api(`/api/personas/${p.id}/photo`, { method: "POST", body: JSON.stringify({ slot: what.slot, clear: true }) });
            await Beta.refreshState();
            toast("Moved to the extra references", "ok");
            drawTab();
          }

          const makeBox = el("div", { className: "b-card hidden", role: "region", "aria-label": "Make references from a photo" });
          /** One photo in, the missing references out. */
          function openMaker(url) {
            const has = new Set((p.items || []).filter((it) => it.media_url).map((it) => it.label));
            for (const [slot, u] of [["Face Close-up", p.face_url], ["Full Body", p.body_url], ["Character Sheet", p.sheet_url]]) if (u) has.add(slot);
            const boxes = ["Face Close-up", "Full Body", "Side Profile", "Back / Hair", "Hands / Arms", "Character Sheet"].map((part) => {
              const box = el("input", { type: "checkbox", checked: !has.has(part) });
              return { part, box, row: el("label", { className: "b-row", style: "gap:6px;cursor:pointer;padding:5px 0" }, box, el("span", { textContent: part }), has.has(part) ? el("span", { className: "tiny muted", textContent: "you have one" }) : "") };
            });
            const go = el("button", {
              type: "button", className: "b-btn b-btn-primary", textContent: "Make these photos",
              onclick: async () => {
                const parts = boxes.filter((b) => b.box.checked).map((b) => b.part);
                if (!parts.length) return toast("Tick at least one photo to make", "error");
                go.disabled = true;
                go.textContent = "Looking at the photo…";
                try {
                  const res = await api(`/api/personas/${p.id}/from-photo`, { method: "POST", body: JSON.stringify({ url, parts, model_name: chState.charModel || undefined }) });
                  makeBox.classList.add("hidden");
                  await followJobs(res.jobs.map((j) => ({ id: j.id })), detailJobs, null, `${p.name} reference`);
                  await Beta.refreshState();
                  toast(`${res.jobs.length} reference photos ready for ${p.name}`, "ok");
                  drawTab();
                } catch (e) { toast(e.message, "error"); go.disabled = false; go.textContent = "Make these photos"; }
              },
            });
            makeBox.replaceChildren(
              el("h2", { textContent: "Make references from this photo" }),
              el("div", { className: "b-row", style: "align-items:flex-start;gap:16px" },
                el("img", { src: url, alt: "The photo the references are made from", style: "width:150px;border-radius:var(--radius-sm)" }),
                el("div", {}, ...boxes.map((b) => b.row))
              ),
              el("div", { className: "b-field", style: "max-width:320px" }, el("span", { className: "b-label", textContent: "Photo model" }), modelCardPicker("photo", chState.charModel, (id) => { chState.charModel = id; })),
              el("p", { className: "tiny muted", textContent: "Works best with a photo where the face is clear. Empty places are filled first; the rest become extra references." }),
              el("div", { className: "b-row" }, go, el("button", { type: "button", className: "b-btn b-btn-secondary", textContent: "Cancel", onclick: () => makeBox.classList.add("hidden") }))
            );
            makeBox.classList.remove("hidden");
            makeBox.scrollIntoView({ block: "center" });
            go.focus({ preventScroll: true });
          }
          const makerBtn = (url) => el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Make references", onclick: () => openMaker(url) });

          const sortBtn = el("button", {
            type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Sort with Qwen", title: "Qwen looks at each photo, names the body part and fills empty places",
            onclick: async () => {
              const items = (p.items || []).filter((it) => it.media_url);
              if (!items.length) return toast("Add a photo first", "error");
              sortBtn.disabled = true;
              let moved = 0, done = 0, why = "";
              for (const [i, it] of items.entries()) {
                sortBtn.textContent = `Looking at ${i + 1} of ${items.length}…`;
                try { moved += (await api(`/api/dataset-items/${it.id}/sort`, { method: "POST", body: "{}" })).moved ? 1 : 0; done++; } catch (e) { why = e.message; }
              }
              await Beta.refreshState();
              toast(done ? `Sorted ${done} of ${items.length} photos${moved ? `, ${moved} moved to an empty place` : ""}` : why, done ? "ok" : "error");
              drawTab();
            },
          });

          function slotCard(title, url, slot, stepName) {
            const fileInp = el("input", { type: "file", accept: "image/*", className: "hidden" });
            fileInp.onchange = async () => {
              const f = fileInp.files?.[0];
              if (!f) return;
              try { await uploadForSlot(f, slot); } catch (e) { toast(e.message, "error"); } finally { fileInp.value = ""; }
            };
            const moveTargets = [
              ...[["face", "Move to Face"], ["body", "Move to Full Body"], ["sheet", "Move to Sheet"]].filter(([k]) => k !== slot).map(([k, txt]) => ({ v: `slot:${k}`, text: txt })),
              ...["Full Body", "Side Profile", "Hands / Arms", "Back / Hair", "Outfit / Wardrobe", "Eyes / Close-up"].map((lbl) => ({ v: `ref:${lbl}`, text: `Move to Extra: ${lbl}` })),
            ];
            const moveSel = url ? el("select", {
              "aria-label": `Move ${title} photo`,
              style: "width:100%;padding:4px 8px;font-size:11.5px;margin-top:4px",
              onchange: async () => {
                const val = moveSel.value;
                if (!val) return;
                const [kind, target] = val.split(":");
                await api(`/api/personas/${p.id}/photo`, {
                  method: "POST",
                  body: JSON.stringify({
                    url,
                    slot: kind === "slot" ? target : "reference",
                    label: kind === "ref" ? target : "",
                    preserve_previous: true,
                  }),
                });
                await api(`/api/personas/${p.id}/photo`, { method: "POST", body: JSON.stringify({ slot, clear: true }) });
                await Beta.refreshState();
                toast(`Moved ${title} photo to ${target}`, "ok");
                drawTab();
              },
            }, new Option("Move to…", ""), ...moveTargets.map((t) => new Option(t.text, t.v))) : "";

            const card = el("div", { className: "b-media-card" },
              url
                ? el("img", { src: url, alt: `${p.name} ${title}`, className: "b-media-thumb", style: "height:150px", onclick: () => openLightbox(url) })
                : el("div", { className: "b-media-thumb b-row", style: "height:150px;display:flex;align-items:center;justify-content:center;color:var(--muted);font-size:13px", textContent: "Drop a photo here" }),
              el("div", { className: "b-media-body" },
                el("strong", { textContent: title }),
                el("div", { className: "b-row", style: "gap:4px" },
                  el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Upload", onclick: () => fileInp.click() }),
                  el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Generate", onclick: () => runCharStep(p, stepName, title, detailJobs) }),
                  url ? el("button", {
                    type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Edit in Studio →",
                    onclick: () => Beta.editPhotoInStudio(url, p.id, title),
                  }) : "",
                  url ? el("button", {
                    type: "button", className: "b-btn-ghost b-btn-xs", textContent: "Clear",
                    onclick: async () => {
                      await api(`/api/personas/${p.id}/photo`, { method: "POST", body: JSON.stringify({ slot, clear: true }) });
                      await Beta.refreshState();
                      toast(`Cleared ${title} slot`, "ok");
                      drawTab();
                    },
                  }) : "",
                  url ? makerBtn(url) : "",
                  fileInp
                ),
                moveSel
              )
            );
            if (url) drag(card, { url, slot });
            return dropZone(card, (what) => what.slot !== slot, (what) => putInSlot(what, slot), (file) => uploadForSlot(file, slot));
          }

          const partSel = el("select", { "aria-label": "Body part or angle" },
            new Option("Full Body", "Full Body"),
            new Option("Side Profile", "Side Profile"),
            new Option("Hands / Arms", "Hands / Arms"),
            new Option("Back / Hair", "Back / Hair"),
            new Option("Eyes / Close-up", "Eyes / Close-up"),
            new Option("Outfit / Wardrobe", "Outfit / Wardrobe"),
            new Option("Legs / Pose", "Legs / Pose"),
            new Option("Custom…", "__custom")
          );
          const customPartInp = el("input", { type: "text", className: "hidden", placeholder: "e.g. Left forearm tattoo, profile smile" });
          partSel.onchange = () => customPartInp.classList.toggle("hidden", partSel.value !== "__custom");
          const partNoteInp = el("input", { type: "text", placeholder: "Optional note (e.g. gold ring on right hand, evening dress)" });
          const getPartLabel = () => (partSel.value === "__custom" ? customPartInp.value.trim() || "Reference" : partSel.value);

          const refPhotoInp = el("input", { type: "file", accept: "image/*", className: "hidden" });
          refPhotoInp.onchange = async () => {
            const f = refPhotoInp.files?.[0];
            if (!f) return;
            try { await uploadForSlot(f, "reference", getPartLabel(), partNoteInp.value.trim()); }
            catch (e) { toast(e.message, "error"); }
            finally { refPhotoInp.value = ""; }
          };

          const refVideoInp = el("input", { type: "file", accept: "video/*", className: "hidden" });
          const vidFramesStatus = el("div", { className: "tiny muted" });
          const vidFramesGrid = el("div", { className: "b-frames-grid", style: "max-height:380px;overflow:auto;padding-right:4px" });
          refVideoInp.onchange = async () => {
            const f = refVideoInp.files?.[0];
            if (!f) return;
            vidFramesStatus.textContent = "Extracting frames from video…";
            vidFramesGrid.replaceChildren();
            try {
              const up = await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: f.name, data_base64: await fileToBase64(f), kind: "video" }) });
              const ref = await api("/api/references/pictures", { method: "POST", body: JSON.stringify({ url: up.url, max_frames: 24 }) });
              const pics = ref.pictures || [];
              if (!pics.length) { vidFramesStatus.textContent = "No frames found."; return; }
              vidFramesStatus.textContent = `Showing ${pics.length} frames across the video — click a frame to save as "${getPartLabel()}" reference:`;
              vidFramesGrid.replaceChildren(...pics.map((pic, i) => el("button", {
                type: "button", className: "b-frame-btn",
                onclick: async () => {
                  await api(`/api/personas/${p.id}/photo`, { method: "POST", body: JSON.stringify({ url: pic, slot: "reference", label: getPartLabel(), caption: partNoteInp.value.trim() }) });
                  await Beta.refreshState();
                  toast(`Added ${getPartLabel()} frame to ${p.name}`, "ok");
                  drawTab();
                },
              }, el("img", { src: pic, alt: `Frame ${i + 1}` }))));
            } catch (e) { toast(e.message, "error"); vidFramesStatus.textContent = e.message; }
            finally { refVideoInp.value = ""; }
          };

          const refItems = (p.items || []).filter((it) => it.media_url);
          const partLabels = ["Face Close-up", "Full Body", "Upper Body", "Side Profile", "Hands / Arms", "Back / Hair", "Eyes / Close-up", "Outfit / Wardrobe", "Legs / Pose", "Character Sheet"];
          const refGrid = refItems.length
            ? el("div", { className: "b-grid-auto" }, ...refItems.map((it) => {
                const curLbl = it.label || "Reference";
                const lblChoices = partLabels.includes(curLbl) ? partLabels : [curLbl, ...partLabels];
                const lblSel = el("select", {
                  "aria-label": "Reference part label",
                  style: "width:auto;max-width:165px;padding:3px 7px;font-size:11.5px",
                  onchange: async () => {
                    await api(`/api/dataset-items/${it.id}`, { method: "PATCH", body: JSON.stringify({ label: lblSel.value }) });
                    toast(`Tagged as ${lblSel.value}`, "ok");
                  },
                }, ...lblChoices.map((l) => new Option(l, l)));
                lblSel.value = curLbl;
                return drag(el("div", { className: "b-media-card" },
                  el("img", { src: it.media_url, alt: curLbl, className: "b-media-thumb", style: "height:150px", onclick: () => openLightbox(it.media_url) }),
                  el("div", { className: "b-media-body" },
                    el("div", { className: "b-between" },
                      lblSel,
                      el("button", {
                        type: "button", className: "b-btn-ghost b-btn-xs", title: "Remove reference", textContent: "×",
                        onclick: async () => {
                          await api(`/api/dataset-items/${it.id}`, { method: "DELETE" });
                          toast("Reference removed", "ok");
                          drawTab();
                        },
                      })
                    ),
                    it.caption ? el("span", { className: "tiny muted", textContent: it.caption }) : "",
                    el("div", { className: "b-row", style: "gap:4px;margin-top:4px" },
                      el("button", {
                        type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Use as Face",
                        onclick: () => putInSlot({ url: it.media_url, itemId: it.id }, "face").catch((e) => toast(e.message, "error")),
                      }),
                      el("button", {
                        type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Use as Body",
                        onclick: () => putInSlot({ url: it.media_url, itemId: it.id }, "body").catch((e) => toast(e.message, "error")),
                      }),
                      el("button", {
                        type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Edit in Studio →",
                        onclick: () => Beta.editPhotoInStudio(it.media_url, p.id, curLbl),
                      }),
                      makerBtn(it.media_url)
                    )
                  )
                ), { url: it.media_url, itemId: it.id });
              }))
            : el("p", { className: "tiny muted", textContent: "No extra body-part or merged references yet. Upload a photo, grab a video frame, or generate a 4/8-photo pack above." });

          const dName = el("input", { type: "text", value: p.name || "" });
          const dTraits = el("textarea", { rows: 4, value: p.traits || "", placeholder: "Face, hair, age, eyes, skin tone…" });
          let bodyVal = p.body_preset || "Editorial Neutral";
          const dBody = lookPicker(["Editorial Neutral", "Hourglass / Curvy", "Voluptuous Hourglass", "Slender", "Athletic", "Curvy", "Muscular", "Average"], bodyVal, (v) => { bodyVal = v || "Editorial Neutral"; }, "e.g. Tall, hourglass figure, fuller bust, curvy hips");
          const dMarks = el("textarea", { rows: 2, value: p.marks || "", placeholder: "Distinctive body details: scars, tattoos, birthmarks, jewelry, proportions…" });
          const dWear = el("input", { type: "text", value: p.wardrobe || "", placeholder: "Default outfit / wardrobe" });

          const saveDetailsBtn = el("button", {
            type: "button", className: "b-btn b-btn-primary", textContent: "Save Changes",
            onclick: async () => {
              if (!dName.value.trim()) return toast("Name cannot be empty", "error");
              await api(`/api/personas/${p.id}`, {
                method: "POST",
                body: JSON.stringify({
                  name: dName.value.trim(),
                  traits: dTraits.value.trim(),
                  body_preset: bodyVal,
                  marks: dMarks.value.trim(),
                  wardrobe: dWear.value.trim(),
                }),
              });
              await Beta.refreshState();
              toast(`Saved ${dName.value.trim()}`, "ok");
              drawTab();
            },
          });

          tabArea.replaceChildren(
            el("div", { className: "b-between" },
              el("div", { className: "b-row" },
                el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "← All Characters", onclick: () => { chState.activeId = ""; drawTab(); } }),
                el("h2", { textContent: p.name }),
                el("span", { className: "tiny muted", textContent: `${refItems.length} extra ref(s)` })
              ),
              el("button", {
                type: "button", className: "b-btn b-btn-danger b-btn-sm", textContent: "Delete Character",
                onclick: async () => {
                  if (!confirm(`Delete "${p.name}"?`)) return;
                  await api(`/api/personas/${p.id}`, { method: "DELETE" });
                  chState.activeId = "";
                  await Beta.refreshState();
                  toast("Character deleted", "ok");
                  drawTab();
                },
              })
            ),
            detailJobs,
            el("div", { className: "b-grid-2" },
              el("div", { className: "b-stack" },
                el("div", { className: "b-card" },
                  el("div", { className: "b-between", style: "margin-bottom:8px" },
                    el("h2", { textContent: "Core References (Face · Body · Sheet)" }),
                    el("div", { className: "b-field", style: "min-width:240px;margin:0" },
                      el("span", { className: "b-label", textContent: "Photo model for Generate" }),
                      modelCardPicker("photo", chState.charModel, (id) => { chState.charModel = id; })
                    )
                  ),
                  el("div", { className: "b-grid-3" },
                    slotCard("Face", p.face_url, "face", "face"),
                    slotCard("Full Body", p.body_url, "body", "body"),
                    slotCard("Character Sheet", p.sheet_url, "sheet", "sheet")
                  )
                ),
                makeBox,
                dropZone(el("div", { className: "b-card" },
                  el("h2", { textContent: "Body Parts & Extra References" }),
                  el("p", { className: "tiny muted", textContent: "Drag a photo onto Face, Full Body or Character Sheet to use it there. Or drop photos from your PC here." }),
                  el("div", { className: "b-grid-2" },
                    el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Body part / angle" }), partSel, customPartInp),
                    el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Detail note (optional)" }), partNoteInp)
                  ),
                  el("div", { className: "b-row" },
                    el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "+ Upload Photo", onclick: () => refPhotoInp.click() }),
                    el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "+ From Video Frame", onclick: () => refVideoInp.click() }),
                    el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "+ Generate 4 Photos", onclick: () => runCharPack(p, "starter-4", 4, detailJobs) }),
                    el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "+ Generate 8 Photos", onclick: () => runCharPack(p, "lifestyle-8", 8, detailJobs) }),
                    sortBtn,
                    refPhotoInp, refVideoInp
                  ),
                  vidFramesStatus,
                  vidFramesGrid,
                  refGrid
                ), (what) => Boolean(what.slot), slotToExtra, (file) => uploadForSlot(file, "reference", getPartLabel(), partNoteInp.value.trim()))
              ),
              el("div", { className: "b-card" },
                el("h2", { textContent: "Character & Body Details" }),
                el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Name" }), dName),
                el("div", { className: "b-field" }, el("div", { className: "b-label-row" }, el("span", { className: "b-label", textContent: "Looks like (face, hair, age)" }), enhanceBtn(dTraits, "person")), dTraits),
                el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Body type / Build" }), dBody),
                el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Body details & distinctive marks" }), dMarks),
                el("div", { className: "b-field" }, el("div", { className: "b-label-row" }, el("span", { className: "b-label", textContent: "Default clothes / Wardrobe" }), enhanceBtn(dWear, "clothes")), dWear),
                saveDetailsBtn
              )
            )
          );
        }

        async function runCharStep(p, step, label, targetBox = jobArea) {
          try {
            const res = await api(`/api/personas/${p.id}/step`, { method: "POST", body: JSON.stringify({ step, quality: "good", model_name: chState.charModel || undefined }) });
            await followJobs([{ id: res.job_id, project_id: res.project_id }], targetBox, null, label);
            await Beta.refreshState();
            toast(`${label} ready for ${p.name}`, "ok");
            drawTab();
          } catch (e) { toast(e.message, "error"); }
        }

        async function runCharPack(p, packId, count, targetBox = jobArea) {
          try {
            const res = await api(`/api/personas/${p.id}/dataset`, { method: "POST", body: JSON.stringify({ pack_id: packId, quality: "good", model_name: chState.charModel || undefined }) });
            const jobs = (res.items || []).map((it) => ({ id: it.job_id }));
            if (!jobs.length) return toast("Nothing queued", "error");
            await followJobs(jobs, targetBox, null, `${p.name} photo`);
            await Beta.refreshState();
            toast(`${count} photos ready for ${p.name}`, "ok");
            drawTab();
          } catch (e) { toast(e.message, "error"); }
        }

        if (chState.activeId) {
          await renderCharacterDetail(chState.activeId);
          return;
        }

        const grid = el("div", { className: "b-grid-auto" }, ...personas.map((p) => {
          const imgUrl = p.face_url || p.photo_url;
          const refCount = (p.item_count || 0) + (p.body_url ? 1 : 0) + (p.sheet_url ? 1 : 0);
          const openChar = () => {
            if (chState.selectMode) {
              chk.checked = !chk.checked;
              chk.onchange();
              return;
            }
            chState.activeId = p.id;
            drawTab();
          };

          const chk = el("input", {
            type: "checkbox", checked: chState.selected.has(p.id),
            onclick: (e) => e.stopPropagation(),
            onchange: () => {
              chk.checked ? chState.selected.add(p.id) : chState.selected.delete(p.id);
              bulkDelBtn.textContent = `Delete selected (${chState.selected.size})`;
              bulkDelBtn.disabled = chState.selected.size === 0;
              mergeBtn.disabled = chState.selected.size === 0 || !mergeTargetSel.value;
            },
          });

          return el("div", { className: "b-media-card" },
            imgUrl
              ? el("img", { src: imgUrl, alt: p.name, className: "b-media-thumb", style: "cursor:pointer", onclick: openChar })
              : el("div", { className: "b-media-thumb b-row", style: "justify-content:center;color:var(--muted);cursor:pointer", textContent: "No photo yet", onclick: openChar }),
            el("div", { className: "b-media-body" },
              el("div", { className: "b-between" },
                el("div", { className: "b-row", style: "gap:6px;cursor:pointer", onclick: openChar },
                  chState.selectMode ? chk : "",
                  el("strong", { textContent: p.name })
                ),
                el("div", { className: "b-row", style: "gap:4px" },
                  el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Open", onclick: openChar }),
                  el("button", {
                    type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Delete",
                    onclick: async () => {
                      if (!confirm(`Delete ${p.name}?`)) return;
                      await api(`/api/personas/${p.id}`, { method: "DELETE" });
                      await Beta.refreshState();
                      drawTab();
                    },
                  })
                )
              ),
              el("span", { className: "tiny muted", textContent: `${refCount ? `${refCount} extra ref(s) · ` : ""}${p.traits || "No traits saved"}` })
            )
          );
        }));

        tabArea.replaceChildren(
          el("div", { className: "b-grid-2" },
            el("div", { className: "b-card" },
              el("h2", { textContent: "New Character" }),
              el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Name" }), nameInp),
              el("div", { className: "b-field" }, el("div", { className: "b-label-row" }, el("span", { className: "b-label", textContent: "Looks like" }), enhanceBtn(lookInp, "person")), lookInp),
              el("div", { className: "b-field" }, el("div", { className: "b-label-row" }, el("span", { className: "b-label", textContent: "Default clothes" }), enhanceBtn(wearInp, "clothes")), wearInp),
              el("div", { className: "b-row" }, createBtn, el("button", { type: "button", className: "b-btn b-btn-secondary", textContent: "Use my own photo", onclick: () => ownFile.click() }), ownFile)
            ),
            el("div", { className: "b-card" },
              el("h2", { textContent: "Import from Video or Photo" }),
              el("p", { className: "tiny muted", textContent: "Upload a photo or short clip. Create a new character or attach the face & details to an existing one." }),
              el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Save to" }), targetSel),
              el("label", { className: "b-row tiny", style: "cursor:pointer" }, detailsChk, "Update look/details from frame"),
              el("div", { className: "b-row" }, el("button", { type: "button", className: "b-btn b-btn-secondary", textContent: "Choose Photo or Video", onclick: () => importFile.click() }), importFile),
              importStatus,
              importFrames
            )
          ),
          el("div", { className: "b-between" },
            el("h2", { textContent: `Saved Characters (${personas.length})` }),
            el("div", { className: "b-row" }, selectToggleBtn, mergeTargetSel, mergeBtn, bulkDelBtn)
          ),
          jobArea,
          grid
        );
      } else {
        const isPlace = chState.tab === "places";
        const subjInp = el("textarea", { rows: 3, placeholder: isPlace ? "Warm wooden kitchen with morning sun, copper pans, stone floor" : "Cyberpunk courier in teal jacket, silver bob hair, combat boots" });
        const stage = el("div", { className: "b-stage" }, el("p", { className: "muted", textContent: `Your ${isPlace ? "place sheet" : "character sheet"} appears here.` }));
        const jobArea = el("div");
        const genBtn = el("button", {
          type: "button", className: "b-btn b-btn-primary", textContent: isPlace ? "Generate Place Sheet" : "Generate Character Sheet",
          onclick: async () => {
            if (!subjInp.value.trim()) return toast("Describe it first", "error");
            genBtn.disabled = true;
            try {
              const compiled = await api("/api/sheets/compile", {
                method: "POST",
                body: JSON.stringify({ kind: isPlace ? "location" : "character", subject: subjInp.value.trim(), panel_height: 1024 }),
              });
              const res = await api("/api/quick-create", {
                method: "POST",
                body: JSON.stringify({
                  task: "t2i", prompt: compiled.prompt || subjInp.value.trim(),
                  width: compiled.width || 1920, height: compiled.height || 1080, quality: "best",
                }),
              });
              await followJobs([{ ...res.job, project_id: res.project_id }], jobArea, (take) => {
                if (take?.media_url) stage.replaceChildren(el("img", { src: take.media_url, onclick: () => openLightbox(take.media_url) }));
              }, "sheet");
            } catch (e) { toast(e.message, "error"); }
            finally { genBtn.disabled = false; }
          },
        });

        tabArea.replaceChildren(
          el("div", { className: "b-grid-2" },
            el("div", { className: "b-card" },
              el("div", { className: "b-label-row" }, el("h2", { textContent: isPlace ? "Place Sheet" : "Character Sheet" }), enhanceBtn(subjInp, isPlace ? "place" : "outfit")),
              subjInp,
              genBtn,
              el("p", { className: "tiny muted", textContent: "Need LoRA dataset export? Open Pro → Characters → Training photos." })
            ),
            el("div", { className: "b-stack" }, jobArea, stage)
          )
        );
      }
    }

    main.replaceChildren(
      el("div", { className: "b-head" }, el("div", {}, el("h1", { textContent: "Characters & Places" }), el("p", { textContent: "Build reusable faces and places from scratch or directly from any video." })), tabs),
      tabArea
    );
    drawTab();
  };

  // --- SOCIAL CREATOR ---
  const scState = { tab: "set", person: new Set(), model: "", count: "4", pace: "steady" };

  Beta.pages.social = async (main) => {
    const profRes = await api("/api/creator/profiles").catch(() => ({ profiles: [] }));
    const profiles = profRes.profiles || [];
    let activeId = profiles[0]?.id || "";
    const briefInp = el("textarea", { rows: 3, placeholder: "A rainy weekend in Lisbon with an old film camera, café mornings and tram rides" });
    const countPills = pillGroup(["2", "4", "6", "8"], scState.count, (v) => { scState.count = v; });
    const pacePills = pillGroup([
      { v: "steady", text: "Steady" },
      { v: "balanced", text: "Balanced" },
      { v: "max-growth", text: "Max Growth" },
    ], scState.pace, (v) => { scState.pace = v; });
    const modelPick = modelCardPicker("photo", scState.model, (id) => { scState.model = id; });
    const personPick = peoplePicker(scState.person, { max: 1 });
    const statusBox = el("div", { className: "tiny muted" });
    const outputBox = el("div", { className: "b-stack" });

    const profSel = el("select", { style: "width:auto;min-width:210px" },
      ...(profiles.length ? profiles.map((p) => new Option(`${p.name} (${p.niche})`, p.id)) : [new Option("No profile yet", "")])
    );
    profSel.value = activeId;
    profSel.onchange = () => { activeId = profSel.value; };

    const createProfBtn = el("button", {
      type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "+ Create Profile",
      onclick: async () => {
        const pid = [...scState.person][0];
        const ch = Beta.state.personas.find((p) => p.id === pid);
        const name = ch?.name || prompt("Creator name:", "Maya");
        if (!name) return;
        const created = await api("/api/creator/profiles", {
          method: "POST",
          body: JSON.stringify({ name, persona_id: pid || undefined, niche: "Lifestyle / Travel" }),
        });
        toast(`Created profile "${created.name}"`, "ok");
        Beta.go("social");
      },
    });

    const tabPills = pillGroup([
      { v: "set", text: "1. Photo Set" },
      { v: "month", text: "2. 30-Day Plan" },
    ], scState.tab, (v) => { scState.tab = v; drawTab(); });

    const tabBody = el("div", { className: "b-grid-2" });

    function drawTab() {
      if (scState.tab === "set") {
        const genPlanBtn = el("button", {
          type: "button", className: "b-btn b-btn-primary", textContent: "Plan Photo Set (Local LLM)",
          onclick: async () => {
            if (!briefInp.value.trim()) return toast("Describe the photo set idea first", "error");
            genPlanBtn.disabled = true;
            statusBox.textContent = "Planning photo set…";
            try {
              const res = await api("/api/creator/plan-photos", {
                method: "POST",
                body: JSON.stringify({ brief: briefInp.value.trim(), count: Number(scState.count), details: true }),
              });
              const photos = res.photos || [];
              statusBox.textContent = `${photos.length} photo ideas ready.`;
              outputBox.replaceChildren(...photos.map((p, i) => el("div", { className: "b-card", style: "padding:12px" },
                el("strong", { textContent: `Post ${i + 1} · ${p.how || "Photo"}` }),
                el("div", { className: "tiny", textContent: `${p.what || ""} — ${p.place || ""} · ${p.outfit || ""} · ${p.light || ""}` }),
                p.caption ? el("div", { className: "tiny muted", textContent: `Caption: "${p.caption}"` }) : ""
              )));
            } catch (e) { toast(e.message, "error"); statusBox.textContent = e.message; }
            finally { genPlanBtn.disabled = false; }
          },
        });

        tabBody.replaceChildren(
          el("div", { className: "b-card" },
            el("h2", { textContent: "Idea → Photo Set" }),
            briefInp,
            el("div", { className: "b-grid-2" },
              el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Photo Model" }), modelPick),
              el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "How many posts" }), countPills)
            ),
            el("div", { className: "b-row" }, genPlanBtn, statusBox)
          ),
          outputBox
        );
        return;
      }

      const planMonthBtn = el("button", {
        type: "button", className: "b-btn b-btn-primary", textContent: "Plan 30 Days",
        onclick: async () => {
          if (!activeId) return toast("Create or select a creator profile above first", "error");
          planMonthBtn.disabled = true;
          statusBox.textContent = "Planning 30-day calendar…";
          try {
            const res = await api(`/api/creator/profiles/${activeId}/calendar`, {
              method: "POST",
              body: JSON.stringify({ pace: scState.pace }),
            });
            const items = res.items || [];
            statusBox.textContent = `${items.length} days planned.`;
            outputBox.replaceChildren(...items.slice(0, 12).map((it) => el("div", { className: "b-card", style: "padding:10px" },
              el("strong", { className: "tiny", textContent: `Day ${it.day_num} · ${it.format || "Post"}` }),
              el("span", { className: "tiny muted", textContent: it.prompt || it.caption || "" })
            )));
          } catch (e) { toast(e.message, "error"); statusBox.textContent = e.message; }
          finally { planMonthBtn.disabled = false; }
        },
      });

      tabBody.replaceChildren(
        el("div", { className: "b-card" },
          el("h2", { textContent: "30-Day Content Calendar" }),
          el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Posting Pace" }), pacePills),
          el("div", { className: "b-row" }, planMonthBtn, statusBox)
        ),
        outputBox
      );
    }

    main.replaceChildren(
      el("div", { className: "b-head" },
        el("div", {}, el("h1", { textContent: "Social Creator" }), el("p", { textContent: "Plan consistent photo sets and 30-day calendars with your saved characters." })),
        el("div", { className: "b-row" }, profSel, createProfBtn)
      ),
      el("div", { className: "b-card", style: "padding:14px 18px;margin-bottom:16px" },
        el("div", { className: "b-between" },
          el("div", { className: "b-field" }, el("span", { className: "b-label", textContent: "Active Character" }), personPick),
          tabPills
        )
      ),
      tabBody
    );
    drawTab();
  };

  // --- EDIT A CLIP (AI Polish + Zero-AI FFmpeg Tools) ---
  Beta.pages.edit = async (main) => {
    const rec = await api("/api/edit-room/recent").catch(() => ({ clips: [] }));
    const clips = rec.clips || [];
    let selectedUrl = clips[0]?.media_url || "";
    const clipSel = el("select", {}, ...(clips.length ? clips.map((c) => new Option(`${c.project_name || "Clip"} (${Number(c.duration_sec || 0).toFixed(1)}s)`, c.media_url)) : [new Option("No recent clips — upload from PC", "")]));
    clipSel.value = selectedUrl;
    const upFile = el("input", { type: "file", accept: "video/*", className: "hidden" });
    const stage = el("div", { className: "b-stage" });

    function showPreview(url, isImage = false, label = "") {
      if (!url) {
        stage.replaceChildren(el("p", { className: "muted", textContent: "Edited copy appears here." }));
        return;
      }
      if (isImage) {
        stage.replaceChildren(
          el("img", { src: url, alt: label || "Frame", onclick: () => openLightbox(url) }),
          el("div", { className: "b-row" },
            el("a", { href: url, download: "", className: "b-btn b-btn-primary b-btn-sm", textContent: "Download PNG" }),
            el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Edit in Studio →", onclick: () => Beta.editPhotoInStudio(url) })
          )
        );
      } else {
        stage.replaceChildren(
          el("video", { src: url, controls: true, playsinline: true }),
          el("div", { className: "b-row" },
            el("a", { href: url, download: "", className: "b-btn b-btn-primary b-btn-sm", textContent: "Download Clip" }),
            url !== selectedUrl ? el("button", {
              type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Use edited clip as source",
              onclick: () => { selectedUrl = url; toast("Now editing the updated clip", "ok"); },
            }) : ""
          )
        );
      }
    }

    clipSel.onchange = () => { selectedUrl = clipSel.value; showPreview(selectedUrl); };
    showPreview(selectedUrl);

    async function runOps(ops, params = null) {
      if (!selectedUrl) return toast("Pick or upload a clip first", "error");
      stage.replaceChildren(el("p", { className: "muted", textContent: `Running ${ops.join(" + ")}…` }));
      try {
        let cur = selectedUrl;
        let lastRes = {};
        for (const op of ops) {
          lastRes = await api("/api/edit-room/process", { method: "POST", body: JSON.stringify({ media_url: cur, operation: op, ...(params ? { params } : {}) }) });
          cur = lastRes.output_url || lastRes.url || lastRes.media_url || cur;
        }
        showPreview(cur, Boolean(lastRes.is_image), lastRes.label);
        toast(lastRes.label ? `${lastRes.label} ready` : "Clip updated", "ok");
      } catch (e) { toast(e.message, "error"); showPreview(selectedUrl); }
    }

    upFile.onchange = async () => {
      const f = upFile.files?.[0];
      if (!f) return;
      const up = await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: f.name, data_base64: await fileToBase64(f), kind: "video" }) });
      selectedUrl = up.url;
      showPreview(selectedUrl);
      toast("Uploaded clip", "ok");
      upFile.value = "";
    };

    const startInp = el("input", { type: "number", min: "0", step: "0.1", value: "0", style: "width:90px" });
    const endInp = el("input", { type: "number", min: "0", step: "0.1", placeholder: "End", style: "width:90px" });
    let speedVal = "1.5";
    const speedPills = pillGroup(["0.5", "0.75", "1.25", "1.5", "2"].map((v) => ({ v, text: `${v}×` })), speedVal, (v) => { speedVal = v; });

    let audioUrl = "";
    const audioFile = el("input", { type: "file", accept: "audio/*", className: "hidden" });
    const audioStatus = el("span", { className: "tiny muted", textContent: "No audio selected" });
    const replaceAudioChk = el("input", { type: "checkbox", checked: true });
    audioFile.onchange = async () => {
      const f = audioFile.files?.[0];
      if (!f) return;
      const up = await api("/api/swaps/upload", { method: "POST", body: JSON.stringify({ filename: f.name, data_base64: await fileToBase64(f), kind: "audio" }) });
      audioUrl = up.url;
      audioStatus.textContent = f.name;
      toast("Audio loaded", "ok");
      audioFile.value = "";
    };

    const grabSecInp = el("input", { type: "number", min: "0", step: "0.1", value: "0", style: "width:90px" });

    main.replaceChildren(
      el("div", { className: "b-head" }, el("div", {}, el("h1", { textContent: "Edit a Clip" }), el("p", { textContent: "AI polish presets + instant zero-AI FFmpeg tools (0 VRAM). Original stays untouched." }))),
      el("div", { className: "b-grid-2" },
        el("div", { className: "b-card" },
          el("h2", { textContent: "1. Choose Clip" }),
          clipSel,
          el("div", { className: "b-row" }, el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Upload from PC", onclick: () => upFile.click() }), upFile),
          el("h2", { textContent: "2. AI Polish Presets" }),
          el("div", { className: "b-model-grid" },
            el("button", { type: "button", className: "b-model-card", onclick: () => runOps(["rtx_1080p", "stabilize_lufs"]) }, el("strong", { textContent: "YouTube Ready" }), el("span", { textContent: "1080p Upscale + Even Loudness" })),
            el("button", { type: "button", className: "b-model-card", onclick: () => runOps(["rtx_4k"]) }, el("strong", { textContent: "4K Sharp" }), el("span", { textContent: "RTX 4K Super Resolution" })),
            el("button", { type: "button", className: "b-model-card", onclick: () => runOps(["fps_boost"]) }, el("strong", { textContent: "60fps Smooth" }), el("span", { textContent: "Frame interpolation" })),
            el("button", { type: "button", className: "b-model-card", onclick: () => runOps(["color_cinematic"]) }, el("strong", { textContent: "Cinema Grade" }), el("span", { textContent: "Cinematic contrast & tone" }))
          ),
          el("h2", { textContent: "3. Zero-AI Quick Tools (Instant · 0 VRAM)" }),
          el("div", { className: "b-field" },
            el("span", { className: "b-label", textContent: "Trim (seconds)" }),
            el("div", { className: "b-row" }, startInp, "to", endInp, el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Trim Clip", onclick: () => runOps(["trim"], { start_sec: Number(startInp.value || 0), end_sec: endInp.value ? Number(endInp.value) : null }) }))
          ),
          el("div", { className: "b-field" },
            el("span", { className: "b-label", textContent: "Speed & Reverse" }),
            el("div", { className: "b-row" }, speedPills, el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Apply Speed", onclick: () => runOps(["speed"], { speed: Number(speedVal) }) }), el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Reverse Clip", onclick: () => runOps(["reverse"]) }))
          ),
          el("div", { className: "b-field" },
            el("span", { className: "b-label", textContent: "Reframe (No AI)" }),
            el("div", { className: "b-row" },
              el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "9:16 Vertical", onclick: () => runOps(["reframe"], { aspect: "9:16" }) }),
              el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "16:9 Wide", onclick: () => runOps(["reframe"], { aspect: "16:9" }) }),
              el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "1:1 Square", onclick: () => runOps(["reframe"], { aspect: "1:1" }) })
            )
          ),
          el("div", { className: "b-field" },
            el("span", { className: "b-label", textContent: "Attach / Swap Audio (MP3/WAV)" }),
            el("div", { className: "b-row" },
              el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Upload Audio", onclick: () => audioFile.click() }),
              audioStatus,
              el("label", { className: "b-row tiny" }, replaceAudioChk, "Replace original audio"),
              el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Attach Audio", onclick: () => runOps(["mux_audio"], { audio_url: audioUrl, replace_audio: replaceAudioChk.checked }) }),
              audioFile
            )
          ),
          el("div", { className: "b-field" },
            el("span", { className: "b-label", textContent: "Grab Still Frame (PNG)" }),
            el("div", { className: "b-row" }, "At (s):", grabSecInp, el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Grab PNG Frame", onclick: () => runOps(["grab_frame"], { at_sec: Number(grabSecInp.value || 0) }) }))
          )
        ),
        stage
      )
    );
  };

  // --- MODELS & CLOUD (5-tab hub inspired by simple-models.js) ---
  const mdState = { tab: sessionStorage.getItem("mf-settings-tab") || "pc", modelId: "" };
  Beta.openAppSettings = () => { mdState.tab = "app"; Beta.go("models"); }; // after an update: back to its result
  sessionStorage.removeItem("mf-settings-tab");

  // --- SETTINGS > THIS APP (update, home network, start with Windows) ---
  async function drawApp(area) {
    const updateBox = el("div", { className: "b-stack", ariaLive: "polite" });
    const homeBox = el("div", { className: "b-stack" });
    const card = (title, ...inside) => el("section", { className: "b-card" }, el("h2", { textContent: title }), ...inside);
    area.replaceChildren(card("Version", updateBox), card("Use on another device", homeBox));
    const line = (text, cls = "tiny muted") => el("p", { className: cls, style: "margin:0", textContent: text });
    const button = (text, kind, onclick) => el("button", { type: "button", className: `b-btn ${kind} b-btn-sm`, textContent: text, onclick });

    function toggle(label, on, send) {
      const box = el("input", { type: "checkbox", checked: on });
      box.onchange = async () => {
        box.disabled = true;
        try { await send(box.checked); } catch (e) { box.checked = !box.checked; toast(e.message, "error"); }
        box.disabled = false;
      };
      return el("label", { className: "b-row b-check" }, box, el("span", { textContent: label }));
    }

    const address = (url) => el("div", { className: "b-address" },
      el("a", { href: url, target: "_blank", rel: "noopener", className: "mono", textContent: url }),
      button("Copy", "b-btn-secondary", () => { Beta.copy(url) ? toast("Address copied", "ok") : toast("Select the address and copy it", "error"); }));

    async function setHome(app, on) {
      app.home = await api("/api/app/home", { method: "POST", body: JSON.stringify({ on }) });
      // Without this the PC has to be opened by hand after every restart, which is what this saves.
      if (on && app.starts_with_windows === false) {
        try { app.starts_with_windows = (await api("/api/app/startup", { method: "POST", body: JSON.stringify({ on: true }) })).starts_with_windows; }
        catch (e) { toast(e.message, "error"); }
      }
      drawHome(app);
    }

    async function checkFirewall(app, box) {
      const fw = await api("/api/app/firewall").catch(() => null);
      if (!box.isConnected || !fw || (fw.allowed && !fw.blocked && !fw.public)) return;
      box.replaceChildren(el("div", { className: "b-notice", role: "alert" },
        line(fw.public ? "Windows treats this network as public, so other devices cannot get in. If this is your home, open Windows Settings > Network & internet and choose Private network." : "Windows Firewall keeps other devices out.", ""),
        fw.public ? "" : button("Let them in", "b-btn-primary", async (e) => {
          e.target.disabled = true;
          try { await setHome(app, true); } catch (err) { e.target.disabled = false; toast(err.message, "error"); }
        })));
    }

    function drawHome(app) {
      const home = app.home;
      if (!home) return homeBox.replaceChildren(line("Not available for the way this copy was started."));
      if (!app.this_pc) return homeBox.replaceChildren(line("You are connected to MythicFrame on your PC. Everything you make is made and saved there.", ""), line("Turn this on or off on the PC itself."));
      const firewallBox = el("div");
      if (!home.on) {
        const go = button("Turn on", "b-btn-primary", async () => {
          go.disabled = true;
          go.textContent = "Turning on…";
          try { await setHome(app, true); } catch (e) { go.disabled = false; go.textContent = "Turn on"; toast(e.message, "error"); }
        });
        return homeBox.replaceChildren(
          line("Work in MythicFrame from any laptop, tablet or phone at home. This PC does the work; the other device only needs a browser.", ""),
          line("There is no password: everyone on your Wi-Fi can use it, see your pictures and videos, and delete them. The internet cannot reach it. Windows may ask once for permission: press Yes."),
          el("div", { className: "b-row" }, go));
      }
      homeBox.replaceChildren(
        home.url ? line("Open this address in the browser of the other device, and save it as a bookmark:", "") : "",
        home.url ? address(home.url) : "",
        home.name_url ? el("details", {}, el("summary", { className: "tiny", textContent: "Address changed or not working?" }), line("Your router can give this PC a new number. This name stays the same, but some devices cannot find it:"), address(home.name_url)) : "",
        firewallBox,
        home.note ? line(home.note, "tiny") : "",
        app.starts_with_windows === null ? "" : toggle("Start when I sign in to this PC (no window)", app.starts_with_windows, (on) => api("/api/app/startup", { method: "POST", body: JSON.stringify({ on }) })),
        line("You can close the MythicFrame window here: it keeps running for your other devices. The PC must be on and not asleep."),
        line("Everyone on your Wi-Fi can use it, see your pictures and videos, and delete them."),
        el("div", { className: "b-row" }, button("Turn off", "b-btn-secondary", () => setHome(app, false).catch((e) => toast(e.message, "error"))))
      );
      checkFirewall(app, firewallBox);
    }

    async function follow(from) {
      const bar = el("progress", { max: 100, value: 0, style: "width:100%", ariaLabel: "Update progress" });
      const what = line("Getting ready");
      updateBox.replaceChildren(line(`Version ${from}`, ""), what, bar);
      let away = 0;
      while (updateBox.isConnected) {
        await new Promise((r) => setTimeout(r, 700));
        let s = null;
        try { s = await api("/api/update?progress"); } catch { away += 1; }
        if (!s) {
          what.textContent = "Restarting. This page comes back by itself.";
          bar.removeAttribute("value");
          if (away > 900) return updateBox.replaceChildren(line("MythicFrame did not come back. Open it again from the desktop."));
          continue;
        }
        if (s.progress.state === "failed") { toast(s.progress.error, "error"); return drawUpdate(s, s.progress.error); }
        if (s.progress.state === "idle") { sessionStorage.setItem("mf-settings-tab", "app"); return location.reload(); } // a new process answers: updated, or put back
        what.textContent = `${s.progress.step}${s.progress.percent && s.progress.percent < 100 ? ` ${s.progress.percent}%` : ""}`;
        bar.value = s.progress.percent || 0;
      }
    }

    function drawUpdate(s, problem = "") {
      const mb = s.size ? ` (${(s.size / 1048576).toFixed(0)} MB)` : "";
      const go = s.newer ? button(`Update to ${s.newest}${mb}`, "b-btn-primary", async () => {
        go.disabled = true;
        try { await api("/api/update/install", { method: "POST", body: "{}" }); follow(s.version); } catch (e) { go.disabled = false; toast(e.message, "error"); }
      }) : "";
      updateBox.replaceChildren(
        el("p", { style: "margin:0" }, "You have ", el("strong", { textContent: s.version }), s.error ? "." : s.newer === false ? ". That is the newest." : s.newest ? `. Version ${s.newest} is ready.` : "."),
        problem || s.error ? line(problem || s.error, "tiny") : "",
        s.last ? line(s.last.message) : "",
        s.newer ? el("details", {}, el("summary", { textContent: "What is new" }), el("pre", { className: "tiny", style: "white-space:pre-wrap;overflow-wrap:anywhere;max-height:260px;overflow:auto", tabIndex: 0, textContent: s.notes })) : "",
        s.newer ? line("Your models, pictures, videos and settings stay. A copy of your project list is saved first. MythicFrame closes for a moment and opens again. If the new version does not start, the old one is put back.") : "",
        el("div", { className: "b-row" }, go, button("Check again", "b-btn-secondary", () => check(true)))
      );
    }

    async function check(fresh) {
      updateBox.replaceChildren(line("Asking GitHub…"));
      try {
        const s = await api(`/api/update${fresh ? "?fresh=1" : ""}`);
        if (["working", "restarting"].includes(s.progress.state)) return follow(s.version);
        drawUpdate(s, s.progress.state === "failed" ? s.progress.error : "");
      } catch (e) { updateBox.replaceChildren(line(e.message, "tiny"), button("Check again", "b-btn-secondary", () => check(true))); }
    }

    check(false);
    try { drawHome(await api("/api/app")); } catch (e) { homeBox.replaceChildren(line(e.message, "tiny")); }
  }

  Beta.pages.models = async (main) => {
    const writerSel = el("select", { style: "width:auto;min-width:200px" },
      new Option("Auto (best installed)", "")
    );
    const tandemBadge = el("span", { className: "b-badge b-badge-ok hidden", textContent: "Tandemind connected" });
    // Asking takes seconds when no writer program runs, so the page does not wait for it.
    api("/api/director/writer").then((info) => {
      writerSel.append(...(info.models || []).map((m) => new Option(m, m)));
      writerSel.value = info.model || "";
      tandemBadge.classList.toggle("hidden", !info.tandemind_connected);
    }).catch(() => {});
    writerSel.onchange = async () => {
      try {
        await api("/api/director/writer", { method: "POST", body: JSON.stringify({ model: writerSel.value }) });
        toast(`Writer set to ${writerSel.value || "Auto"}`, "ok");
      } catch (e) { toast(e.message, "error"); }
    };

    const scanBtn = el("button", {
      type: "button", className: "b-btn b-btn-primary b-btn-sm", textContent: "Scan Models Folder",
      onclick: async () => {
        scanBtn.disabled = true;
        await api("/api/models/scan-all", { method: "POST", body: "{}" }).catch((e) => toast(e.message, "error"));
        await Beta.refreshState();
        toast("Model scan complete", "ok");
        Beta.go("models");
      },
    });
    const unloadBtn = el("button", {
      type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Unload GPU",
      onclick: async () => {
        await api("/api/pipeline/unload", { method: "POST", body: "{}" }).catch((e) => toast(e.message, "error"));
        await Beta.refreshState();
        toast("GPU memory freed", "ok");
      },
    });

    const tabArea = el("div", { className: "b-stack" });
    const tabs = pillGroup([
      { v: "pc", text: "On this PC" },
      { v: "parts", text: "Parts & LoRAs" },
      { v: "workflows", text: "Workflows" },
      { v: "download", text: "Download" },
      { v: "cloud", text: "Cloud APIs (Optional)" },
      { v: "app", text: "This app" },
    ], mdState.tab, (v) => { mdState.tab = v; drawTab(); });

    const testWriterBtn = el("button", {
      type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Test Writer",
      onclick: async () => {
        testWriterBtn.disabled = true;
        const t0 = performance.now();
        try {
          const res = await api("/api/prompts/improve", { method: "POST", body: JSON.stringify({ prompt: "woman walking in rain-lit alley", kind: "photo" }) });
          const sec = ((performance.now() - t0) / 1000).toFixed(1);
          toast(`Writer OK (${sec}s): ${(res.better || "").slice(0, 70)}`, "ok");
        } catch (e) { toast(e.message, "error"); }
        finally { testWriterBtn.disabled = false; }
      },
    });

    const writerBar = el("div", { className: "b-card", style: "padding:14px 18px;gap:6px" },
      el("div", { className: "b-row" },
        el("strong", { className: "tiny", textContent: "Writer: improves your words and plans stories" }),
        writerSel,
        tandemBadge,
        testWriterBtn
      ),
      el("span", { className: "tiny muted", textContent: "Tandemind Free Cloud uses 0 GB VRAM. Local Qwen4 (7.1 GB) auto-unloads before MythicFrame renders. Unsloth / Ollama act as fallbacks." })
    );

    async function drawTab() {
      writerBar.classList.toggle("hidden", mdState.tab === "app");
      if (mdState.tab === "app") return drawApp(tabArea);
      if (mdState.tab === "pc") {
        const pathInp = el("input", { type: "text", placeholder: "D:\\Models or D:\\Models\\my_file.safetensors" });
        const findBtn = el("button", {
          type: "button", className: "b-btn b-btn-primary b-btn-sm", textContent: "Find my models",
          onclick: async () => {
            findBtn.disabled = true;
            await api("/api/models/scan-all", { method: "POST", body: "{}" }).catch((e) => toast(e.message, "error"));
            await Beta.refreshState();
            toast("Model scan complete", "ok");
            drawTab();
          },
        });
        const pickFolderBtn = !Beta.onThisPc ? "" : el("button", {
          type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Choose a folder",
          onclick: async () => {
            const picked = await api("/api/dialog/pick-folder", { method: "POST", body: "{}" }).catch((e) => { toast(e.message, "error"); return null; });
            if (!picked?.path) return;
            await api("/api/models/scan-folder", { method: "POST", body: JSON.stringify({ path: picked.path }) }).catch((e) => toast(e.message, "error"));
            await Beta.refreshState();
            toast("Folder scanned", "ok");
            drawTab();
          },
        });
        const addBtn = el("button", {
          type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Add",
          onclick: async () => {
            if (!pathInp.value.trim()) return toast("Enter a folder or file path", "error");
            await api("/api/models/scan-folder", { method: "POST", body: JSON.stringify({ path: pathInp.value.trim() }) }).catch((e) => toast(e.message, "error"));
            await Beta.refreshState();
            toast("Folder scanned", "ok");
            drawTab();
          },
        });
        const gatherBtn = el("button", {
          type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Gather in one folder",
          onclick: async () => {
            const res = await api("/api/models/gather", { method: "POST", body: "{}" }).catch((e) => { toast(e.message, "error"); return null; });
            if (res) toast("Models gathered in library", "ok");
          },
        });

        const ready = (Beta.state.models || []).filter((m) => !m.blocker && !m.helper);
        const blocked = (Beta.state.models || []).filter((m) => m.blocker && !m.helper);
        const video = ready.filter((m) => m.kind === "video");
        const photo = ready.filter((m) => m.kind === "photo");

        const renderCol = (title, list, kind) => el("div", { className: "b-stack" },
          el("h3", { textContent: title }),
          ...(list.length ? list.map((m) => {
            const meta = familyMeta(m.architecture);
            const isAuto = m.model_id === Beta.state.auto?.[kind];
            const loraCount = (Beta.state.loras?.[m.model_id] || []).length;
            const loraNote = loraCount ? ` ${loraCount} LoRA${loraCount === 1 ? "" : "s"} fit.` : "";
            return el("div", { className: "b-card", style: "padding:14px;gap:8px" },
              el("div", { className: "b-row" },
                el("strong", { textContent: meta.label }),
                isAuto ? el("span", { className: "b-badge b-badge-h3", textContent: "The app's choice" }) : "",
                Beta.isAdultModel(m) ? el("span", { className: "b-badge b-badge-warn", textContent: "18+ / Uncensored" }) : ""
              ),
              el("span", { className: "tiny muted mono", textContent: m.name }),
              el("span", { className: "tiny", textContent: `${meta.bestFor || m.architecture}.${loraNote}` }),
              el("div", { className: "b-row", style: "margin-top:4px" },
                el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: kind === "video" ? "Use for videos" : "Use for photos", onclick: () => Beta.useModelIn(kind, m.model_id) }),
                el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Parts & LoRAs", onclick: () => { mdState.modelId = m.model_id; mdState.tab = "parts"; tabs.value = "parts"; drawTab(); } })
              )
            );
          }) : [el("p", { className: "tiny muted", textContent: "None ready." })])
        );

        const fileSearch = el("input", { type: "search", placeholder: "Filter registered files…" });
        const fileList = el("div", { className: "b-stack", style: "margin-top:10px;max-height:280px;overflow:auto" });
        const drawFiles = () => {
          const q = fileSearch.value.trim().toLowerCase();
          const items = (Beta.state.rawModels || []).filter((r) => !q || `${r.name} ${r.architecture} ${r.format}`.toLowerCase().includes(q));
          fileList.replaceChildren(...items.slice(0, 80).map((r) => el("div", { className: "b-between tiny" }, el("span", { textContent: r.name }), el("span", { className: "muted mono", textContent: `${r.architecture} · ${r.format}` }))));
        };
        fileSearch.oninput = drawFiles;
        drawFiles();

        tabArea.replaceChildren(
          el("div", { className: "b-card" },
            el("h2", { textContent: "1. Find or add files" }),
            el("div", { className: "b-row" }, findBtn, pickFolderBtn),
            el("span", { className: "tiny muted", textContent: "Looks in ComfyUI folders, Downloads, and folders you added before. Finds models, VAEs, text encoders, sound parts, and LoRAs." }),
            el("div", { className: "b-row" }, el("div", { style: "flex:1;min-width:240px" }, pathInp), addBtn)
          ),
          el("div", { className: "b-card" },
            el("div", { className: "b-between" },
              el("h2", { textContent: "2. Ready to use" }),
              el("label", { className: "b-row tiny", style: "cursor:pointer" },
                el("input", {
                  type: "checkbox",
                  checked: Beta.nsfwEnabled(),
                  onchange: (e) => { Beta.setNsfwEnabled(e.target.checked); toast(e.target.checked ? "18+ / Uncensored models enabled in Smart Mix" : "18+ / Uncensored models kept manual-only", "ok"); },
                }),
                "Allow 18+ / Uncensored models in Auto Smart Mix"
              )
            ),
            el("div", { className: "b-grid-2" }, renderCol("For photos", photo, "photo"), renderCol("For videos", video, "video"))
          ),
          el("div", { className: "b-card" },
            el("h2", { textContent: "3. Everything else on this PC" }),
            blocked.length ? el("details", { className: "b-details" },
              el("summary", { textContent: `Files that cannot make pictures (${blocked.length})` }),
              el("div", { className: "b-stack", style: "margin-top:10px" }, ...blocked.map((b) => el("div", { className: "b-between tiny" }, el("strong", { textContent: b.name }), el("span", { className: "muted", textContent: b.blocker }))))
            ) : "",
            el("details", { className: "b-details" },
              el("summary", { textContent: `All files on this PC (${(Beta.state.rawModels || []).length})` }),
              el("div", { style: "margin-top:10px" }, fileSearch, fileList)
            )
          ),
          el("div", { className: "b-card" },
            el("h2", { textContent: "4. Tidy up" }),
            el("div", { className: "b-grid-2" },
              el("div", { className: "b-stack", style: "gap:6px" },
                el("div", {}, el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Free the graphics card", onclick: () => unloadBtn.click() })),
                el("span", { className: "tiny muted", textContent: "Unloads active diffusion weights from VRAM so other tools or games can use the card." })
              ),
              el("div", { className: "b-stack", style: "gap:6px" },
                el("div", {}, gatherBtn),
                el("span", { className: "tiny muted", textContent: "Puts every file in the app's own folder. On the same drive this takes no extra space." })
              )
            )
          )
        );
        return;
      }

      if (mdState.tab === "parts") {
        const pipe = await api("/api/pipeline/status").catch(() => ({ stacks: [] }));
        const choices = (Beta.state.models || []).filter((m) => !m.blocker && !m.helper);
        if (!mdState.modelId || !choices.some((c) => c.model_id === mdState.modelId)) mdState.modelId = choices[0]?.model_id || "";

        if (!mdState.modelId) {
          tabArea.replaceChildren(el("div", { className: "b-card" }, el("p", { className: "muted", textContent: "No ready model found. Scan your models folder first." })));
          return;
        }

        const modelPills = pillGroup(choices.map((c) => ({ v: c.model_id, text: `${familyMeta(c.architecture).short}: ${c.name}` })), mdState.modelId, (v) => { mdState.modelId = v; drawTab(); });
        const val = await api("/api/pipeline/validate", { method: "POST", body: JSON.stringify({ model_id: mdState.modelId }) }).catch(() => ({}));
        const stack = (pipe.stacks || []).find((s) => s.model_id === mdState.modelId) || {};
        const loras = Beta.state.loras?.[mdState.modelId] || [];
        const activeLoras = new Set((stack.lora_paths || []).map((p) => String(p).split(":")[0]));
        const strengths = new Map((stack.lora_paths || []).map((p) => {
          const [lp, st] = String(p).split(":");
          return [lp, st || "1"];
        }));

        const strengthList = el("div", { className: "b-stack" });
        const drawStrengths = () => {
          if (!activeLoras.size) {
            strengthList.replaceChildren(el("span", { className: "tiny muted", textContent: "Pick a LoRA chip or use the dropdown above to turn one on." }));
            return;
          }
          strengthList.replaceChildren(...[...activeLoras].map((lp) => {
            const info = loras.find((l) => l.path === lp);
            const strInp = el("input", { type: "number", min: "0", max: "2", step: "0.05", value: strengths.get(lp) || "1", style: "width:76px" });
            strInp.onchange = () => { strengths.set(lp, strInp.value || "1"); };
            return el("div", { className: "b-between" },
              el("strong", { className: "tiny", textContent: info?.name || lp.split(/[\\/]/).pop() }),
              strInp
            );
          }));
        };
        const loraPick = loraPicker(() => mdState.modelId, activeLoras, drawStrengths);
        drawStrengths();
        const loraBox = el("div", { className: "b-stack" }, loraPick, strengthList);

        tabArea.replaceChildren(
          el("div", { className: "b-card" }, el("h2", { textContent: "Select Model" }), modelPills),
          el("div", { className: "b-grid-2" },
            el("div", { className: "b-card" },
              el("h2", { textContent: "Active Parts" }),
              el("div", { className: "tiny" }, el("strong", { textContent: "VAE: " }), el("span", { className: "muted mono", textContent: val.effective_vae || "Auto / Built-in" })),
              el("div", { className: "tiny" }, el("strong", { textContent: "Text Encoders: " }), el("span", { className: "muted mono", textContent: Object.values(val.effective_text_encoders || {}).join(", ") || "Built-in" })),
              el("div", { className: `b-badge ${(val.missing_roles || []).length ? "b-badge-bad" : "b-badge-ok"}`, textContent: (val.missing_roles || []).length ? `Missing: ${val.missing_roles.join(", ")}` : "✓ Parts fit together" }),
              el("div", { className: "b-row" },
                el("button", { type: "button", className: "b-btn b-btn-primary b-btn-sm", textContent: "Load on GPU now", onclick: async () => { await api("/api/pipeline/switch", { method: "POST", body: JSON.stringify({ model_id: mdState.modelId }) }); toast("Model loaded on GPU", "ok"); } }),
                el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Back to automatic", onclick: async () => { await api("/api/pipeline/override", { method: "POST", body: JSON.stringify({ model_id: mdState.modelId, automatic: true }) }); toast("Reset to automatic", "ok"); drawTab(); } }),
                el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Use what worked last", onclick: async () => { await api("/api/pipeline/use-last-working", { method: "POST", body: "{}" }); toast("Restored last working pairing", "ok"); drawTab(); } })
              )
            ),
            el("div", { className: "b-card" },
              el("div", { className: "b-between" },
                el("h2", { textContent: `Compatible LoRAs (${loras.length})` }),
                el("button", {
                  type: "button", className: "b-btn b-btn-primary b-btn-xs", textContent: "Save LoRAs",
                  onclick: async () => {
                    await api("/api/pipeline/override", { method: "POST", body: JSON.stringify({ model_id: mdState.modelId, lora_paths: [...activeLoras] }) });
                    toast("LoRAs saved", "ok");
                  },
                })
              ),
              loraBox
            )
          )
        );
        return;
      }

      if (mdState.tab === "workflows") {
        const recipesRes = await api("/api/recipes").catch(() => ({ recipes: [] }));
        const recipes = recipesRes.recipes || [];
        const wfFile = el("input", { type: "file", accept: ".json", className: "hidden" });
        const wfOut = el("div", { className: "b-stack" }, el("p", { className: "tiny muted", textContent: "Choose a ComfyUI .json workflow or try the sample." }));
        const SAMPLE = {
          1: { class_type: "UNETLoader", inputs: { unet_name: "ltx_25_distilled.safetensors" } },
          3: { class_type: "CLIPTextEncode", inputs: { text: "Calm aerial reveal over sunlit coastal cliffs" } },
          4: { class_type: "EmptyLTXVLatentVideo", inputs: { width: 960, height: 544, length: 121 } },
          5: { class_type: "KSampler", inputs: { steps: 8, cfg: 1.5, seed: 42, positive: ["3", 0] } },
        };
        const runCompile = async (wf, name) => {
          const compiled = await api("/api/workflows/compile", { method: "POST", body: JSON.stringify({ workflow: wf }) });
          wfOut.replaceChildren(
            el("div", { className: "tiny", textContent: `Task: ${compiled.task} · ${compiled.width}×${compiled.height} · ${compiled.steps} steps` }),
            el("button", {
              type: "button", className: "b-btn b-btn-primary b-btn-sm", textContent: "Save as Preset",
              onclick: async () => { await api("/api/recipes", { method: "POST", body: JSON.stringify({ name, recipe: compiled, source: "compiled" }) }); toast("Preset saved", "ok"); drawTab(); },
            })
          );
        };
        wfFile.onchange = async () => {
          const f = wfFile.files?.[0];
          if (!f) return;
          runCompile(JSON.parse(await f.text()), f.name.replace(/\.json$/i, ""));
        };

        tabArea.replaceChildren(
          el("div", { className: "b-grid-2" },
            el("div", { className: "b-card" },
              el("h2", { textContent: "Import ComfyUI Workflow (.json)" }),
              el("div", { className: "b-row" },
                el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Choose .json file", onclick: () => wfFile.click() }),
                el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-sm", textContent: "Try sample workflow", onclick: () => runCompile(SAMPLE, "Sample LTX Workflow") }),
                wfFile
              ),
              wfOut
            ),
            el("div", { className: "b-card" },
              el("h2", { textContent: `Saved Presets (${recipes.length})` }),
              recipes.length ? el("div", { className: "b-stack" }, ...recipes.map((r) => el("div", { className: "b-between" },
                el("strong", { className: "tiny", textContent: r.name }),
                el("button", { type: "button", className: "b-btn b-btn-danger b-btn-xs", textContent: "Delete", onclick: async () => { await api(`/api/recipes/${r.id}`, { method: "DELETE" }); drawTab(); } })
              ))) : el("p", { className: "tiny muted", textContent: "No saved presets yet." })
            )
          )
        );
        return;
      }

      if (mdState.tab === "download") {
        const cat = await api("/api/models/starter-catalog").catch(() => ({ models: [], downloads: {} }));
        const downloads = cat.downloads || {};
        const cards = (cat.models || []).map((m) => {
          const st = downloads[m.id] || {};
          return el("div", { className: "b-model-card" },
            el("strong", { textContent: m.name }),
            el("span", { textContent: `${m.kind} · ${m.size_gb} GB · ~${m.vram_gb} GB VRAM` }),
            el("span", { textContent: m.notes || m.license || "" }),
            st.state === "downloading"
              ? el("div", { className: "b-stack", style: "gap:4px;margin-top:6px" },
                  el("progress", { max: 1, value: st.progress || 0 }),
                  el("button", { type: "button", className: "b-btn b-btn-secondary b-btn-xs", textContent: "Stop", onclick: async () => { await api(`/api/models/downloads/${m.id}/cancel`, { method: "POST", body: "{}" }); drawTab(); } })
                )
              : st.state === "done"
                ? el("span", { className: "b-badge b-badge-ok", textContent: "✓ Ready" })
                : el("button", { type: "button", className: "b-btn b-btn-primary b-btn-xs", style: "margin-top:6px", textContent: `Download ${m.size_gb} GB`, onclick: async () => { await api("/api/models/download", { method: "POST", body: JSON.stringify({ model_id: m.id }) }); toast(`Downloading ${m.name}`, "ok"); drawTab(); } })
          );
        });
        tabArea.replaceChildren(el("div", { className: "b-card" }, el("h2", { textContent: "Starter Models" }), el("div", { className: "b-model-grid" }, ...cards)));
        return;
      }

      // Tab 5: Cloud APIs
      const cloudCards = (Beta.state.providers || []).map((p) => {
        const keyInp = el("input", { type: p.requires_url ? "text" : "password", placeholder: p.requires_url ? "http://192.168.x.x:4200" : `Paste ${p.env_var || "API key"}…`, value: p.requires_url ? (p.base_url || "") : "" });
        return el("div", { className: "b-card" },
          el("div", { className: "b-between" }, el("strong", { textContent: p.name }), el("span", { className: `b-badge ${p.configured ? "b-badge-ok" : ""}`, textContent: p.configured ? "Connected" : "Optional" })),
          el("p", { className: "tiny muted", style: "margin:0", textContent: p.description }),
          keyInp,
          el("div", { className: "b-row" },
            el("button", {
              type: "button", className: "b-btn b-btn-primary b-btn-xs", textContent: "Save",
              onclick: async () => {
                const body = p.requires_url ? { base_url: keyInp.value.trim(), enabled: true } : { api_key: keyInp.value.trim(), enabled: true };
                await api(`/api/providers/${p.id}`, { method: "POST", body: JSON.stringify(body) });
                await Beta.refreshState();
                toast(`${p.name} saved`, "ok");
                drawTab();
              },
            }),
            p.configured ? el("button", {
              type: "button", className: "b-btn b-btn-danger b-btn-xs", textContent: "Clear",
              onclick: async () => { await api(`/api/providers/${p.id}`, { method: "DELETE" }); await Beta.refreshState(); toast(`${p.name} cleared`, "ok"); drawTab(); },
            }) : ""
          )
        );
      });
      tabArea.replaceChildren(el("div", { className: "b-grid-auto" }, ...cloudCards));
    }

    main.replaceChildren(
      el("div", { className: "b-head" },
        el("div", {}, el("h1", { textContent: "Models & Cloud" }), el("p", { textContent: "The AI files that make your pictures and videos. The app matches the parts, and you can change every one." })),
        el("div", { className: "b-row" }, scanBtn, unloadBtn)
      ),
      tabs,
      writerBar,
      tabArea
    );
    drawTab();
  };

  // --- CAST & WORLD (Unified Characters, Places & Social Creator) ---
  const cwState = { tab: "people" };

  Beta.pages.cast = async (main) => {
    if (Beta.pendingCastTab) {
      cwState.tab = Beta.pendingCastTab;
      Beta.pendingCastTab = "";
    }
    const modePills = pillGroup([
      { v: "people", text: "Characters & Places" },
      { v: "social", text: "Social Creator" },
    ], cwState.tab, (v) => { cwState.tab = v; drawCast(); });

    const body = el("div");
    async function drawCast() {
      const tmp = el("div");
      await Beta.pages[cwState.tab === "social" ? "social" : "characters"](tmp);
      tmp.querySelector(".b-head h1")?.remove();
      tmp.querySelector(".b-head p")?.remove();
      body.replaceChildren(...tmp.children);
    }

    main.replaceChildren(
      el("div", { className: "b-head" },
        el("div", {}, el("h1", { textContent: "Cast & World" }), el("p", { textContent: "Reusable characters, video/photo face import, places, and 30-day social packs." })),
        modePills
      ),
      body
    );
    await drawCast();
  };
})();
