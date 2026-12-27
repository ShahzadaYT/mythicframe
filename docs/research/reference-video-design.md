# Design: "Start from a video" in the Director

Status: **approved and built** (2026-12-27). Code: `engine/watcher.py`, routes `/api/director/watch`, card in `ui/app.js` (`directorWatch`, `drawSeen`), tests in `tests/test_watcher.py`.

## What you get

Give the Director a video and a few words. It gives back characters of the same type and a new story of the same kind, as the plan you can already edit. Nothing renders until you press make.

## What you do

1. Director > **Start from a video**: choose a file from your PC (up to 5 minutes, 290 MB).
2. Wait while it reads the video. A step text shows progress, with a Stop button.
3. Check the **"What I saw"** card: people, places, mood, camera, story in short. Correct anything that is wrong.
4. Write what should be different: "same feeling, but two brothers in a desert town".
5. Press **Make a plan**. The normal Director plan opens.

## How it works

| Step | What happens | Reuses |
|---|---|---|
| 1. Open | Save and check the file | `upload_swap_media`, `probe_video` |
| 2. Pick pictures | One picture per shot from FFmpeg cut detection, plus evenly spaced ones; at most 24 | FFmpeg |
| 3. Listen | `E4b-qat` writes down the spoken words | Ollama, as `writer._ask` does, plus sound |
| 4. Look | **All pictures in one question, with the spoken words**: people, places, story, mood, style | same, plus pictures |
| 5. Write | Your words plus the corrected card go in as the idea | `start_brief`, `write_story` |
| 6. Make | Characters, shots and project are created | `make_story`, no change |

New code: one file `engine/watcher.py` (steps 2 to 4), three small routes (start, status, stop), the card in the Director page, one test file. No new Python package. Everything stays on this PC.

`write_story` invents its own people today. It needs one small change: accept the people from the card, with their looks, and keep them.

## Rules

- **New faces by default.** Characters are made from the written description, not from a face in the video.
- **New story.** The writer gets the type of story, mood and pace, and is told not to repeat lines or names.
- **Processor only,** like the writer now, so the graphics card stays free for renders.
- **Clear stop.** Too little free memory, or no vision model: say so in plain words and do not start.

## Not in the first version

- Copying the exact camera moves or cut timing
- Taking a face straight from the video (you can still use a screenshot with "Use my own photo")
- YouTube links
- Long speech: only short videos were tested

## Test result

Two videos, answers written down before the test. Evidence: `D:/AI/_evidence/mythicframe-reference-video-20261227/REPORT.md`

| Way of asking | People found (right: 2 and 2) | Time per video |
|---|---|---|
| `e4b`, 4 pictures at a time | Invented. **This model cannot see pictures on this PC** | about 2 min |
| `E4b-qat`, 4 pictures at a time | 5 and 5 | about 2 min |
| `E4b-qat`, all pictures at once + spoken words | **2 and 2** | about 20 s, plus 5 s to listen |

Still wrong in the best run: some colours (grey hair called blonde, green coat called navy), one missing place, and a weak story for the lighthouse film. Only two short English videos were tested, and the best question was improved on those same videos.

Cut detection also missed cuts (2 of 3 found on joined clips, 1 found in the lighthouse film), so evenly spaced pictures stay.

## Risks

- **Main risk:** a small model may mix up people between shots or read the story wrong. That is why the card can be corrected before the plan is written.
- A model can list "vision" and still be blind. Use `E4b-qat` by name, and check it once with a known picture.
- Longer videos (up to 5 minutes, 24 pictures) are untested.
- In the built version the lighthouse film gave 3 people instead of 2 (one man counted twice). The × on the card takes the double off. The cartoon was right.
- Reading needs about 7 GB of memory; it does not start with less than 9 GB free.

## Order of work

1. ~~Test first, no app changes~~ Done, see above.
2. `engine/watcher.py` with its test.
3. Routes and the Director card, checked in the running app.
4. One full run: video > card > plan > one rendered scene.

## Approved

The design as a whole, including two choices: **new faces by default** and **file from the PC only**.
