"""Token-lean dual-transport MCP server (stdio + HTTP JSON-RPC 2.0 at POST /mcp)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Callable
from urllib import error as urlerror
from urllib import request as urlrequest

from engine import __version__

MCP_PROTOCOL_VERSION = "2024-11-05"
MCP_PROTOCOL_VERSIONS = (MCP_PROTOCOL_VERSION, "2025-06-18")

CORE_TOOLS: list[dict[str, Any]] = [
    {
        "name": "mf_status",
        "description": "Studio health, GPU class, active backends, VRAM lock, model count, queue depth, and saved characters (IDs, names, traits, body_preset).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "mf_create",
        "description": "Generate a photo (t2i), video (t2v/i2v), or 4-seed batch (batch_4x) from one prompt. @Name puts a saved character in it with the same face. Task practice makes small tests of the installed models and LoRAs instead, to learn what works here; call it again for the next ones (count, or only one model_name or some lora_paths).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "task": {"type": "string", "enum": ["t2i", "t2v", "i2v", "batch_4x", "practice"], "default": "t2v"},
                "resolution": {"type": "string", "enum": ["360p", "480p", "576p", "720p", "1080p", "1440p", "2160p", "custom"]},
                "aspect": {"type": "string", "enum": ["16:9", "9:16", "1:1", "4:3"]},
                "steps": {"type": "integer"},
                "model_name": {"type": "string"},
                "accel_profile": {"type": "string", "enum": ["turbo", "fast", "balanced", "quality"], "description": "Videos: quality renders up to 1280 px for real, the others render smaller and enlarge"},
                "count": {"type": "integer", "description": "Task practice: how many tests, 1 to 8"},
                "hires_fix": {"type": "boolean"},
                "auto_compile": {"type": "boolean"},
                "duration_sec": {"type": "number", "description": "Seconds. One clip is 1 to 8. More, up to 300, writes a story from the prompt, makes it as short clips with the same people and places, and joins them: give the whole story in prompt, with who, where and what happens"},
                "one_take": {"type": "boolean", "description": "Longer than 8 s: no cuts, every part goes on from the one before. Only for one place"},
                "style": {"type": "string"},
                "start_image": {"type": "string", "description": "Image file path: the photo a clip starts on (task i2v), or the photo to change (task t2i, SenseNova or Qwen-Image; the prompt says what to change)"},
                "end_image": {"type": "string", "description": "Image file path to end on (task i2v, MiniMax H3 only), with or without start_image"},
                "source_video": {"type": "string", "description": "Video file path: puts the one saved person in characters into this clip (task t2v, MiniMax H3, up to 5 s, keeps its sound). prompt then describes who is replaced, e.g. the woman in the green coat"},
                "source_start": {"type": "number", "description": "Second of source_video to start at"},
                "characters": {"type": "array", "items": {"type": "string"}, "description": "Ids of saved people to show"},
                "reference_images": {
                    "type": "array",
                    "description": "Task t2v, MiniMax H3: up to 4 photos of a person or product to keep the same. Use the same names in the prompt",
                    "items": {"type": "object", "properties": {"path": {"type": "string"}, "name": {"type": "string", "description": "What it shows, e.g. the woman"}}, "required": ["path"]},
                },
                "reference_model": {"type": "string", "description": "Part of the file name of the H3 reference model to use, e.g. singularity. Default: MiniMax's own"},
                "lora_paths": {"type": "array", "items": {"type": "string"}, "description": "LoRA file paths, each optionally path@strength. [] = none"},
                "quality": {"type": "string", "enum": ["preview", "good", "best", "fast"], "description": "Tested model and settings; use good unless told otherwise. Photos: fast or best"},
                "finish": {"type": "string", "enum": ["720p", "1080p", "1440p", "2160p", "720p+detail", "1080p+detail", "1440p+detail"], "description": "Size of the saved file, enlarged sharply at almost no cost; 2160p is for photos only. +detail (videos) adds natural skin, hair and cloth detail but takes longer: use it when a good clip looks soft, not when a known face must stay exactly the same. Leave out resolution"},
                "photo_first": {"type": "string", "enum": ["fast", "best"], "description": "Task t2v: make a photo of the scene and animate it. Sharper faces. Leave it out when you pass characters"},
                "negative_prompt": {"type": "string"},
                "seed": {"type": "integer"},
                "recipe_id": {"type": "string", "description": "A saved preset: sets model and LoRAs unless given here"},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "mf_job",
        "description": "Follow a job. After mf_create use wait: it answers when the job is finished, or after 45 s; call wait again until the state is done, failed or cancelled, and do not finish before that. Only when it answers with waiting_for, do what that says. done has media_path. Also get, list, cancel (also a running render) and retry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["wait", "get", "list", "cancel", "retry"]},
                "job_id": {"type": "string"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "mf_prompt",
        "description": "Compile plain story prose with @tags into the format each model was trained on (H3, LTX, Wan, FLUX, Z-Image).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "story": {"type": "string"},
                "model": {"type": "string"},
                "task": {"type": "string"},
                "duration_sec": {"type": "number"},
                "dialogue": {"type": "string"},
                "audio_cue": {"type": "string"},
            },
            "required": ["story"],
        },
    },
    {
        "name": "mf_project",
        "description": "Manage projects, Story Bible entries, script planning, shots, take review, and final cut export (uses approved takes).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "list_characters", "create", "add_bible", "plan_script", "direct_blueprint", "add_shot", "generate_shot", "review_take", "render_cut"],
                },
                "project_id": {"type": "string"},
                "shot_id": {"type": "string"},
                "take_id": {"type": "string"},
                "status": {"type": "string", "enum": ["approved", "rejected", "pending_review"]},
                "name": {"type": "string"},
                "description": {"type": "string"},
                "kind": {"type": "string", "enum": ["character", "location", "prop", "style"]},
                "script": {"type": "string"},
                "story": {"type": "string"},
                "blueprint": {"type": "string"},
                "cast": {"type": "string"},
                "location": {"type": "string"},
                "auto_queue": {"type": "boolean"},
                "title": {"type": "string"},
                "prompt": {"type": "string"},
                "task": {"type": "string", "enum": ["t2v", "i2v", "t2i"]},
                "transition": {"type": "string", "enum": ["cut", "crossfade"]},
                "look": {"type": "string"},
                "normalize_lufs": {"type": "boolean"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "mf_creator",
        "description": "AI Creator personas, Instagram multi-shot packs, 30-day calendar, and autopilot.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list_profiles", "create_profile", "instagram_pack", "month_plan", "autopilot_run"],
                },
                "profile_id": {"type": "string"},
                "name": {"type": "string"},
                "niche": {"type": "string"},
                "pack_id": {"type": "string"},
                "fmt_id": {"type": "string"},
                "rule_id": {"type": "string"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "mf_drama_edit",
        "description": "Short Drama episodes and Editing Room post-processing (single op or chained pipeline).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["plan_drama", "drama_photos", "render_drama", "export_drama", "edit_clip", "edit_chain"], "description": "Drama order: plan_drama, drama_photos (a photo of every scene, look at them), render_drama, export_drama"},
                "series_id": {"type": "string"},
                "episode_id": {"type": "string"},
                "quality": {"type": "string", "enum": ["preview", "good", "best"]},
                "finish": {"type": "string", "enum": ["720p", "1080p", "1440p", "720p+detail", "1080p+detail", "1440p+detail"], "description": "Size of the saved clips; +detail adds natural fine detail but takes longer"},
                "script": {"type": "string"},
                "title": {"type": "string"},
                "input_path": {"type": "string"},
                "operation": {"type": "string", "description": "Clips: rtx_1080p or rtx_4k (sharp NVIDIA upscaling), upscale, fps_boost, or a look such as color_cinematic. Photos, twice as large: photo_natural (standard, closest to the photo), photo_cartoon (drawn pictures only, crisp lines; bad for real faces), photo_repair (a blurry photo, 15-40 s; it guesses lost detail, so look at the result)"},
                "operations": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["action"],
        },
    },
    {
        "name": "mf_reference",
        "description": "Use a video as a reference for a new film. 1 search (query) finds YouTube videos of up to 5 minutes. 2 watch (video = a url or file path) looks at it and answers with a card: people, places, story, mood, camera, style. 3 plan (wish = what should be different) writes a new story and shots from the card. While state is working, call wait. The results are put on the Director page for the user; nothing is rendered.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["search", "watch", "plan", "wait"]},
                "query": {"type": "string", "description": "For search"},
                "video": {"type": "string", "description": "For watch: a url from search, or a video file path"},
                "wish": {"type": "string", "description": "For plan: what the new story should be about"},
                "kind": {"type": "string", "enum": ["film", "drama"], "description": "For plan. Default film"},
                "seconds": {"type": "number", "description": "For plan: length of the new video"},
            },
            "required": ["action"],
        },
    },
    {
        "name": "mf_models",
        "description": "new = files put in the models folder that nobody has looked at yet, with what the file says about itself; look at them, then label = save what you found, all files in one call (labels). Labelling never renders. ready = models that can render now plus the LoRAs that fit each. scan without a path finds every model folder on this PC; gather puts the files in one library folder (originals stay). Also list files, validate mix-and-match stacks, list cloud APIs, or benchmark.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["ready", "new", "label", "list", "scan", "gather", "validate_stack", "cloud_providers", "benchmark"],
                },
                "path": {"type": "string"},
                "model_id": {"type": "string"},
                "labels": {
                    "type": "array",
                    "description": "label: one row per file",
                    "items": {
                        "type": "object",
                        "properties": {
                            "model_id": {"type": "string"},
                            "adult": {"type": "boolean", "description": "true when it is made for 18+ pictures"},
                            "purpose": {"type": "string", "description": "the group for a LoRA, one of purposes from new"},
                            "about": {"type": "string", "description": "one plain line: what it is good for and which word switches it on"},
                        },
                        "required": ["model_id", "adult", "about"],
                    },
                },
                "override": {"type": "object"},
            },
            "required": ["action"],
        },
    },
]

MCP_RESOURCES: list[dict[str, Any]] = [
    {
        "uri": "mythicframe://status",
        "name": "Studio Status",
        "description": "Live hardware, backends, queue depth, VRAM lock, and safety gate mode.",
        "mimeType": "application/json",
    },
    {
        "uri": "mythicframe://models",
        "name": "Local Model Registry",
        "description": "Registered local models, auto-paired stacks, and active warm cache.",
        "mimeType": "application/json",
    },
    {
        "uri": "mythicframe://projects",
        "name": "Projects Overview",
        "description": "All projects with shot and approved-take counts.",
        "mimeType": "application/json",
    },
]

MCP_PROMPTS: list[dict[str, Any]] = [
    {
        "name": "cinematic_video",
        "description": "Craft a model-optimized cinematic video shot using MythicFrame.",
        "arguments": [
            {"name": "idea", "description": "Short scene idea", "required": True},
            {"name": "model", "description": "Target model (ltx, wan, minimax-h3, auto)", "required": False},
        ],
    },
    {
        "name": "instagram_creator_pack",
        "description": "Generate a multi-shot photorealistic Instagram pack with consistent persona.",
        "arguments": [
            {"name": "profile_id", "description": "Creator profile ID", "required": True},
            {"name": "pack_id", "description": "daily-trio | carousel-4 | lifestyle-6 | lora-12", "required": False},
        ],
    },
    {
        "name": "short_drama_episode",
        "description": "Plan and export a 9:16 vertical Short Drama episode with safe-zone captions.",
        "arguments": [
            {"name": "series_id", "description": "Drama series ID", "required": True},
            {"name": "premise", "description": "Episode conflict premise", "required": True},
        ],
    },
    {
        "name": "character_sheet",
        "description": "Build a multi-view Character Sheet prompt to lock identity before animating.",
        "arguments": [
            {"name": "name", "description": "Character name", "required": True},
            {"name": "traits", "description": "Hair, eyes, clothing, signature marks", "required": True},
        ],
    },
]

TOOLS: list[dict[str, Any]] = [
    {
        "name": "studio_health",
        "description": "Hardware, active backends, queue depth, gate mode, and VRAM lock status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "vram_status",
        "description": "Current GPU lock and local LLM handoff state.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_models",
        "description": "List registered local models (.safetensors/.gguf).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "import_model",
        "description": "Inspect and register a local .safetensors or .gguf file.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "compile_workflow",
        "description": "Read a ComfyUI workflow (saved file or API export) and match its model and LoRAs with the installed files.",
        "inputSchema": {
            "type": "object",
            "properties": {"workflow": {"type": "object"}},
            "required": ["workflow"],
        },
    },
    {
        "name": "list_templates",
        "description": "List built-in starter shot-list templates.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "apply_template",
        "description": "Add a starter template's shots to a project.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "template_id": {"type": "string"},
            },
            "required": ["project_id", "template_id"],
        },
    },
    {
        "name": "create_project",
        "description": "Create a new film production project.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "description": {"type": "string"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "list_projects",
        "description": "List all projects with shot and approved-take counts.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "add_bible_entry",
        "description": "Add a character, location, prop, or style entry to a project Story Bible.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "kind": {"type": "string", "enum": ["character", "location", "prop", "style"]},
                "name": {"type": "string"},
                "description": {"type": "string"},
            },
            "required": ["project_id", "kind", "name"],
        },
    },
    {
        "name": "list_bible",
        "description": "List Story Bible entries for a project.",
        "inputSchema": {
            "type": "object",
            "properties": {"project_id": {"type": "string"}},
            "required": ["project_id"],
        },
    },
    {
        "name": "plan_from_script",
        "description": "Deterministically plan Story Bible starters, shots, and mandatory Director gates from a script.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "script": {"type": "string"},
            },
            "required": ["project_id", "script"],
        },
    },
    {
        "name": "list_director_tasks",
        "description": "List Director tasks and mandatory human gates for a project.",
        "inputSchema": {
            "type": "object",
            "properties": {"project_id": {"type": "string"}},
            "required": ["project_id"],
        },
    },
    {
        "name": "transition_director_task",
        "description": "Transition a Director task state (enforces awaiting_approval for mandatory gates).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"},
                "state": {
                    "type": "string",
                    "enum": ["queued", "assigned", "running", "awaiting_approval", "done", "failed", "cancelled"],
                },
                "note": {"type": "string"},
            },
            "required": ["task_id", "state"],
        },
    },
    {
        "name": "add_shot",
        "description": "Add a shot to a project.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "title": {"type": "string"},
                "prompt": {"type": "string"},
                "task": {"type": "string", "enum": ["t2v", "i2v", "t2i"]},
                "duration_sec": {"type": "number"},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "seed": {"type": "integer"},
            },
            "required": ["project_id", "title", "prompt"],
        },
    },
    {
        "name": "generate_take",
        "description": "Queue generation for a shot. Returns compact job id & state.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "shot_id": {"type": "string"},
                "backend": {"type": "string"},
            },
            "required": ["shot_id"],
        },
    },
    {
        "name": "get_job",
        "description": "Poll a generation job; when done it returns take_id and media_path.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "cancel_job",
        "description": "Cancel a queued job or stop a running render.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "retry_job",
        "description": "Re-queue a failed or cancelled generation job using the same shot and backend.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "review_take",
        "description": "Approve or reject a take.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "take_id": {"type": "string"},
                "status": {"type": "string", "enum": ["approved", "rejected", "pending_review"]},
                "note": {"type": "string"},
            },
            "required": ["take_id", "status"],
        },
    },
    {
        "name": "render_cut",
        "description": "Render approved takes into MP4 + FCPXML 1.9 with optional crossfade, look, and -14 LUFS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "transition": {"type": "string", "enum": ["cut", "crossfade"]},
                "look": {"type": "string", "enum": ["none", "cinematic", "noir", "vivid", "warm_film"]},
                "normalize_lufs": {"type": "boolean"},
            },
            "required": ["project_id"],
        },
    },
    {
        "name": "list_cuts",
        "description": "List rendered cut history for a project.",
        "inputSchema": {
            "type": "object",
            "properties": {"project_id": {"type": "string"}},
            "required": ["project_id"],
        },
    },
    {
        "name": "quick_create",
        "description": "One-step prompt to queued photo (t2i) or video (t2v/i2v).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "task": {"type": "string", "enum": ["t2v", "i2v", "t2i"]},
                "style": {"type": "string"},
                "aspect": {"type": "string", "enum": ["16:9", "9:16", "1:1", "4:3"]},
                "resolution": {"type": "string", "enum": ["360p", "480p", "576p", "720p", "1080p", "1440p", "2160p", "custom"]},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "steps": {"type": "integer"},
                "model_name": {"type": "string"},
                "duration_sec": {"type": "number"},
                "accel_profile": {"type": "string", "enum": ["turbo", "fast", "balanced", "quality"], "description": "Videos: quality renders up to 1280 px for real, the others render smaller and enlarge"},
                "hires_fix": {"type": "boolean"},
                "start_image": {"type": "string", "description": "Image file path: the photo a clip starts on (task i2v), or the photo to change (task t2i, SenseNova or Qwen-Image; the prompt says what to change)"},
                "end_image": {"type": "string", "description": "Image file path to end on (task i2v, MiniMax H3 only), with or without start_image"},
                "source_video": {"type": "string", "description": "Video file path: puts the one saved person in characters into this clip (task t2v, MiniMax H3, up to 5 s, keeps its sound). prompt then describes who is replaced, e.g. the woman in the green coat"},
                "source_start": {"type": "number", "description": "Second of source_video to start at"},
                "characters": {"type": "array", "items": {"type": "string"}, "description": "Ids of saved people to show"},
                "reference_images": {
                    "type": "array",
                    "description": "Task t2v, MiniMax H3: up to 4 photos of a person or product to keep the same. Use the same names in the prompt",
                    "items": {"type": "object", "properties": {"path": {"type": "string"}, "name": {"type": "string", "description": "What it shows, e.g. the woman"}}, "required": ["path"]},
                },
                "reference_model": {"type": "string", "description": "Part of the file name of the H3 reference model to use, e.g. singularity. Default: MiniMax's own"},
                "lora_paths": {"type": "array", "items": {"type": "string"}, "description": "LoRA file paths, each optionally path@strength. [] = none"},
                "quality": {"type": "string", "enum": ["preview", "good", "best", "fast"], "description": "Tested model and settings; use good unless told otherwise. Photos: fast or best"},
                "finish": {"type": "string", "enum": ["720p", "1080p", "1440p", "2160p", "720p+detail", "1080p+detail", "1440p+detail"], "description": "Size of the saved file, enlarged sharply at almost no cost; 2160p is for photos only. +detail (videos) adds natural skin, hair and cloth detail but takes longer: use it when a good clip looks soft, not when a known face must stay exactly the same. Leave out resolution"},
                "photo_first": {"type": "string", "enum": ["fast", "best"], "description": "Task t2v: make a photo of the scene and animate it. Sharper faces. Leave it out when you pass characters"},
                "negative_prompt": {"type": "string"},
                "seed": {"type": "integer"},
                "recipe_id": {"type": "string", "description": "A saved preset: sets model and LoRAs unless given here"},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "delete_shot",
        "description": "Delete a shot from a project.",
        "inputSchema": {
            "type": "object",
            "properties": {"shot_id": {"type": "string"}},
            "required": ["shot_id"],
        },
    },
    {
        "name": "analyze_reference_video",
        "description": "Extract keyframes and metadata from a reference video and map a synced shot plan onto selected saved characters.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "video_path": {"type": "string", "description": "Local path or /media/ URL of the reference video"},
                "characters": {"type": "array", "items": {"type": "string"}, "description": "Saved character IDs or names to place in the recreation"},
                "instruction": {"type": "string", "description": "Optional direction or changes to apply"},
            },
            "required": ["video_path"],
        },
    },
    {
        "name": "scan_models_folder",
        "description": "Recursively scan a local/ComfyUI model folder header-only and register models.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "recursive": {"type": "boolean"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "list_recipes",
        "description": "List saved reusable generation recipes.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "save_recipe",
        "description": "Save a compiled MythicRecipe as a reusable preset.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "recipe": {"type": "object"},
                "source": {"type": "string"},
            },
            "required": ["name", "recipe"],
        },
    },
    {
        "name": "generate_asset_sheet",
        "description": "Compile and queue a Character Sheet, Location Sheet, or Scene Builder keyframe.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["character", "location", "scene"]},
                "subject": {"type": "string"},
                "views": {"type": "array", "items": {"type": "string"}},
                "camera": {"type": "string"},
                "lighting": {"type": "string"},
                "steps": {"type": "integer"},
                "model_name": {"type": "string"},
            },
            "required": ["kind", "subject"],
        },
    },
    {
        "name": "create_persona",
        "description": "Create a reusable character persona for 4-step Face/Body/Sheet/Dataset generation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "trigger_word": {"type": "string"},
                "traits": {"type": "string"},
                "marks": {"type": "string"},
                "body_preset": {"type": "string"},
                "wardrobe": {"type": "string"},
            },
            "required": ["name", "trigger_word"],
        },
    },
    {
        "name": "generate_dataset_batch",
        "description": "Queue a captioned LoRA dataset batch (starter-4, lifestyle-8, editorial-12) for a persona.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "persona_id": {"type": "string"},
                "pack_id": {"type": "string", "enum": ["starter-4", "lifestyle-8", "editorial-12"]},
            },
            "required": ["persona_id"],
        },
    },
    {
        "name": "export_dataset",
        "description": "Export kept dataset images with matching .txt captions into a LoRA training .zip.",
        "inputSchema": {
            "type": "object",
            "properties": {"persona_id": {"type": "string"}},
            "required": ["persona_id"],
        },
    },
    {
        "name": "start_character_swap",
        "description": "Test only: cuts and joins a long clip, does not change the person. To put a saved person into a clip use mf_create with source_video.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_video": {"type": "string"},
                "title": {"type": "string"},
                "character_sheet": {"type": "string"},
                "prompt_sections": {"type": "object"},
                "fps": {"type": "integer"},
                "chunk_frames": {"type": "integer"},
                "overlap_frames": {"type": "integer"},
                "seam_blend_frames": {"type": "integer"},
                "color_anchor": {"type": "boolean"},
            },
            "required": ["source_video"],
        },
    },
    {
        "name": "get_swap_status",
        "description": "Check progress and output URLs for a long-video character swap job.",
        "inputSchema": {
            "type": "object",
            "properties": {"swap_id": {"type": "string"}},
            "required": ["swap_id"],
        },
    },
    {
        "name": "pipeline_status",
        "description": "Show model stacks, which models can render now (choices), the LoRAs that fit each, and warm cache status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "switch_model_stack",
        "description": "Hot-switch the active model stack, reusing shared encoders and freeing stale VRAM.",
        "inputSchema": {
            "type": "object",
            "properties": {"model_ref": {"type": "string"}},
            "required": ["model_ref"],
        },
    },
    {
        "name": "validate_model_stack",
        "description": "Preview compatibility and auto-adaptations for a mix-and-match model, VAE, encoder, audio, vision, and LoRA pairing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_id": {"type": "string"},
                "override": {"type": "object"},
            },
            "required": ["model_id"],
        },
    },
    {
        "name": "list_cloud_providers",
        "description": "List opt-in cloud API and LAN GPU providers (masked keys only) and their unlocked models.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "run_autopilot_rule",
        "description": "Auto-render and publish the next unpublished day from a creator's 30-day calendar via an autopilot rule.",
        "inputSchema": {
            "type": "object",
            "properties": {"rule_id": {"type": "string"}},
            "required": ["rule_id"],
        },
    },
    {
        "name": "create_drama_episode",
        "description": "Plan a 9:16 vertical Short Drama episode with Shot/Reverse-Shot beats from a script.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "series_id": {"type": "string"},
                "episode_number": {"type": "integer"},
                "title": {"type": "string"},
                "script": {"type": "string"},
                "location": {"type": "string"},
                "resolution": {"type": "string"},
            },
            "required": ["series_id", "script"],
        },
    },
    {
        "name": "export_drama_episode",
        "description": "Export a rendered Short Drama episode as 9:16 MP4 + .srt captions + FCPXML 1.9.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_id": {"type": "string"},
                "look": {"type": "string"},
                "normalize_lufs": {"type": "boolean"},
                "burn_captions": {"type": "boolean"},
            },
            "required": ["episode_id"],
        },
    },
    {
        "name": "compile_model_prompt",
        "description": "Compile plain story prose with @tags into the official MiniMax H3 layout, LTX, Wan, or FLUX format.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "story": {"type": "string"},
                "model": {"type": "string"},
                "task": {"type": "string"},
                "duration_sec": {"type": "number"},
                "dialogue": {"type": "string"},
                "audio_cue": {"type": "string"},
            },
            "required": ["story"],
        },
    },
    {
        "name": "generate_instagram_pack",
        "description": "Queue a multi-shot photorealistic Instagram pack (4:5, 1:1, or 9:16) for a Creator profile.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "profile_id": {"type": "string"},
                "pack_id": {"type": "string", "enum": ["daily-trio", "carousel-4", "lifestyle-6", "lora-12"]},
                "fmt_id": {"type": "string", "enum": ["feed-4x5", "square-1x1", "story-9x16"]},
                "ideas": {"type": "array", "items": {"type": "string"}, "maxItems": 12, "description": "Your own photos in your own words, one each, instead of a pack."},
            },
            "required": ["profile_id"],
        },
    },
]


class McpDispatcher:
    """Shared JSON-RPC 2.0 MCP handler used by both HTTP `/mcp` and `stdio`."""

    def __init__(
        self,
        tool_handler: Callable[[str, dict[str, Any]], Any],
        *,
        resource_handler: Callable[[str], dict[str, Any]] | None = None,
        prompt_handler: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        default_profile: str = "full",
    ) -> None:
        self._tool_handler = tool_handler
        self._resource_handler = resource_handler
        self._prompt_handler = prompt_handler
        self._default_profile = default_profile if default_profile in ("core", "full", "all") else "full"

    def _tools_for_profile(self, profile: str | None) -> list[dict[str, Any]]:
        eff = (profile or self._default_profile).strip().lower()
        if eff == "core":
            return CORE_TOOLS
        if eff == "all":
            return CORE_TOOLS + TOOLS
        return TOOLS

    def handle(self, message: dict[str, Any], *, profile: str | None = None) -> dict[str, Any] | None:
        if not isinstance(message, dict):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Expected one JSON-RPC object"}}
        msg_id = message.get("id")
        method = str(message.get("method", ""))
        params = message.get("params") or {}

        if msg_id is None and method.startswith("notifications/"):
            return None

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "initialize":
            wanted = params.get("protocolVersion")
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": wanted if wanted in MCP_PROTOCOL_VERSIONS else MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                    "serverInfo": {"name": "mythicframe", "version": __version__},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"tools": self._tools_for_profile(profile)},
            }

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"resources": MCP_RESOURCES},
            }

        if method == "resources/read":
            uri = str(params.get("uri", ""))
            if not self._resource_handler:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": "Resources not configured"},
                }
            try:
                res = self._resource_handler(uri)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": json.dumps(res, separators=(",", ":")),
                            }
                        ]
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32602, "message": f"Resource error: {exc}"},
                }

        if method == "prompts/list":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"prompts": MCP_PROMPTS},
            }

        if method == "prompts/get":
            pname = str(params.get("name", ""))
            pargs = params.get("arguments") or {}
            if not self._prompt_handler:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": "Prompts not configured"},
                }
            try:
                return {"jsonrpc": "2.0", "id": msg_id, "result": self._prompt_handler(pname, pargs)}
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32602, "message": f"Prompt error: {exc}"},
                }

        if method == "tools/call":
            name = str(params.get("name", ""))
            args = params.get("arguments") or {}
            try:
                result = self._tool_handler(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result, separators=(",", ":"))}],
                        # The spec only allows an object here; strict clients reject a bare list.
                        "structuredContent": result if isinstance(result, dict) else {"items": result},
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def build_openapi_schema(base_url: str = "http://127.0.0.1:4200") -> dict[str, Any]:
    """Generate an OpenAPI 3.1.0 schema for ChatGPT Actions, OpenAI SDK, and REST clients."""
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "MythicFrame Local AI Studio API",
            "version": __version__,
            "description": "Local-first video, photo, Short Drama, AI Creator, Editing Room, and MCP API.",
        },
        "servers": [{"url": base_url.rstrip("/")}],
        "paths": {
            "/api/health": {
                "get": {
                    "operationId": "getStudioHealth",
                    "summary": "Check hardware, active backends, VRAM lock, and queue depth.",
                    "responses": {"200": {"description": "Studio health snapshot"}},
                }
            },
            "/api/models": {
                "get": {
                    "operationId": "listLocalModels",
                    "summary": "List registered local models and auto-paired stacks.",
                    "responses": {"200": {"description": "Registered models"}},
                }
            },
            "/api/quick-create": {
                "post": {
                    "operationId": "quickCreateMedia",
                    "summary": "Generate a photo (t2i) or video (t2v/i2v) from one prompt.",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["prompt"],
                                    "properties": {
                                        "prompt": {"type": "string"},
                                        "task": {"type": "string", "enum": ["t2v", "i2v", "t2i"]},
                                        "resolution": {"type": "string"},
                                        "aspect": {"type": "string"},
                                        "steps": {"type": "integer"},
                                        "accel_profile": {"type": "string", "enum": ["turbo", "fast", "balanced", "quality"]},
                                        "hires_fix": {"type": "boolean"},
                                        "model_name": {"type": "string"},
                                        "duration_sec": {"type": "number"},
                                        "start_image": {"type": "string"},
                                        "end_image": {"type": "string"},
                                        "lora_paths": {"type": "array", "items": {"type": "string"}},
                                        "negative_prompt": {"type": "string"},
                                        "seed": {"type": "integer"},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"202": {"description": "Queued job"}},
                }
            },
            "/api/quick-create/batch": {
                "post": {
                    "operationId": "quickCreateBatchSeeds",
                    "summary": "Generate 4 seed variations in one call.",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["prompt"],
                                    "properties": {
                                        "prompt": {"type": "string"},
                                        "task": {"type": "string", "enum": ["t2v", "i2v", "t2i"]},
                                        "count": {"type": "integer", "default": 4},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"202": {"description": "Queued batch jobs"}},
                }
            },
            "/api/jobs/{job_id}": {
                "get": {
                    "operationId": "getJobStatus",
                    "summary": "Poll status and output take for a generation job.",
                    "parameters": [{"name": "job_id", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "responses": {"200": {"description": "Job status"}},
                }
            },
            "/api/prompts/compile": {
                "post": {
                    "operationId": "compileModelPrompt",
                    "summary": "Compile plain story prose with @tags into model-optimal format.",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["story"],
                                    "properties": {
                                        "story": {"type": "string"},
                                        "model": {"type": "string"},
                                        "task": {"type": "string"},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "Compiled prompt"}},
                }
            },
            "/api/edit-room/process": {
                "post": {
                    "operationId": "processEditRoomClip",
                    "summary": "Apply Editing Room upscale, FPS boost, relight, or color look.",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["input_path"],
                                    "properties": {
                                        "input_path": {"type": "string"},
                                        "operation": {"type": "string"},
                                        "operations": {"type": "array", "items": {"type": "string"}},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"200": {"description": "Processed clip"}},
                }
            },
            "/mcp": {
                "post": {
                    "operationId": "mcpJsonRpc",
                    "summary": "JSON-RPC 2.0 MCP endpoint (supports ?profile=core|full|all).",
                    "parameters": [
                        {
                            "name": "profile",
                            "in": "query",
                            "required": False,
                            "schema": {"type": "string", "enum": ["core", "full", "all"]},
                        }
                    ],
                    "responses": {"200": {"description": "JSON-RPC 2.0 response"}},
                }
            },
        },
    }


class StdioBridge:
    """Answers MCP over stdio through the open app when there is one, so both share one queue and one loaded model.

    Without an open app it starts its own studio on the first call that needs one.
    """

    def __init__(self, server_file: Path, make_studio: Callable[[], Any], profile: str) -> None:
        self._server_file = server_file
        self._make_studio = make_studio
        self._profile = profile
        self._studio: Any = None
        self._dispatcher = McpDispatcher(self._no_studio, default_profile=profile)

    @staticmethod
    def _no_studio(name: str, args: dict[str, Any]) -> Any:
        raise RuntimeError("Studio is not running")

    def _app_url(self) -> str | None:
        """URL of the app that serves this same data folder, or None."""
        try:
            info = json.loads(self._server_file.read_text(encoding="utf-8"))
            with urlrequest.urlopen(f"{info['url']}/api/health", timeout=10) as resp:
                return info["url"] if json.load(resp).get("pid") == info["pid"] else None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if isinstance(getattr(exc, "reason", None), ConnectionRefusedError):
                self._server_file.unlink(missing_ok=True)  # left by a crash; retrying it costs 2 s per call
            return None

    def _forward(self, url: str, message: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if os.environ.get("MF_API_TOKEN"):
            headers["Authorization"] = f"Bearer {os.environ['MF_API_TOKEN']}"
        req = urlrequest.Request(f"{url}/mcp?profile={self._profile}", json.dumps(message).encode("utf-8"), headers)
        try:
            with urlrequest.urlopen(req, timeout=3600) as resp:  # a final cut can take minutes
                return json.load(resp)
        except urlerror.HTTPError as exc:
            reason = f"MythicFrame app refused the call: HTTP {exc.code}"
            if exc.code == 401:
                reason += ". Set MF_API_TOKEN for this MCP server"
            exc.close()
        except (OSError, ValueError) as exc:
            reason = f"Lost the connection to the MythicFrame app: {exc}"
        return {"jsonrpc": "2.0", "id": message.get("id"), "error": {"code": -32000, "message": reason}}

    def handle(self, message: Any) -> dict[str, Any] | None:
        if isinstance(message, dict) and message.get("method") in ("tools/call", "resources/read", "prompts/get"):
            url = self._app_url()
            if url:
                return self._forward(url, message)
            if self._studio is None:
                self._studio = self._make_studio()
                self._dispatcher = McpDispatcher(
                    self._studio.dispatch_tool,
                    resource_handler=self._studio.read_mcp_resource,
                    prompt_handler=self._studio.get_mcp_prompt,
                    default_profile=self._profile,
                )
        return self._dispatcher.handle(message)

    def close(self) -> None:
        if self._studio is not None:
            self._studio.close()


def run_stdio(dispatcher: McpDispatcher | StdioBridge) -> None:
    """Serve MCP over stdin/stdout (newline-delimited JSON-RPC 2.0)."""
    sys.stdin.reconfigure(encoding="utf-8")  # Windows would decode prompts as cp1252
    out, sys.stdout = sys.stdout, sys.stderr  # a stray print() must not corrupt the protocol
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        try:
            reply = dispatcher.handle(json.loads(text))
        except json.JSONDecodeError as exc:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
        if reply is not None:
            out.write(json.dumps(reply) + "\n")
            out.flush()
