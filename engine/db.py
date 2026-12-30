"""Embedded SQLite store (zero MongoDB) + Story Bible + Cuts + Director task state machine."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import threading
import uuid

DIRECTOR_STATES = (
    "queued",
    "assigned",
    "running",
    "awaiting_approval",
    "done",
    "failed",
    "cancelled",
)
MANDATORY_GATES = frozenset({"story-bible", "shot-plan", "final-cut"})
ALLOWED_TRANSITIONS = {
    "queued": frozenset({"assigned", "running", "cancelled"}),
    "assigned": frozenset({"running", "queued", "cancelled"}),
    "running": frozenset({"done", "awaiting_approval", "failed", "cancelled"}),
    "awaiting_approval": frozenset({"done", "queued", "cancelled"}),
    "failed": frozenset({"queued", "cancelled"}),
    "done": frozenset(),
    "cancelled": frozenset(),
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class StudioDB:
    """Thread-safe SQLite database for projects, story bible, shots, takes, cuts, models, jobs, and director tasks."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        try:
            self._conn.execute("PRAGMA journal_mode = WAL;")
        except sqlite3.OperationalError:
            self._conn.execute("PRAGMA journal_mode = DELETE;")
        self._conn.execute("PRAGMA busy_timeout = 5000;")
        try:
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.execute("PRAGMA temp_store = MEMORY;")
        except sqlite3.OperationalError:
            pass
        self.journal_mode = self._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        self._init_schema()
        self._migrate_schema()
        self._follow_moved_folder()

    def _follow_moved_folder(self) -> None:
        """Photos and clips are stored with their full path. When the data folder was moved, point them at the new place."""
        here, before = str(self.db_path.resolve().parent), self.get_setting("data_folder")
        if before and before != here and not Path(before).exists():
            as_json = lambda p: json.dumps(p)[1:-1]  # noqa: E731
            pairs = [(form(before + end), form(here + end)) for end in ("\\", "/") for form in (str, as_json, lambda p: p.replace("\\", "/"))]
            with self._lock, self._conn:
                for (table,) in self._conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'").fetchall():
                    for col in [r[1] for r in self._conn.execute(f'PRAGMA table_info("{table}")')]:
                        for old, new in dict(pairs).items():
                            self._conn.execute(f'UPDATE "{table}" SET "{col}" = replace("{col}", ?, ?) WHERE instr("{col}", ?)', (old, new, old))
        if before != here:
            self.set_setting("data_folder", here)

    def _migrate_schema(self) -> None:
        with self._lock, self._conn:
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(shots)").fetchall()}
            if "steps" not in cols:
                self._conn.execute("ALTER TABLE shots ADD COLUMN steps INTEGER NOT NULL DEFAULT 12")
            if "options_json" not in cols:
                self._conn.execute("ALTER TABLE shots ADD COLUMN options_json TEXT NOT NULL DEFAULT '{}'")
            ov_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(model_overrides)").fetchall()}
            if ov_cols and "extra_json" not in ov_cols:
                self._conn.execute("ALTER TABLE model_overrides ADD COLUMN extra_json TEXT NOT NULL DEFAULT '{}'")
            cc_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(creator_calendar)").fetchall()}
            if cc_cols and "published_at" not in cc_cols:
                self._conn.execute("ALTER TABLE creator_calendar ADD COLUMN published_at TEXT")
            if "auto_join" not in {r[1] for r in self._conn.execute("PRAGMA table_info(projects)").fetchall()}:
                self._conn.execute("ALTER TABLE projects ADD COLUMN auto_join TEXT NOT NULL DEFAULT ''")  # a Long Video: "photos" waits for the user, "join" joins the clips when all are there

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS story_bible (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    kind TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    ref_media TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS shots (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    sort_order INTEGER NOT NULL DEFAULT 0,
                    title TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    task TEXT NOT NULL DEFAULT 't2v',
                    duration_sec REAL NOT NULL DEFAULT 2.0,
                    width INTEGER NOT NULL DEFAULT 640,
                    height INTEGER NOT NULL DEFAULT 360,
                    fps INTEGER NOT NULL DEFAULT 24,
                    steps INTEGER NOT NULL DEFAULT 12,
                    seed INTEGER NOT NULL DEFAULT 42,
                    model_name TEXT,
                    options_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS takes (
                    id TEXT PRIMARY KEY,
                    shot_id TEXT NOT NULL REFERENCES shots(id) ON DELETE CASCADE,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    job_id TEXT,
                    backend TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending_review',
                    media_path TEXT NOT NULL,
                    contact_sheet_path TEXT,
                    duration_sec REAL NOT NULL DEFAULT 0,
                    render_ms INTEGER NOT NULL DEFAULT 0,
                    seed INTEGER NOT NULL DEFAULT 42,
                    note TEXT NOT NULL DEFAULT '',
                    provenance_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cuts (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    cut_path TEXT NOT NULL,
                    fcpxml_path TEXT NOT NULL,
                    clip_count INTEGER NOT NULL DEFAULT 0,
                    total_duration_sec REAL NOT NULL DEFAULT 0,
                    settings_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS models (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    path TEXT NOT NULL UNIQUE,
                    format TEXT NOT NULL,
                    architecture TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256_fingerprint TEXT NOT NULL,
                    tensor_count INTEGER NOT NULL DEFAULT 0,
                    license TEXT,
                    license_tier TEXT NOT NULL DEFAULT 'unknown',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    shot_id TEXT NOT NULL REFERENCES shots(id) ON DELETE CASCADE,
                    backend TEXT NOT NULL DEFAULT 'auto',
                    state TEXT NOT NULL DEFAULT 'queued',
                    progress REAL NOT NULL DEFAULT 0.0,
                    take_id TEXT,
                    error TEXT,
                    admission_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS director_tasks (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    capability TEXT NOT NULL,
                    gate TEXT,
                    state TEXT NOT NULL DEFAULT 'queued',
                    requires_approval INTEGER NOT NULL DEFAULT 0,
                    note TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS recipes (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    task TEXT NOT NULL DEFAULT 't2v',
                    recipe_json TEXT NOT NULL DEFAULT '{}',
                    source TEXT NOT NULL DEFAULT 'compiled',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS personas (
                    id TEXT PRIMARY KEY,
                    project_id TEXT,
                    name TEXT NOT NULL,
                    trigger_word TEXT NOT NULL,
                    traits TEXT NOT NULL DEFAULT '',
                    marks TEXT NOT NULL DEFAULT '',
                    body_preset TEXT NOT NULL DEFAULT 'Editorial Neutral',
                    wardrobe TEXT NOT NULL DEFAULT '',
                    face_media TEXT,
                    body_media TEXT,
                    sheet_media TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dataset_items (
                    id TEXT PRIMARY KEY,
                    persona_id TEXT NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
                    shot_id TEXT,
                    job_id TEXT,
                    label TEXT NOT NULL DEFAULT '',
                    caption TEXT NOT NULL DEFAULT '',
                    media_path TEXT,
                    kept INTEGER NOT NULL DEFAULT 1,
                    published_at TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS autopilot_rules (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    profile_id TEXT NOT NULL,
                    target_type TEXT NOT NULL,
                    webhook_url TEXT NOT NULL DEFAULT '',
                    export_dir TEXT NOT NULL DEFAULT '',
                    ig_user_id TEXT NOT NULL DEFAULT '',
                    schedule_minutes INTEGER NOT NULL DEFAULT 0,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    last_run_at TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS autopilot_runs (
                    id TEXT PRIMARY KEY,
                    rule_id TEXT NOT NULL,
                    profile_id TEXT NOT NULL,
                    day_num INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    target_type TEXT NOT NULL,
                    media_path TEXT,
                    detail TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS swap_jobs (
                    id TEXT PRIMARY KEY,
                    project_id TEXT,
                    title TEXT NOT NULL DEFAULT 'Character Swap',
                    source_video TEXT NOT NULL,
                    character_sheet TEXT,
                    prompt_json TEXT NOT NULL DEFAULT '{}',
                    compiled_prompt TEXT NOT NULL DEFAULT '',
                    model_name TEXT,
                    fps INTEGER NOT NULL DEFAULT 24,
                    chunk_frames INTEGER NOT NULL DEFAULT 158,
                    overlap_frames INTEGER NOT NULL DEFAULT 22,
                    seam_blend_frames INTEGER NOT NULL DEFAULT 4,
                    color_anchor INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'queued',
                    total_chunks INTEGER NOT NULL DEFAULT 0,
                    completed_chunks INTEGER NOT NULL DEFAULT 0,
                    skipped_tail_frames INTEGER NOT NULL DEFAULT 0,
                    output_path TEXT,
                    contact_sheet_path TEXT,
                    error TEXT,
                    render_ms INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_overrides (
                    model_id TEXT PRIMARY KEY,
                    vae_path TEXT,
                    text_encoders_json TEXT NOT NULL DEFAULT '{}',
                    lora_paths_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS drama_series (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    genre TEXT NOT NULL DEFAULT 'Thriller',
                    style TEXT NOT NULL DEFAULT 'Cinematic Vertical Drama',
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS drama_cast (
                    id TEXT PRIMARY KEY,
                    series_id TEXT NOT NULL REFERENCES drama_series(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    visual_traits TEXT NOT NULL DEFAULT '',
                    voice_profile TEXT NOT NULL DEFAULT 'female-warm',
                    persona_id TEXT,
                    ref_media TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS drama_episodes (
                    id TEXT PRIMARY KEY,
                    series_id TEXT NOT NULL REFERENCES drama_series(id) ON DELETE CASCADE,
                    project_id TEXT NOT NULL,
                    episode_number INTEGER NOT NULL DEFAULT 1,
                    title TEXT NOT NULL,
                    location TEXT NOT NULL DEFAULT '',
                    script TEXT NOT NULL DEFAULT '',
                    aspect TEXT NOT NULL DEFAULT '9:16',
                    resolution TEXT NOT NULL DEFAULT '480p',
                    status TEXT NOT NULL DEFAULT 'planned',
                    output_mp4 TEXT,
                    output_srt TEXT,
                    output_fcpxml TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS drama_beats (
                    id TEXT PRIMARY KEY,
                    episode_id TEXT NOT NULL REFERENCES drama_episodes(id) ON DELETE CASCADE,
                    shot_id TEXT,
                    sort_order INTEGER NOT NULL DEFAULT 0,
                    beat_type TEXT NOT NULL DEFAULT 'dialogue',
                    speaker TEXT NOT NULL DEFAULT '',
                    emotion TEXT NOT NULL DEFAULT 'neutral',
                    dialogue TEXT NOT NULL DEFAULT '',
                    camera TEXT NOT NULL DEFAULT '',
                    duration_sec REAL NOT NULL DEFAULT 3.0,
                    prompt TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS creator_profiles (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    niche TEXT NOT NULL DEFAULT 'Lifestyle / Travel',
                    age INTEGER NOT NULL DEFAULT 25,
                    city TEXT NOT NULL DEFAULT '',
                    personality TEXT NOT NULL DEFAULT '',
                    interests TEXT NOT NULL DEFAULT '',
                    look_json TEXT NOT NULL DEFAULT '{}',
                    wardrobe_json TEXT NOT NULL DEFAULT '[]',
                    rooms_json TEXT NOT NULL DEFAULT '[]',
                    persona_id TEXT,
                    ref_sheet_media TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS creator_calendar (
                    id TEXT PRIMARY KEY,
                    profile_id TEXT NOT NULL REFERENCES creator_profiles(id) ON DELETE CASCADE,
                    day_num INTEGER NOT NULL DEFAULT 0,
                    format TEXT NOT NULL DEFAULT '4:5 Feed',
                    hook TEXT NOT NULL DEFAULT '',
                    scene TEXT NOT NULL DEFAULT '',
                    wardrobe TEXT NOT NULL DEFAULT '',
                    location TEXT NOT NULL DEFAULT '',
                    caption TEXT NOT NULL DEFAULT '',
                    prompt TEXT NOT NULL DEFAULT '',
                    shot_id TEXT,
                    job_id TEXT,
                    media_path TEXT,
                    kept INTEGER NOT NULL DEFAULT 1,
                    published_at TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_shots_project ON shots(project_id, sort_order);
                CREATE INDEX IF NOT EXISTS idx_takes_project ON takes(project_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_takes_shot ON takes(shot_id);
                CREATE INDEX IF NOT EXISTS idx_jobs_state ON jobs(state);
                CREATE INDEX IF NOT EXISTS idx_creator_cal_profile ON creator_calendar(profile_id, day_num);
                CREATE INDEX IF NOT EXISTS idx_drama_beats_ep ON drama_beats(episode_id, sort_order);
                """
            )

    # --- Projects ---

    def create_project(self, name: str, description: str = "") -> dict:
        pid = _new_id("proj")
        ts = _now()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO projects (id, name, description, created_at) VALUES (?, ?, ?, ?)",
                (pid, name.strip(), description.strip(), ts),
            )
        return {"id": pid, "name": name.strip(), "description": description.strip(), "created_at": ts}

    def get_or_create_project(self, name: str, description: str = "") -> dict:
        clean = name.strip()
        with self._lock:
            row = self._conn.execute("SELECT * FROM projects WHERE name = ? ORDER BY created_at ASC LIMIT 1", (clean,)).fetchone()
        if row:
            return dict(row)
        return self.create_project(clean, description)

    def delete_project(self, project_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            self._conn.execute("DELETE FROM drama_episodes WHERE project_id = ?", (project_id,))  # its shots were the episode
        return cur.rowcount > 0

    def list_projects(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.*,
                    (SELECT COUNT(*) FROM shots s WHERE s.project_id = p.id) AS shot_count,
                    (SELECT COUNT(*) FROM takes t WHERE t.project_id = p.id AND t.status = 'approved') AS approved_takes
                FROM projects p
                ORDER BY p.created_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_project(self, project_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            if not row:
                return None
            shots = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT * FROM shots WHERE project_id = ? ORDER BY sort_order ASC, created_at ASC",
                    (project_id,),
                ).fetchall()
            ]
            takes = [
                self._decode_take(dict(r))
                for r in self._conn.execute(
                    "SELECT * FROM takes WHERE project_id = ? ORDER BY created_at DESC",
                    (project_id,),
                ).fetchall()
            ]
        proj = dict(row)
        proj["shots"] = shots
        proj["takes"] = takes
        proj["bible"] = self.list_bible(project_id)
        proj["director_tasks"] = self.list_director_tasks(project_id)
        proj["cuts"] = self.list_cuts(project_id)
        return proj

    # --- Story Bible ---

    def add_bible_entry(
        self,
        project_id: str,
        kind: str,
        name: str,
        description: str = "",
        ref_media: str | None = None,
    ) -> dict:
        k = kind.strip().lower()
        if k not in ("character", "location", "prop", "style"):
            raise ValueError(f"Invalid Story Bible kind: {kind}")
        eid = _new_id("bib")
        ts = _now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO story_bible (id, project_id, kind, name, description, ref_media, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (eid, project_id, k, name.strip(), description.strip(), ref_media, ts),
            )
            row = self._conn.execute("SELECT * FROM story_bible WHERE id = ?", (eid,)).fetchone()
        return dict(row)

    def list_bible(self, project_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM story_bible WHERE project_id = ? ORDER BY kind ASC, created_at ASC",
                (project_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_bible_entry(self, entry_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM story_bible WHERE id = ?", (entry_id,))
        return cur.rowcount > 0

    # --- Shots ---

    def add_shot(
        self,
        project_id: str,
        title: str,
        prompt: str,
        *,
        task: str = "t2v",
        duration_sec: float = 2.0,
        width: int = 640,
        height: int = 360,
        fps: int = 24,
        steps: int = 12,
        seed: int = 42,
        model_name: str | None = None,
        options: dict | None = None,
    ) -> dict:
        """options: render settings that are not prompt text (negative_prompt, accel_profile, start_image, hires_fix, lora_paths)."""
        sid = _new_id("shot")
        ts = _now()
        with self._lock, self._conn:
            max_ord = self._conn.execute(
                "SELECT COALESCE(MAX(sort_order), -1) FROM shots WHERE project_id = ?",
                (project_id,),
            ).fetchone()[0]
            self._conn.execute(
                """
                INSERT INTO shots (id, project_id, sort_order, title, prompt, task, duration_sec, width, height, fps, steps, seed, model_name, options_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    project_id,
                    int(max_ord) + 1,
                    title.strip(),
                    prompt.strip(),
                    task,
                    float(duration_sec),
                    int(width),
                    int(height),
                    int(fps),
                    int(steps),
                    int(seed),
                    model_name,
                    json.dumps(options or {}),
                    ts,
                ),
            )
        return self.get_shot(sid)  # type: ignore[return-value]

    def get_shot(self, shot_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM shots WHERE id = ?", (shot_id,)).fetchone()
        return dict(row) if row else None

    def update_shot(self, shot_id: str, **fields: object) -> dict | None:
        allowed = {"title", "prompt", "duration_sec", "width", "height", "steps", "seed", "model_name", "sort_order", "options_json"}
        updates: list[str] = []
        values: list[object] = []
        for k, v in fields.items():
            if k not in allowed or v is None:
                continue
            updates.append(f"{k} = ?")
            values.append(v.strip() if isinstance(v, str) else v)
        if not updates:
            return self.get_shot(shot_id)
        values.append(shot_id)
        with self._lock, self._conn:
            self._conn.execute(f"UPDATE shots SET {', '.join(updates)} WHERE id = ?", values)
        return self.get_shot(shot_id)

    def delete_shot(self, shot_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM shots WHERE id = ?", (shot_id,))
        return cur.rowcount > 0

    def set_auto_join(self, project_id: str, value: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("UPDATE projects SET auto_join = ? WHERE id = ?", (value, project_id))

    def last_jobs(self, project_id: str) -> dict[str, dict]:
        """Shot id to the state and error of its newest job."""
        with self._lock:
            rows = self._conn.execute("SELECT id, shot_id, state, error, progress FROM jobs WHERE project_id = ? ORDER BY created_at ASC, rowid ASC", (project_id,)).fetchall()
        return {r["shot_id"]: {"id": r["id"], "state": r["state"], "error": r["error"], "progress": r["progress"]} for r in rows}

    def order_shots(self, project_id: str, shot_ids: list[str]) -> None:
        """Put the shots of a film in this order. All of them, each once."""
        with self._lock, self._conn:
            have = {r["id"] for r in self._conn.execute("SELECT id FROM shots WHERE project_id = ?", (project_id,)).fetchall()}
            if len(shot_ids) != len(have) or set(shot_ids) != have:
                raise ValueError("The new order must name every shot of the film once")
            for n, shot_id in enumerate(shot_ids):
                self._conn.execute("UPDATE shots SET sort_order = ? WHERE id = ?", (n, shot_id))

    def reorder_shot(self, shot_id: str, direction: str) -> list[dict]:
        if direction not in ("up", "down"):
            raise ValueError("direction must be 'up' or 'down'")
        shot = self.get_shot(shot_id)
        if not shot:
            raise KeyError(f"Shot not found: {shot_id}")
        pid = shot["project_id"]
        with self._lock, self._conn:
            rows = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT id, sort_order FROM shots WHERE project_id = ? ORDER BY sort_order ASC, created_at ASC",
                    (pid,),
                ).fetchall()
            ]
            idx = next((i for i, r in enumerate(rows) if r["id"] == shot_id), -1)
            swap_idx = idx - 1 if direction == "up" else idx + 1
            if 0 <= idx < len(rows) and 0 <= swap_idx < len(rows):
                rows[idx], rows[swap_idx] = rows[swap_idx], rows[idx]
            for new_order, r in enumerate(rows):
                self._conn.execute("UPDATE shots SET sort_order = ? WHERE id = ?", (new_order, r["id"]))
            updated = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT * FROM shots WHERE project_id = ? ORDER BY sort_order ASC, created_at ASC",
                    (pid,),
                ).fetchall()
            ]
        return updated

    # --- Models ---

    def upsert_model(self, info: dict) -> dict:
        mid = _new_id("mdl")
        ts = _now()
        with self._lock, self._conn:
            existing = self._conn.execute("SELECT id FROM models WHERE path = ?", (info["path"],)).fetchone()
            if existing:
                mid = existing["id"]
                self._conn.execute(
                    """
                    UPDATE models
                    SET name=?, format=?, architecture=?, size_bytes=?, sha256_fingerprint=?,
                        tensor_count=?, license=?, license_tier=?
                    WHERE id=?
                    """,
                    (
                        info["name"],
                        info["format"],
                        info["architecture"],
                        info["size_bytes"],
                        info["sha256_fingerprint"],
                        info.get("tensor_count", 0),
                        info.get("license"),
                        info.get("license_tier", "unknown"),
                        mid,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO models (id, name, path, format, architecture, size_bytes, sha256_fingerprint, tensor_count, license, license_tier, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mid,
                        info["name"],
                        info["path"],
                        info["format"],
                        info["architecture"],
                        info["size_bytes"],
                        info["sha256_fingerprint"],
                        info.get("tensor_count", 0),
                        info.get("license"),
                        info.get("license_tier", "unknown"),
                        ts,
                    ),
                )
        with self._lock:
            row = self._conn.execute("SELECT * FROM models WHERE id = ?", (mid,)).fetchone()
        return dict(row)

    def upsert_models_batch(self, infos: list[dict]) -> list[dict]:
        """Insert/update many scanned models in a single SQLite transaction (much faster on large folders)."""
        if not infos:
            return []
        ts = _now()
        mids: list[str] = []
        with self._lock, self._conn:
            for info in infos:
                existing = self._conn.execute("SELECT id FROM models WHERE path = ?", (info["path"],)).fetchone()
                if existing:
                    mid = existing["id"]
                    self._conn.execute(
                        """
                        UPDATE models
                        SET name=?, format=?, architecture=?, size_bytes=?, sha256_fingerprint=?,
                            tensor_count=?, license=?, license_tier=?
                        WHERE id=?
                        """,
                        (
                            info["name"],
                            info["format"],
                            info["architecture"],
                            info["size_bytes"],
                            info["sha256_fingerprint"],
                            info.get("tensor_count", 0),
                            info.get("license"),
                            info.get("license_tier", "unknown"),
                            mid,
                        ),
                    )
                else:
                    mid = _new_id("mdl")
                    self._conn.execute(
                        """
                        INSERT INTO models (id, name, path, format, architecture, size_bytes, sha256_fingerprint, tensor_count, license, license_tier, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            mid,
                            info["name"],
                            info["path"],
                            info["format"],
                            info["architecture"],
                            info["size_bytes"],
                            info["sha256_fingerprint"],
                            info.get("tensor_count", 0),
                            info.get("license"),
                            info.get("license_tier", "unknown"),
                            ts,
                        ),
                    )
                mids.append(mid)
            placeholders = ",".join("?" for _ in mids)
            rows = self._conn.execute(f"SELECT * FROM models WHERE id IN ({placeholders})", mids).fetchall()
        by_id = {r["id"]: dict(r) for r in rows}
        return [by_id[m] for m in mids if m in by_id]

    def list_models(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM models ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def delete_model(self, model_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM models WHERE id = ?", (model_id,))
            self._conn.execute("DELETE FROM model_overrides WHERE model_id = ?", (model_id,))

    def relocate_model(self, model_id: str, old: str, new: str) -> None:
        """Point a model, and every saved pairing that uses it, at the file's new path."""
        swaps = [(json.dumps(old), json.dumps(new)), (json.dumps(old)[:-1] + "@", json.dumps(new)[:-1] + "@")]  # "path@strength"
        with self._lock, self._conn:
            if self._conn.execute("SELECT 1 FROM models WHERE path = ? AND id != ?", (new, model_id)).fetchone():
                self._conn.execute("DELETE FROM models WHERE id = ?", (model_id,))  # that file is already listed
            else:
                self._conn.execute("UPDATE models SET path = ? WHERE id = ?", (new, model_id))
            self._conn.execute("UPDATE model_overrides SET vae_path = ? WHERE vae_path = ?", (new, old))
            for a, b in swaps:
                for table, col in (
                    ("model_overrides", "text_encoders_json"),
                    ("model_overrides", "lora_paths_json"),
                    ("model_overrides", "extra_json"),
                    ("app_settings", "value_json"),
                ):
                    self._conn.execute(f"UPDATE {table} SET {col} = replace({col}, ?, ?)", (a, b))

    # --- Jobs ---

    def create_job(self, project_id: str, shot_id: str, backend: str = "auto") -> dict:
        jid = _new_id("job")
        ts = _now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO jobs (id, project_id, shot_id, backend, state, progress, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'queued', 0.0, ?, ?)
                """,
                (jid, project_id, shot_id, backend, ts, ts),
            )
        return self.get_job(jid)  # type: ignore[return-value]

    def update_job(
        self,
        job_id: str,
        *,
        state: str | None = None,
        progress: float | None = None,
        take_id: str | None = None,
        error: str | None = None,
        backend: str | None = None,
        admission: dict | None = None,
    ) -> dict | None:
        fields: list[str] = ["updated_at = ?"]
        values: list[object] = [_now()]
        if state is not None:
            fields.append("state = ?")
            values.append(state)
        if progress is not None:
            fields.append("progress = ?")
            values.append(float(progress))
        if take_id is not None:
            fields.append("take_id = ?")
            values.append(take_id)
        if error is not None:
            fields.append("error = ?")
            values.append(error)
        if backend is not None:
            fields.append("backend = ?")
            values.append(backend)
        if admission is not None:
            fields.append("admission_json = ?")
            values.append(json.dumps(admission))
        values.append(job_id)
        with self._lock, self._conn:
            self._conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE id = ?", values)
        return self.get_job(job_id)

    def move_job(self, job_id: str, old: str, new: str, admission: dict) -> bool:
        """Change the state only if it is still the expected one, so a Stop pressed meanwhile is never undone."""
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE jobs SET state = ?, admission_json = ?, updated_at = ? WHERE id = ? AND state = ?",
                (new, json.dumps(admission), _now(), job_id, old),
            )
        return cur.rowcount == 1

    def cancel_job(self, job_id: str) -> dict | None:
        with self._lock, self._conn:
            row = self._conn.execute("SELECT state FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            if row["state"] in ("queued", "assigned", "running"):  # a running render stops at its next progress report
                self._conn.execute(
                    "UPDATE jobs SET state = 'cancelled', updated_at = ? WHERE id = ?",
                    (_now(), job_id),
                )
        return self.get_job(job_id)

    def recover_interrupted_jobs(self) -> dict:
        """Fail jobs stuck in 'running' after a crash/restart and return queued job IDs to re-dispatch."""
        now = _now()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE jobs SET state = 'failed', error = ?, updated_at = ? WHERE state = 'running'",
                ("Interrupted by server restart — click Retry to re-run", now),
            )
            failed_running = int(cur.rowcount or 0)
            rows = self._conn.execute(
                "SELECT id FROM jobs WHERE state = 'queued' ORDER BY created_at ASC"
            ).fetchall()
        return {"failed_running": failed_running, "requeued_ids": [r["id"] for r in rows]}

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["admission"] = json.loads(d.pop("admission_json") or "{}")
        return d

    def list_jobs(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["admission"] = json.loads(d.pop("admission_json") or "{}")
            out.append(d)
        return out

    # --- Takes ---

    @staticmethod
    def _decode_take(row: dict) -> dict:
        row["provenance"] = json.loads(row.pop("provenance_json") or "{}")
        return row

    def create_take(
        self,
        *,
        shot_id: str,
        project_id: str,
        job_id: str | None,
        backend: str,
        media_path: str,
        contact_sheet_path: str | None,
        duration_sec: float,
        render_ms: int,
        seed: int,
        provenance: dict,
    ) -> dict:
        tid = _new_id("take")
        ts = _now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO takes (id, shot_id, project_id, job_id, backend, status, media_path, contact_sheet_path, duration_sec, render_ms, seed, provenance_json, created_at)
                VALUES (?, ?, ?, ?, ?, 'pending_review', ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    shot_id,
                    project_id,
                    job_id,
                    backend,
                    media_path,
                    contact_sheet_path,
                    float(duration_sec),
                    int(render_ms),
                    int(seed),
                    json.dumps(provenance),
                    ts,
                ),
            )
        return self.get_take(tid)  # type: ignore[return-value]

    def get_take(self, take_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM takes WHERE id = ?", (take_id,)).fetchone()
        return self._decode_take(dict(row)) if row else None

    def forget_result(self, result_id: str, media_path: str | None) -> None:
        """Drop a photo, clip, finished film or drama episode video from every list. The files are the caller's job."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM takes WHERE id = ?", (result_id,))
            self._conn.execute("DELETE FROM cuts WHERE id = ?", (result_id,))
            self._conn.execute("UPDATE drama_episodes SET output_mp4 = NULL, output_srt = NULL, output_fcpxml = NULL WHERE id = ?", (result_id,))
            if media_path:
                self._conn.execute("DELETE FROM dataset_items WHERE media_path = ?", (media_path,))
                self._conn.execute("DELETE FROM creator_calendar WHERE media_path = ? AND day_num = 0", (media_path,))  # a planned day stays, without its photo
                self._conn.execute("UPDATE creator_calendar SET media_path = NULL, job_id = NULL WHERE media_path = ?", (media_path,))

    def take_of_file(self, media_path: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT id FROM takes WHERE media_path = ? ORDER BY created_at DESC", (media_path,)).fetchone()
        return row["id"] if row else None

    def episode_of_project(self, project_id: str) -> dict:
        with self._lock:
            row = self._conn.execute("SELECT series_id, id AS episode_id FROM drama_episodes WHERE project_id = ?", (project_id,)).fetchone()
        return dict(row) if row else {}

    def finished_episodes(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT e.*, s.title AS series_title FROM drama_episodes e JOIN drama_series s ON s.id = e.series_id WHERE e.output_mp4 IS NOT NULL"
            ).fetchall()
        return [dict(r) for r in rows]

    def creator_words(self) -> dict[str, str]:
        """job id -> what the user asked for in Social Creator, instead of the long text sent to the model."""
        with self._lock:
            rows = self._conn.execute("SELECT job_id, scene FROM creator_calendar WHERE job_id IS NOT NULL AND scene != ''").fetchall()
        # the scene is kept as a video line: "Handheld ... video of Nia. <the words>. Subtle natural camera shake, ..."
        return {r["job_id"]: re.sub(r"^Handheld [^.]*\. | Subtle natural camera shake.*$", "", r["scene"]) for r in rows}

    def review_take(self, take_id: str, status: str, note: str = "") -> dict | None:
        if status not in ("approved", "rejected", "pending_review"):
            raise ValueError(f"Invalid review status: {status}")
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE takes SET status = ?, note = ? WHERE id = ?",
                (status, note.strip(), take_id),
            )
        return self.get_take(take_id)

    def approved_takes_for_project(self, project_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT t.*, s.title AS shot_title, s.sort_order
                FROM takes t
                JOIN shots s ON s.id = t.shot_id
                WHERE t.project_id = ? AND t.status = 'approved'
                ORDER BY s.sort_order ASC, t.created_at DESC
                """,
                (project_id,),
            ).fetchall()
        seen_shots: set[str] = set()
        ordered: list[dict] = []
        for r in rows:
            d = self._decode_take(dict(r))
            if d["shot_id"] in seen_shots:
                continue
            seen_shots.add(d["shot_id"])
            ordered.append(d)
        return ordered

    # --- Cuts History ---

    def save_cut(self, project_id: str, cut_info: dict, settings: dict) -> dict:
        cid = _new_id("cut")
        ts = _now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO cuts (id, project_id, cut_path, fcpxml_path, clip_count, total_duration_sec, settings_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    project_id,
                    cut_info["cut_path"],
                    cut_info["fcpxml_path"],
                    int(cut_info["clip_count"]),
                    float(cut_info["total_duration_sec"]),
                    json.dumps(settings),
                    ts,
                ),
            )
            row = self._conn.execute("SELECT * FROM cuts WHERE id = ?", (cid,)).fetchone()
        d = dict(row)
        d["settings"] = json.loads(d.pop("settings_json") or "{}")
        return d

    def list_cuts(self, project_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM cuts WHERE project_id = ? ORDER BY created_at DESC LIMIT 20",
                (project_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["settings"] = json.loads(d.pop("settings_json") or "{}")
            out.append(d)
        return out

    # --- Director State Machine ---

    def create_director_task(self, project_id: str, capability: str, gate: str | None = None) -> dict:
        if gate is not None and gate not in MANDATORY_GATES:
            raise ValueError(f"Unknown mandatory gate: {gate}")
        tid = _new_id("task")
        ts = _now()
        requires_approval = 1 if gate in MANDATORY_GATES else 0
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO director_tasks (id, project_id, capability, gate, state, requires_approval, updated_at)
                VALUES (?, ?, ?, ?, 'queued', ?, ?)
                """,
                (tid, project_id, capability, gate, requires_approval, ts),
            )
            row = self._conn.execute("SELECT * FROM director_tasks WHERE id = ?", (tid,)).fetchone()
        return dict(row)

    def list_director_tasks(self, project_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM director_tasks WHERE project_id = ? ORDER BY updated_at ASC",
                (project_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def transition_director_task(self, task_id: str, target_state: str, note: str = "") -> dict:
        if target_state not in DIRECTOR_STATES:
            raise ValueError(f"Invalid director state: {target_state}")
        with self._lock, self._conn:
            row = self._conn.execute("SELECT * FROM director_tasks WHERE id = ?", (task_id,)).fetchone()
            if not row:
                raise KeyError(f"Director task not found: {task_id}")
            current = row["state"]
            if target_state not in ALLOWED_TRANSITIONS[current]:
                raise ValueError(f"Invalid transition: {current} -> {target_state}")
            if row["requires_approval"] and current == "running" and target_state == "done":
                raise ValueError("Mandatory gate task must enter awaiting_approval before done")
            ts = _now()
            self._conn.execute(
                "UPDATE director_tasks SET state = ?, note = ?, updated_at = ? WHERE id = ?",
                (target_state, note.strip(), ts, task_id),
            )
            updated = self._conn.execute("SELECT * FROM director_tasks WHERE id = ?", (task_id,)).fetchone()
        return dict(updated)

    # --- Reusable Saved Recipes ---

    def save_recipe(self, name: str, recipe: dict, source: str = "compiled") -> dict:
        rid = _new_id("rcp")
        ts = _now()
        task = str(recipe.get("task", "t2v"))
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO recipes (id, name, task, recipe_json, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (rid, name.strip(), task, json.dumps(recipe), source.strip(), ts),
            )
            row = self._conn.execute("SELECT * FROM recipes WHERE id = ?", (rid,)).fetchone()
        d = dict(row)
        d["recipe"] = json.loads(d.pop("recipe_json") or "{}")
        return d

    def list_recipes(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM recipes ORDER BY created_at DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["recipe"] = json.loads(d.pop("recipe_json") or "{}")
            out.append(d)
        return out

    def get_recipe(self, recipe_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM recipes WHERE id = ?", (recipe_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["recipe"] = json.loads(d.pop("recipe_json") or "{}")
        return d

    def delete_recipe(self, recipe_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM recipes WHERE id = ?", (recipe_id,))
        return cur.rowcount > 0

    # --- Personas & LoRA Datasets ---

    def create_persona(
        self,
        name: str,
        trigger_word: str,
        *,
        traits: str = "",
        marks: str = "",
        body_preset: str = "Editorial Neutral",
        wardrobe: str = "",
        project_id: str | None = None,
    ) -> dict:
        pid = _new_id("per")
        ts = _now()
        clean_trigger = trigger_word.strip().replace(" ", "_") or name.strip().lower().replace(" ", "_")
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO personas (id, project_id, name, trigger_word, traits, marks, body_preset, wardrobe, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pid, project_id, name.strip(), clean_trigger, traits.strip(), marks.strip(), body_preset.strip(), wardrobe.strip(), ts),
            )
            row = self._conn.execute("SELECT * FROM personas WHERE id = ?", (pid,)).fetchone()
        return dict(row)

    def list_personas(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.*, (SELECT COUNT(*) FROM dataset_items d WHERE d.persona_id = p.id) AS item_count
                FROM personas p
                ORDER BY p.created_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_persona(self, persona_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM personas WHERE id = ?", (persona_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["items"] = self.list_dataset_items(persona_id)
        return d

    def delete_persona(self, persona_id: str) -> bool:
        """Its pictures stay on disk; a cast that used it falls back to a character with the same name."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM dataset_items WHERE persona_id = ?", (persona_id,))
            return self._conn.execute("DELETE FROM personas WHERE id = ?", (persona_id,)).rowcount > 0

    def update_persona(self, persona_id: str, **fields: object) -> dict | None:
        allowed = {"name", "trigger_word", "traits", "marks", "body_preset", "wardrobe", "face_media", "body_media", "sheet_media"}
        updates: list[str] = []
        values: list[object] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            updates.append(f"{k} = ?")
            values.append(v)
        if updates:
            values.append(persona_id)
            with self._lock, self._conn:
                self._conn.execute(f"UPDATE personas SET {', '.join(updates)} WHERE id = ?", values)
        return self.get_persona(persona_id)

    def add_dataset_item(
        self,
        persona_id: str,
        label: str,
        caption: str,
        *,
        shot_id: str | None = None,
        job_id: str | None = None,
        media_path: str | None = None,
    ) -> dict:
        did = _new_id("dst")
        ts = _now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO dataset_items (id, persona_id, shot_id, job_id, label, caption, media_path, kept, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (did, persona_id, shot_id, job_id, label.strip(), caption.strip(), media_path, ts),
            )
            row = self._conn.execute("SELECT * FROM dataset_items WHERE id = ?", (did,)).fetchone()
        return dict(row)

    def merge_personas(self, target_id: str, source_ids: list[str]) -> dict | None:
        """Link/merge source personas into target_id: preserve unique photos as dataset items, merge traits/wardrobe, and remove duplicates."""
        target = self.get_persona(target_id)
        if not target:
            return None

        def merge_text(existing: str, extra: str) -> str:
            parts: list[str] = []
            seen_parts: set[str] = set()
            for chunk in re.split(r"[,;]+", f"{existing or ''},{extra or ''}"):
                clean = chunk.strip()
                key = clean.lower()
                if clean and key not in seen_parts:
                    seen_parts.add(key)
                    parts.append(clean)
            return ", ".join(parts)

        seen_paths: set[str] = {
            p for p in [
                target.get("face_media"),
                target.get("body_media"),
                target.get("sheet_media"),
                *(it.get("media_path") for it in target.get("items") or []),
            ] if p
        }
        updates: dict[str, str] = {
            "traits": target.get("traits") or "",
            "marks": target.get("marks") or "",
            "wardrobe": target.get("wardrobe") or "",
        }
        for slot in ("face_media", "body_media", "sheet_media"):
            if target.get(slot):
                updates[slot] = target[slot]

        for sid in source_ids:
            if not sid or sid == target_id:
                continue
            src = self.get_persona(sid)
            if not src:
                continue
            with self._lock, self._conn:
                self._conn.execute("UPDATE dataset_items SET persona_id = ? WHERE persona_id = ?", (target_id, sid))
            for slot in ("face_media", "body_media", "sheet_media"):
                path = src.get(slot)
                if not path or path in seen_paths:
                    continue
                if not updates.get(slot):
                    updates[slot] = path
                else:
                    self.add_dataset_item(target_id, {"face_media": "Face Close-up", "body_media": "Full Body", "sheet_media": "Character Sheet"}[slot], src.get("traits") or "", media_path=path)
                seen_paths.add(path)
            updates["traits"] = merge_text(updates["traits"], src.get("traits") or "")
            updates["marks"] = merge_text(updates["marks"], src.get("marks") or "")
            updates["wardrobe"] = merge_text(updates["wardrobe"], src.get("wardrobe") or "")
            with self._lock, self._conn:
                self._conn.execute("DELETE FROM personas WHERE id = ?", (sid,))

        return self.update_persona(target_id, **updates)

    def list_dataset_items(self, persona_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM dataset_items WHERE persona_id = ? ORDER BY created_at ASC",
                (persona_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_dataset_item(self, item_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM dataset_items WHERE id = ?", (item_id,)).fetchone()
        return dict(row) if row else None

    def delete_dataset_item(self, item_id: str) -> bool:
        with self._lock, self._conn:
            return self._conn.execute("DELETE FROM dataset_items WHERE id = ?", (item_id,)).rowcount > 0

    def update_dataset_item(self, item_id: str, *, label: str | None = None, caption: str | None = None) -> dict | None:
        updates: list[str] = []
        values: list[object] = []
        if label is not None:
            updates.append("label = ?")
            values.append(label.strip())
        if caption is not None:
            updates.append("caption = ?")
            values.append(caption.strip())
        if not updates:
            with self._lock:
                row = self._conn.execute("SELECT * FROM dataset_items WHERE id = ?", (item_id,)).fetchone()
            return dict(row) if row else None
        values.append(item_id)
        with self._lock, self._conn:
            self._conn.execute(f"UPDATE dataset_items SET {', '.join(updates)} WHERE id = ?", values)
            row = self._conn.execute("SELECT * FROM dataset_items WHERE id = ?", (item_id,)).fetchone()
        return dict(row) if row else None

    def set_dataset_item_kept(self, item_id: str, kept: bool) -> dict | None:
        with self._lock, self._conn:
            self._conn.execute("UPDATE dataset_items SET kept = ? WHERE id = ?", (1 if kept else 0, item_id))
            row = self._conn.execute("SELECT * FROM dataset_items WHERE id = ?", (item_id,)).fetchone()
        return dict(row) if row else None

    def sync_dataset_item_media(self, job_id: str, media_path: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("UPDATE dataset_items SET media_path = ? WHERE job_id = ?", (media_path, job_id))

    # --- Long-Video Character Swap Jobs ---

    def create_swap_job(
        self,
        *,
        source_video: str,
        title: str = "Character Swap",
        character_sheet: str | None = None,
        prompt_json: dict | None = None,
        compiled_prompt: str = "",
        model_name: str | None = None,
        fps: int = 24,
        chunk_frames: int = 158,
        overlap_frames: int = 22,
        seam_blend_frames: int = 4,
        color_anchor: bool = True,
        project_id: str | None = None,
        total_chunks: int = 0,
        skipped_tail_frames: int = 0,
    ) -> dict:
        sid = _new_id("swp")
        ts = _now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO swap_jobs (
                    id, project_id, title, source_video, character_sheet,
                    prompt_json, compiled_prompt, model_name, fps,
                    chunk_frames, overlap_frames, seam_blend_frames, color_anchor,
                    status, total_chunks, completed_chunks, skipped_tail_frames,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, 0, ?, ?, ?)
                """,
                (
                    sid,
                    project_id,
                    title.strip() or "Character Swap",
                    source_video,
                    character_sheet,
                    json.dumps(prompt_json or {}),
                    compiled_prompt,
                    model_name,
                    int(fps),
                    int(chunk_frames),
                    int(overlap_frames),
                    int(seam_blend_frames),
                    1 if color_anchor else 0,
                    int(total_chunks),
                    int(skipped_tail_frames),
                    ts,
                    ts,
                ),
            )
            row = self._conn.execute("SELECT * FROM swap_jobs WHERE id = ?", (sid,)).fetchone()
        return self._decode_swap_row(row)

    def _decode_swap_row(self, row: sqlite3.Row | None) -> dict | None:
        if not row:
            return None
        d = dict(row)
        try:
            d["prompt_sections"] = json.loads(d.get("prompt_json") or "{}")
        except json.JSONDecodeError:
            d["prompt_sections"] = {}
        d["color_anchor"] = bool(d.get("color_anchor"))
        return d

    def get_swap_job(self, swap_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM swap_jobs WHERE id = ?", (swap_id,)).fetchone()
        return self._decode_swap_row(row)

    def list_swap_jobs(self, project_id: str | None = None) -> list[dict]:
        with self._lock:
            if project_id:
                rows = self._conn.execute(
                    "SELECT * FROM swap_jobs WHERE project_id = ? ORDER BY created_at DESC",
                    (project_id,),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM swap_jobs ORDER BY created_at DESC").fetchall()
        return [self._decode_swap_row(r) for r in rows if r]

    def update_swap_job(self, swap_id: str, **fields: object) -> dict | None:
        allowed = {
            "status",
            "total_chunks",
            "completed_chunks",
            "skipped_tail_frames",
            "output_path",
            "contact_sheet_path",
            "error",
            "render_ms",
        }
        updates: list[str] = ["updated_at = ?"]
        values: list[object] = [_now()]
        for k, v in fields.items():
            if k not in allowed:
                continue
            updates.append(f"{k} = ?")
            values.append(v)
        values.append(swap_id)
        with self._lock, self._conn:
            self._conn.execute(f"UPDATE swap_jobs SET {', '.join(updates)} WHERE id = ?", values)
            row = self._conn.execute("SELECT * FROM swap_jobs WHERE id = ?", (swap_id,)).fetchone()
        return self._decode_swap_row(row)

    # --- Model Component Overrides ---

    def set_model_override(
        self,
        model_id: str,
        *,
        vae_path: str | None = None,
        text_encoders: dict[str, str] | None = None,
        lora_paths: list[str] | None = None,
        audio_vae_path: str | None = None,
        audio_encoder_path: str | None = None,
        vision_encoder_path: str | None = None,
        vocoder_path: str | None = None,
    ) -> dict:
        ts = _now()
        extra = {
            k: v
            for k, v in {
                "audio_vae_path": audio_vae_path,
                "audio_encoder_path": audio_encoder_path,
                "vision_encoder_path": vision_encoder_path,
                "vocoder_path": vocoder_path,
            }.items()
            if v
        }
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO model_overrides (model_id, vae_path, text_encoders_json, lora_paths_json, extra_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    vae_path = excluded.vae_path,
                    text_encoders_json = excluded.text_encoders_json,
                    lora_paths_json = excluded.lora_paths_json,
                    extra_json = excluded.extra_json,
                    updated_at = excluded.updated_at
                """,
                (
                    model_id,
                    vae_path,
                    json.dumps(text_encoders or {}),
                    json.dumps(lora_paths or []),
                    json.dumps(extra),
                    ts,
                ),
            )
        return {
            "model_id": model_id,
            "vae_path": vae_path,
            "text_encoders": text_encoders or {},
            "lora_paths": lora_paths or [],
            "audio_vae_path": extra.get("audio_vae_path"),
            "audio_encoder_path": extra.get("audio_encoder_path"),
            "vision_encoder_path": extra.get("vision_encoder_path"),
            "vocoder_path": extra.get("vocoder_path"),
            "updated_at": ts,
        }

    def clear_model_override(self, model_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM model_overrides WHERE model_id = ?", (model_id,))

    def list_model_overrides(self) -> dict[str, dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM model_overrides").fetchall()
        out: dict[str, dict] = {}
        for r in rows:
            try:
                te = json.loads(r["text_encoders_json"] or "{}")
            except json.JSONDecodeError:
                te = {}
            try:
                lr = json.loads(r["lora_paths_json"] or "[]")
            except json.JSONDecodeError:
                lr = []
            try:
                extra = json.loads(r["extra_json"] or "{}") if "extra_json" in r.keys() else {}
            except json.JSONDecodeError:
                extra = {}
            out[r["model_id"]] = {
                "model_id": r["model_id"],
                "vae_path": r["vae_path"],
                "text_encoders": te,
                "lora_paths": lr,
                "audio_vae_path": extra.get("audio_vae_path"),
                "audio_encoder_path": extra.get("audio_encoder_path"),
                "vision_encoder_path": extra.get("vision_encoder_path"),
                "vocoder_path": extra.get("vocoder_path"),
                "updated_at": r["updated_at"],
            }
        return out

    # --- Short Drama Studio ---

    def create_drama_series(
        self,
        title: str,
        *,
        genre: str = "Thriller",
        style: str = "Cinematic Vertical Drama",
        description: str = "",
    ) -> dict:
        sid = _new_id("drs")
        ts = _now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO drama_series (id, title, genre, style, description, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sid, title.strip() or "Untitled Series", genre.strip(), style.strip(), description.strip(), ts),
            )
            row = self._conn.execute("SELECT * FROM drama_series WHERE id = ?", (sid,)).fetchone()
        return dict(row)

    def list_drama_series(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.*,
                    (SELECT COUNT(*) FROM drama_cast c WHERE c.series_id = s.id) AS cast_count,
                    (SELECT COUNT(*) FROM drama_episodes e WHERE e.series_id = s.id) AS episode_count
                FROM drama_series s
                ORDER BY s.created_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_drama_series(self, series_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM drama_series WHERE id = ?", (series_id,)).fetchone()
            if not row:
                return None
            cast = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT * FROM drama_cast WHERE series_id = ? ORDER BY created_at ASC",
                    (series_id,),
                ).fetchall()
            ]
            episodes = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT * FROM drama_episodes WHERE series_id = ? AND project_id IN (SELECT id FROM projects) ORDER BY episode_number ASC, created_at ASC",
                    (series_id,),
                ).fetchall()
            ]
        out = dict(row)
        out["cast"] = cast
        out["episodes"] = episodes
        return out

    def add_drama_cast(
        self,
        series_id: str,
        name: str,
        *,
        visual_traits: str = "",
        voice_profile: str = "female-warm",
        persona_id: str | None = None,
        ref_media: str | None = None,
    ) -> dict:
        cid = _new_id("drc")
        ts = _now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO drama_cast (id, series_id, name, visual_traits, voice_profile, persona_id, ref_media, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, series_id, name.strip(), visual_traits.strip(), voice_profile.strip(), persona_id, ref_media, ts),
            )
            row = self._conn.execute("SELECT * FROM drama_cast WHERE id = ?", (cid,)).fetchone()
        return dict(row)

    def create_drama_episode(
        self,
        series_id: str,
        project_id: str,
        episode_number: int,
        title: str,
        location: str,
        script: str,
        *,
        resolution: str = "480p",
    ) -> dict:
        eid = _new_id("dre")
        ts = _now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO drama_episodes (
                    id, series_id, project_id, episode_number, title, location, script, aspect, resolution, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, '9:16', ?, 'planned', ?)
                """,
                (eid, series_id, project_id, int(episode_number), title.strip() or f"Episode {episode_number}", location.strip(), script, resolution, ts),
            )
            row = self._conn.execute("SELECT * FROM drama_episodes WHERE id = ?", (eid,)).fetchone()
        return dict(row)

    def add_drama_beat(
        self,
        episode_id: str,
        shot_id: str | None,
        sort_order: int,
        beat_type: str,
        speaker: str,
        emotion: str,
        dialogue: str,
        camera: str,
        duration_sec: float,
        prompt: str,
    ) -> dict:
        bid = _new_id("drb")
        ts = _now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO drama_beats (
                    id, episode_id, shot_id, sort_order, beat_type, speaker, emotion, dialogue, camera, duration_sec, prompt, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (bid, episode_id, shot_id, int(sort_order), beat_type, speaker, emotion, dialogue, camera, float(duration_sec), prompt, ts),
            )
            row = self._conn.execute("SELECT * FROM drama_beats WHERE id = ?", (bid,)).fetchone()
        return dict(row)

    def get_drama_episode(self, episode_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM drama_episodes WHERE id = ?", (episode_id,)).fetchone()
            if not row:
                return None
            beats = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT * FROM drama_beats WHERE episode_id = ? ORDER BY sort_order ASC",
                    (episode_id,),
                ).fetchall()
            ]
        out = dict(row)
        out["beats"] = beats
        return out

    def update_drama_episode(self, episode_id: str, **fields: object) -> dict | None:
        allowed = {"status", "output_mp4", "output_srt", "output_fcpxml"}
        updates: list[str] = []
        values: list[object] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            updates.append(f"{k} = ?")
            values.append(v)
        if updates:
            values.append(episode_id)
            with self._lock, self._conn:
                self._conn.execute(f"UPDATE drama_episodes SET {', '.join(updates)} WHERE id = ?", values)
        return self.get_drama_episode(episode_id)

    # --- AI Creator / Instagram Realistic Studio ---

    def _decode_creator_row(self, row: sqlite3.Row | None) -> dict | None:
        if not row:
            return None
        d = dict(row)
        for key, target, default in (
            ("look_json", "look", {}),
            ("wardrobe_json", "wardrobe", []),
            ("rooms_json", "rooms", []),
        ):
            try:
                d[target] = json.loads(d.get(key) or json.dumps(default))
            except json.JSONDecodeError:
                d[target] = default
        return d

    def create_creator_profile(
        self,
        name: str,
        *,
        niche: str = "Lifestyle / Travel",
        age: int = 25,
        city: str = "",
        personality: str = "",
        interests: str = "",
        look: dict | None = None,
        wardrobe: list[str] | None = None,
        rooms: list[str] | None = None,
        persona_id: str | None = None,
        ref_sheet_media: str | None = None,
    ) -> dict:
        pid = _new_id("crp")
        ts = _now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO creator_profiles (
                    id, name, niche, age, city, personality, interests,
                    look_json, wardrobe_json, rooms_json, persona_id, ref_sheet_media, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    name.strip() or "Creator",
                    niche.strip(),
                    int(age),
                    city.strip(),
                    personality.strip(),
                    interests.strip(),
                    json.dumps(look or {}),
                    json.dumps(wardrobe or []),
                    json.dumps(rooms or []),
                    persona_id,
                    ref_sheet_media,
                    ts,
                ),
            )
            row = self._conn.execute("SELECT * FROM creator_profiles WHERE id = ?", (pid,)).fetchone()
        return self._decode_creator_row(row) or {}

    def list_creator_profiles(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.*,
                    (SELECT COUNT(*) FROM creator_calendar c WHERE c.profile_id = p.id) AS item_count
                FROM creator_profiles p
                ORDER BY p.created_at DESC
                """
            ).fetchall()
        return [self._decode_creator_row(r) for r in rows if r]

    def get_creator_profile(self, profile_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM creator_profiles WHERE id = ?", (profile_id,)).fetchone()
        out = self._decode_creator_row(row)
        if not out:
            return None
        out["items"] = self.list_creator_calendar(profile_id)
        return out

    def update_creator_profile(self, profile_id: str, **fields: object) -> dict | None:
        allowed_raw = {"name", "niche", "age", "city", "personality", "interests", "persona_id", "ref_sheet_media"}
        updates: list[str] = []
        values: list[object] = []
        for k, v in fields.items():
            if k in allowed_raw:
                updates.append(f"{k} = ?")
                values.append(v)
            elif k in ("look", "wardrobe", "rooms"):
                updates.append(f"{k}_json = ?")
                values.append(json.dumps(v))
        if updates:
            values.append(profile_id)
            with self._lock, self._conn:
                self._conn.execute(f"UPDATE creator_profiles SET {', '.join(updates)} WHERE id = ?", values)
        return self.get_creator_profile(profile_id)

    def add_creator_shot_item(
        self,
        profile_id: str,
        *,
        day_num: int = 0,
        fmt: str = "4:5 Feed",
        hook: str = "",
        scene: str = "",
        wardrobe: str = "",
        location: str = "",
        caption: str = "",
        prompt: str = "",
        shot_id: str | None = None,
        job_id: str | None = None,
    ) -> dict:
        iid = _new_id("cri")
        ts = _now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO creator_calendar (
                    id, profile_id, day_num, format, hook, scene, wardrobe, location,
                    caption, prompt, shot_id, job_id, kept, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (iid, profile_id, int(day_num), fmt, hook, scene, wardrobe, location, caption, prompt, shot_id, job_id, ts),
            )
            row = self._conn.execute("SELECT * FROM creator_calendar WHERE id = ?", (iid,)).fetchone()
        d = dict(row)
        d["kept"] = bool(d.get("kept"))
        return d

    def save_creator_calendar(self, profile_id: str, entries: list[dict]) -> list[dict]:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM creator_calendar WHERE profile_id = ? AND day_num > 0", (profile_id,))
        saved = []
        for e in entries:
            saved.append(
                self.add_creator_shot_item(
                    profile_id,
                    day_num=int(e.get("day_num", 1)),
                    fmt=str(e.get("format", "4:5 Feed")),
                    hook=str(e.get("hook", "")),
                    scene=str(e.get("scene", "")),
                    wardrobe=str(e.get("wardrobe", "")),
                    location=str(e.get("location", "")),
                    caption=str(e.get("caption", "")),
                    prompt=str(e.get("prompt", "")),
                )
            )
        return saved

    def list_creator_calendar(self, profile_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM creator_calendar WHERE profile_id = ? ORDER BY day_num ASC, created_at DESC",
                (profile_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["kept"] = bool(d.get("kept"))
            out.append(d)
        return out

    def update_creator_item(self, item_id: str, **fields: str) -> dict | None:
        names = [k for k in ("hook", "scene", "wardrobe", "location", "caption", "prompt", "format") if k in fields]
        if names:
            with self._lock, self._conn:
                self._conn.execute(f"UPDATE creator_calendar SET {', '.join(f'{n} = ?' for n in names)} WHERE id = ?", [*(str(fields[n]) for n in names), item_id])
        return self.get_creator_item(item_id)

    def set_creator_item_kept(self, item_id: str, kept: bool) -> dict | None:
        with self._lock, self._conn:
            self._conn.execute("UPDATE creator_calendar SET kept = ? WHERE id = ?", (1 if kept else 0, item_id))
            row = self._conn.execute("SELECT * FROM creator_calendar WHERE id = ?", (item_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["kept"] = bool(d.get("kept"))
        return d

    def get_creator_item(self, item_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM creator_calendar WHERE id = ?", (item_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["kept"] = bool(d.get("kept"))
        return d

    def bind_creator_item_job(self, item_id: str, shot_id: str, job_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("UPDATE creator_calendar SET shot_id = ?, job_id = ? WHERE id = ?", (shot_id, job_id, item_id))

    def sync_creator_item_media(self, job_id: str, media_path: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("UPDATE creator_calendar SET media_path = ? WHERE job_id = ?", (media_path, job_id))

    def mark_creator_item_published(self, item_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("UPDATE creator_calendar SET published_at = ? WHERE id = ?", (_now(), item_id))

    # --- Autopilot & Auto-Publish ---

    def save_autopilot_rule(
        self,
        *,
        rule_id: str | None = None,
        name: str = "Creator Autopilot",
        profile_id: str,
        target_type: str = "n8n_webhook",
        webhook_url: str = "",
        export_dir: str = "",
        ig_user_id: str = "",
        schedule_minutes: int = 0,
        enabled: bool = True,
    ) -> dict:
        rid = rule_id or _new_id("apr")
        now = _now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO autopilot_rules
                    (id, name, profile_id, target_type, webhook_url, export_dir, ig_user_id, schedule_minutes, enabled, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    profile_id = excluded.profile_id,
                    target_type = excluded.target_type,
                    webhook_url = excluded.webhook_url,
                    export_dir = excluded.export_dir,
                    ig_user_id = excluded.ig_user_id,
                    schedule_minutes = excluded.schedule_minutes,
                    enabled = excluded.enabled
                """,
                (
                    rid,
                    name,
                    profile_id,
                    target_type,
                    webhook_url,
                    export_dir,
                    ig_user_id,
                    int(schedule_minutes),
                    1 if enabled else 0,
                    now,
                ),
            )
        return self.get_autopilot_rule(rid) or {}

    def get_autopilot_rule(self, rule_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM autopilot_rules WHERE id = ?", (rule_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["enabled"] = bool(d.get("enabled"))
        return d

    def list_autopilot_rules(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM autopilot_rules ORDER BY created_at DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["enabled"] = bool(d.get("enabled"))
            out.append(d)
        return out

    def delete_autopilot_rule(self, rule_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM autopilot_rules WHERE id = ?", (rule_id,))
            return (cur.rowcount or 0) > 0

    def touch_autopilot_rule(self, rule_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("UPDATE autopilot_rules SET last_run_at = ? WHERE id = ?", (_now(), rule_id))

    def add_autopilot_run(
        self,
        rule_id: str,
        profile_id: str,
        day_num: int,
        status: str,
        target_type: str,
        *,
        media_path: str | None = None,
        detail: str = "",
    ) -> dict:
        run_id = _new_id("apn")
        now = _now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO autopilot_runs (id, rule_id, profile_id, day_num, status, target_type, media_path, detail, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, rule_id, profile_id, int(day_num), status, target_type, media_path, detail, now),
            )
        return {
            "id": run_id,
            "rule_id": rule_id,
            "profile_id": profile_id,
            "day_num": int(day_num),
            "status": status,
            "target_type": target_type,
            "media_path": media_path,
            "detail": detail,
            "created_at": now,
        }

    def list_autopilot_runs(self, limit: int = 25) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM autopilot_runs ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [dict(r) for r in rows]

    # --- App Settings (Default & Last Working Pairing, etc.) ---

    def photo_seconds(self, model_path: str) -> list[int] | None:
        """The quickest and the slowest of this model's last photos: already loaded, and loaded first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT render_ms FROM takes WHERE media_path LIKE '%.png' AND render_ms > 0"
                " AND json_extract(provenance_json, '$.model_path') = ? ORDER BY created_at DESC LIMIT 8",
                (model_path,),
            ).fetchall()
        times = [round(r["render_ms"] / 1000) for r in rows]
        return [min(times), max(times)] if len(times) > 1 else None

    def clip_times(self, model_path: str) -> list[dict[str, int]]:
        """What this model's clips really took on this PC: the middle time per length and number of steps, shortest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT render_ms, duration_sec, json_extract(provenance_json, '$.steps') AS steps FROM takes WHERE media_path LIKE '%.mp4' AND render_ms > 0 AND duration_sec > 0"
                " AND json_extract(provenance_json, '$.model_path') = ? ORDER BY created_at DESC LIMIT 40",
                (model_path,),
            ).fetchall()
        groups: dict[tuple[int, int], list[float]] = {}
        for r in rows:
            groups.setdefault((max(1, round(r["duration_sec"])), int(r["steps"] or 0)), []).append(r["render_ms"] / 1000)
        return [{"clip": c, "steps": n, "seconds": round(sorted(t)[len(t) // 2])} for (c, n), t in sorted(groups.items())]

    def get_setting(self, key: str) -> Any | None:
        with self._lock:
            row = self._conn.execute("SELECT value_json FROM app_settings WHERE key = ?", (str(key),)).fetchone()
        if not row:
            return None
        try:
            return json.loads(row["value_json"])
        except Exception:
            return None

    def set_setting(self, key: str, value: Any) -> Any:
        now = _now()
        encoded = json.dumps(value)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO app_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (str(key), encoded, now),
            )
        return value
