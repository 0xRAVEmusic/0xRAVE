import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tracks (
    track_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    subgenre TEXT NOT NULL,
    bpm REAL NOT NULL,
    musical_key TEXT NOT NULL,
    scale TEXT NOT NULL,
    seed INTEGER NOT NULL,
    shader_biome TEXT NOT NULL,
    config_path TEXT NOT NULL,
    render_dir TEXT,
    status TEXT NOT NULL DEFAULT 'planned',
    qc_passed INTEGER DEFAULT 0,
    lufs REAL,
    true_peak_dbtp REAL,
    sub_corr REAL,
    duration_sec REAL,
    qc_report_json TEXT,
    jury_score REAL,
    jury_verdict TEXT,
    jury_round INTEGER DEFAULT 0,
    jury_report_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jury_reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id TEXT NOT NULL,
    revision_round INTEGER NOT NULL,
    category_id TEXT NOT NULL,
    score REAL NOT NULL,
    verdict_note TEXT,
    review_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (track_id) REFERENCES tracks(track_id)
);

CREATE TABLE IF NOT EXISTS publish_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id TEXT NOT NULL,
    platform TEXT NOT NULL,
    format TEXT NOT NULL,
    scheduled_at TEXT,
    published_url TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    notes TEXT,
    FOREIGN KEY (track_id) REFERENCES tracks(track_id)
);
"""


class CatalogDB:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(tracks)").fetchall()}
            migrations = [
                ("jury_score", "ALTER TABLE tracks ADD COLUMN jury_score REAL"),
                ("jury_verdict", "ALTER TABLE tracks ADD COLUMN jury_verdict TEXT"),
                ("jury_round", "ALTER TABLE tracks ADD COLUMN jury_round INTEGER DEFAULT 0"),
                ("jury_report_json", "ALTER TABLE tracks ADD COLUMN jury_report_json TEXT"),
                ("short_qc_json", "ALTER TABLE tracks ADD COLUMN short_qc_json TEXT"),
                ("git_commit", "ALTER TABLE tracks ADD COLUMN git_commit TEXT"),
                ("artifact_sha256", "ALTER TABLE tracks ADD COLUMN artifact_sha256 TEXT"),
            ]
            for col_name, sql in migrations:
                if col_name not in cols:
                    conn.execute(sql)

    def upsert_track(self, data: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tracks (
                    track_id, title, subgenre, bpm, musical_key, scale, seed,
                    shader_biome, config_path, render_dir, status,
                    qc_passed, lufs, true_peak_dbtp, sub_corr, duration_sec,
                    qc_report_json, short_qc_json, git_commit, artifact_sha256,
                    created_at, updated_at
                ) VALUES (
                    :track_id, :title, :subgenre, :bpm, :musical_key, :scale, :seed,
                    :shader_biome, :config_path, :render_dir, :status,
                    :qc_passed, :lufs, :true_peak_dbtp, :sub_corr, :duration_sec,
                    :qc_report_json, :short_qc_json, :git_commit, :artifact_sha256,
                    :now, :now
                )
                ON CONFLICT(track_id) DO UPDATE SET
                    title=excluded.title,
                    subgenre=excluded.subgenre,
                    bpm=excluded.bpm,
                    musical_key=excluded.musical_key,
                    scale=excluded.scale,
                    seed=excluded.seed,
                    shader_biome=excluded.shader_biome,
                    config_path=excluded.config_path,
                    render_dir=excluded.render_dir,
                    status=excluded.status,
                    qc_passed=excluded.qc_passed,
                    lufs=excluded.lufs,
                    true_peak_dbtp=excluded.true_peak_dbtp,
                    sub_corr=excluded.sub_corr,
                    duration_sec=excluded.duration_sec,
                    qc_report_json=excluded.qc_report_json,
                    short_qc_json=excluded.short_qc_json,
                    git_commit=excluded.git_commit,
                    artifact_sha256=excluded.artifact_sha256,
                    jury_score=NULL,
                    jury_verdict=NULL,
                    jury_round=0,
                    jury_report_json=NULL,
                    updated_at=excluded.updated_at
                """,
                {
                    "track_id": data["track_id"],
                    "title": data["title"],
                    "subgenre": data["subgenre"],
                    "bpm": float(data["bpm"]),
                    "musical_key": data["musical_key"],
                    "scale": data["scale"],
                    "seed": int(data["seed"]),
                    "shader_biome": data.get("shader_biome", "raymarch_warehouse"),
                    "config_path": str(data["config_path"]),
                    "render_dir": str(data.get("render_dir", "")),
                    "status": data.get("status", "awaiting_jury"),
                    "qc_passed": int(bool(data.get("qc_passed", False))),
                    "lufs": data.get("lufs"),
                    "true_peak_dbtp": data.get("true_peak_dbtp"),
                    "sub_corr": data.get("sub_corr"),
                    "duration_sec": data.get("duration_sec"),
                    "qc_report_json": json.dumps(data.get("qc_report", {}), ensure_ascii=False),
                    "short_qc_json": json.dumps(data.get("short_qc_report", {}), ensure_ascii=False),
                    "git_commit": data.get("git_commit"),
                    "artifact_sha256": json.dumps(data.get("artifact_sha256", {}), ensure_ascii=False),
                    "now": now,
                },
            )

    def record_jury_verdict(self, track_id: str, report: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        verdict = report["verdict"]
        status_map = {"PUBLISH": "approved", "REVISE": "needs_revision", "REJECT": "rejected"}
        new_status = status_map.get(verdict, "awaiting_jury")
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE tracks SET
                    jury_score = ?,
                    jury_verdict = ?,
                    jury_round = ?,
                    jury_report_json = ?,
                    status = ?,
                    updated_at = ?
                WHERE track_id = ?
                """,
                (
                    float(report["weighted_score"]),
                    verdict,
                    int(report["revision_round"]),
                    json.dumps(report, ensure_ascii=False),
                    new_status,
                    now,
                    track_id,
                ),
            )
            for rev in report.get("reviews", []):
                conn.execute(
                    """
                    INSERT INTO jury_reviews (track_id, revision_round, category_id, score, verdict_note, review_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        track_id,
                        int(report["revision_round"]),
                        rev["category_id"],
                        float(rev["score"]),
                        rev.get("verdict_note", ""),
                        json.dumps(rev, ensure_ascii=False),
                        now,
                    ),
                )

    def log_publish(
        self,
        track_id: str,
        platform: str,
        fmt: str,
        url: str = "",
        status: str = "published",
        notes: str = "",
        scheduled_at: Optional[str] = None,
        update_track_status: bool = True,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        ts = scheduled_at or now
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO publish_log (track_id, platform, format, scheduled_at, published_url, status, notes) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (track_id, platform, fmt, ts, url, status, notes),
            )
            if update_track_status and status in ("published", "scheduled", "unlisted"):
                row = conn.execute("SELECT status FROM tracks WHERE track_id = ?", (track_id,)).fetchone()
                if row is not None:
                    cur = row["status"]
                    # Never downgrade an already published track to scheduled/unlisted
                    if cur != "published" or status == "published":
                        conn.execute(
                            "UPDATE tracks SET status = ?, updated_at = ? WHERE track_id = ?",
                            (status, now, track_id),
                        )

    def list_publish_log(self, track_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if track_id:
                rows = conn.execute(
                    "SELECT * FROM publish_log WHERE track_id = ? ORDER BY id ASC",
                    (track_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM publish_log ORDER BY id ASC").fetchall()
            return [dict(r) for r in rows]

    def list_tracks(self, order_by: str = "track_id ASC") -> List[Dict[str, Any]]:
        allowed = {"track_id ASC", "created_at DESC", "updated_at DESC"}
        clause = order_by if order_by in allowed else "track_id ASC"
        with self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM tracks ORDER BY {clause}").fetchall()
            return [dict(r) for r in rows]

    def get_track(self, track_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tracks WHERE track_id = ?", (track_id,)).fetchone()
            return dict(row) if row else None
