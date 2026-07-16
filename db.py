import json
import sqlite3
from datetime import datetime
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "fault_diagnosis" / "fault_diagnosis.db"


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                original_name TEXT NOT NULL,
                saved_path TEXT NOT NULL,
                suffix TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                source TEXT DEFAULT 'api',
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS diagnosis_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT UNIQUE NOT NULL,
                file_id INTEGER,
                status TEXT NOT NULL,
                fault_type_zh TEXT,
                confidence REAL,
                risk_level TEXT,
                window_count INTEGER,
                state_path TEXT,
                diagnosis_result_path TEXT,
                report_path TEXT,
                llm_status TEXT,
                created_at TEXT NOT NULL,
                finished_at TEXT,
                error TEXT,
                FOREIGN KEY(file_id) REFERENCES files(id)
            )
        """)


def insert_file(original_name, saved_path, suffix, size_bytes, source="api"):
    init_db()
    with connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO files (original_name, saved_path, suffix, size_bytes, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (original_name, saved_path, suffix, int(size_bytes), source, now_iso()),
        )
        return cur.lastrowid


def insert_run_from_result(result, file_id=None, status="completed", error=None):
    init_db()
    diagnosis = result.get("diagnosis") or {}
    state_path = result.get("state_path")
    state = {}
    if state_path and Path(state_path).exists():
        state = json.loads(Path(state_path).read_text(encoding="utf-8"))
    llm_status = state.get("llm_report_status")
    with connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO diagnosis_runs (
                run_id, file_id, status, fault_type_zh, confidence, risk_level, window_count,
                state_path, diagnosis_result_path, report_path, llm_status, created_at, finished_at, error
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.get("run_id"),
                file_id,
                status,
                diagnosis.get("fault_type_zh"),
                diagnosis.get("confidence"),
                diagnosis.get("risk_level"),
                diagnosis.get("window_count"),
                state_path,
                result.get("diagnosis_result_path"),
                result.get("report_path"),
                json.dumps(llm_status, ensure_ascii=False) if llm_status else None,
                state.get("started_at") or now_iso(),
                state.get("finished_at") or now_iso(),
                error,
            ),
        )


def list_files(limit=100):
    init_db()
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM files ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [dict(row) for row in rows]


def list_runs(limit=100):
    init_db()
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT r.*, f.original_name, f.saved_path, f.suffix
            FROM diagnosis_runs r
            LEFT JOIN files f ON f.id = r.file_id
            ORDER BY r.id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [dict(row) for row in rows]
