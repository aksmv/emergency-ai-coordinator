import json
import sqlite3
from datetime import datetime, timezone

DB_NAME = "incidents.db"


def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            raw_text TEXT NOT NULL,
            source TEXT NOT NULL,
            category TEXT NOT NULL,
            location TEXT NOT NULL,
            severity TEXT NOT NULL,
            confidence REAL NOT NULL,
            summary TEXT NOT NULL,
            matched_sops TEXT NOT NULL,
            action_plan TEXT NOT NULL,
            model_used TEXT NOT NULL DEFAULT 'unknown',
            audit_status TEXT NOT NULL DEFAULT 'VERIFIED',
            source_url TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT ''
        )
    """)

    cursor.execute("PRAGMA table_info(reports)")
    existing_columns = {row[1] for row in cursor.fetchall()}
    migrations = {
        "model_used": "ALTER TABLE reports ADD COLUMN model_used TEXT NOT NULL DEFAULT 'unknown'",
        "audit_status": "ALTER TABLE reports ADD COLUMN audit_status TEXT NOT NULL DEFAULT 'VERIFIED'",
        "source_url": "ALTER TABLE reports ADD COLUMN source_url TEXT NOT NULL DEFAULT ''",
        "created_at": "ALTER TABLE reports ADD COLUMN created_at TEXT NOT NULL DEFAULT ''",
    }
    for col, sql in migrations.items():
        if col not in existing_columns:
            cursor.execute(sql)

    conn.commit()
    conn.close()


def get_seen_urls() -> set[str]:
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT source_url FROM reports WHERE source_url != ''")
    urls = {row[0] for row in cursor.fetchall()}
    conn.close()
    return urls


def save_report(raw_text: str, source: str, extracted: dict, protocol: dict, source_url: str = "") -> int:
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    cursor.execute(
        """
        INSERT INTO reports (
            raw_text, source, category, location, severity,
            confidence, summary, matched_sops, action_plan,
            model_used, audit_status, source_url, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            raw_text,
            source,
            extracted["category"],
            extracted["location"],
            extracted["severity"],
            extracted["confidence"],
            extracted["summary"],
            json.dumps(protocol["matched_sops"]),
            protocol["action_plan"],
            protocol.get("model_used", "unknown"),
            protocol.get("audit_status", "VERIFIED"),
            source_url,
            created_at,
        )
    )
    report_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return report_id


def get_all_reports() -> list[dict]:
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM reports ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()

    results = []
    for row in rows:
        item = dict(row)
        item["matched_sops"] = json.loads(item["matched_sops"])
        results.append(item)
    return results