import json
import sqlite3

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
            action_plan TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def save_report(raw_text: str, source: str, extracted: dict, protocol: dict) -> int:
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO reports (
            raw_text, source, category, location, severity,
            confidence, summary, matched_sops, action_plan
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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