"""Local screening records (SQLite + image files). Nothing here ever leaves the hospital PC."""
from __future__ import annotations

import json
import os
import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS screenings (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at REAL NOT NULL,
  patient_id TEXT NOT NULL,
  patient_name TEXT,
  age INTEGER,
  eye TEXT,
  filename TEXT,
  grade INTEGER,
  grade_name TEXT,
  confidence REAL,
  refer INTEGER,
  refer_probability REAL,
  probs TEXT,
  quality TEXT,
  model_version TEXT
)"""

FIELDS = ["id", "created_at", "patient_id", "patient_name", "age", "eye", "filename", "grade",
          "grade_name", "confidence", "refer", "refer_probability", "probs", "quality",
          "model_version"]


class Store:
    def __init__(self, root: str):
        self.root = root
        self.img_dir = os.path.join(root, "images")
        os.makedirs(self.img_dir, exist_ok=True)
        self.db = os.path.join(root, "records.db")
        with self._conn() as c:
            c.execute(SCHEMA)

    def _conn(self):
        return sqlite3.connect(self.db)

    @staticmethod
    def _row(r) -> dict:
        d = dict(zip(FIELDS, r))
        d["probs"] = json.loads(d["probs"] or "[]")
        d["quality"] = json.loads(d["quality"] or "[]")
        d["refer"] = bool(d["refer"])
        return d

    def add(self, rec: dict) -> int:
        cols = [f for f in FIELDS if f not in ("id", "created_at")]
        vals = [json.dumps(rec[f]) if f in ("probs", "quality") else rec.get(f) for f in cols]
        with self._conn() as c:
            cur = c.execute(
                f"INSERT INTO screenings (created_at, {', '.join(cols)}) "
                f"VALUES (?, {', '.join('?' * len(cols))})", [time.time(), *vals])
            return int(cur.lastrowid)

    def get(self, sid: int) -> dict | None:
        with self._conn() as c:
            r = c.execute(f"SELECT {', '.join(FIELDS)} FROM screenings WHERE id=?", (sid,)).fetchone()
        return self._row(r) if r else None

    def list(self, refer_only: bool = False, q: str = "", limit: int = 500) -> list[dict]:
        sql = f"SELECT {', '.join(FIELDS)} FROM screenings WHERE 1=1"
        args: list = []
        if refer_only:
            sql += " AND refer=1"
        if q:
            sql += " AND (patient_id LIKE ? OR patient_name LIKE ?)"
            args += [f"%{q}%", f"%{q}%"]
        sql += " ORDER BY created_at DESC LIMIT ?"
        with self._conn() as c:
            rows = c.execute(sql, [*args, limit]).fetchall()
        return [self._row(r) for r in rows]

    def stats(self) -> dict:
        with self._conn() as c:
            total, refer = c.execute("SELECT COUNT(*), COALESCE(SUM(refer),0) FROM screenings").fetchone()
            day = time.time() - 86400
            today = c.execute("SELECT COUNT(*) FROM screenings WHERE created_at>?", (day,)).fetchone()[0]
            by_grade = dict(c.execute("SELECT grade, COUNT(*) FROM screenings GROUP BY grade").fetchall())
        return {"total": total, "refer": int(refer), "today": today,
                "by_grade": [by_grade.get(g, 0) for g in range(5)]}

    def image_path(self, sid: int, kind: str) -> str:
        return os.path.join(self.img_dir, f"{sid}_{kind}.jpg")
