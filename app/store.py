"""Translation history: Neon Postgres when DATABASE_URL is set, else a local SQLite file.

Only text is stored. Recorded audio is never written anywhere.
"""
import logging
import sqlite3
import threading

from . import config

log = logging.getLogger("store")

COLUMNS = (
    "id, created_at, mode, source_lang, target_lang, source_text, translated_text, "
    "confidence, asr_ms, mt_ms, tts_ms, total_ms, rating"
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS translations (
    id {serial},
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    client_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    source_text TEXT NOT NULL,
    translated_text TEXT NOT NULL,
    confidence REAL,
    asr_ms INTEGER,
    mt_ms INTEGER,
    tts_ms INTEGER,
    total_ms INTEGER,
    rating INTEGER CHECK (rating BETWEEN 1 AND 5)
)
"""


class Store:
    def __init__(self, url: str = config.DATABASE_URL, sqlite_path=None) -> None:
        self.url = url
        self.sqlite_path = str(sqlite_path or config.ROOT / "history.db")
        self.backend = "neon" if url else "sqlite"
        self._lock = threading.Lock()
        try:
            self._init()
        except Exception:
            if self.backend == "sqlite":
                raise
            log.exception("Could not reach Neon; using the local SQLite file instead")
            self.backend = "sqlite"
            self._init()
        log.info("History stored in %s", self.backend)

    def _init(self) -> None:
        serial = (
            "BIGSERIAL PRIMARY KEY" if self.backend == "neon" else "INTEGER PRIMARY KEY AUTOINCREMENT"
        )
        self._execute(SCHEMA.format(serial=serial))
        self._execute(
            "CREATE INDEX IF NOT EXISTS translations_client ON translations (client_id, id DESC)"
        )

    def _execute(self, sql: str, params: tuple = ()) -> list[dict]:
        if self.backend == "neon":
            import psycopg
            from psycopg.rows import dict_row

            # A new connection per call survives Neon suspending an idle database.
            with psycopg.connect(self.url, row_factory=dict_row, connect_timeout=15) as conn:
                cur = conn.execute(sql.replace("?", "%s"), params)
                return cur.fetchall() if cur.description else []
        with self._lock:
            conn = sqlite3.connect(self.sqlite_path)
            conn.row_factory = sqlite3.Row
            try:
                with conn:
                    cur = conn.execute(sql, params)
                    return [dict(r) for r in cur.fetchall()]
            finally:
                conn.close()

    def add(self, *, client_id, mode, source, target, source_text, translated_text,
            confidence, timings) -> int:
        rows = self._execute(
            "INSERT INTO translations (client_id, mode, source_lang, target_lang, source_text, "
            "translated_text, confidence, asr_ms, mt_ms, tts_ms, total_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING id",
            (client_id, mode, source, target, source_text, translated_text, confidence,
             timings.get("asr_ms"), timings.get("mt_ms"), timings.get("tts_ms"),
             timings.get("total_ms")),
        )
        return rows[0]["id"]

    def history(self, client_id: str, limit: int = 50) -> list[dict]:
        rows = self._execute(
            f"SELECT {COLUMNS} FROM translations WHERE client_id = ? ORDER BY id DESC LIMIT ?",
            (client_id, limit),
        )
        for row in rows:
            row["created_at"] = str(row["created_at"]).replace(" ", "T")[:19] + "Z"
        return rows

    def rate(self, client_id: str, record_id: int, rating: int) -> bool:
        return bool(self._execute(
            "UPDATE translations SET rating = ? WHERE id = ? AND client_id = ? RETURNING id",
            (rating, record_id, client_id),
        ))

    def clear(self, client_id: str) -> int:
        return len(self._execute(
            "DELETE FROM translations WHERE client_id = ? RETURNING id", (client_id,)
        ))
