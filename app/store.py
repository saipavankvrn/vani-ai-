"""Accounts, call log and translation history: Neon Postgres when DATABASE_URL is set, else a local SQLite file.

Only text is stored. Recorded audio is never written anywhere.
"""
import logging
import secrets
import sqlite3
import threading
import time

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

ACCOUNT_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE, name TEXT NOT NULL DEFAULT '',
        language TEXT NOT NULL DEFAULT 'en', voice TEXT NOT NULL DEFAULT 'auto')""",
    """CREATE TABLE IF NOT EXISTS sessions (
        token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, expires_at BIGINT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS calls (
        id TEXT PRIMARY KEY, caller TEXT NOT NULL, callee TEXT NOT NULL,
        started_at BIGINT NOT NULL, status TEXT NOT NULL, seconds INTEGER NOT NULL DEFAULT 0)""",
    "CREATE INDEX IF NOT EXISTS calls_caller ON calls (caller, started_at DESC)",
    "CREATE INDEX IF NOT EXISTS calls_callee ON calls (callee, started_at DESC)",
)

VOICE_SCHEMA = """
CREATE TABLE IF NOT EXISTS voices (
    user_id TEXT PRIMARY KEY, language TEXT NOT NULL, words TEXT NOT NULL,
    gender TEXT NOT NULL, sample {blob} NOT NULL, saved_at BIGINT NOT NULL)
"""


class Store:
    def __init__(self, url: str = config.DATABASE_URL, sqlite_path=None) -> None:
        self.url = url
        self.sqlite_path = str(sqlite_path or config.ROOT / "history.db")
        self.backend = "neon" if url else "sqlite"
        self._lock = threading.Lock()
        self._voices: dict[str, dict | None] = {}  # saves fetching the sample for every sentence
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
        for statement in ACCOUNT_SCHEMA:
            self._execute(statement)
        self._execute(VOICE_SCHEMA.format(blob="BYTEA" if self.backend == "neon" else "BLOB"))

    # ---------- accounts ----------

    def user_by_email(self, email: str) -> dict:
        """Find the account for a verified email, creating it with a new 8-digit ID."""
        for _ in range(5):
            rows = self._execute("SELECT id, email, name, language, voice FROM users WHERE email = ?", (email,))
            if rows:
                return rows[0]
            user_id = str(secrets.randbelow(90_000_000) + 10_000_000)
            self._execute("INSERT INTO users (id, email) VALUES (?, ?) ON CONFLICT DO NOTHING", (user_id, email))
        raise RuntimeError("Could not create the account")

    def user(self, user_id: str) -> dict | None:
        rows = self._execute("SELECT id, email, name, language, voice FROM users WHERE id = ?", (user_id,))
        return rows[0] if rows else None

    def update_user(self, user_id: str, name: str, language: str, voice: str) -> None:
        self._execute("UPDATE users SET name = ?, language = ?, voice = ? WHERE id = ?",
                      (name, language, voice, user_id))

    def add_session(self, token_hash: str, user_id: str, expires_at: int) -> None:
        self._execute("DELETE FROM sessions WHERE expires_at < ?", (int(time.time()),))
        self._execute("INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
                      (token_hash, user_id, expires_at))

    def session_user(self, token_hash: str) -> dict | None:
        rows = self._execute(
            "SELECT u.id, u.email, u.name, u.language, u.voice FROM sessions s "
            "JOIN users u ON u.id = s.user_id WHERE s.token_hash = ? AND s.expires_at > ?",
            (token_hash, int(time.time())))
        return rows[0] if rows else None

    def end_session(self, token_hash: str) -> None:
        self._execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))

    # ---------- recorded voices: kept until removed or replaced ----------

    def save_voice(self, user_id: str, sample: bytes, words: str, language: str, gender: str) -> None:
        self._execute(
            "INSERT INTO voices (user_id, language, words, gender, sample, saved_at) VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (user_id) DO UPDATE SET language = excluded.language, words = excluded.words, "
            "gender = excluded.gender, sample = excluded.sample, saved_at = excluded.saved_at",
            (user_id, language, words, gender, sample, int(time.time())))
        self._voices.pop(user_id, None)

    def voice(self, user_id: str) -> dict | None:
        if user_id not in self._voices:
            rows = self._execute(
                "SELECT language, words, gender, sample FROM voices WHERE user_id = ?", (user_id,))
            while len(self._voices) >= 50:
                self._voices.pop(next(iter(self._voices)), None)
            self._voices[user_id] = {**rows[0], "sample": bytes(rows[0]["sample"])} if rows else None
        return self._voices[user_id]

    def delete_voice(self, user_id: str) -> None:
        self._execute("DELETE FROM voices WHERE user_id = ?", (user_id,))
        self._voices.pop(user_id, None)

    # ---------- call log ----------

    def add_call(self, call_id: str, caller: str, callee: str, started_at: int,
                 status: str, seconds: int) -> None:
        self._execute(
            "INSERT INTO calls (id, caller, callee, started_at, status, seconds) VALUES (?, ?, ?, ?, ?, ?)",
            (call_id, caller, callee, started_at, status, seconds))

    def calls(self, user_id: str, limit: int = 30) -> list[dict]:
        return self._execute(
            "SELECT c.started_at, c.status, c.seconds, c.caller = ? AS outgoing, "
            "u.id AS peer_id, u.name AS peer_name, u.language AS peer_language "
            "FROM calls c JOIN users u ON u.id = CASE WHEN c.caller = ? THEN c.callee ELSE c.caller END "
            "WHERE c.caller = ? OR c.callee = ? ORDER BY c.started_at DESC LIMIT ?",
            (user_id, user_id, user_id, user_id, limit))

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
