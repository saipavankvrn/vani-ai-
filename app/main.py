"""FastAPI server: sign-in, call signalling, the media socket and the translation API."""
import asyncio
import hashlib
import json
import logging
import re
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import auth, config, models, voice
from .calls import Hub, Line, public
from .pipeline import Job, Pipeline
from .rtc import WEBRTC, Participant, ice_servers
from .store import Store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("aioice").setLevel(logging.WARNING)
log = logging.getLogger("main")

COOKIE = "vaani_session"
EMAIL = r"^[^@\s]{1,64}@[^@\s]{1,190}\.[^@\s]{2,}$"
recent: dict[str, list[float]] = {}
cached: dict[str, tuple[float, dict]] = {}  # session hash -> (read at, user)


def limited(key: str, most: int, seconds: int) -> bool:
    """Sliding window: True once `key` has been used `most` times in `seconds`."""
    now = time.monotonic()
    if len(recent) > 10_000:
        recent.clear()
    hits = [t for t in recent.get(key, []) if now - t < seconds]
    full = len(hits) >= most
    if not full:
        hits.append(now)
    recent[key] = hits
    return full


def too_many(connection) -> bool:
    """Per-address limit that protects the free API quotas."""
    # Behind a host's proxy the real address is the last X-Forwarded-For entry.
    forwarded = connection.headers.get("x-forwarded-for", "")
    address = forwarded.split(",")[-1].strip() or (connection.client.host if connection.client else "?")
    return limited(address, config.RATE_LIMIT_PER_MINUTE, 60)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cached.clear()
    app.state.store = Store()
    app.state.pipeline = Pipeline(app.state.store)
    app.state.hub = Hub(app.state.store)
    await app.state.pipeline.start()
    yield
    await app.state.pipeline.stop()


app = FastAPI(title="Vaani", lifespan=lifespan)


@app.middleware("http")
async def headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


async def _database(fn, *args):
    try:
        return await asyncio.to_thread(fn, *args)
    except Exception:
        log.exception("Database error")
        raise HTTPException(503, "The database is not reachable right now. Try again.")


# ---------- sessions ----------

def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


async def session_user(token: str | None) -> dict | None:
    if not token:
        return None
    key = _hash(token)
    hit = cached.get(key)
    if hit and time.monotonic() - hit[0] < 60:
        return hit[1]
    user = await _database(app.state.store.session_user, key)
    if len(cached) > 5_000:
        cached.clear()
    if user:
        cached[key] = (time.monotonic(), user)
    return user


async def current_user(request: Request) -> dict:
    user = await session_user(request.cookies.get(COOKIE))
    if not user:
        raise HTTPException(401, "Sign in to continue.")
    return user


class EmailBody(BaseModel):
    email: str = Field(max_length=256)


class VerifyBody(EmailBody):
    code: str = Field(pattern=r"^\d{4,8}$")


def _email(value: str) -> str:
    value = value.strip().lower()
    if not re.match(EMAIL, value):
        raise HTTPException(400, "Enter a valid email address.")
    return value


@app.post("/api/auth/code")
async def request_code(body: EmailBody, request: Request):
    email = _email(body.email)
    if too_many(request) or limited(f"code:{email}", 3, 600):
        raise HTTPException(429, "Too many codes were requested. Wait a few minutes.")
    try:
        await auth.send_code(email)
    except models.ServiceError as exc:
        raise HTTPException(502, str(exc))
    return {"sent": True, "development": config.DEV_LOGIN}


@app.post("/api/auth/verify")
async def verify_code(body: VerifyBody, request: Request, response: Response):
    email = _email(body.email)
    if too_many(request) or limited(f"try:{email}", 6, 600):
        raise HTTPException(429, "Too many attempts. Wait a few minutes.")
    try:
        ok = await auth.check_code(email, body.code)
    except models.ServiceError as exc:
        raise HTTPException(502, str(exc))
    if not ok:
        raise HTTPException(400, "That code is wrong or has expired.")
    user = await _database(app.state.store.user_by_email, email)
    token = secrets.token_urlsafe(32)
    age = config.SESSION_DAYS * 86400
    await _database(app.state.store.add_session, _hash(token), user["id"], int(time.time()) + age)
    secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    response.set_cookie(COOKIE, token, max_age=age, httponly=True, samesite="lax", secure=secure)
    return user


@app.post("/api/auth/logout")
async def logout(request: Request, response: Response):
    token = request.cookies.get(COOKIE)
    if token:
        cached.pop(_hash(token), None)
        await _database(app.state.store.end_session, _hash(token))
    response.delete_cookie(COOKIE)
    return {"ok": True}


class Profile(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    language: str
    voice: Literal["male", "female", "auto"]


@app.get("/api/me")
async def me(user: dict = Depends(current_user)):
    return user


@app.post("/api/me")
async def update_me(body: Profile, user: dict = Depends(current_user)):
    name = " ".join(body.name.split())
    if not name or body.language not in config.LANGUAGES:
        raise HTTPException(400, "Enter your name and choose a language.")
    await _database(app.state.store.update_user, user["id"], name, body.language, body.voice)
    cached.clear()
    fresh = {**user, "name": name, "language": body.language, "voice": body.voice}
    for line in app.state.hub.lines.get(user["id"], ()):
        line.user = fresh
    return fresh


@app.get("/api/users/{user_id}")
async def find_user(user_id: str, request: Request, user: dict = Depends(current_user)):
    if too_many(request):
        raise HTTPException(429, "Too many searches. Wait a minute.")
    found = await _database(app.state.store.user, user_id) if re.fullmatch(r"\d{8}", user_id) else None
    if not found or found["id"] == user["id"]:
        raise HTTPException(404, "No one has that ID.")
    return {**public(found), "online": app.state.hub.online(user_id)}


@app.get("/api/calls")
async def call_log(user: dict = Depends(current_user)):
    rows = await _database(app.state.store.calls, user["id"])
    for row in rows:
        row["outgoing"] = bool(row["outgoing"])
        row["peer_name"] = row["peer_name"] or "Unnamed"
        row["online"] = app.state.hub.online(row["peer_id"])
    return rows


# ---------- translation ----------

@app.get("/")
async def index():
    return FileResponse(config.ROOT / "static" / "index.html")


@app.get("/api/status")
async def status():
    pipeline = app.state.pipeline
    return {
        "ready": pipeline.ready.is_set() and not pipeline.error,
        "error": pipeline.error,
        "database": app.state.store.backend,
        "webrtc": config.USE_WEBRTC and WEBRTC,
        "ice_servers": ice_servers(),
        "threshold": config.CONFIDENCE_THRESHOLD,
        "voice_samples": voice.SAMPLES,
        "languages": {k: {"name": v["name"], "native": v["native"]}
                      for k, v in config.LANGUAGES.items()},
    }


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=config.MAX_TEXT_CHARS)
    source: str
    target: str


@app.post("/api/translate")
async def translate_text(body: TextRequest, request: Request, user: dict = Depends(current_user)):
    if too_many(request):
        raise HTTPException(429, "Too many requests. Wait a minute and try again.")
    if body.source not in config.LANGUAGES or body.target not in config.LANGUAGES:
        raise HTTPException(400, "Unsupported language.")
    if body.source == body.target:
        raise HTTPException(400, "Choose two different languages.")
    if not body.text.strip():
        raise HTTPException(400, "Enter some text to translate.")

    async def ignore(event):
        pass

    gender = user["voice"]
    if gender == "auto":
        recorded = await _database(app.state.store.voice, user["id"])
        gender = (recorded or {}).get("gender") or "female"

    done = await app.state.pipeline.submit(Job(
        source=body.source, target=body.target, text=body.text.strip(), emit=ignore,
        mode="text", client_id=user["id"], utterance_id=uuid.uuid4().hex[:12],
        gender=gender,
    ))
    result = await done
    if result["type"] == "error":
        return JSONResponse({"detail": result["message"]}, status_code=500)
    return result


@app.get("/api/history")
async def history(user: dict = Depends(current_user)):
    return await _database(app.state.store.history, user["id"])


class Rating(BaseModel):
    rating: int = Field(ge=1, le=5)


@app.post("/api/history/{record_id}/rating")
async def rate(record_id: int, body: Rating, user: dict = Depends(current_user)):
    if not await _database(app.state.store.rate, user["id"], record_id, body.rating):
        raise HTTPException(404, "That translation was not found.")
    return {"ok": True}


@app.delete("/api/history")
async def clear_history(user: dict = Depends(current_user)):
    return {"deleted": await _database(app.state.store.clear, user["id"])}


# ---------- my own voice ----------

@app.post("/api/voice")
async def save_voice(request: Request, language: str, consent: bool = False,
                     user: dict = Depends(current_user)):
    """The body is the recording itself. A non-simple content type keeps other sites out (CORS)."""
    if too_many(request):
        raise HTTPException(429, "Too many requests. Wait a minute and try again.")
    if not consent:
        raise HTTPException(400, "Tick the box to agree before recording your voice.")
    if language not in voice.SAMPLES:
        raise HTTPException(400, "Read the sample in English, Hindi, Telugu or Tamil.")
    if not request.headers.get("content-type", "").startswith("audio/"):
        raise HTTPException(415, "Send an audio recording.")
    recording = bytearray()
    async for chunk in request.stream():
        recording += chunk
        if len(recording) > voice.MAX_UPLOAD:
            raise HTTPException(413, "That recording is too large.")
    try:
        sample, speech = await asyncio.to_thread(voice.prepare, bytes(recording))
        heard, _ = await asyncio.to_thread(app.state.pipeline.asr.transcribe, speech, language)
    except models.ServiceError as exc:
        raise HTTPException(400, str(exc))
    if not voice.matches(heard, voice.SAMPLES[language]):
        raise HTTPException(400, "That did not sound like the sentence shown. Read it again, clearly.")
    gender = await asyncio.to_thread(models.voice_gender, speech) or ""
    await _database(app.state.store.save_voice, user["id"], sample, voice.SAMPLES[language], language, gender)
    return {"saved": True, "gender": gender, "language": language}


@app.get("/api/voice")
async def has_voice(user: dict = Depends(current_user)):
    recorded = await _database(app.state.store.voice, user["id"])
    if not recorded:
        return {"saved": False}
    return {"saved": True, "gender": recorded["gender"], "language": recorded["language"]}


@app.delete("/api/voice")
async def forget_voice(user: dict = Depends(current_user)):
    await _database(app.state.store.delete_voice, user["id"])
    return {"saved": False}


# ---------- sockets ----------

async def _open(ws: WebSocket) -> dict | None:
    """Accept a socket only from our own pages and a signed-in user."""
    # Browsers let any web page open a socket elsewhere, so require our own origin.
    origin = ws.headers.get("origin")
    if origin and urlsplit(origin).netloc != ws.headers.get("host"):
        await ws.close(code=1008)
        return None
    user = await session_user(ws.cookies.get(COOKIE))
    if not user:
        await ws.close(code=4401)
        return None
    await ws.accept()
    return user


def _sender(ws: WebSocket, lock: asyncio.Lock):
    async def send(message: dict) -> None:
        async with lock:
            await ws.send_text(json.dumps(message, ensure_ascii=False))
    return send


@app.websocket("/ws/line")
async def line_socket(ws: WebSocket):
    """Presence and call set-up."""
    user = await _open(ws)
    if not user:
        return
    hub: Hub = app.state.hub
    line = Line(user, _sender(ws, asyncio.Lock()))
    hub.join(line)
    try:
        while True:
            try:
                message = json.loads(await ws.receive_text())
                kind = message["type"]
                call_id = str(message.get("call_id", ""))
            except (ValueError, KeyError, TypeError, AttributeError):
                await line.send({"type": "error", "message": "Malformed message."})
                continue
            if kind == "call":
                if limited(f"dial:{line.user['id']}", 12, 60):
                    await line.send({"type": "call_failed", "message": "Too many calls. Wait a minute."})
                else:
                    await hub.dial(line, re.sub(r"\D", "", str(message.get("to", ""))))
            elif kind == "accept":
                await hub.accept(line, call_id)
            elif kind == "hangup":
                await hub.hang_up(line, call_id)
            elif kind == "mute":
                await hub.mute(line, call_id, bool(message.get("on")))
            elif kind == "ping":
                await line.send({"type": "pong"})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        await hub.leave(line)


@app.websocket("/ws")
async def media_socket(ws: WebSocket):
    """Audio: a practice session (you hear yourself translated) or one side of a call."""
    user = await _open(ws)
    if not user:
        return
    lock = asyncio.Lock()
    send = _sender(ws, lock)

    async def send_bytes(data: bytes) -> None:
        async with lock:
            await ws.send_bytes(data)

    me: Participant | None = None
    try:
        while True:
            packet = await ws.receive()
            if packet["type"] == "websocket.disconnect":
                break
            if packet.get("bytes") is not None:  # fallback audio
                if me:
                    await me.receive_audio(packet["bytes"])
                continue
            try:
                message = json.loads(packet.get("text") or "")
                kind = message["type"]
            except (ValueError, KeyError, TypeError):
                await send({"type": "error", "message": "Malformed message."})
                continue

            if kind in ("offer", "join") and me is None:  # join: no WebRTC
                mode, call, problem = message.get("mode"), None, ""
                speak, hear = message.get("speak"), message.get("hear")
                if mode == "call":
                    call = app.state.hub.calls.get(str(message.get("call_id", "")))
                    if not call or not call.answered or not call.has(user["id"]):
                        problem = "That call has ended."
                    else:  # each side speaks and hears their own language
                        mine = call.caller if call.caller["id"] == user["id"] else call.callee
                        speak = hear = mine["language"]
                elif mode != "solo":
                    problem = "Unknown mode."
                elif speak not in config.LANGUAGES or hear not in config.LANGUAGES:
                    problem = "Unsupported language."
                elif speak == hear:
                    problem = "Choose two different languages."
                if not problem and too_many(ws):
                    problem = "Too many connections. Wait a minute and try again."
                if problem:
                    await send({"type": "error", "message": problem, "fatal": True})
                    continue
                recorded = await _database(app.state.store.voice, user["id"])
                me = Participant(send, app.state.pipeline, user["id"], speak, hear, mode == "solo",
                                 send_bytes=send_bytes if kind == "join" else None,
                                 voice_pref=user["voice"], sample_gender=(recorded or {}).get("gender", ""))
                try:
                    answer = await me.answer(str(message.get("sdp", ""))) if me.pc else ""
                except Exception:
                    log.exception("Bad offer")
                    await me.close()
                    me = None
                    await send({"type": "error", "message": "Could not set up audio.", "fatal": True})
                    continue
                if call:
                    me.room = call.room
                    # A retry after a failed WebRTC attempt replaces this user's old seat.
                    me.room.members[:] = [p for p in me.room.members if p.client_id != user["id"]]
                    me.room.members.append(me)
                me.browser_asr = message.get("asr") == "browser"
                await send({"type": "answer", "sdp": answer} if me.pc else {"type": "joined"})
            elif kind == "said" and me:
                try:
                    confidence = min(max(float(message.get("confidence") or 0), 0.0), 1.0)
                except (TypeError, ValueError):
                    confidence = 0.0
                await me.said(str(message.get("text") or ""), confidence, str(message.get("backup") or ""))
            elif kind == "asr" and me:  # browser recognition stopped working: recognise here
                me.browser_asr = False
            elif kind == "capture" and me:
                await me.set_capturing(bool(message.get("on")))
    except WebSocketDisconnect:
        pass
    finally:
        if me:
            if me.room and me in me.room.members:
                me.room.members.remove(me)
            await me.close()


app.mount("/static", StaticFiles(directory=config.ROOT / "static"), name="static")
