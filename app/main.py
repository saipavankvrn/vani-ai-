"""FastAPI server: static UI, text translation API and the WebRTC signaling socket."""
import asyncio
import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, models, voice
from .pipeline import Job, Pipeline
from .rtc import Participant, Room, ice_servers
from .store import Store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("aioice").setLevel(logging.WARNING)
log = logging.getLogger("main")

CLIENT_ID = r"^[A-Za-z0-9-]{8,64}$"
ROOM_CODE = re.compile(r"^[A-Z0-9]{4,12}$")
rooms: dict[str, Room] = {}
recent: dict[str, list[float]] = {}


def too_many(connection) -> bool:
    """Sliding one-minute window per address."""
    # Behind a host's proxy the real address is the last X-Forwarded-For entry.
    forwarded = connection.headers.get("x-forwarded-for", "")
    address = forwarded.split(",")[-1].strip() or (connection.client.host if connection.client else "?")
    now = time.monotonic()
    if len(recent) > 10_000:
        recent.clear()
    hits = [t for t in recent.get(address, []) if now - t < 60]
    limited = len(hits) >= config.RATE_LIMIT_PER_MINUTE
    if not limited:
        hits.append(now)
    recent[address] = hits
    return limited


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = Store()
    app.state.pipeline = Pipeline(app.state.store)
    await app.state.pipeline.start()
    yield
    await app.state.pipeline.stop()


app = FastAPI(title="Voice translator", lifespan=lifespan)


@app.middleware("http")
async def no_stale_assets(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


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
    client_id: str = Field(pattern=CLIENT_ID)


@app.post("/api/translate")
async def translate_text(body: TextRequest, request: Request):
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

    done = await app.state.pipeline.submit(Job(
        source=body.source, target=body.target, text=body.text.strip(), emit=ignore,
        mode="text", client_id=body.client_id, utterance_id=uuid.uuid4().hex[:12],
    ))
    result = await done
    if result["type"] == "error":
        return JSONResponse({"detail": result["message"]}, status_code=500)
    return result


@app.post("/api/voice")
async def save_voice(request: Request, client_id: str, language: str, consent: bool = False):
    """The body is the recording itself. A non-simple content type keeps other sites out (CORS)."""
    _check_client(client_id)
    if too_many(request):
        raise HTTPException(429, "Too many requests. Wait a minute and try again.")
    if not consent:
        raise HTTPException(400, "Tick the box to agree before recording your voice.")
    if language not in voice.SAMPLES:
        raise HTTPException(400, "Read the sample in Hindi, Telugu or Tamil.")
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
    voice.put(client_id, sample, voice.SAMPLES[language])
    return {"saved": True}


@app.get("/api/voice")
async def has_voice(client_id: str):
    _check_client(client_id)
    return {"saved": voice.get(client_id) is not None}


@app.delete("/api/voice")
async def forget_voice(client_id: str):
    _check_client(client_id)
    voice.remove(client_id)
    return {"saved": False}


@app.get("/api/history")
async def history(client_id: str):
    _check_client(client_id)
    return await _database(app.state.store.history, client_id)


class Rating(BaseModel):
    client_id: str = Field(pattern=CLIENT_ID)
    rating: int = Field(ge=1, le=5)


@app.post("/api/history/{record_id}/rating")
async def rate(record_id: int, body: Rating):
    if not await _database(app.state.store.rate, body.client_id, record_id, body.rating):
        raise HTTPException(404, "That translation was not found.")
    return {"ok": True}


@app.delete("/api/history")
async def clear_history(client_id: str):
    _check_client(client_id)
    return {"deleted": await _database(app.state.store.clear, client_id)}


def _check_client(client_id: str) -> None:
    if not re.match(CLIENT_ID, client_id):
        raise HTTPException(400, "Invalid client id.")


async def _database(fn, *args):
    try:
        return await asyncio.to_thread(fn, *args)
    except Exception:
        log.exception("Database error")
        raise HTTPException(503, "The history database is not reachable right now.")


@app.websocket("/ws")
async def signaling(ws: WebSocket):
    # Browsers let any web page open a socket to localhost, so require our own origin.
    origin = ws.headers.get("origin")
    if origin and urlsplit(origin).netloc != ws.headers.get("host"):
        await ws.close(code=1008)
        return
    await ws.accept()
    lock = asyncio.Lock()

    async def send(message: dict) -> None:
        async with lock:
            await ws.send_text(json.dumps(message, ensure_ascii=False))

    async def send_bytes(data: bytes) -> None:
        async with lock:
            await ws.send_bytes(data)

    me: Participant | None = None
    room_code = ""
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
                speak, hear = message.get("speak"), message.get("hear")
                mode = message.get("mode")
                client_id = str(message.get("client_id", ""))
                room_code = str(message.get("room", "")).upper()
                problem = ""
                if speak not in config.LANGUAGES or hear not in config.LANGUAGES:
                    problem = "Unsupported language."
                elif mode not in ("solo", "room"):
                    problem = "Unknown mode."
                elif not re.match(CLIENT_ID, client_id):
                    problem = "Invalid client id."
                elif mode == "solo" and speak == hear:
                    problem = "Choose two different languages."
                elif mode == "room" and not ROOM_CODE.match(room_code):
                    problem = "Room code must be 4 to 12 letters or numbers."
                elif mode == "room" and len(rooms.get(room_code, Room()).members) >= 2:
                    problem = "That room already has two people."
                elif too_many(ws):
                    problem = "Too many connections. Wait a minute and try again."
                if problem:
                    await send({"type": "error", "message": problem, "fatal": True})
                    continue
                me = Participant(send, app.state.pipeline, client_id, speak, hear, mode == "solo",
                                 send_bytes=send_bytes if kind == "join" else None)
                try:
                    answer = await me.answer(str(message.get("sdp", ""))) if me.pc else ""
                except Exception:
                    log.exception("Bad offer")
                    await me.close()
                    me = None
                    await send({"type": "error", "message": "Could not set up audio.", "fatal": True})
                    continue
                if mode == "room":
                    me.room = rooms.setdefault(room_code, Room())
                    me.room.members.append(me)
                await send({"type": "answer", "sdp": answer} if me.pc else {"type": "joined"})
                if me.room:
                    await me.room.announce()
            elif kind == "capture" and me:
                await me.set_capturing(bool(message.get("on")))
    except WebSocketDisconnect:
        pass
    finally:
        if me:
            if me.room:
                me.room.members.remove(me)
                if me.room.members:
                    await me.room.announce()
                else:
                    rooms.pop(room_code, None)
            await me.close()


app.mount("/static", StaticFiles(directory=config.ROOT / "static"), name="static")
