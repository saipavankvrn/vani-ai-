"""Fast tests that need no model downloads: python -m pytest tests/test_units.py"""
import asyncio
import base64
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import auth, config, main, models, voice
from app.pipeline import Job, Pipeline
from app.rtc import Endpointer, OutgoingAudio, Participant, Room
from app.store import Store

CHUNK = config.SAMPLE_RATE // 10
CLIENT = "test-client-0001"
LOUD = (0.2 * np.sin(np.linspace(0, 2000, CHUNK))).astype(np.float32)
QUIET = np.zeros(CHUNK, dtype=np.float32)


# ---------- sentence splitting ----------

def test_splits_on_latin_and_devanagari_stops():
    assert models.split_sentences("One. Two? Three!") == ["One.", "Two?", "Three!"]
    assert models.split_sentences("नमस्ते। आप कैसे हैं?") == ["नमस्ते।", "आप कैसे हैं?"]


def test_very_long_sentence_is_cut_and_nothing_is_lost():
    text = "word " * 300
    parts = models.split_sentences(text)
    assert all(len(p) <= 351 for p in parts)
    assert " ".join(parts).split() == text.split()


def test_unbroken_text_still_terminates():
    parts = models.split_sentences("x" * 1000)
    assert "".join(parts) == "x" * 1000


# ---------- end of utterance detection ----------

def feed(endpointer, chunk, count):
    return [u for u in (endpointer.feed(chunk) for _ in range(count)) if u is not None]


def test_silence_never_produces_an_utterance():
    assert feed(Endpointer(), QUIET, 100) == []


def test_speech_followed_by_pause_produces_one_utterance():
    ep = Endpointer()
    assert feed(ep, QUIET, 5) == []
    assert feed(ep, LOUD, 10) == []
    utterances = feed(ep, QUIET, 10)
    assert len(utterances) == 1
    # 3 pre-roll + 10 speech + 9 closing silence
    assert len(utterances[0]) == 22 * CHUNK


def test_a_click_is_ignored():
    ep = Endpointer()
    feed(ep, LOUD, 1)
    assert feed(ep, QUIET, 10) == []


def test_non_stop_speech_is_cut_at_the_maximum():
    utterances = feed(Endpointer(), LOUD, 450)
    assert len(utterances) == 2
    assert len(utterances[0]) == config.MAX_UTTERANCE_MS // 100 * CHUNK


def test_outgoing_track_is_silent_then_plays_pushed_audio():
    async def run():
        track = OutgoingAudio()
        first = (await track.recv()).to_ndarray()
        track.push(np.full(960, 1000, dtype=np.int16))
        second = (await track.recv()).to_ndarray()
        return first, second

    first, second = asyncio.run(run())
    assert not first.any() and (second == 1000).all()


def test_live_buffer_is_capped():
    track = OutgoingAudio(max_buffer_ms=100)
    track.push(np.zeros(48_000, dtype=np.int16))
    assert len(track._buffer) == 4800


# ---------- storage ----------

def add(store, client=CLIENT, text="hello"):
    return store.add(client_id=client, mode="text", source="en", target="hi", source_text=text,
                     translated_text="नमस्ते", confidence=None, timings={"mt_ms": 5})


def test_history_is_private_to_each_browser(tmp_path):
    store = Store(url="", sqlite_path=tmp_path / "t.db")
    mine = add(store)
    add(store, client="someone-else-01")
    assert [r["id"] for r in store.history(CLIENT)] == [mine]
    assert not store.rate("someone-else-01", mine, 5)
    assert store.rate(CLIENT, mine, 4)
    assert store.history(CLIENT)[0]["rating"] == 4
    assert store.clear(CLIENT) == 1
    assert store.history(CLIENT) == []
    assert len(store.history("someone-else-01")) == 1


def test_hostile_text_is_stored_as_text(tmp_path):
    store = Store(url="", sqlite_path=tmp_path / "t.db")
    nasty = "'); DROP TABLE translations; --"
    add(store, text=nasty)
    assert store.history(CLIENT)[0]["source_text"] == nasty


def test_unreachable_neon_falls_back_to_sqlite(tmp_path):
    store = Store(url="postgresql://u:p@127.0.0.1:1/none", sqlite_path=tmp_path / "t.db")
    assert store.backend == "sqlite"


# ---------- confidence gate and pipeline ----------

class FakeASR:
    def __init__(self, confidence):
        self.confidence = confidence

    def transcribe(self, audio, language):
        return "hello there", self.confidence


class FakeMT:
    def translate(self, text, source, target, context=None, spoken=False, fallback=""):
        return f"[{target}] {text}"


def run_job(tmp_path, monkeypatch, confidence):
    monkeypatch.setattr(models, "Translator", FakeMT)
    monkeypatch.setattr(models, "SpeechRecognizer", lambda: FakeASR(confidence))
    monkeypatch.setattr(models, "synthesize", lambda text, lang: b"mp3")
    monkeypatch.setattr(models, "neural_speech", lambda text, lang, gender: b"mp3")

    async def run():
        store = Store(url="", sqlite_path=tmp_path / "t.db")
        pipeline = Pipeline(store)
        await pipeline.start()
        events, played, clarified = [], [], []

        async def emit(event):
            events.append(event)

        async def clarify(event):
            clarified.append(event)

        done = await pipeline.submit(Job(
            source="en", target="ta", emit=emit, clarify=clarify, play=played.append,
            audio=LOUD, client_id=CLIENT, utterance_id="u1"))
        await asyncio.wait_for(done, 5)
        await pipeline.stop()
        return events, played, clarified, store.history(CLIENT)

    return asyncio.run(run())


def test_confident_speech_is_translated_spoken_and_saved(tmp_path, monkeypatch):
    events, played, clarified, rows = run_job(tmp_path, monkeypatch, 0.9)
    assert [e["type"] for e in events] == ["transcript", "translation", "result"]
    assert played == [b"mp3"] and not clarified
    assert rows[0]["translated_text"] == "[ta] hello there"


@pytest.mark.parametrize("confidence,passes", [(0.62, True), (0.6199, False), (0.1, False)])
def test_confidence_threshold_is_0_62(tmp_path, monkeypatch, confidence, passes):
    events, played, clarified, rows = run_job(tmp_path, monkeypatch, confidence)
    assert bool(rows) is passes
    assert bool(clarified) is not passes
    if not passes:
        assert events == [] and played == []


# ---------- signing in ----------

@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "Translator", FakeMT)
    monkeypatch.setattr(models, "SpeechRecognizer", lambda: FakeASR(0.9))
    monkeypatch.setattr(models, "synthesize", lambda text, lang: b"gtts")
    monkeypatch.setattr(models, "neural_speech", lambda text, lang, gender: f"{gender}-mp3".encode())
    monkeypatch.setattr(main, "Store", lambda: Store(url="", sqlite_path=tmp_path / "api.db"))
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 1000)
    monkeypatch.setattr(config, "NEON_AUTH_URL", "")
    monkeypatch.setattr(config, "DEV_LOGIN", True)
    main.recent.clear()
    with TestClient(main.app) as c:
        yield c


def sign_in(client, email="asha@example.com", **profile):
    """Sign in and set up a profile. Returns (user, headers that act as this user)."""
    main.recent.clear()
    assert client.post("/api/auth/code", json={"email": email}).status_code == 200
    reply = client.post("/api/auth/verify", json={"email": email, "code": auth._dev_codes[email][0]})
    assert reply.status_code == 200, reply.text
    headers = {"cookie": f"vaani_session={reply.cookies['vaani_session']}"}
    client.cookies.clear()
    details = {"name": email.split("@")[0], "language": "en", "voice": "female", **profile}
    user = client.post("/api/me", json=details, headers=headers).json()
    return user, headers


def test_sign_in_gives_an_eight_digit_id_that_stays(client):
    first, _ = sign_in(client)
    again, headers = sign_in(client, "  ASHA@example.com ".strip().lower())
    assert len(first["id"]) == 8 and first["id"].isdigit() and again["id"] == first["id"]
    assert client.get("/api/me", headers=headers).json()["name"] == "asha"


def test_wrong_and_reused_codes_are_refused(client):
    email = "ravi@example.com"
    client.post("/api/auth/code", json={"email": email})
    code = auth._dev_codes[email][0]
    wrong = "000000" if code != "000000" else "111111"
    assert client.post("/api/auth/verify", json={"email": email, "code": wrong}).status_code == 400
    assert client.post("/api/auth/verify", json={"email": email, "code": code}).status_code == 200
    client.cookies.clear()
    assert client.post("/api/auth/verify", json={"email": email, "code": code}).status_code == 400


def test_code_requests_and_bad_addresses_are_limited(client):
    assert client.post("/api/auth/code", json={"email": "not-an-email"}).status_code == 400
    codes = [client.post("/api/auth/code", json={"email": "a@example.com"}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_a_hosted_copy_without_neon_auth_never_prints_codes(client, monkeypatch):
    monkeypatch.setattr(config, "DEV_LOGIN", False)
    assert client.post("/api/auth/code", json={"email": "b@example.com"}).status_code == 502


@pytest.mark.parametrize("method, path", [
    ("get", "/api/me"), ("get", "/api/history"), ("get", "/api/calls"), ("get", "/api/voice"),
    ("get", "/api/users/12345678"), ("delete", "/api/history"),
])
def test_everything_private_needs_a_session(client, method, path):
    assert getattr(client, method)(path).status_code == 401


def test_signing_out_ends_the_session(client):
    _, headers = sign_in(client)
    assert client.post("/api/auth/logout", headers=headers).status_code == 200
    assert client.get("/api/me", headers=headers).status_code == 401


def test_profile_is_checked_and_email_is_never_shown_to_others(client):
    a, a_headers = sign_in(client)
    b, b_headers = sign_in(client, "ravi@example.com")
    for bad in ({"name": "  "}, {"language": "fr"}, {"voice": "robot"}):
        body = {"name": "x", "language": "en", "voice": "male", **bad}
        assert client.post("/api/me", json=body, headers=a_headers).status_code in (400, 422)
    seen = client.get(f"/api/users/{a['id']}", headers=b_headers).json()
    assert seen == {"id": a["id"], "name": "asha", "language": "en", "online": False}


# ---------- translation over HTTP ----------

def body(**over):
    return {"text": "hello", "source": "en", "target": "hi", **over}


def test_text_translation_round_trip_and_private_history(client):
    _, a = sign_in(client)
    _, b = sign_in(client, "ravi@example.com")
    result = client.post("/api/translate", json=body(), headers=a).json()
    assert result["translation"] == "[hi] hello" and result["audio"]
    rows = client.get("/api/history", headers=a).json()
    assert rows[0]["source_text"] == "hello" and client.get("/api/history", headers=b).json() == []
    rating = f"/api/history/{rows[0]['id']}/rating"
    assert client.post(rating, json={"rating": 5}, headers=b).status_code == 404
    assert client.post(rating, json={"rating": 9}, headers=a).status_code == 422
    assert client.post(rating, json={"rating": 5}, headers=a).status_code == 200


@pytest.mark.parametrize("over,status", [
    ({"text": ""}, 422), ({"text": "   "}, 400), ({"text": "a" * 2001}, 422),
    ({"source": "fr"}, 400), ({"target": "en"}, 400),
])
def test_bad_requests_are_rejected(client, over, status):
    _, a = sign_in(client)
    assert client.post("/api/translate", json=body(**over), headers=a).status_code == status


def test_rate_limit_protects_the_free_quota(client, monkeypatch):
    _, a = sign_in(client)
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 2)
    main.recent.clear()
    codes = [client.post("/api/translate", json=body(), headers=a).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


# ---------- male and female voices ----------

def test_translation_uses_the_speakers_gender(client):
    for email, pref in (("m@example.com", "male"), ("f@example.com", "female")):
        _, headers = sign_in(client, email, voice=pref)
        result = client.post("/api/translate", json=body(), headers=headers).json()
        assert base64.b64decode(result["audio"]) == f"{pref}-mp3".encode() and result["gender"] == pref


def test_if_the_male_voice_fails_the_user_is_told(client, monkeypatch):
    def down(*args):
        raise RuntimeError("blocked")

    monkeypatch.setattr(models, "neural_speech", down)
    _, headers = sign_in(client, voice="male")
    result = client.post("/api/translate", json=body(), headers=headers).json()
    assert base64.b64decode(result["audio"]) == b"gtts" and "male voice" in result["warning"]


def buzz(pitch, seconds=1.5):
    t = np.arange(int(config.SAMPLE_RATE * seconds)) / config.SAMPLE_RATE
    return (0.1 * sum(np.sin(2 * np.pi * pitch * k * t) / k for k in range(1, 6))).astype(np.float32)


@pytest.mark.parametrize("pitch, gender", [(95, "male"), (125, "male"), (210, "female"), (260, "female")])
def test_gender_is_guessed_from_pitch(pitch, gender):
    assert models.voice_gender(buzz(pitch)) == gender


def test_silence_and_noise_give_no_guess():
    assert models.voice_gender(np.zeros(16000, dtype=np.float32)) is None
    assert models.voice_gender(np.random.default_rng(1).normal(0, 0.1, 16000).astype(np.float32)) is None


# ---------- hosted API handling ----------

def segment(logprob, tokens=4, text="hi", silent=0.0):
    return {"text": text, "avg_logprob": logprob, "tokens": [1] * tokens, "no_speech_prob": silent}


def test_confidence_is_weighted_by_token_count():
    text, c = models.score_segments([segment(-0.1, 9, "a"), segment(-1.1, 1, "b")])
    assert text == "a b" and c == pytest.approx(np.exp(-0.2))


def test_segments_whisper_marks_as_noise_are_dropped():
    assert models.score_segments([segment(-0.9, silent=0.9)]) == ("", 0.0)
    assert models.score_segments([]) == ("", 0.0)


class Reply:
    def __init__(self, status, payload=None):
        self.status_code, self.payload, self.text = status, payload or {}, ""

    def json(self):
        return self.payload


def fake_groq(monkeypatch, replies):
    used = []

    def post(url, **kwargs):
        used.append(kwargs.get("json", kwargs.get("data"))["model"])
        return replies[len(used) - 1]

    monkeypatch.setattr(config, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(models.httpx, "post", post)
    return used


def answer(text, finish="stop"):
    return Reply(200, {"choices": [{"message": {"content": text}, "finish_reason": finish}]})


def test_quota_exhaustion_moves_to_the_next_model(monkeypatch):
    used = fake_groq(monkeypatch, [Reply(429), answer("नमस्ते")])
    assert models.Translator().translate("hello", "en", "hi") == "नमस्ते"
    assert used == config.GROQ_MT_MODELS[:2]


@pytest.mark.parametrize("replies", [
    [Reply(429), Reply(429), Reply(429)], [Reply(401)], [answer("cut", "length")], [answer("")],
])
def test_translation_falls_back_to_the_backup(monkeypatch, replies):
    fake_groq(monkeypatch, replies)
    monkeypatch.setattr(models.Translator, "_backup", lambda self, *a: "from backup")
    assert models.Translator().translate("hello", "en", "hi") == "from backup"


def test_speech_limit_gives_a_readable_message(monkeypatch):
    fake_groq(monkeypatch, [Reply(429), Reply(429)])
    with pytest.raises(models.ServiceError, match="limit"):
        models.SpeechRecognizer().transcribe(LOUD, "en")


def test_missing_key_is_reported(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    with pytest.raises(models.ServiceError, match="GROQ_API_KEY"):
        models.SpeechRecognizer().transcribe(LOUD, "en")


def test_wav_is_16khz_mono():
    import io
    import wave

    with wave.open(io.BytesIO(models.wav_bytes(LOUD))) as w:
        assert (w.getframerate(), w.getnchannels(), w.getnframes()) == (16000, 1, CHUNK)


def test_backup_quota_message_is_not_shown_as_a_translation(monkeypatch):
    fake_groq(monkeypatch, [Reply(429), Reply(429), Reply(429)])
    warning = Reply(200, {"responseStatus": 429, "responseData": {"translatedText": "QUOTA"}})
    warning.raise_for_status = lambda: None
    monkeypatch.setattr(models.httpx, "get", lambda *a, **k: warning)
    with pytest.raises(models.ServiceError, match="Translation is not available"):
        models.Translator().translate("hello", "en", "hi")


def test_punctuation_only_is_not_speech():
    assert models.score_segments([segment(-0.4, text=" .")]) == ("", 0.0)
    assert models.score_segments([segment(-0.4, text="నీరు.")])[0] == "నీరు."


# ---------- sockets ----------

def pcm(chunk):
    return (chunk * 32767).astype("<i2").tobytes()


def until(ws, kind):
    """Return (the first message of this type, the binary packets seen before it)."""
    audio = []
    while True:
        packet = ws.receive()
        if packet.get("bytes"):
            audio.append(packet["bytes"])
            continue
        message = json.loads(packet["text"])
        if message["type"] == kind:
            return message, audio


def speak(ws):
    ws.send_json({"type": "capture", "on": True})
    for _ in range(10):
        ws.send_bytes(pcm(LOUD))
    ws.send_json({"type": "capture", "on": False})


@pytest.mark.parametrize("path", ["/ws", "/ws/line"])
def test_sockets_need_our_origin_and_a_session(client, path):
    from starlette.websockets import WebSocketDisconnect

    _, headers = sign_in(client)
    for bad in ({}, {**headers, "origin": "https://evil.example"}):
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(path, headers=bad) as ws:
                ws.receive_text()


@pytest.mark.parametrize("over", [{"speak": "xx"}, {"mode": "room"}, {"hear": "en"},
                                  {"mode": "call", "call_id": "nope"}])
def test_bad_media_requests_get_a_readable_error(client, over):
    _, headers = sign_in(client)
    with client.websocket_connect("/ws", headers=headers) as ws:
        ws.send_json({"type": "join", "mode": "solo", "speak": "en", "hear": "hi", **over})
        reply = ws.receive_json()
        assert reply["type"] == "error" and reply["fatal"]


def test_garbage_on_the_sockets_does_not_kill_them(client):
    _, headers = sign_in(client)
    for path in ("/ws", "/ws/line"):
        with client.websocket_connect(path, headers=headers) as ws:
            ws.send_text("not json")
            assert ws.receive_json()["type"] == "error"
            ws.send_text("[1,2]")
            assert ws.receive_json()["type"] == "error"


def test_practice_audio_is_echoed_and_translated(client):
    _, headers = sign_in(client, voice="male")
    with client.websocket_connect("/ws", headers=headers) as ws:
        ws.send_json({"type": "join", "mode": "solo", "speak": "en", "hear": "hi"})
        assert ws.receive_json()["type"] == "joined"
        ws.send_json({"type": "capture", "on": True})
        ws.send_bytes(b"odd")  # malformed packets are ignored
        ws.send_bytes(b"\0\0" * 20000)  # as are oversized ones
        for _ in range(10):
            ws.send_bytes(pcm(LOUD))
        ws.send_json({"type": "capture", "on": False})
        result, audio = until(ws, "result")
        assert result["translation"] == "[hi] hello there" and result["gender"] == "male"
        assert audio == [pcm(LOUD)] * 10  # original path: byte for byte


# ---------- calls ----------

def ring(a, b, callee):
    a.send_json({"type": "call", "to": callee["id"]})
    call_id = until(a, "ringing")[0]["call_id"]
    assert until(b, "incoming")[0]["call_id"] == call_id
    return call_id


def two_users(client, **second):
    a = sign_in(client, "asha@example.com", language="en", voice="female")
    b = sign_in(client, "ravi@example.com", **{"language": "ta", "voice": "male", **second})
    return a, b


def test_a_call_translates_each_side_into_the_others_language(client):
    (asha, ha), (ravi, hr) = two_users(client)
    with client.websocket_connect("/ws/line", headers=ha) as a, \
         client.websocket_connect("/ws/line", headers=hr) as b:
        call_id = ring(a, b, ravi)
        b.send_json({"type": "accept", "call_id": call_id})
        assert until(a, "connected")[0]["peer"]["language"] == "ta"
        assert until(b, "connected")[0]["peer"]["name"] == "asha"
        with client.websocket_connect("/ws", headers=ha) as am, \
             client.websocket_connect("/ws", headers=hr) as bm:
            for media in (am, bm):
                media.send_json({"type": "join", "mode": "call", "call_id": call_id})
                assert media.receive_json()["type"] == "joined"
            speak(am)
            heard, original = until(bm, "result")
            assert heard["target"] == "ta" and heard["gender"] == "female" and len(original) == 10
            mine, echoed = until(am, "result")
            assert mine["mine"] and not mine["audio"] and not echoed
            speak(bm)
            heard, _ = until(am, "result")
            assert heard["target"] == "en" and base64.b64decode(heard["audio"]) == b"male-mp3"
            a.send_json({"type": "mute", "call_id": call_id, "on": True})
            assert until(b, "peer_muted")[0]["on"]
            a.send_json({"type": "hangup", "call_id": call_id})
            assert until(b, "ended")[0]["reason"] == "hangup"
    log = client.get("/api/calls", headers=hr).json()
    assert log[0]["peer_id"] == asha["id"] and log[0]["status"] == "answered" and not log[0]["outgoing"]


def test_same_language_calls_keep_the_real_voice(client):
    (_, ha), (ravi, hr) = two_users(client, language="en")
    with client.websocket_connect("/ws/line", headers=ha) as a, \
         client.websocket_connect("/ws/line", headers=hr) as b:
        call_id = ring(a, b, ravi)
        b.send_json({"type": "accept", "call_id": call_id})
        until(a, "connected")
        with client.websocket_connect("/ws", headers=ha) as am, \
             client.websocket_connect("/ws", headers=hr) as bm:
            for media in (am, bm):
                media.send_json({"type": "join", "mode": "call", "call_id": call_id})
                media.receive_json()
            speak(am)
            heard, original = until(bm, "result")
            assert heard["audio"] == "" and original


def test_declined_and_dropped_calls_are_logged(client):
    (_, ha), (ravi, hr) = two_users(client)
    with client.websocket_connect("/ws/line", headers=ha) as a:
        with client.websocket_connect("/ws/line", headers=hr) as b:
            b.send_json({"type": "hangup", "call_id": ring(a, b, ravi)})
            assert until(a, "ended")[0]["reason"] == "declined"
            ring(a, b, ravi)
        assert until(a, "ended")[0]["reason"] == "lost"  # their browser closed while ringing
    assert [c["status"] for c in client.get("/api/calls", headers=ha).json()].count("answered") == 0


def test_calls_that_cannot_be_placed_say_why(client):
    (asha, ha), (ravi, hr) = two_users(client)
    third, ht = sign_in(client, "mina@example.com")
    with client.websocket_connect("/ws/line", headers=ha) as a:
        for to, words in ((asha["id"], "your own"), ("00000000", "No one"), ("12", "No one"),
                          (ravi["id"], "not online")):
            a.send_json({"type": "call", "to": to})
            assert words in until(a, "call_failed")[0]["message"]
        with client.websocket_connect("/ws/line", headers=hr) as b, \
             client.websocket_connect("/ws/line", headers=ht) as t:
            call_id = ring(a, b, ravi)
            t.send_json({"type": "call", "to": ravi["id"]})
            assert "another call" in until(t, "call_failed")[0]["message"]
            # A stranger can neither answer it, end it, nor listen in.
            t.send_json({"type": "accept", "call_id": call_id})
            assert until(t, "ended")[0]["reason"] == "gone"
            t.send_json({"type": "hangup", "call_id": call_id})
            b.send_json({"type": "accept", "call_id": call_id})
            until(a, "connected")
            with client.websocket_connect("/ws", headers=ht) as tm:
                tm.send_json({"type": "join", "mode": "call", "call_id": call_id})
                assert tm.receive_json()["fatal"]


def test_a_second_device_stops_ringing_when_the_first_answers(client):
    (_, ha), (ravi, hr) = two_users(client)
    with client.websocket_connect("/ws/line", headers=ha) as a, \
         client.websocket_connect("/ws/line", headers=hr) as phone, \
         client.websocket_connect("/ws/line", headers=hr) as laptop:
        call_id = ring(a, phone, ravi)
        until(laptop, "incoming")
        phone.send_json({"type": "accept", "call_id": call_id})
        assert until(laptop, "ended")[0]["reason"] == "elsewhere"


# ---------- my voice ----------

def recording(seconds):
    tone = 0.2 * np.sin(np.linspace(0, 2000 * seconds, int(16000 * seconds))).astype(np.float32)
    return models.wav_bytes(np.concatenate([QUIET, tone, QUIET]))


def upload(client, data, **over):
    query = {"language": "te", "consent": "true", **over}
    return client.post("/api/voice", params=query, content=data,
                       headers={**client.who, "content-type": "audio/wav"})


@pytest.fixture
def reads_sample(client, monkeypatch):
    client.user, client.who = sign_in(client)
    monkeypatch.setattr(main.app.state.pipeline.asr, "transcribe",
                        lambda audio, language: (voice.SAMPLES[language], 0.9))
    return client


def test_voice_sample_is_saved_checked_and_removed(reads_sample):
    client = reads_sample
    saved = {"saved": True, "gender": "female", "language": "te"}
    assert upload(client, recording(5)).json() == saved
    assert client.get("/api/voice", headers=client.who).json() == saved
    assert not client.delete("/api/voice", headers=client.who).json()["saved"]
    assert main.app.state.store.voice(client.user["id"]) is None


@pytest.mark.parametrize("data, over, status", [
    (recording(5), {"consent": "false"}, 400),
    (recording(5), {"language": "fr"}, 400),
    (recording(1), {}, 400),        # too short
    (recording(14), {}, 400),       # too long
    (b"\0" * 100, {}, 400),         # not audio
    (b"\0" * 2_000_001, {}, 413),
])
def test_bad_voice_samples_are_refused(reads_sample, data, over, status):
    assert upload(reads_sample, data, **over).status_code == status
    assert main.app.state.store.voice(reads_sample.user["id"]) is None


def test_reading_something_else_is_refused(reads_sample, monkeypatch):
    monkeypatch.setattr(main.app.state.pipeline.asr, "transcribe", lambda a, l: ("వేరే మాటలు", 0.9))
    assert upload(reads_sample, recording(5)).status_code == 400


def test_own_voice_is_used_only_for_indic_targets_and_falls_back(client, monkeypatch):
    user, headers = sign_in(client)

    def translate(target):
        return client.post("/api/translate", headers=headers, json={
            "text": "hello", "source": "ta", "target": target}).json()

    main.app.state.store.save_voice(user["id"], b"sample", "words", "te", "female")
    monkeypatch.setattr(voice, "clone", lambda text, sample, words: b"CLONED")
    assert translate("hi")["voice"] == "own"
    assert translate("en")["voice"] == "standard"

    def refuse(*args):
        raise RuntimeError("quota")

    monkeypatch.setattr(voice, "clone", refuse)
    result = translate("hi")
    assert result["voice"] == "standard" and result["audio"] and "standard voice" in result["warning"]
    monkeypatch.setattr(voice, "clone", lambda *a: pytest.fail("do not retry straight away"))
    assert translate("hi")["voice"] == "standard"


def test_cloned_audio_is_converted_to_mp3():
    mp3 = voice._to_mp3(recording(2))
    assert len(models.decode_audio(mp3, 16000)) > 16000


def test_clone_follows_the_service_protocol(monkeypatch):
    import httpx

    wav, seen = recording(2), []

    def answer(request):
        path = request.url.path
        seen.append(path.removeprefix("/gradio_api"))
        if path.endswith("/upload"):
            return httpx.Response(200, json=["/tmp/sample.wav"])
        if path.endswith("/call/synthesize_speech"):
            return httpx.Response(200, json={"event_id": "abc"})
        if path.endswith("/abc"):
            return httpx.Response(200, text='event: heartbeat\ndata: null\n\n'
                                  'event: complete\ndata: [{"path": "/tmp/out.wav"}]\n\n')
        return httpx.Response(200, content=wav)

    real = httpx.Client
    monkeypatch.setattr(voice.httpx, "Client",
                        lambda **kw: real(transport=httpx.MockTransport(answer), **kw))
    assert len(models.decode_audio(voice.clone("text", wav, "words"), 16000)) > 16000
    assert seen == ["/upload", "/call/synthesize_speech", "/call/synthesize_speech/abc", "/file=/tmp/out.wav"]


# ---------- noisy rooms, echo and context ----------

def run_endpointer(chunks):
    e, found = Endpointer(), []
    for chunk in chunks:
        utterance = e.feed(chunk)
        if utterance is not None:
            found.append(len(utterance) / config.SAMPLE_RATE)
    return found


@pytest.mark.parametrize("noise_level", [0.0, 0.006, 0.012, 0.02])
def test_sentences_still_end_in_a_noisy_room(noise_level):
    rng = np.random.default_rng(3)

    def noise():
        return rng.normal(0, noise_level, CHUNK).astype(np.float32)

    quiet, talk = [noise() for _ in range(30)], [noise() + LOUD for _ in range(20)]
    found = run_endpointer(quiet + talk + quiet + talk + quiet)
    assert len(found) == 2 and all(length < 4 for length in found)


def test_noise_that_starts_later_is_not_one_endless_sentence():
    rng = np.random.default_rng(4)
    hum = [rng.normal(0, 0.012, CHUNK).astype(np.float32) for _ in range(150)]
    found = run_endpointer([QUIET] * 20 + hum)
    assert all(length < 9 for length in found) and len(found) <= 1


def participant(**kw):
    async def nothing(*args):
        pass

    return Participant(nothing, None, CLIENT, "en", "hi", False, send_bytes=nothing, **kw)


def test_the_translator_is_told_it_is_noisy_speech_and_given_context(monkeypatch):
    sent = []
    monkeypatch.setattr(config, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(models.httpx, "post",
                        lambda url, **kw: sent.append(kw["json"]["messages"]) or answer("ok"))
    models.Translator().translate("hello", "te", "hi", [("other person", "are you coming?")], True)
    system, user = sent[0][0]["content"], sent[0][1]["content"]
    assert "speech recognition" in system and "are you coming?" in user and "<text>hello</text>" in user
    models.Translator().translate("typed", "en", "hi")
    assert "speech recognition" not in sent[1][0]["content"] and sent[1][1]["content"] == "<text>typed</text>"


def test_the_client_is_told_while_you_are_speaking():
    async def run():
        sent = []

        class Recorder:
            async def submit(self, job):
                sent.append("job")

        async def send(event):
            if event["type"] == "hearing":
                sent.append(event["on"])

        async def nothing(*args):
            pass

        me = Participant(send, Recorder(), CLIENT, "en", "hi", True, send_bytes=nothing)
        await me.set_capturing(True)
        for chunk in [QUIET] * 5 + [LOUD] * 10 + [QUIET] * 10:
            await me.receive_audio((chunk * 32767).astype("<i2").tobytes())
        assert sent[0] is True and sent[1] is False and sent[2] == "job" and len(sent) == 3

    asyncio.run(run())


# ---------- speech recognised by the browser ----------

@pytest.mark.parametrize("confidence,passes", [(0.0, True), (0.45, True), (0.95, True), (0.39, False)])
def test_browser_sentences_use_their_own_confidence_rule(tmp_path, monkeypatch, confidence, passes):
    monkeypatch.setattr(models, "Translator", FakeMT)
    monkeypatch.setattr(models, "SpeechRecognizer", lambda: FakeASR(0.9))
    monkeypatch.setattr(models, "neural_speech", lambda *a: b"mp3")

    async def run():
        pipeline = Pipeline(Store(url="", sqlite_path=tmp_path / "b.db"))
        await pipeline.start()
        events, clarified = [], []

        async def send(event):
            (clarified if event["type"] == "clarify" else events).append(event)

        async def nothing(*args):
            pass

        me = Participant(send, pipeline, CLIENT, "en", "ta", True, send_bytes=nothing)
        me.browser_asr = True
        await me.said("  see you tomorrow  ", confidence)
        for _ in range(200):
            if clarified or any(e["type"] == "result" for e in events):
                break
            await asyncio.sleep(0.02)
        await pipeline.stop()
        return events, clarified

    events, clarified = asyncio.run(run())
    assert bool(clarified) is not passes
    if passes:
        assert [e["type"] for e in events] == ["processing", "transcript", "translation", "result"]
        assert events[1]["text"] == "see you tomorrow"


def test_audio_is_only_passed_on_when_the_browser_recognises(monkeypatch):
    async def run():
        jobs, relayed = [], []

        class Recorder:
            async def submit(self, job):
                jobs.append(job)

        async def relay(data):
            relayed.append(data)

        async def nothing(*args):
            pass

        me = Participant(nothing, Recorder(), CLIENT, "en", "hi", True, send_bytes=relay)
        me.browser_asr = True
        await me.set_capturing(True)
        for chunk in [LOUD] * 10 + [QUIET] * 12:
            await me.receive_audio((chunk * 32767).astype("<i2").tobytes())
        await me.set_capturing(False)
        assert not jobs and len(relayed) == 22 and len(me.voiced) == 10

    asyncio.run(run())


def test_the_devices_translation_is_used_when_ours_is_unavailable(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(models.httpx, "post", lambda url, **kw: Reply(429))
    monkeypatch.setattr(models.httpx, "get", lambda *a, **kw: pytest.fail("no web backup needed"))
    translator = models.Translator()
    assert translator.translate("hello", "en", "hi", fallback="नमस्ते") == "नमस्ते" and translator.used_backup


# ---------- male or female, and the saved voice ----------

def spoken(pitch, seconds=5, level=1.0):
    return models.wav_bytes(np.concatenate([QUIET, level * buzz(pitch, seconds), QUIET]))


def test_a_quiet_voice_is_still_recognised_as_male_or_female():
    assert models.voice_gender(buzz(110) / 40) == "male"
    assert models.voice_gender(buzz(220) / 40) == "female"


def test_the_recording_survives_a_restart_until_removed_or_replaced(tmp_path):
    path = tmp_path / "v.db"
    Store(url="", sqlite_path=path).save_voice("11111111", b"first", "words", "te", "male")
    again = Store(url="", sqlite_path=path)
    assert again.voice("11111111") == {"language": "te", "words": "words", "gender": "male", "sample": b"first"}
    again.save_voice("11111111", b"second", "more words", "hi", "female")
    assert Store(url="", sqlite_path=path).voice("11111111")["sample"] == b"second"
    again.delete_voice("11111111")
    assert Store(url="", sqlite_path=path).voice("11111111") is None


@pytest.mark.parametrize("pitch, gender", [(110, "male"), (220, "female")])
def test_a_recorded_voice_decides_the_translation_voice(reads_sample, pitch, gender):
    client = reads_sample
    client.post("/api/me", headers=client.who, json={"name": "asha", "language": "en", "voice": "auto"})
    assert upload(client, spoken(pitch), language="en").json()["gender"] == gender
    result = client.post("/api/translate", headers=client.who,
                         json={"text": "hello", "source": "en", "target": "hi"}).json()
    assert result["gender"] == gender and base64.b64decode(result["audio"]) == f"{gender}-mp3".encode()


def test_live_speech_decides_only_without_a_recording_or_a_choice():
    async def nothing(*args):
        pass

    def person(pref, recorded=""):
        return Participant(nothing, None, CLIENT, "en", "hi", True, send_bytes=nothing,
                           voice_pref=pref, sample_gender=recorded)

    assert (person("auto", "male").gender, person("auto", "male").detect) == ("male", False)
    assert (person("female", "male").gender, person("female", "male").detect) == ("female", False)
    assert person("auto").detect


def test_a_phone_without_audio_is_told_how_to_get_the_right_voice():
    async def run():
        sent = []

        class Recorder:
            async def submit(self, job):
                pass

        async def send(event):
            sent.append(event["type"])

        async def nothing(*args):
            pass

        me = Participant(send, Recorder(), CLIENT, "en", "hi", True, send_bytes=nothing, voice_pref="auto")
        me.browser_asr = True
        await me.said("hello there", 0.9)
        await me.said("hello again", 0.9)
        assert sent.count("voice_hint") == 1

    asyncio.run(run())
