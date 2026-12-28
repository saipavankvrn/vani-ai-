"""Fast tests that need no model downloads: python -m pytest tests/test_units.py"""
import asyncio
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import config, main, models, voice
from app.pipeline import Job, Pipeline
from app.rtc import Endpointer, OutgoingAudio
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
    # 3 pre-roll + 10 speech + 7 closing silence
    assert len(utterances[0]) == 20 * CHUNK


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
    def translate(self, text, source, target):
        return f"[{target}] {text}"


def run_job(tmp_path, monkeypatch, confidence):
    monkeypatch.setattr(models, "Translator", FakeMT)
    monkeypatch.setattr(models, "SpeechRecognizer", lambda: FakeASR(confidence))
    monkeypatch.setattr(models, "synthesize", lambda text, lang: b"mp3")

    async def run():
        store = Store(url="", sqlite_path=tmp_path / "t.db")
        pipeline = Pipeline(store)
        await pipeline.start()
        events, played, clarified = [], [], []

        async def emit(event):
            events.append(event)

        async def clarify(audio, event):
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


# ---------- HTTP and WebSocket validation ----------

@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "Translator", FakeMT)
    monkeypatch.setattr(models, "SpeechRecognizer", lambda: FakeASR(0.9))
    monkeypatch.setattr(models, "synthesize", lambda text, lang: b"mp3")
    monkeypatch.setattr(main, "Store", lambda: Store(url="", sqlite_path=tmp_path / "api.db"))
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 1000)
    main.recent.clear()
    with TestClient(main.app) as c:
        yield c


def body(**over):
    return {"text": "hello", "source": "en", "target": "hi", "client_id": CLIENT, **over}


def test_text_translation_round_trip(client):
    result = client.post("/api/translate", json=body()).json()
    assert result["translation"] == "[hi] hello" and result["audio"]
    rows = client.get("/api/history", params={"client_id": CLIENT}).json()
    assert rows[0]["source_text"] == "hello"
    assert client.post(f"/api/history/{rows[0]['id']}/rating",
                       json={"client_id": CLIENT, "rating": 5}).status_code == 200


@pytest.mark.parametrize("over,status", [
    ({"text": ""}, 422), ({"text": "   "}, 400), ({"text": "a" * 2001}, 422),
    ({"source": "fr"}, 400), ({"target": "en"}, 400), ({"client_id": "x"}, 422),
])
def test_bad_requests_are_rejected(client, over, status):
    assert client.post("/api/translate", json=body(**over)).status_code == status


def test_rating_out_of_range_and_unknown_record(client):
    assert client.post("/api/history/1/rating",
                       json={"client_id": CLIENT, "rating": 9}).status_code == 422
    assert client.post("/api/history/999/rating",
                       json={"client_id": CLIENT, "rating": 3}).status_code == 404


def test_foreign_website_cannot_open_the_socket(client):
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_text()


@pytest.mark.parametrize("over", [
    {"speak": "xx"}, {"mode": "nope"}, {"hear": "en"}, {"client_id": "?"},
    {"mode": "room", "room": "!!"},
])
def test_bad_offers_get_a_readable_error(client, over):
    offer = {"type": "offer", "sdp": "", "mode": "solo", "speak": "en", "hear": "hi",
             "client_id": CLIENT, **over}
    with client.websocket_connect("/ws") as ws:
        ws.send_json(offer)
        reply = ws.receive_json()
        assert reply["type"] == "error" and reply["fatal"]


def test_garbage_on_the_socket_does_not_kill_it(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_text("not json")
        assert ws.receive_json()["type"] == "error"
        ws.send_text("[1,2]")
        assert ws.receive_json()["type"] == "error"


def test_rate_limit_protects_the_free_quota(client, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 2)
    main.recent.clear()
    codes = [client.post("/api/translate", json=body()).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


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
    assert used == config.GROQ_MT_MODELS


@pytest.mark.parametrize("replies", [
    [Reply(429), Reply(429)], [Reply(401)], [answer("cut", "length")], [answer("")],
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
    fake_groq(monkeypatch, [Reply(429), Reply(429)])
    warning = Reply(200, {"responseStatus": 429, "responseData": {"translatedText": "QUOTA"}})
    warning.raise_for_status = lambda: None
    monkeypatch.setattr(models.httpx, "get", lambda *a, **k: warning)
    with pytest.raises(models.ServiceError, match="Translation is not available"):
        models.Translator().translate("hello", "en", "hi")


def test_punctuation_only_is_not_speech():
    assert models.score_segments([segment(-0.4, text=" .")]) == ("", 0.0)
    assert models.score_segments([segment(-0.4, text="నీరు.")])[0] == "నీరు."


# ---------- fallback: audio over the WebSocket ----------

def pcm(chunk):
    return (chunk * 32767).astype("<i2").tobytes()


def join(ws, **over):
    ws.send_json({"type": "join", "mode": "solo", "speak": "en", "hear": "hi",
                  "client_id": CLIENT, **over})
    assert ws.receive_json()["type"] == "joined"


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


def test_socket_audio_is_echoed_and_translated(client):
    with client.websocket_connect("/ws") as ws:
        join(ws)
        ws.send_json({"type": "capture", "on": True})
        ws.send_bytes(b"odd")  # malformed packets are ignored
        ws.send_bytes(b"\0\0" * 20000)  # as are oversized ones
        for _ in range(10):
            ws.send_bytes(pcm(LOUD))
        ws.send_json({"type": "capture", "on": False})
        result, audio = until(ws, "result")
        assert result["translation"] == "[hi] hello there" and result["audio"]
        assert audio == [pcm(LOUD)] * 10  # original path: byte for byte


def test_socket_room_gives_the_listener_both_paths(client):
    room = {"mode": "room", "room": "SOCK1"}
    with client.websocket_connect("/ws") as a, client.websocket_connect("/ws") as b:
        join(a, hear="en", **room)
        join(b, speak="ta", hear="ta", client_id="test-client-0002", **room)
        a.send_json({"type": "capture", "on": True})
        for _ in range(10):
            a.send_bytes(pcm(LOUD))
        a.send_json({"type": "capture", "on": False})
        heard, original = until(b, "result")
        assert heard["target"] == "ta" and heard["audio"] and len(original) == 10
        mine, echoed = until(a, "result")
        assert mine["mine"] and not mine["audio"] and not echoed


# ---------- my voice ----------

def recording(seconds):
    tone = 0.2 * np.sin(np.linspace(0, 2000 * seconds, int(16000 * seconds))).astype(np.float32)
    return models.wav_bytes(np.concatenate([QUIET, tone, QUIET]))


def upload(client, data, **over):
    query = {"client_id": CLIENT, "language": "te", "consent": "true", **over}
    return client.post("/api/voice", params=query, content=data, headers={"content-type": "audio/wav"})


@pytest.fixture
def reads_sample(client, monkeypatch):
    voice.remove(CLIENT)
    main.recent.clear()
    monkeypatch.setattr(main.app.state.pipeline.asr, "transcribe",
                        lambda audio, language: (voice.SAMPLES[language], 0.9))
    yield client
    voice.remove(CLIENT)


def test_voice_sample_is_saved_checked_and_removed(reads_sample):
    client = reads_sample
    assert upload(client, recording(5)).json() == {"saved": True}
    assert client.get("/api/voice", params={"client_id": CLIENT}).json()["saved"]
    assert not client.delete("/api/voice", params={"client_id": CLIENT}).json()["saved"]
    assert voice.get(CLIENT) is None


@pytest.mark.parametrize("data, over, status", [
    (recording(5), {"consent": "false"}, 400),
    (recording(5), {"language": "en"}, 400),
    (recording(1), {}, 400),        # too short
    (recording(14), {}, 400),       # too long
    (b"\0" * 100, {}, 400),         # not audio
    (b"\0" * 2_000_001, {}, 413),
])
def test_bad_voice_samples_are_refused(reads_sample, data, over, status):
    assert upload(reads_sample, data, **over).status_code == status
    assert voice.get(CLIENT) is None


def test_reading_something_else_is_refused(reads_sample, monkeypatch):
    monkeypatch.setattr(main.app.state.pipeline.asr, "transcribe", lambda a, l: ("వేరే మాటలు", 0.9))
    assert upload(reads_sample, recording(5)).status_code == 400


def test_own_voice_is_used_only_for_indic_targets_and_falls_back(client, monkeypatch):
    def translate(target):
        return client.post("/api/translate", json={
            "text": "hello", "source": "ta", "target": target, "client_id": CLIENT}).json()

    main.recent.clear()
    voice.put(CLIENT, b"sample", "words")
    monkeypatch.setattr(voice, "clone", lambda text, sample, words: b"CLONED")
    assert translate("hi")["voice"] == "own"
    assert translate("en")["voice"] == "standard"

    def refuse(*args):
        raise RuntimeError("quota")

    monkeypatch.setattr(voice, "clone", refuse)
    result = translate("hi")
    assert result["voice"] == "standard" and result["audio"] and "standard voice" in result["warning"]
    voice.remove(CLIENT)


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
