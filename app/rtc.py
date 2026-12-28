"""Dual-path WebRTC (Sec. III-A, III-C).

Each browser holds ONE peer connection to this server with two incoming audio tracks:
  track 0  original voice    - forwarded frame by frame, never enters the models
  track 1  translated voice  - gTTS output of the cascaded pipeline
The speaker's microphone is also tapped in 100 ms chunks for the translated path.

Fallback: where WebRTC cannot connect (a host without UDP and no TURN relay), the same two
paths run over the signaling WebSocket. The browser sends 16 kHz PCM, the original voice is
forwarded as PCM, and the translated voice arrives as MP3 inside the result message.
"""
import asyncio
import base64
import collections
import difflib
import fractions
import logging
import time
import unicodedata
import uuid

import av
import numpy as np

from . import config, models
from .pipeline import Job, Pipeline

log = logging.getLogger("rtc")

try:
    from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
    from aiortc import MediaStreamTrack
    from aiortc.mediastreams import MediaStreamError
    WEBRTC = True
except ImportError as exc:  # e.g. Windows Smart App Control refusing one of its libraries
    log.warning("WebRTC is unavailable (%s); audio will go over the WebSocket", exc)
    WEBRTC = False

    class MediaStreamTrack:  # just enough for OutgoingAudio to exist
        readyState = "live"

    class MediaStreamError(Exception):
        pass

OUT_RATE = 48_000
OUT_SAMPLES = 960  # 20 ms
CHUNK_SAMPLES = config.SAMPLE_RATE * config.CHUNK_MS // 1000
MAX_PACKET = config.SAMPLE_RATE * 2  # one second of 16-bit audio
ECHO_SECONDS = 25
PLAYBACK_TAIL = 1.0  # seconds; a room keeps ringing briefly after a clip ends


def _plain(text: str) -> str:
    """Letters, vowel signs and digits only, for comparing two wordings."""
    return "".join(c for c in text.lower() if unicodedata.category(c)[0] in "LMN")


class OutgoingAudio(MediaStreamTrack):
    """A real-time audio track that plays whatever PCM is pushed and silence otherwise."""

    kind = "audio"

    def __init__(self, max_buffer_ms: int | None = None) -> None:
        super().__init__()
        self._buffer = np.zeros(0, dtype=np.int16)
        self._max = None if max_buffer_ms is None else OUT_RATE * max_buffer_ms // 1000
        self._start: float | None = None
        self._pts = 0

    def push(self, samples: np.ndarray) -> None:
        self._buffer = np.concatenate([self._buffer, samples])
        if self._max and len(self._buffer) > self._max:  # keep live audio live
            self._buffer = self._buffer[-self._max:]

    async def recv(self) -> av.AudioFrame:
        if self.readyState != "live":
            raise MediaStreamError
        if self._start is None:
            self._start = time.monotonic()
        else:
            self._pts += OUT_SAMPLES
            wait = self._start + self._pts / OUT_RATE - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
        data, self._buffer = self._buffer[:OUT_SAMPLES], self._buffer[OUT_SAMPLES:]
        if len(data) < OUT_SAMPLES:
            data = np.pad(data, (0, OUT_SAMPLES - len(data)))
        frame = av.AudioFrame.from_ndarray(data.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = OUT_RATE
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, OUT_RATE)
        return frame


class Endpointer:
    """Group 100 ms chunks into utterances using an adaptive energy threshold."""

    def __init__(self) -> None:
        self.recent: collections.deque = collections.deque(maxlen=60)  # loudness, last 6 s
        self.peak = 0.0
        self.preroll: collections.deque = collections.deque(
            maxlen=config.PREROLL_MS // config.CHUNK_MS
        )
        self._reset()

    def _reset(self) -> None:
        self.chunks: list[np.ndarray] = []
        self.speech_ms = 0
        self.silence_ms = 0
        self.peak = 0.0

    def feed(self, chunk: np.ndarray) -> np.ndarray | None:
        """chunk: 100 ms of float32. Returns a finished utterance or None."""
        rms = float(np.sqrt(np.mean(chunk**2)))
        # The room's noise is the quieter part of the last few seconds, so a fan or traffic that
        # starts later does not count as endless speech. A sentence also ends when the level
        # falls far below its own loudest moment.
        self.recent.append(rms)
        floor = sorted(self.recent)[len(self.recent) // 5]
        threshold = max(config.MIN_SPEECH_RMS, min(floor * 3, 0.03), self.peak * 0.1)
        is_speech = rms > threshold
        if not self.chunks:
            if not is_speech:
                self.preroll.append(chunk)
                return None
            self.chunks = list(self.preroll)
            self.preroll.clear()
        self.chunks.append(chunk)
        self.peak = max(self.peak, rms)
        if is_speech:
            self.speech_ms += config.CHUNK_MS
            self.silence_ms = 0
        else:
            self.silence_ms += config.CHUNK_MS
        if (self.silence_ms >= config.END_SILENCE_MS
                or len(self.chunks) * config.CHUNK_MS >= config.MAX_UTTERANCE_MS):
            return self.flush()
        return None

    def flush(self) -> np.ndarray | None:
        utterance = None
        if self.chunks and self.speech_ms >= config.MIN_SPEECH_MS:
            utterance = np.concatenate(self.chunks)
        self._reset()
        return utterance


def ice_servers() -> list[dict]:
    servers = [{"urls": config.STUN_URL}] if config.STUN_URL else []
    if config.TURN_URL:
        servers.append({
            "urls": [u.strip() for u in config.TURN_URL.split(",")],
            "username": config.TURN_USERNAME,
            "credential": config.TURN_PASSWORD,
        })
    return servers


class Participant:
    def __init__(self, send, pipeline: Pipeline, client_id: str, speak: str, hear: str,
                 solo: bool, send_bytes=None, voice_pref: str = "female") -> None:
        self._send = send
        self._send_bytes = send_bytes   # set only for socket (fallback) participants
        self.pipeline = pipeline
        self.client_id = client_id
        self.speak = speak      # language this person speaks
        self.hear = hear        # language this person wants to hear
        self.solo = solo        # practice mode: you are your own listener
        self.room: "Room | None" = None
        self.voice_pref = voice_pref  # "male", "female" or "auto"
        self.gender = "female" if voice_pref == "auto" else voice_pref
        self._guesses: collections.deque = collections.deque(maxlen=5)
        self.heard: collections.deque = collections.deque(maxlen=8)   # (time, text) played to me
        self.turns: collections.deque = collections.deque(maxlen=4)   # for practice context
        self.playing = False          # socket clients say when a translation is on their speaker
        self.playing_until = 0.0
        self._over_playback = False   # did the sentence being recorded overlap that?
        self.capturing = False
        self.endpointer = Endpointer()
        self._tasks: list[asyncio.Task] = []
        self._closed = False
        self._pending = np.zeros(0, dtype=np.float32)
        self._upsample = av.AudioResampler(format="s16", layout="mono", rate=OUT_RATE)
        self.pc = None
        if send_bytes:
            return
        self.original = OutgoingAudio(max_buffer_ms=300)
        self.translated = OutgoingAudio()
        ice = [RTCIceServer(**server) for server in ice_servers()]
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=ice))

        @self.pc.on("track")
        def on_track(track):
            if track.kind == "audio":
                self._tasks.append(asyncio.create_task(self._read(track)))

    async def send(self, message: dict) -> None:
        if self._closed:
            return
        try:
            await self._send(message)
        except Exception:
            log.debug("Could not send to client", exc_info=True)

    async def answer(self, sdp: str) -> str:
        await self.pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="offer"))
        self.pc.addTrack(self.original)    # m-line 0
        self.pc.addTrack(self.translated)  # m-line 1
        await self.pc.setLocalDescription(await self.pc.createAnswer())
        return self.pc.localDescription.sdp

    def is_echo(self, text: str) -> bool:
        """True if my microphone picked up the translation my own device just played."""
        said = _plain(text)
        if len(said) < 12:  # short replies such as "yes, okay" are often repeated on purpose
            return False
        for when, played in self.heard:
            if time.monotonic() - when > ECHO_SECONDS:
                continue
            match = difflib.SequenceMatcher(None, said, played, autojunk=False)
            same = sum(block.size for block in match.get_matching_blocks() if block.size >= 4)
            if same >= 0.7 * len(said):
                return True
        return False

    def set_playing(self, on: bool) -> None:
        if self.playing and not on:
            self.playing_until = time.monotonic()
        self.playing = on

    def _playback_heard(self) -> bool:
        """A translation is coming out of this device, or did so a moment ago."""
        return self.playing or time.monotonic() < self.playing_until + PLAYBACK_TAIL

    def _take_overlap(self) -> bool:
        over, self._over_playback = self._over_playback, False
        return over

    def listeners(self) -> list["Participant"]:
        if self.solo:
            return [self]
        return [p for p in self.room.members if p is not self] if self.room else []

    async def _read(self, track) -> None:
        to_out = av.AudioResampler(format="s16", layout="mono", rate=OUT_RATE)
        to_asr = av.AudioResampler(format="s16", layout="mono", rate=config.SAMPLE_RATE)
        while True:
            try:
                frame = await track.recv()
            except MediaStreamError:
                return
            # Original path: straight to the listeners.
            listeners = self.listeners()
            for out in to_out.resample(frame):
                samples = out.to_ndarray()[0]
                for listener in listeners:
                    if listener.pc:
                        listener.original.push(samples)
            for out in to_asr.resample(frame):
                samples = out.to_ndarray()[0]
                for listener in listeners:
                    if not listener.pc:
                        await listener.send_original(samples.astype("<i2").tobytes())
                await self._tap(samples)

    async def receive_audio(self, data: bytes) -> None:
        """Fallback input: 16 kHz mono 16-bit little-endian PCM from the socket."""
        if self.pc or not data or len(data) % 2 or len(data) > MAX_PACKET:
            return
        samples = np.frombuffer(data, dtype="<i2").astype(np.int16)
        frame = None
        for listener in self.listeners():
            if not listener.pc:
                await listener.send_original(data)
                continue
            if frame is None:  # resample once for any WebRTC listeners
                source = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="mono")
                source.sample_rate = config.SAMPLE_RATE
                frame = [f.to_ndarray()[0] for f in self._upsample.resample(source)]
            for part in frame:
                listener.original.push(part)
        await self._tap(samples)

    async def send_original(self, data: bytes) -> None:
        if self._closed:
            return
        try:
            await self._send_bytes(data)
        except Exception:
            log.debug("Could not send audio", exc_info=True)

    async def _tap(self, samples: np.ndarray) -> None:
        """Translated path: cut 100 ms chunks while the user has the mic on."""
        self._pending = np.concatenate([self._pending, samples.astype(np.float32) / 32768])
        while len(self._pending) >= CHUNK_SAMPLES:
            chunk, self._pending = self._pending[:CHUNK_SAMPLES], self._pending[CHUNK_SAMPLES:]
            if self.capturing:
                playing = self._playback_heard()
                utterance = self.endpointer.feed(chunk)
                self._over_playback |= playing
                if utterance is not None:
                    await self.translate(utterance, self._take_overlap())
                elif not self.endpointer.chunks:
                    self._over_playback = playing

    def play_translated(self, audio: bytes) -> None:
        """WebRTC only; socket clients play the MP3 carried in the message."""
        if self.pc and audio:
            samples = models.decode_audio(audio, OUT_RATE)
            self.translated.push(samples)
            self.playing_until = max(self.playing_until, time.monotonic()) + len(samples) / OUT_RATE

    async def set_capturing(self, on: bool) -> None:
        was, self.capturing = self.capturing, on
        if was and not on:
            utterance = self.endpointer.flush()
            over = self._take_overlap()
            if utterance is not None:
                await self.translate(utterance, over)
            else:
                await self.send({"type": "idle"})

    def _detect_gender(self, utterance: np.ndarray) -> None:
        guess = models.voice_gender(utterance)
        if guess:
            self._guesses.append(guess)
        if self._guesses:  # majority of recent sentences, so the voice does not flip about
            self.gender = max(("female", "male"), key=self._guesses.count)

    async def translate(self, utterance: np.ndarray, over_playback: bool = False) -> None:
        listeners = self.listeners()
        if not listeners:
            await self.send({"type": "notice", "message": "The other person is not connected yet."})
            return
        if self.voice_pref == "auto":
            await asyncio.to_thread(self._detect_gender, utterance)
        for listener in listeners:
            utterance_id = uuid.uuid4().hex[:12]
            target = self.hear if self.solo else listener.hear

            turns = self.turns if self.solo else self.room.turns
            context = [("speaker" if who == self.client_id else "other person", said) for who, said in turns]

            async def emit(event, listener=listener, turns=turns):
                if event["type"] == "transcript":
                    turns.append((self.client_id, event["text"]))
                if event["type"] == "translation" and not self.solo:
                    listener.heard.append((time.monotonic(), _plain(event["translation"])))
                await listener.send(event)
                if listener is not self:  # the speaker sees what was understood
                    await self.send({**event, "audio": "", "record_id": None, "mine": True})

            async def clarify(audio, event):
                self.heard.append((time.monotonic(), _plain(event["message"])))
                self.play_translated(audio)
                if audio and not self.pc:
                    event = {**event, "audio": base64.b64encode(audio).decode()}
                await self.send(event)

            def play(audio, listener=listener):
                listener.play_translated(audio)

            await self.send({"type": "processing", "id": utterance_id})
            await self.pipeline.submit(Job(
                source=self.speak,
                target=target,
                emit=emit,
                clarify=clarify,
                play=play,
                audio=utterance,
                mode="speech" if self.solo else "call",
                gender=self.gender,
                context=context,
                is_echo=self.is_echo if over_playback and not self.solo else None,
                client_id=listener.client_id,
                voice_id=self.client_id,  # the speaker's voice, saved history stays the listener's
                utterance_id=utterance_id,
            ))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for task in self._tasks:
            task.cancel()
        if self.pc:
            await self.pc.close()


class Room:
    """The two ends of a call, each hearing the other in their own language."""

    def __init__(self) -> None:
        self.members: list[Participant] = []
        self.turns: collections.deque = collections.deque(maxlen=4)  # (who, what they said)
