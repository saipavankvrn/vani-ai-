"""Dual-path WebRTC (Sec. III-A, III-C).

Each browser holds ONE peer connection to this server with two incoming audio tracks:
  track 0  original voice    - forwarded frame by frame, never enters the models
  track 1  translated voice  - gTTS output of the cascaded pipeline
The speaker's microphone is also tapped in 100 ms chunks for the translated path.
"""
import asyncio
import collections
import fractions
import logging
import time
import uuid

import av
import numpy as np
from aiortc import (MediaStreamTrack, RTCConfiguration, RTCIceServer, RTCPeerConnection,
                    RTCSessionDescription)
from aiortc.mediastreams import MediaStreamError

from . import config, models
from .pipeline import Job, Pipeline

log = logging.getLogger("rtc")

OUT_RATE = 48_000
OUT_SAMPLES = 960  # 20 ms
CHUNK_SAMPLES = config.SAMPLE_RATE * config.CHUNK_MS // 1000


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
        self.noise = 0.002
        self.preroll: collections.deque = collections.deque(
            maxlen=config.PREROLL_MS // config.CHUNK_MS
        )
        self._reset()

    def _reset(self) -> None:
        self.chunks: list[np.ndarray] = []
        self.speech_ms = 0
        self.silence_ms = 0

    def feed(self, chunk: np.ndarray) -> np.ndarray | None:
        """chunk: 100 ms of float32. Returns a finished utterance or None."""
        rms = float(np.sqrt(np.mean(chunk**2)))
        is_speech = rms > max(config.MIN_SPEECH_RMS, self.noise * 3)
        if not self.chunks:
            if not is_speech:
                self.noise = 0.95 * self.noise + 0.05 * rms
                self.preroll.append(chunk)
                return None
            self.chunks = list(self.preroll)
            self.preroll.clear()
        self.chunks.append(chunk)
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
                 solo: bool) -> None:
        self._send = send
        self.pipeline = pipeline
        self.client_id = client_id
        self.speak = speak      # language this person speaks
        self.hear = hear        # language this person wants to hear
        self.solo = solo        # practice mode: you are your own listener
        self.room: "Room | None" = None
        self.capturing = False
        self.endpointer = Endpointer()
        self.original = OutgoingAudio(max_buffer_ms=300)
        self.translated = OutgoingAudio()
        ice = [RTCIceServer(**server) for server in ice_servers()]
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=ice))
        self._tasks: list[asyncio.Task] = []
        self._closed = False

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

    def listeners(self) -> list["Participant"]:
        if self.solo:
            return [self]
        return [p for p in self.room.members if p is not self] if self.room else []

    async def _read(self, track) -> None:
        to_out = av.AudioResampler(format="s16", layout="mono", rate=OUT_RATE)
        to_asr = av.AudioResampler(format="s16", layout="mono", rate=config.SAMPLE_RATE)
        pending = np.zeros(0, dtype=np.float32)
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
                    listener.original.push(samples)
            # Translated path: tap 100 ms chunks while the user has the mic on.
            for out in to_asr.resample(frame):
                pending = np.concatenate([pending, out.to_ndarray()[0].astype(np.float32) / 32768])
            while len(pending) >= CHUNK_SAMPLES:
                chunk, pending = pending[:CHUNK_SAMPLES], pending[CHUNK_SAMPLES:]
                if self.capturing:
                    utterance = self.endpointer.feed(chunk)
                    if utterance is not None:
                        await self.translate(utterance)

    async def set_capturing(self, on: bool) -> None:
        was, self.capturing = self.capturing, on
        if was and not on:
            utterance = self.endpointer.flush()
            if utterance is not None:
                await self.translate(utterance)
            else:
                await self.send({"type": "idle"})

    async def translate(self, utterance: np.ndarray) -> None:
        listeners = self.listeners()
        if not listeners:
            await self.send({"type": "notice", "message": "Nobody else is in the room yet."})
            return
        for listener in listeners:
            utterance_id = uuid.uuid4().hex[:12]
            target = self.hear if self.solo else listener.hear

            async def emit(event, listener=listener):
                await listener.send(event)
                if listener is not self:  # the speaker sees what was understood
                    await self.send({**event, "audio": "", "record_id": None, "mine": True})

            async def clarify(audio, event):
                if audio:
                    self.translated.push(models.decode_audio(audio, OUT_RATE))
                await self.send(event)

            def play(audio, listener=listener):
                listener.translated.push(models.decode_audio(audio, OUT_RATE))

            await self.send({"type": "processing", "id": utterance_id})
            await self.pipeline.submit(Job(
                source=self.speak,
                target=target,
                emit=emit,
                clarify=clarify,
                play=play,
                audio=utterance,
                mode="speech" if self.solo else "conversation",
                client_id=listener.client_id,
                utterance_id=utterance_id,
            ))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for task in self._tasks:
            task.cancel()
        await self.pc.close()


class Room:
    """Two people, each hearing the other in their own language."""

    def __init__(self) -> None:
        self.members: list[Participant] = []

    async def announce(self) -> None:
        for member in self.members:
            others = [p for p in self.members if p is not member]
            await member.send({
                "type": "peer",
                "connected": bool(others),
                "speaks": others[0].speak if others else None,
            })
