"""Sec. III-G: ASR, MT and TTS run concurrently, joined by bounded queues."""
import asyncio
import base64
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import numpy as np

from . import config, models, voice

log = logging.getLogger("pipeline")
QUEUE_SIZE = 8

Emit = Callable[[dict], Awaitable[None]]


@dataclass
class Job:
    source: str
    target: str
    emit: Emit                                  # progress events for the listener
    audio: np.ndarray | None = None             # speech input (16 kHz float32)
    text: str = ""                              # text input, or the transcript
    mode: str = "speech"
    client_id: str = ""
    voice_id: str = ""                          # whose voice to use, if not client_id
    gender: str = "female"                      # the speaker's, so the translation matches
    utterance_id: str = ""
    spoken: bool = False                        # text is speech already recognised by the browser
    backup: str = ""                            # the browser's own translation, if it has one
    context: list = field(default_factory=list)  # earlier sentences: (who, text)
    play: Callable[[bytes], None] | None = None          # translated WebRTC track
    clarify: Callable[[dict], Awaitable[None]] | None = None  # back to the speaker
    started: float = field(default_factory=time.perf_counter)
    timings: dict = field(default_factory=dict)
    confidence: float | None = None
    translation: str = ""
    warning: str = ""
    done: asyncio.Future | None = None


class Pipeline:
    def __init__(self, store) -> None:
        self.store = store
        self.asr: models.SpeechRecognizer | None = None
        self.mt: models.Translator | None = None
        self.ready = asyncio.Event()
        self.error = ""
        self.clone_after = 0.0  # no copying of voices before this time (the free allowance ran out)
        self._tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        self.asr_q: asyncio.Queue[Job] = asyncio.Queue(QUEUE_SIZE)
        self.mt_q: asyncio.Queue[Job] = asyncio.Queue(QUEUE_SIZE)
        self.tts_q: asyncio.Queue[Job] = asyncio.Queue(QUEUE_SIZE)
        # One thread per stage so a slow stage never blocks the other two.
        self._threads = {n: ThreadPoolExecutor(1, n) for n in ("asr", "mt", "tts")}
        self._tasks = [
            asyncio.create_task(self._worker(self.asr_q, self._asr_stage)),
            asyncio.create_task(self._worker(self.mt_q, self._mt_stage)),
            asyncio.create_task(self._worker(self.tts_q, self._tts_stage)),
            asyncio.create_task(self._load()),
        ]

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        for pool in self._threads.values():
            pool.shutdown(wait=False, cancel_futures=True)

    async def _load(self) -> None:
        self.mt = models.Translator()
        self.asr = models.SpeechRecognizer()
        if not config.GROQ_API_KEY:
            self.error = "Add GROQ_API_KEY to the server settings."
        self.ready.set()

    async def _run(self, stage: str, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self._threads[stage], fn, *args)

    async def submit(self, job: Job) -> asyncio.Future:
        """Queue a job; a full queue makes the caller wait (back-pressure)."""
        job.done = asyncio.get_running_loop().create_future()
        await (self.asr_q if job.audio is not None or job.spoken else self.mt_q).put(job)
        return job.done

    async def _worker(self, queue: asyncio.Queue, stage) -> None:
        while True:
            job = await queue.get()
            try:
                await self.ready.wait()
                await stage(job)
            except models.ServiceError as exc:
                await self._finish(job, {"type": "error", "message": str(exc)})
            except Exception:
                log.exception("Pipeline stage failed")
                await self._finish(job, {"type": "error", "message": "Something went wrong. Try again."})

    async def _finish(self, job: Job, event: dict) -> None:
        event.setdefault("id", job.utterance_id)
        try:
            await job.emit(event)
        except Exception:
            log.debug("Listener went away", exc_info=True)
        if job.done and not job.done.done():
            job.done.set_result(event)

    async def _asr_stage(self, job: Job) -> None:
        threshold = config.BROWSER_CONFIDENCE_THRESHOLD
        if job.audio is not None:
            start = time.perf_counter()
            job.text, job.confidence = await self._run("asr", self.asr.transcribe, job.audio, job.source)
            job.timings["asr_ms"] = _ms(start)
            threshold = config.CONFIDENCE_THRESHOLD
        doubtful = job.confidence is not None and job.confidence < threshold
        # What happened to each sentence, never the words.
        log.info("sentence %s %s>%s by %s confidence=%s: %s", job.mode, job.source, job.target,
                 "browser" if job.audio is None else "server",
                 "-" if job.confidence is None else f"{job.confidence:.2f}",
                 "nothing recognised" if not job.text else "asked to repeat" if doubtful else "translating")
        if not job.text:
            await self._finish(job, {"type": "no_speech"})
            return
        if doubtful:
            await self._clarify(job)
            return
        await job.emit(
            {
                "type": "transcript",
                "id": job.utterance_id,
                "text": job.text,
                "confidence": None if job.confidence is None else round(job.confidence, 3),
                "source": job.source,
                "target": job.target,
            }
        )
        await self.mt_q.put(job)

    async def _clarify(self, job: Job) -> None:
        """Ask on screen only. A spoken prompt gets picked up by the microphone and repeats for ever."""
        event = {
            "type": "clarify",
            "id": job.utterance_id,
            "heard": job.text,
            "confidence": round(job.confidence, 3),
            "message": config.CLARIFY[job.source],
        }
        if job.clarify:
            await job.clarify(event)
        if job.done and not job.done.done():
            job.done.set_result(event)

    async def _mt_stage(self, job: Job) -> None:
        start = time.perf_counter()
        job.translation = await self._run("mt", self.mt.translate, job.text, job.source, job.target,
                                          job.context, job.audio is not None or job.spoken,
                                          job.backup)
        job.timings["mt_ms"] = _ms(start)
        if getattr(self.mt, "used_backup", False):
            job.warning = "Translated by the backup service, which is less accurate. Check the text."
        await job.emit(
            {
                "type": "translation",
                "id": job.utterance_id,
                "text": job.text,
                "translation": job.translation,
                "source": job.source,
                "target": job.target,
            }
        )
        await self.tts_q.put(job)

    async def _tts_stage(self, job: Job) -> None:
        start = time.perf_counter()
        audio, warning, spoken_as = b"", job.warning, "standard"
        same = job.mode == "call" and job.source == job.target  # the listener hears the real voice
        saved = None
        if job.target in voice.CLONE_LANGUAGES and not same:
            try:
                saved = await asyncio.to_thread(self.store.voice, job.voice_id or job.client_id)
            except Exception:
                log.warning("Could not load the saved voice", exc_info=True)
        if saved and saved["language"] in voice.CLONE_LANGUAGES:
            if time.monotonic() >= self.clone_after:
                try:
                    audio = await self._run("tts", voice.clone, job.translation, saved["sample"], saved["words"])
                    spoken_as = "own"
                except Exception as exc:
                    log.warning("Voice cloning failed: %s", exc)
                    self.clone_after = time.monotonic() + 300  # do not make every sentence wait
            if not audio:
                warning = (f"{warning} The copied voice is not available right now (free daily limit "
                           "or busy service), so this is the standard voice.").strip()
        if not audio and not same:
            try:
                audio = await self._run("tts", models.neural_speech, job.translation, job.target, job.gender)
            except Exception:
                log.warning("edge-tts failed; using gTTS", exc_info=True)
        if not audio and not same:
            try:
                audio = await self._run("tts", models.synthesize, job.translation, job.target)
                if job.gender == "male":  # gTTS has female voices only
                    warning = f"{warning} The male voice is unavailable right now.".strip()
            except Exception:
                log.warning("gTTS failed", exc_info=True)
                warning = f"{warning} Audio could not be generated.".strip()
        job.timings["tts_ms"] = _ms(start)
        job.timings["total_ms"] = _ms(job.started)
        if audio and job.play:
            job.play(audio)

        record_id = None
        try:
            record_id = await asyncio.to_thread(
                self.store.add,
                client_id=job.client_id,
                mode=job.mode,
                source=job.source,
                target=job.target,
                source_text=job.text,
                translated_text=job.translation,
                confidence=job.confidence,
                timings=job.timings,
            )
        except Exception:
            log.warning("Could not save to the database", exc_info=True)

        await self._finish(
            job,
            {
                "type": "result",
                "record_id": record_id,
                "text": job.text,
                "translation": job.translation,
                "source": job.source,
                "target": job.target,
                "confidence": None if job.confidence is None else round(job.confidence, 3),
                "timings": job.timings,
                "audio": base64.b64encode(audio).decode() if audio else "",
                "warning": warning,
                "voice": spoken_as,
                "gender": job.gender,
            },
        )


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)
