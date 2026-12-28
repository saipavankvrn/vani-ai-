"""Optional: speak Hindi, Telugu and Tamil translations in the user's own voice.

Uses AI4Bharat's IndicF5 through its free public demo on Hugging Face. This goes beyond the
paper, which only uses gTTS. The free GPU allowance is small (a few requests a day), so every
caller must be ready to fall back to the standard voice.

The voice sample is kept in memory only, for two hours at most, and never written to the database.
"""
import difflib
import io
import json
import time
import unicodedata
import wave

import av
import httpx
import numpy as np

from . import config, models

# IndicF5 has no English. A sample in English was tried and leaked stray words into the output.
SAMPLES = {
    "te": "ఈ రోజు వాతావరణం చాలా బాగుంది. సాయంత్రం తోటలో నడవడం నాకు ఇష్టం.",
    "hi": "आज मौसम बहुत अच्छा है। शाम को बगीचे में टहलना मुझे पसंद है।",
    "ta": "இன்று வானிலை மிகவும் நன்றாக உள்ளது. மாலையில் தோட்டத்தில் நடப்பது எனக்குப் பிடிக்கும்.",
}
RATE = 24_000
MIN_SECONDS, MAX_SECONDS = 3, 12   # IndicF5 cuts longer samples, which breaks the transcript
MAX_UPLOAD = 2_000_000
TTL = 2 * 3600
MAX_VOICES = 50

_voices: dict[str, tuple[float, bytes, str]] = {}  # client id -> (saved at, WAV, its words)


def get(client_id: str) -> tuple[bytes, str] | None:
    entry = _voices.get(client_id)
    if not entry or time.monotonic() - entry[0] > TTL:
        _voices.pop(client_id, None)
        return None
    return entry[1], entry[2]


def put(client_id: str, sample: bytes, words: str) -> None:
    _voices.pop(client_id, None)
    while len(_voices) >= MAX_VOICES:
        _voices.pop(next(iter(_voices)))  # oldest first
    _voices[client_id] = (time.monotonic(), sample, words)


def remove(client_id: str) -> None:
    _voices.pop(client_id, None)


def _wav(pcm: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(pcm.astype("<i2").tobytes())
    return buffer.getvalue()


def prepare(recording: bytes) -> tuple[bytes, np.ndarray]:
    """Trim silence and check the length. Returns (WAV, 16 kHz float32 for transcription)."""
    try:
        pcm = models.decode_audio(recording, RATE)
    except Exception as exc:
        raise models.ServiceError("That recording could not be read. Record it again.") from exc
    frame = RATE // 50
    frames = pcm[: len(pcm) // frame * frame].reshape(-1, frame).astype(np.float32) / 32768
    loud = np.nonzero(np.sqrt((frames ** 2).mean(axis=1)) > 0.01)[0]
    if not len(loud):
        raise models.ServiceError("The recording is silent. Check your microphone.")
    start, end = max(loud[0] - 5, 0), min(loud[-1] + 10, len(frames))
    pcm = pcm[start * frame : end * frame]
    seconds = len(pcm) / RATE
    if not MIN_SECONDS <= seconds <= MAX_SECONDS:
        raise models.ServiceError(
            f"The recording was {seconds:.0f} seconds. Read the sentence once, "
            f"in {MIN_SECONDS} to {MAX_SECONDS} seconds.")
    sample = _wav(pcm)
    return sample, models.decode_audio(sample, config.SAMPLE_RATE).astype(np.float32) / 32768


def matches(heard: str, expected: str) -> bool:
    """Cloning needs the words to match the sound, so check the sentence was actually read."""
    def letters(text: str) -> str:
        return "".join(c for c in text if unicodedata.category(c)[0] in "LMN")

    return difflib.SequenceMatcher(None, letters(heard), letters(expected), autojunk=False).ratio() >= 0.6


def _to_mp3(audio: bytes) -> bytes:
    pcm = models.decode_audio(audio, RATE)
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp3") as out:
        stream = out.add_stream("libmp3lame", rate=RATE)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = RATE
        out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    return buffer.getvalue()


def clone(text: str, sample: bytes, words: str, timeout: float = 45) -> bytes:
    """Say `text` in the sampled voice. Returns MP3, or raises on any failure."""
    deadline = time.monotonic() + timeout
    headers = {"Authorization": f"Bearer {config.HF_TOKEN}"} if config.HF_TOKEN else {}
    with httpx.Client(base_url=config.VOICE_URL, headers=headers, timeout=timeout) as http:
        upload = http.post("/upload", files={"files": ("sample.wav", sample, "audio/wav")})
        upload.raise_for_status()
        reference = {"path": upload.json()[0], "meta": {"_type": "gradio.FileData"}}
        call = http.post("/call/synthesize_speech", json={"data": [text, reference, words]})
        call.raise_for_status()
        event = ""
        with http.stream("GET", f"/call/synthesize_speech/{call.json()['event_id']}") as stream:
            for line in stream.iter_lines():
                if time.monotonic() > deadline:
                    raise TimeoutError("The voice service took too long.")
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:") and event == "error":
                    raise RuntimeError(f"The voice service refused: {line[5:].strip()[:200]}")
                elif line.startswith("data:") and event == "complete":
                    path = json.loads(line[5:])[0]["path"]
                    break
            else:
                raise RuntimeError("The voice service closed without audio.")
        audio = http.get(f"/file={path}")
        audio.raise_for_status()
    return _to_mp3(audio.content)
