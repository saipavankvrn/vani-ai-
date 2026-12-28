"""Settings. Every value from the paper is named here so it can be checked against it."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Paper Sec. III-B: four languages, twelve directional pairs.
LANGUAGES = {
    "en": {"name": "English", "native": "English"},
    "hi": {"name": "Hindi", "native": "हिन्दी"},
    "te": {"name": "Telugu", "native": "తెలుగు"},
    "ta": {"name": "Tamil", "native": "தமிழ்"},
}

# Hosted APIs. Later models in each list are used when an earlier one is out of free quota.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_URL = "https://api.groq.com/openai/v1"


def _list(name: str, default: str) -> list[str]:
    return [v.strip() for v in os.getenv(name, default).split(",") if v.strip()]


GROQ_ASR_MODELS = _list("GROQ_ASR_MODELS", "whisper-large-v3,whisper-large-v3-turbo")
GROQ_MT_MODELS = _list("GROQ_MT_MODELS", "openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b")
BACKUP_MT_URL = "https://api.mymemory.translated.net/get"

CONFIDENCE_THRESHOLD = 0.62   # Sec. III-D, Eq. 1
# Chrome's scores are not Whisper's: correct Tamil and Telugu sentences often score 0.64 to 0.70,
# so only clearly doubtful ones are held back.
BROWSER_CONFIDENCE_THRESHOLD = 0.4
CHUNK_MS = 100                # Table II
SAMPLE_RATE = 16_000          # Table II

# End-of-utterance detection over the 100 ms chunks.
END_SILENCE_MS = 900
PREROLL_MS = 300
MIN_SPEECH_MS = 300
MAX_UTTERANCE_MS = 20_000
MIN_SPEECH_RMS = 0.004

MAX_TEXT_CHARS = 2000
# Optional "My voice": IndicF5's free public demo. A free Hugging Face token raises the daily limit.
VOICE_URL = "https://ai4bharat-indicf5.hf.space/gradio_api"
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
# Not needed on localhost. A hosted copy usually needs STUN and a TURN relay.
STUN_URL = os.getenv("STUN_URL", "").strip()
TURN_URL = os.getenv("TURN_URL", "").strip()          # comma separated
TURN_USERNAME = os.getenv("TURN_USERNAME", "").strip()
TURN_PASSWORD = os.getenv("TURN_PASSWORD", "").strip()
# Protects the free API quota on a public deployment.
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()

# Sign-in codes are emailed by Neon Auth. Without it, only a developer machine can sign in.
NEON_AUTH_URL = os.getenv("NEON_AUTH_URL", "").strip().rstrip("/")
ON_HOST = bool(os.getenv("RENDER"))
DEV_LOGIN = not NEON_AUTH_URL and not ON_HOST
SESSION_DAYS = 30
# Render's free plan has no UDP, so without a TURN relay WebRTC cannot connect there.
USE_WEBRTC = bool(TURN_URL) or not ON_HOST
RING_SECONDS = 45

# Microsoft's neural voices through the open-source edge-tts library (male and female).
VOICES = {
    "en": {"female": "en-IN-NeerjaNeural", "male": "en-IN-PrabhatNeural"},
    "hi": {"female": "hi-IN-SwaraNeural", "male": "hi-IN-MadhurNeural"},
    "te": {"female": "te-IN-ShrutiNeural", "male": "te-IN-MohanNeural"},
    "ta": {"female": "ta-IN-PallaviNeural", "male": "ta-IN-ValluvarNeural"},
}

# Spoken to the speaker when confidence is below the threshold.
CLARIFY = {
    "en": "Sorry, I did not catch that clearly. Please say it again.",
    "hi": "माफ़ कीजिए, मैं ठीक से समझ नहीं पाया। कृपया दोबारा कहें।",
    "te": "క్షమించండి, నాకు స్పష్టంగా వినిపించలేదు. దయచేసి మళ్ళీ చెప్పండి.",
    "ta": "மன்னிக்கவும், எனக்கு தெளிவாகப் புரியவில்லை. தயவுசெய்து மீண்டும் சொல்லுங்கள்.",
}
