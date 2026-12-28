# Vaani: speech-to-speech translator

English, Hindi, Telugu and Tamil, in all twelve directions. Speak (or type), then read the
transcript and hear the translation. Built on the method in *"A Dual-Path WebRTC Framework for
Real-Time Speech-to-Speech Translation Across High-Resource and Dravidian Languages"*.

No models are downloaded and no GPU is needed: speech recognition, translation and voice all
come from free hosted services.

## Run it on your PC

1. Copy `.env.example` to `.env` and fill in `GROQ_API_KEY` (free, from
   https://console.groq.com/keys) and `DATABASE_URL` (Neon). Leave the STUN and TURN lines empty.
2. First time only:

```powershell
python -m venv .venv
```
```powershell
.\.venv\Scripts\pip install -r requirements.txt
```

3. Start it, then open http://localhost:8000:

```powershell
.\run.ps1
```

## Host it

The `Dockerfile` runs on any container host (for example Render's free web service).

1. Push this folder to a GitHub repository. `.env` is ignored by git; never commit it.
2. Create a web service from the repository, using the Dockerfile.
3. Add these environment variables in the host's dashboard:

| Variable | Value |
|---|---|
| `GROQ_API_KEY` | your Groq key |
| `DATABASE_URL` | your Neon string |
| `STUN_URL` | `stun:stun.l.google.com:19302` |
| `TURN_URL`, `TURN_USERNAME`, `TURN_PASSWORD` | optional, from a TURN service |

**Live speech on a host.** WebRTC needs UDP, which many free hosts block. When it cannot connect,
the app sends the audio over the web connection (WebSocket) instead and says so on screen. No
extra account is needed. Add a TURN relay (the `TURN_` variables) if you want real WebRTC there.

Run one instance only: conversation rooms are held in memory.

## Use my own voice (optional)

Open **Use my own voice** on the page, tick the consent box and read the sentence shown in Telugu,
Hindi or Tamil. For two hours, translations into those three languages are spoken in a copy of your
voice. English keeps the standard voice.

This uses the free [IndicF5 demo](https://huggingface.co/spaces/ai4bharat/IndicF5), which allows
only about 2 minutes of GPU time a day without an account and 5 with a free one. That is a few
sentences. When it runs out the app says so and uses the standard voice. To get the larger limit,
create a read token on Hugging Face and set `HF_TOKEN` (in `.env`, and in Render's Environment page).

## Free-plan limits

Groq's free plan is small (about 10 requests a minute and 100 a day per model; check your
account's limits page). The app moves to a second model when one runs out, and translation then
falls back to MyMemory (about 5,000 characters a day). So expect roughly 200 spoken sentences a day. Each browser
address is also limited to 20 requests a minute (`RATE_LIMIT_PER_MINUTE`).

gTTS is an unofficial, free interface to Google's voice. It can be slowed or blocked,
especially from cloud servers.

## What you can do

| Tab | What happens |
|---|---|
| Speak | Read the passage shown (or say anything). Each pause sends that part for translation. |
| Type | Type or paste up to 2000 characters; get the translation and its audio. |
| Two-person talk | Two people join one room code. Each hears the other's real voice and the translation. |

## How it follows the paper

| Paper | Here |
|---|---|
| getUserMedia with echo cancellation, noise suppression, gain control | `static/app.js` |
| One WebRTC peer connection carrying original and translated voice | `app/rtc.py` |
| 100 ms chunk tap, 16 kHz mono | `app/rtc.py` |
| Whisper large-v3 | Groq API, `app/models.py` |
| Confidence C = exp(mean log p), threshold 0.62, clarification prompt | `app/models.py`, `app/pipeline.py` |
| gTTS | `app/models.py` |
| ASR, MT, TTS concurrent with bounded queues | `app/pipeline.py` |
| WebSocket signaling | `/ws` in `app/main.py` |
| Stage-wise latency | shown under every translation |
| 5-point user rating | History list |

### Where it differs (say this in your report)

- **Translation does not use NLLB-200.** No free service hosts it. A language model on Groq
  (`openai/gpt-oss-120b`) does the translation, with MyMemory as backup. The paper's
  translation scores (spBLEU) therefore do not describe this app.
- **Utterances, not single 100 ms chunks, go to Whisper.** A tenth of a second holds less than a
  syllable. Chunks are collected until a 0.7 s pause (20 s maximum).
- **WebRTC ends at the server, not browser to browser**, because the server adds the translated
  track. The original voice is forwarded unprocessed (re-encoded with Opus on the way).
- **Where WebRTC is blocked, audio goes over a WebSocket instead**, which the paper does not do.
- **"Use my own voice" is an addition.** The paper only uses gTTS.
- **The paper's latency and accuracy figures are not reproduced.**

## Privacy

Audio is sent to Groq for recognition and text to Groq, Google (voice) and MyMemory (backup). The database keeps text,
language, confidence, timings and your 1-5 rating, never audio. If you use your own voice, the
sample and the translated text go to Hugging Face, and the sample stays in the server's memory for
up to two hours. There are no user accounts:
anyone who has the address of a hosted copy can use it and spend your quota.

## Tests

```powershell
.\.venv\Scripts\pip install -r requirements-dev.txt
```
```powershell
.\.venv\Scripts\python -m pytest tests/test_units.py
```

These two use real API quota. The second needs the server running:

```powershell
.\.venv\Scripts\python -m tests.e2e_models
```
```powershell
.\.venv\Scripts\python -m tests.e2e_webrtc
```
