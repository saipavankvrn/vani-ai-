# Vaani: translated voice calls

Call another person by their Vaani ID and speak your own language; they hear it in theirs.
English, Hindi, Telugu and Tamil, in all twelve directions. Built on the method in *"A Dual-Path
WebRTC Framework for Real-Time Speech-to-Speech Translation Across High-Resource and Dravidian
Languages"*.

No models are downloaded and no GPU is needed: speech recognition, translation, voices and the
sign-in emails all come from free hosted services.

## Using it

1. Sign in with your email and the code sent to it.
2. Choose your name, your language, and a male or female voice (or let it detect this from your voice).
3. Share your 8-digit ID, or type someone's ID and press **Call**. They need to have Vaani open.
4. Talk, and pause after each sentence. Both sides see captions in both languages.

Without headphones you take turns: a translation waits until you finish your sentence, and your
microphone is off while it plays, so the app never hears itself. Press **Headphones** to talk at
any time. A sentence that was not clear is mentioned on screen only, never spoken.

**Translate** lets you try it alone by speaking or typing, **History** keeps what you heard with a
1 to 5 rating, and **You** changes your name, language and voice.

## Run it on your PC

1. Copy `.env.example` to `.env` and fill in `GROQ_API_KEY` (free, from
   https://console.groq.com/keys) and `DATABASE_URL` (Neon). Leave the STUN and TURN lines empty.
   Without `NEON_AUTH_URL` the sign-in code is printed in the server window.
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
| `NEON_AUTH_URL` | the Auth URL, after turning Auth on in the Neon project |
| `STUN_URL` | `stun:stun.l.google.com:19302` |
| `TURN_URL`, `TURN_USERNAME`, `TURN_PASSWORD` | optional, from a TURN service |

**Live speech on a host.** WebRTC needs UDP, which many free hosts block. On Render without a TURN
relay the app sends the audio over the web connection (WebSocket) instead. No extra account is
needed. Add a TURN relay (the `TURN_` variables) if you want real WebRTC there.

Run one instance only: who is online and the calls in progress are held in memory. A free Render
service sleeps after 15 minutes without visitors, so open it a minute before a demonstration.

## Voices

Translations are spoken with Microsoft's Indian neural voices, male and female for each language,
through the open-source [edge-tts](https://github.com/rany2/edge-tts) library. The voices are free
to use this way but are not open source, and the interface is unofficial. If it fails, gTTS speaks
instead (female only) and the app says the male voice is unavailable.

### Male or female, and my own voice

With voice set to **Match my voice automatically**, a male speaker is translated into a male voice
and a female speaker into a female one, judged from the pitch of their speech. Under **You**, you
can also record one sentence in your language. It is kept with your account **until you remove it
or record a new one**, and then decides male or female on every device. Android phones send no audio
during a call, so there the recording (or choosing Male or Female) is needed.

A Telugu, Hindi or Tamil recording is also used to speak those three languages in a **copy of your
voice**, through the free [IndicF5 demo](https://huggingface.co/spaces/ai4bharat/IndicF5). It allows
only about 2 minutes of GPU time a day without an account and 5 with a free one (`HF_TOKEN`): a few
sentences, after which the matching standard voice is used. English is never copied.

## Who does what, and the free limits

**Recognising speech.** In Chrome and Edge the browser's own recognition is used. It is free with no
daily limit, and the browser sends the audio to its maker (Google for Chrome, Microsoft for Edge)
to turn it into text. Browsers without it (and same-language calls on Android) use Whisper on Groq.

**Translating.** Groq's open models, then, when their daily limit is used up, the translator built
into desktop Chrome, then MyMemory (about 5,000 characters a day). A new free Groq account can be
as low as **100 requests a day per model**, so three models give about **300 translated sentences a
day**, roughly one hour of turn-taking conversation on phones. Check your account's limits page, and
do not spend them on testing just before a demonstration.

## Accuracy

Measured on 8 real recordings per language from FLEURS (share of characters recognised wrongly;
lower is better). Small sample, not a benchmark.

| Language | Chrome recognition | Whisper large-v3 |
|---|---|---|
| Telugu | 12% | 32% |
| Tamil | 19% | 13% |
| Hindi | 20% (one clip got nothing) | 13% |
| English | 24% (at normal loudness) | 1% |

Sign-in emails come from Neon Auth's shared sender (`auth@mail.myneon.app`), which is meant for
testing and small projects and is rate-limited. Check the spam folder.

## How it follows the paper

| Paper | Here |
|---|---|
| getUserMedia with echo cancellation, noise suppression, gain control | `static/js/ui.js` |
| One WebRTC peer connection carrying original and translated voice | `app/rtc.py` |
| 100 ms chunk tap, 16 kHz mono | `app/rtc.py` |
| Whisper large-v3 | Groq API, `app/models.py` |
| Confidence C = exp(mean log p), threshold 0.62, clarification prompt | `app/models.py`, `app/pipeline.py` |
| gTTS | backup voice in `app/models.py` |
| ASR, MT, TTS concurrent with bounded queues | `app/pipeline.py` |
| WebSocket signaling | `/ws` in `app/main.py` |
| Stage-wise latency | shown under every translation |
| 5-point user rating | History list |

### Where it differs (say this in your report)

- **Translation does not use NLLB-200.** No free service hosts it. A language model on Groq
  (`openai/gpt-oss-120b`) does the translation, with MyMemory as backup. The paper's
  translation scores (spBLEU) therefore do not describe this app.
- **Chrome and Edge recognise speech themselves.** The paper uses Whisper large-v3; its free daily
  limit is too small for a real conversation and it is much weaker on Telugu, so it is now the
  fallback. The browser's recogniser is not open source.
- **Utterances, not single 100 ms chunks, go to Whisper.** A tenth of a second holds less than a
  syllable. Chunks are collected until a 0.7 s pause (20 s maximum).
- **WebRTC ends at the server, not browser to browser**, because the server adds the translated
  track. The original voice is forwarded unprocessed (re-encoded with Opus on the way).
- **Where WebRTC is blocked, audio goes over a WebSocket instead**, which the paper does not do.
- **Male and female neural voices replace gTTS**, which has one female voice. Accounts, calling by ID
  and the copy of your own voice are also additions.
- **The paper's latency and accuracy figures are not reproduced.**

## Privacy

Audio is sent to Groq for recognition; text goes to Groq (translation), Microsoft (voice) and, as
backups, Google and MyMemory. The database keeps your email, name, language and voice choice, who
called whom and for how long, and the text of translations with your ratings. The only audio it
keeps is the voice sentence you choose to record, until you remove it.
Other users see only your name, language and ID, never your email. Anyone with an email address can
sign up to a hosted copy and use its free quota.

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
