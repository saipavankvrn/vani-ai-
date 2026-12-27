"""Real-service check of all 12 directions and all 4 languages of speech recognition.

Speech is produced with gTTS, so this proves the chain works; it is NOT the paper's
FLEURS benchmark and its error rates will look better than real human speech.

Run:  python -m tests.e2e_models
"""
import json
import logging
import re
import statistics
import time
import unicodedata

import numpy as np

from app import config, models

logging.basicConfig(level=logging.WARNING)

SENTENCES = {
    "en": "Good morning. Today the weather is very nice. I am going to the market to buy vegetables.",
    "hi": "नमस्ते। आज मौसम बहुत अच्छा है। मैं सब्जी खरीदने बाज़ार जा रहा हूँ।",
    "te": "నమస్కారం. ఈ రోజు వాతావరణం చాలా బాగుంది. నేను కూరగాయలు కొనడానికి మార్కెట్‌కు వెళ్తున్నాను.",
    "ta": "வணக்கம். இன்று வானிலை மிகவும் நன்றாக உள்ளது. நான் காய்கறி வாங்க சந்தைக்குச் செல்கிறேன்.",
}
SCRIPT = {"en": "LATIN", "hi": "DEVANAGARI", "te": "TELUGU", "ta": "TAMIL"}


def words(text):
    # Keep combining marks: Indic vowel signs are part of the word.
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " "
                   for c in text.lower().replace("\u200c", "")).split()


def error_rate(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1] / max(len(ref), 1)


def in_script(text, lang):
    letters = [c for c in text if c.isalpha()]
    hits = sum(unicodedata.name(c, "").startswith(SCRIPT[lang]) for c in letters)
    return hits / max(len(letters), 1)


PACE = 6.5  # seconds; the free plan allows about 10 requests a minute


def main():
    asr, mt = models.SpeechRecognizer(), models.Translator()
    failures, report = [], {"asr": {}, "mt": {}}

    print("Speech recognition (gTTS voice)")
    for lang, sentence in SENTENCES.items():
        pcm = models.decode_audio(models.synthesize(sentence, lang), config.SAMPLE_RATE)
        audio = pcm.astype(np.float32) / 32768
        time.sleep(PACE)
        t = time.perf_counter()
        text, confidence = asr.transcribe(audio, lang)
        took = time.perf_counter() - t
        wer = error_rate(words(sentence), words(text))
        cer = error_rate(list("".join(words(sentence))), list("".join(words(text))))
        report["asr"][lang] = {"wer": wer, "cer": cer, "confidence": confidence, "seconds": took}
        print(f"  {lang}: WER {wer:5.1%}  CER {cer:5.1%}  conf {confidence:.2f}  "
              f"{took:.2f}s for {len(audio) / 16000:.1f}s audio\n      {text}")
        if cer > 0.25 or confidence < config.CONFIDENCE_THRESHOLD:
            failures.append(f"ASR {lang}: CER {cer:.0%}, confidence {confidence:.2f}")

    print("\nTranslation, all 12 directions")
    for source, sentence in SENTENCES.items():
        for target in SENTENCES:
            if source == target:
                continue
            time.sleep(PACE)
            t = time.perf_counter()
            out = mt.translate(sentence, source, target)
            took = time.perf_counter() - t
            share = in_script(out, target)
            report["mt"][f"{source}-{target}"] = {"seconds": took, "output": out}
            print(f"  {source}->{target}  {took:.2f}s  {out}")
            if share < 0.9 or len(out) < 0.3 * len(sentence):
                failures.append(f"MT {source}->{target}: script {share:.0%}, {len(out)} chars")

    print("\nSpeech synthesis")
    for lang in SENTENCES:
        t = time.perf_counter()
        data = models.synthesize(SENTENCES[lang], lang)
        seconds = len(models.decode_audio(data, 16000)) / 16000
        print(f"  {lang}: {len(data)} bytes, {seconds:.1f}s of audio, {time.perf_counter() - t:.2f}s")
        if seconds < 2:
            failures.append(f"TTS {lang}: only {seconds:.1f}s of audio")

    silence = asr.transcribe(np.zeros(16000 * 3, dtype=np.float32), "en")
    noise = asr.transcribe(np.random.default_rng(0).normal(0, 0.05, 48000).astype(np.float32), "en")
    print(f"\nsilence -> {silence}\nnoise   -> {noise}")
    for name, (text, confidence) in (("silence", silence), ("noise", noise)):
        if text and confidence >= config.CONFIDENCE_THRESHOLD:
            failures.append(f"{name} was accepted as speech: {text!r}")

    print("\nBackup translator")
    for target in ("hi", "te", "ta"):
        out = mt._backup(SENTENCES["en"], "en", target)
        print(f"  en->{target}  {out}")
        if in_script(out, target) < 0.9:
            failures.append(f"backup en->{target} is not in the right script")

    mt_times = [v["seconds"] for v in report["mt"].values()]
    print(f"\nmedian translation time {statistics.median(mt_times):.2f}s (3 sentences)")
    report["failures"] = failures
    (config.ROOT / "tests" / "last_model_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nPASS" if not failures else "\nFAILURES:\n  " + "\n  ".join(failures))
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
