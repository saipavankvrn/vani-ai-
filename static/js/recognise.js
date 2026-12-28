// Speech recognition built into Chrome and Edge: free, with no daily limit. The browser sends the
// audio to its maker (Google, for Chrome) and gets the words back.
const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
const LOCALES = { en: "en-IN", hi: "hi-IN", ta: "ta-IN", te: "te-IN" };
const PAUSE_MS = 1300;      // this much quiet ends a sentence
const LONG_CHARS = 220;     // send a long run of speech without waiting for a pause
const STUCK_MS = 60000;     // Chrome sometimes stops without saying so
let unavailable = false;    // remembered for this visit

export const canRecognise = () => Boolean(Recognition) && !unavailable;

export class Recogniser {
  constructor(language, { onSentence, onHearing, onInterim, onNothing, onFail }) {
    Object.assign(this, { language, onSentence, onHearing, onInterim, onNothing, onFail });
    this.wanted = false;
    this.session = null;
    this.parts = [];        // finished phrases of the sentence being spoken
    this.interim = "";
    this.failures = 0;
    this.sent = 0;
  }

  start() {
    if (this.wanted) return;
    this.wanted = true;
    this.sent = 0;
    if (!this.session) this.begin();
    this.watchdog = setInterval(() => {
      if (this.wanted && performance.now() - this.seen > STUCK_MS) { this.drop(); this.begin(); }
    }, 5000);
  }

  // Stop listening but keep what was said.
  stop() {
    if (!this.wanted) return;
    this.wanted = false;
    clearInterval(this.watchdog);
    if (this.session) this.session.stop(); // the last words arrive, then onend sends them
    else this.finish();
  }

  // Stop listening and throw away anything half heard (our own loudspeaker is about to talk).
  abort() {
    this.wanted = false;
    clearInterval(this.watchdog);
    clearTimeout(this.restart);
    this.drop();
    this.parts.length = 0;
    this.interim = "";
    this.hearing(false);
  }

  drop() {
    const session = this.session;
    this.session = null;
    if (!session) return;
    session.onresult = session.onerror = session.onend = session.onstart = null;
    session.abort();
  }

  begin() {
    clearTimeout(this.restart);
    if (!this.wanted || this.session) return;
    const session = new Recognition();
    Object.assign(session, { lang: LOCALES[this.language], continuous: true, interimResults: true });
    let delay = 100;
    session.onstart = () => { this.seen = performance.now(); };
    session.onresult = (event) => {
      this.seen = performance.now();
      this.failures = 0;
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const { transcript, confidence } = event.results[i][0];
        if (!event.results[i].isFinal) interim += transcript;
        else if (transcript.trim()) this.parts.push({ text: transcript.trim(), confidence });
      }
      this.interim = interim.trim();
      const heard = [...this.parts.map((p) => p.text), this.interim].join(" ").trim();
      this.hearing(Boolean(heard));
      if (heard) this.onInterim(heard);
      clearTimeout(this.pause);
      if (heard.length > LONG_CHARS && !this.interim) this.flush();
      else this.pause = setTimeout(() => this.flush(), this.interim ? PAUSE_MS * 3 : PAUSE_MS);
    };
    session.onerror = ({ error }) => {
      if (["not-allowed", "service-not-allowed", "language-not-supported", "audio-capture"].includes(error)) {
        this.fail();
      } else if (error === "network" || error === "aborted") {
        delay = 1500;
        if (++this.failures >= 4) this.fail();
      }
    };
    session.onend = () => {
      this.session = null;
      if (this.wanted) this.restart = setTimeout(() => this.begin(), delay); // Chrome stops on its own
      else this.finish();
    };
    this.session = session;
    this.seen = performance.now();
    try {
      session.start();
    } catch {
      this.session = null;
      this.restart = setTimeout(() => this.begin(), 1000);
    }
  }

  finish() {
    this.flush();
    if (!this.sent) this.onNothing();
  }

  flush() {
    clearTimeout(this.pause);
    // Words Chrome never finalised still count.
    const parts = this.parts.length || !this.interim ? this.parts : [{ text: this.interim, confidence: 0 }];
    const text = parts.map((p) => p.text).join(" ").trim();
    const scores = parts.map((p) => p.confidence).filter((c) => c > 0); // 0 means "not given"
    this.parts = [];
    this.interim = "";
    this.hearing(false);
    if (!text) return;
    this.sent += 1;
    this.onSentence(text, scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : 0);
  }

  hearing(on) {
    if (on !== this.isHearing) {
      this.isHearing = on;
      this.onHearing(on);
    }
  }

  fail() {
    unavailable = true;
    this.abort();
    this.onFail();
  }
}
