// Ringing, answering and the call screen.
import { Media, prepareTranslator } from "./media.js";
import { $, LETTERS, clock, el, groupId, languageName, openMic, socketUrl, state } from "./ui.js";

let line = null;       // the socket that keeps us reachable
let call = null;       // {id, peer, phase, stream, media, timer, seconds}
let retry = 1000;
let ringer = null;
let onChange = () => {}; // refresh recent calls

export function startLine(refresh) {
  onChange = refresh;
  connectLine();
  setInterval(() => send({ type: "ping" }), 25000);
}

function connectLine() {
  line = new WebSocket(socketUrl("/ws/line"));
  line.onopen = () => {
    retry = 1000;
    setLineStatus(true, "Ready for calls");
    onChange();
  };
  line.onmessage = ({ data }) => receive(JSON.parse(data));
  line.onclose = (event) => {
    if (call) finish("The connection was lost");
    if (event.code === 4401) return location.reload();
    setLineStatus(false, "Reconnecting…");
    setTimeout(connectLine, retry);
    retry = Math.min(retry * 2, 15000);
  };
}

function setLineStatus(on, text) {
  $("line-status").dataset.state = on ? "on" : "off";
  $("line-status").textContent = text;
}

function send(message) {
  if (line?.readyState === WebSocket.OPEN) line.send(JSON.stringify(message));
}

export async function dial(userId) {
  if (call) return;
  $("dial-message").textContent = "";
  if (line?.readyState !== WebSocket.OPEN) {
    $("dial-message").textContent = "Not connected yet. Wait a moment and try again.";
    return;
  }
  call = { phase: "dialling" };
  try {
    call.stream = await openMic(); // ask before ringing anyone
  } catch (error) {
    call = null;
    $("dial-message").textContent = error.message;
    return;
  }
  send({ type: "call", to: userId });
}

function receive(message) {
  if (message.type === "ringing" && call?.phase === "dialling") {
    Object.assign(call, { id: message.call_id, peer: message.peer, phase: "ringing" });
    show();
    setStatus("Ringing…", true);
    startRinging([440, 480], 3000);
  } else if (message.type === "incoming") {
    if (call) return send({ type: "hangup", call_id: message.call_id });
    call = { id: message.call_id, peer: message.peer, phase: "incoming" };
    show();
    setStatus("is calling you", true);
    $("call-status").textContent = `${message.peer.name} is calling you`;
    startRinging([523, 659, 784], 1800);
    announce(message.peer.name);
    $("accept").focus();
  } else if (message.type === "connected" && call?.id === message.call_id) {
    call.peer = message.peer;
    connect();
  } else if (message.type === "call_failed") {
    finish(null);
    $("dial-message").textContent = message.message;
    onChange();
  } else if (message.type === "ended" && call?.id === message.call_id) {
    const reasons = {
      declined: "Call declined", missed: "No answer", cancelled: "Caller hung up", hangup: "Call ended",
      lost: "The other person's connection dropped", elsewhere: "Answered on another device", gone: "That call has ended",
    };
    finish(reasons[message.reason] || "Call ended");
  } else if (message.type === "peer_muted" && call?.id === message.call_id) {
    $("call-peer-info").textContent = `${languageName(call.peer.language)}${message.on ? " · muted" : ""}`;
  }
}

async function accept() {
  if (call?.phase !== "incoming") return;
  stopRinging();
  const current = call;
  current.phase = "answering";
  prepareTranslator(state.me.language, current.peer.language);
  $("incoming-controls").hidden = true;
  setStatus("Connecting…", true);
  try {
    current.stream = await openMic();
  } catch (error) {
    if (call !== current) return;
    current.phase = "incoming";
    $("incoming-controls").hidden = false;
    $("call-notice").textContent = error.message;
    return;
  }
  if (call !== current) return current.stream.getTracks().forEach((t) => t.stop());
  send({ type: "accept", call_id: current.id });
}

async function connect() {
  const current = call;
  stopRinging();
  current.phase = "connecting";
  prepareTranslator(state.me.language, current.peer.language); // caller: works if already downloaded
  show();
  setStatus("Connecting…", true);
  try {
    const media = await Media.open({
      join: { mode: "call", call_id: current.id },
      speech: { from: state.me.language, to: current.peer.language },
      stream: current.stream,
      onEvent: (event) => call === current && handle(event),
      onLost: () => call === current && hangUp("The audio connection was lost"),
    });
    if (call !== current) return media.close();
    current.media = media;
    current.stream = media.stream;
  } catch (error) {
    if (call === current) hangUp(error.message);
    return;
  }
  current.phase = "active";
  current.seconds = 0;
  const same = current.peer.language === state.me.language;
  current.media.original.muted = !same;
  $("original").setAttribute("aria-pressed", String(same));
  $("original").disabled = same;
  current.media.setCapturing(true);
  show();
  setStatus("Speak now. Pause after each sentence.", false);
  $("call-timer").textContent = clock(0);
  current.timer = setInterval(() => { $("call-timer").textContent = clock(++current.seconds); }, 1000);
  const hello = same
    ? `You both chose ${languageName(state.me.language)}, so you hear each other directly.`
    : `${current.peer.name} hears you in ${languageName(current.peer.language)}. You hear them in ${languageName(state.me.language)}.`;
  $("captions").append(el("li", "hello", `${hello} Say a sentence, then pause. Take turns, or switch on Headphones to talk at any time. Chrome and Edge send speech to their maker to write it down.`));
  keepAwake();
}

function handle(event) {
  if (event.type === "processing") {
    call.pending = (call.pending || 0) + 1;
    setStatus("Translating what you said…", true);
  } else if (event.type === "transcript" || event.type === "translation" || event.type === "result") {
    caption(event);
    if (event.type === "result" && event.mine) idle();
    if (event.type === "result" && event.warning && !event.mine) $("call-notice").textContent = event.warning;
  } else if (event.type === "clarify") {
    $("call-notice").textContent = "That last sentence was not clear, so it was not sent. Please say it again.";
    idle();
  } else if (event.type === "voice_hint") {
    $("call-notice").textContent = event.message;
  } else if (event.type === "interim") {
    setStatus(`Hearing: …${event.text.slice(-30)}`, false);
  } else if (event.type === "no_speech" || event.type === "idle" || event.type === "playback") {
    idle();
  } else if (event.type === "notice" || event.type === "error") {
    $("call-notice").textContent = event.message;
    idle();
  }
}

function idle() {
  const { media } = call;
  const waiting = media?.speaking && !media.headphones;
  setStatus(waiting ? "Playing the translation. Speak when it ends."
    : media?.muted ? "You are muted" : "Speak now. Pause after each sentence.", waiting);
}

function caption(event) {
  const mine = Boolean(event.mine);
  let item = document.querySelector(`#captions li[data-id="${CSS.escape(event.id)}-${mine}"]`);
  if (!item) {
    item = el("li", mine ? "mine" : "theirs");
    item.dataset.id = `${event.id}-${mine}`;
    item.append(el("p", "translated"), el("p", "heard"), el("p", "meta"));
    $("captions").append(item);
    $("call-notice").textContent = "";
  }
  const [main, small, meta] = item.children;
  // What you read large is in your own language: your words, or the translation of theirs.
  if (mine) {
    if (event.text) { main.textContent = event.text; main.lang = event.source; }
    if (event.translation && event.target !== event.source) {
      small.textContent = event.translation;
      small.lang = event.target;
    }
  } else {
    if (event.translation) { main.textContent = event.translation; main.lang = event.target; }
    if (event.text && event.source !== event.target) { small.textContent = event.text; small.lang = event.source; }
  }
  if (event.type === "result") meta.textContent = `${(event.timings.total_ms / 1000).toFixed(1)} s`;
  $("captions").scrollTop = $("captions").scrollHeight;
}

function show() {
  const { peer, phase } = call;
  $("call").hidden = false;
  $("app").inert = true;
  const root = document.documentElement.style;
  const colour = `var(--${peer.language})`;
  root.setProperty("--peer", colour);
  root.setProperty("--on-peer", peer.language === "hi" ? "var(--ink)" : "#fff");
  $("call").querySelector(".peer .glyph").textContent = LETTERS[peer.language];
  $("call").querySelector(".you .glyph").textContent = LETTERS[state.me.language];
  $("call-name").textContent = peer.name;
  $("call-peer-info").textContent = `${languageName(peer.language)} · ${groupId(peer.id)}`;
  $("call-me-info").textContent = languageName(state.me.language);
  $("incoming-controls").hidden = phase !== "incoming";
  $("active-controls").hidden = phase === "incoming";
  for (const button of document.querySelectorAll(".in-call")) button.hidden = phase !== "active";
  if (phase !== "incoming") $("hangup").focus(); // the page behind is inert
}

function setStatus(text, busy) {
  $("call-status").textContent = text;
  $("call").classList.toggle("busy", busy);
}

export function hangUp(reason = "Call ended") {
  if (!call) return;
  if (call.id) send({ type: "hangup", call_id: call.id });
  finish(reason);
}

// Close the audio now; leave the reason on screen for a moment.
function finish(reason) {
  if (!call) return;
  const ended = call;
  call = null;
  stopRinging();
  clearInterval(ended.timer);
  wakeLock?.release().catch(() => {});
  ended.media?.close();
  ended.stream?.getTracks().forEach((track) => track.stop());
  const close = () => {
    if (call) return; // another call has taken over the screen
    $("call").hidden = true;
    $("app").inert = false;
    reset();
    onChange();
  };
  if (!reason || $("call").hidden) return close();
  setStatus(ended.seconds ? `${reason} · ${clock(ended.seconds)}` : reason, false);
  $("incoming-controls").hidden = $("active-controls").hidden = true;
  setTimeout(close, 1800);
}

function reset() {
  $("captions").replaceChildren();
  $("call-notice").textContent = "";
  $("call-timer").textContent = "";
  for (const id of ["mute", "original", "headphones"]) $(id).setAttribute("aria-pressed", "false");
  $("original").disabled = false;
}

// A long call must not stop because the phone's screen switched off.
let wakeLock = null;
async function keepAwake() {
  wakeLock = await navigator.wakeLock?.request("screen").catch(() => null);
}
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && call?.phase === "active") keepAwake();
});

// ---------- ringing ----------

let audio = null;
addEventListener("pointerdown", () => { audio ||= new AudioContext(); audio.resume(); }, { capture: true });

function startRinging(notes, every) {
  stopRinging();
  const beep = () => {
    if (audio?.state !== "running") return;
    notes.forEach((frequency, i) => {
      const tone = audio.createOscillator();
      const gain = audio.createGain();
      const at = audio.currentTime + i * 0.18;
      tone.frequency.value = frequency;
      gain.gain.setValueAtTime(0, at);
      gain.gain.linearRampToValueAtTime(0.12, at + 0.03);
      gain.gain.exponentialRampToValueAtTime(0.001, at + 0.5);
      tone.connect(gain).connect(audio.destination);
      tone.start(at);
      tone.stop(at + 0.55);
    });
    navigator.vibrate?.(200);
  };
  beep();
  ringer = setInterval(beep, every);
}

function stopRinging() {
  clearInterval(ringer);
  document.title = "Vaani · Talk in your language";
}

function announce(name) {
  document.title = `📞 ${name} is calling`;
  if (document.hidden && window.Notification?.permission === "granted") {
    const note = new Notification(`${name} is calling you on Vaani`, { tag: "vaani-call" });
    note.onclick = () => { window.focus(); note.close(); };
  }
}

// ---------- controls ----------

$("accept").onclick = accept;
$("decline").onclick = () => hangUp("Call declined");
$("hangup").onclick = () => hangUp();
$("mute").onclick = () => {
  const media = call?.media;
  if (!media) return;
  media.muted = !media.muted;
  $("mute").setAttribute("aria-pressed", String(media.muted));
  $("mute").querySelector("use").setAttribute("href", media.muted ? "#i-mic-off" : "#i-mic");
  media.applyMic();
  media.setCapturing(!media.muted); // turning it off translates what was already said
  send({ type: "mute", call_id: call.id, on: media.muted });
  idle();
};
function toggle(id, on) {
  $(id).setAttribute("aria-pressed", String(on));
}
$("original").onclick = () => {
  const media = call?.media;
  if (!media) return;
  const on = $("original").getAttribute("aria-pressed") !== "true";
  if (on && !media.headphones) {
    $("call-notice").textContent = "Switch on Headphones first, then you can hear their real voice too.";
    return;
  }
  toggle("original", on);
  media.original.muted = !on;
};
$("headphones").onclick = () => {
  const media = call?.media;
  if (!media) return;
  media.headphones = $("headphones").getAttribute("aria-pressed") !== "true";
  toggle("headphones", media.headphones);
  if (!media.headphones && !$("original").disabled) {
    toggle("original", false);
    media.original.muted = true;
  }
  media.applyMic();
  media.playNext();
  idle();
};
