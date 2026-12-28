// Start-up, sign-in, profile, the dialer and recent calls.
import { dial, startLine } from "./call.js";
import { prepareTranslator } from "./media.js";
import { loadHistory, resetLanguages, setupTranslate, stopPractice } from "./translate.js";
import { $, LETTERS, api, clock, el, groupId, languageName, openMic, state } from "./ui.js";

const VIEWS = ["boot", "view-signin", "view-setup", "app"];
const show = (view) => VIEWS.forEach((id) => { $(id).hidden = id !== view; });

async function boot() {
  try {
    state.status = await api("/api/status");
    state.languages = state.status.languages;
    state.me = await api("/api/me").catch((error) => {
      if (error.status === 401) return null;
      throw error;
    });
  } catch (error) {
    $("boot-text").textContent = `${error.message} Trying again…`;
    return setTimeout(boot, 3000);
  }
  fillForms();
  if (!state.me) return show("view-signin");
  if (!state.me.name) {
    setFields($("setup-form"), state.me);
    return show("view-setup");
  }
  enter();
}

function enter() {
  applyMe();
  show("app");
  setupTranslate();
  startLine(loadRecents);
  checkServer();
  setupVoice();
}

async function checkServer() {
  try {
    state.status = await api("/api/status");
    $("server-notice").textContent = state.status.error || "";
  } catch (error) {
    $("server-notice").textContent = error.message;
  }
  $("server-notice").hidden = !$("server-notice").textContent;
  setTimeout(checkServer, 30000);
}

// ---------- sign in ----------

let email = "";

async function withButton(button, message, work) {
  button.disabled = true;
  message.textContent = "";
  try {
    await work();
  } catch (error) {
    message.textContent = error.message;
  }
  button.disabled = false;
}

async function requestCode() {
  const reply = await api("/api/auth/code", { method: "POST", json: { email } });
  $("email-form").hidden = true;
  $("code-form").hidden = false;
  $("code-email").textContent = email;
  $("signin-message").className = "message ok";
  $("signin-message").textContent = reply.development
    ? "Development mode: the code is printed in the server log."
    : "It can take a minute. Check your spam folder too.";
  $("code").value = "";
  $("code").focus();
}

$("email-form").onsubmit = (e) => {
  e.preventDefault();
  email = $("email").value.trim();
  $("signin-message").className = "message";
  if (!/^\S+@\S+\.\S{2,}$/.test(email)) {
    $("signin-message").textContent = "Enter a valid email address.";
    return $("email").focus();
  }
  withButton(e.submitter, $("signin-message"), requestCode);
};

$("code-form").onsubmit = (e) => {
  e.preventDefault();
  const code = $("code").value.replace(/\D/g, "");
  $("signin-message").className = "message";
  if (code.length < 4) {
    $("signin-message").textContent = "Enter the code from the email.";
    return;
  }
  withButton(e.submitter, $("signin-message"), async () => {
    state.me = await api("/api/auth/verify", { method: "POST", json: { email, code } });
    if (state.me.name) return enter();
    setFields($("setup-form"), state.me);
    show("view-setup");
  });
};

$("code-again").onclick = (e) => {
  $("signin-message").className = "message";
  withButton(e.target, $("signin-message"), requestCode);
};
$("code-back").onclick = () => {
  $("code-form").hidden = true;
  $("email-form").hidden = false;
  $("signin-message").textContent = "";
  $("email").focus();
};

// ---------- profile ----------

function fillForms() {
  for (const form of [$("setup-form"), $("me-form")]) {
    form.querySelector(".tiles").replaceChildren(...Object.entries(state.languages).map(([code, lang]) => {
      const label = el("label");
      label.dataset.lang = code;
      const input = el("input");
      Object.assign(input, { type: "radio", name: "language", value: code });
      const face = el("span");
      const letter = el("b", "", LETTERS[code]);
      letter.setAttribute("aria-hidden", "true");
      face.append(letter, el("small", "", lang.name));
      label.append(input, face);
      return label;
    }));
    form.onsubmit = saveProfile;
  }
}

function setFields(form, me) {
  form.elements.name.value = me.name;
  form.elements.language.value = me.language;
  form.elements.voice.value = me.voice;
}

function saveProfile(e) {
  e.preventDefault();
  const form = e.target;
  const message = form.querySelector(".message");
  const data = Object.fromEntries(new FormData(form));
  message.className = "message";
  if (!data.name.trim()) {
    message.textContent = "Enter your name.";
    return form.elements.name.focus();
  }
  withButton(e.submitter, message, async () => {
    state.me = await api("/api/me", { method: "POST", json: data });
    if (form.id === "setup-form") return enter();
    applyMe();
    resetLanguages();
    message.className = "message ok";
    message.textContent = "Saved.";
  });
}

function applyMe() {
  const me = state.me;
  const root = document.documentElement.style;
  root.setProperty("--me", `var(--${me.language})`);
  root.setProperty("--on-me", me.language === "hi" ? "var(--ink)" : "#fff");
  $("my-id").textContent = groupId(me.id);
  document.querySelector(".my-id .glyph").textContent = LETTERS[me.language];
  $("me-email").textContent = me.email;
  setFields($("me-form"), me);
}

$("signout").onclick = async () => {
  await api("/api/auth/logout", { method: "POST" }).catch(() => {});
  location.reload();
};

// ---------- sections ----------

for (const button of document.querySelectorAll("[data-nav]")) {
  button.onclick = () => {
    const page = button.dataset.nav;
    for (const other of document.querySelectorAll("[data-nav]")) {
      if (other === button) other.setAttribute("aria-current", "page");
      else other.removeAttribute("aria-current");
      $(`page-${other.dataset.nav}`).hidden = other !== button;
    }
    if (page !== "translate") stopPractice();
    if (page === "history") loadHistory();
    if (page === "calls") loadRecents();
    window.scrollTo(0, 0);
  };
}

// ---------- dialer and recent calls ----------

let lookup = 0;

function avatar(person) {
  const node = el("span", `avatar${person.online ? " online" : ""}`, LETTERS[person.language]);
  node.dataset.lang = person.language;
  node.setAttribute("aria-hidden", "true");
  return node;
}

async function dialChanged() {
  const digits = $("dial").value.replace(/\D/g, "").slice(0, 8);
  $("dial").value = digits.length > 4 ? groupId(digits) : digits;
  $("dial-call").disabled = true;
  $("dial-message").textContent = "";
  $("dial-preview").replaceChildren();
  const mine = ++lookup;
  if (digits.length < 8) return;
  try {
    const person = await api(`/api/users/${digits}`);
    if (mine !== lookup) return;
    $("dial-preview").textContent = `${person.name} · ${languageName(person.language)} · ${person.online ? "online" : "not online"}`;
    $("dial-call").disabled = false;
    prepareTranslator(state.me.language, person.language); // typing counts as the needed click
  } catch (error) {
    if (mine === lookup) $("dial-message").textContent = digits === state.me.id ? "That is your own ID." : error.message;
  }
}

$("dial").oninput = dialChanged;
for (const key of document.querySelectorAll(".keypad button:not(#dial-erase)")) {
  key.onclick = () => {
    if ($("dial").value.replace(/\D/g, "").length >= 8) return;
    $("dial").value += key.textContent;
    dialChanged();
  };
}
$("dial-erase").onclick = () => {
  $("dial").value = $("dial").value.replace(/\D/g, "").slice(0, -1);
  dialChanged();
};

function placeCall(userId) {
  if (window.Notification?.permission === "default") Notification.requestPermission();
  dial(userId);
}

$("dial-form").onsubmit = (e) => {
  e.preventDefault();
  if (!$("dial-call").disabled) placeCall($("dial").value.replace(/\D/g, ""));
};

$("copy-id").onclick = async () => {
  const label = $("copy-id").querySelector("span");
  try {
    await navigator.clipboard.writeText(state.me.id);
    label.textContent = "Copied";
  } catch {
    label.textContent = "Select the number to copy";
  }
  if (window.Notification?.permission === "default") Notification.requestPermission();
  setTimeout(() => { label.textContent = "Copy"; }, 2500);
};

async function loadRecents() {
  let rows;
  try {
    rows = await api("/api/calls");
  } catch {
    return; // the line status already says when the server is away
  }
  $("recents-empty").hidden = rows.length > 0;
  $("recents").replaceChildren(...rows.map((row) => {
    const item = el("li");
    const who = el("div", "who");
    const missed = !row.outgoing && row.status !== "answered";
    const what = missed ? "Missed" : row.outgoing ? "You called" : "They called";
    const how = row.status === "answered" ? clock(row.seconds) : row.status === "declined" ? "declined" : "no answer";
    const when = new Date(row.started_at * 1000).toLocaleString([], { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" });
    who.append(el("strong", "", row.peer_name),
      el("small", missed ? "missed" : "", `${what} · ${how} · ${when}`), el("br"),
      el("small", "", `${languageName(row.peer_language)} · ${groupId(row.peer_id)}`));
    const again = el("button", "redial");
    again.type = "button";
    again.setAttribute("aria-label", `Call ${row.peer_name}`);
    again.innerHTML = '<svg aria-hidden="true"><use href="#i-phone"/></svg>';
    again.onclick = () => placeCall(row.peer_id);
    item.append(avatar({ language: row.peer_language, online: row.online }), who, again);
    return item;
  }));
}

// ---------- my own voice ----------

let recorder = null;

let voiceSaved = false;

function recordLabel() {
  return voiceSaved ? "Record a new one" : "Record the sentence";
}

function setVoiceSaved(info) {
  voiceSaved = info.saved;
  $("voice-state").textContent = !info.saved ? "Off" : info.gender ? `Saved, ${info.gender}` : "Saved";
  $("voice-remove").hidden = !info.saved;
  $("voice-record").textContent = recordLabel();
}

function savedMessage({ gender, language }) {
  const match = gender ? `Your translations now use a ${gender} voice when voice is set to automatic.`
    : "It was not clear whether this is a male or female voice; choose one above, or record again.";
  const copy = language === "en" ? "To have your voice copied, read the sentence in Telugu, Hindi or Tamil instead."
    : "Hindi, Telugu and Tamil translations are spoken in a copy of it while the free daily limit lasts.";
  return `Saved until you remove it or record a new one. ${match} ${copy}`;
}

function voiceControls(busy = false) {
  $("voice-record").disabled = !recorder && (busy || !$("voice-consent").checked);
}

function setupVoice() {
  const samples = state.status.voice_samples || {};
  $("voice-language").replaceChildren(...Object.keys(samples).map((code) => new Option(languageName(code), code)));
  if (samples[state.me.language]) $("voice-language").value = state.me.language;
  const showSample = () => {
    $("voice-sample").textContent = samples[$("voice-language").value] || "";
    $("voice-sample").lang = $("voice-language").value;
  };
  $("voice-language").onchange = showSample;
  showSample();
  api("/api/voice").then(setVoiceSaved).catch(() => {});
}

async function recordVoice() {
  if (recorder) return recorder.stop();
  const message = $("voice-message");
  let stream;
  try {
    stream = await openMic();
  } catch (error) {
    message.textContent = error.message;
    return;
  }
  const chunks = [];
  const active = new MediaRecorder(stream);
  recorder = active;
  active.ondataavailable = (e) => chunks.push(e.data);
  const limit = setTimeout(() => active.stop(), 14000);
  active.onstop = async () => {
    clearTimeout(limit);
    recorder = null;
    stream.getTracks().forEach((track) => track.stop());
    $("voice-record").textContent = recordLabel();
    voiceControls(true);
    message.className = "message";
    message.textContent = "Checking the recording…";
    try {
      const query = new URLSearchParams({ language: $("voice-language").value, consent: "true" });
      const saved = await api(`/api/voice?${query}`, {
        method: "POST",
        headers: { "Content-Type": active.mimeType || "audio/webm" },
        body: new Blob(chunks, { type: active.mimeType }),
      });
      setVoiceSaved(saved);
      message.className = "message ok";
      message.textContent = savedMessage(saved);
    } catch (error) {
      message.textContent = error.message;
    }
    voiceControls();
  };
  active.start();
  $("voice-record").textContent = "Stop recording";
  message.className = "message";
  message.textContent = "Recording. Read the sentence, then press Stop.";
}

$("voice-consent").onchange = () => voiceControls();
$("voice-record").onclick = recordVoice;
$("voice-remove").onclick = async () => {
  try {
    await api("/api/voice", { method: "DELETE" });
    setVoiceSaved({ saved: false });
    $("voice-message").textContent = "Your voice sample was removed.";
  } catch (error) {
    $("voice-message").textContent = error.message;
  }
};

boot();
