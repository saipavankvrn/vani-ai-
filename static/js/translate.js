// Trying a translation on your own (speak or type), and the saved history.
import { Media, prepareTranslator } from "./media.js";
import { $, api, el, languageName, state } from "./ui.js";

let media = null;
let byText = false;
let talking = false;
let pending = 0;
let passage = 0;

const notice = (text) => { $("practice-notice").textContent = text || ""; };
const progress = (text) => { $("progress").textContent = text || ""; };
const other = (code) => Object.keys(state.languages).find((c) => c !== code);

export function setupTranslate() {
  for (const select of [$("source"), $("target")]) {
    select.replaceChildren(...Object.entries(state.languages).map(([code, lang]) =>
      new Option(code === "en" ? lang.name : `${lang.name} · ${lang.native}`, code)));
  }
  resetLanguages();
}

export function resetLanguages() {
  $("source").value = state.me.language;
  $("target").value = state.me.language === "en" ? "te" : "en";
  stopPractice();
  showPassage();
}

export function stopPractice() {
  media?.close();
  media = null;
  pending = 0;
  setTalking(false);
  progress("");
}

function showPassage() {
  const list = window.PASSAGES[$("source").value] || [];
  $("passage").textContent = list[passage % list.length] || "";
  $("passage").lang = $("source").value;
}

function setTalking(on) {
  talking = on;
  $("mic").setAttribute("aria-pressed", String(on));
  $("mic").querySelector("span").textContent = on ? "Stop speaking" : "Start speaking";
  if (on) paintMeter([]);
}

function paintMeter(levels) {
  const canvas = $("meter");
  const paint = canvas.getContext("2d");
  levels.push(Math.min(1, (media?.level() || 0) * 8));
  if (levels.length > 40) levels.shift();
  paint.clearRect(0, 0, canvas.width, canvas.height);
  paint.fillStyle = getComputedStyle(canvas).color;
  levels.forEach((level, i) => {
    const height = 3 + level * (canvas.height - 3);
    paint.fillRect(i * 5, (canvas.height - height) / 2, 3, height);
  });
  if (talking) requestAnimationFrame(() => paintMeter(levels));
}

async function toggleMic() {
  const button = $("mic");
  notice("");
  button.disabled = true;
  if (talking) {
    setTalking(false);
    progress("Finishing…");
    await new Promise((resolve) => setTimeout(resolve, 400)); // let the last words arrive
    media?.setCapturing(false);
    media?.release(); // now play what was translated while you were speaking
  } else {
    prepareTranslator($("source").value, $("target").value);
    try {
      if (!media) {
        progress("Connecting…");
        media = await Media.open({
          join: { mode: "solo", speak: $("source").value, hear: $("target").value },
          speech: { from: $("source").value, to: $("target").value },
          onEvent: handle,
          onLost: () => { stopPractice(); notice("The connection was lost. Start again."); },
        });
        media.original.muted = !$("play-original").checked;
      }
      // Without headphones a playing translation would be recorded again, so wait for Stop.
      media.headphones = $("play-original").checked;
      media.hold = !media.headphones;
      media.setCapturing(true);
      setTalking(true);
      progress("Listening…");
    } catch (error) {
      progress("");
      notice(error.message);
    }
  }
  button.disabled = false;
}

function finished() {
  pending = Math.max(0, pending - 1);
  if (!pending) progress(talking ? "Listening…" : "");
}

function handle(event) {
  if (event.type === "playback") return;
  if (event.type === "voice_hint") return notice(event.message);
  if (event.type === "interim") return progress(`Hearing: …${event.text.slice(-80)}`);
  if (event.type === "processing") {
    pending += 1;
    notice("");
    progress("Recognising speech…");
  } else if (event.type === "transcript") {
    render(event);
    progress("Translating…");
  } else if (event.type === "translation") {
    render(event);
    progress("Creating the voice…");
  } else if (event.type === "result") {
    render(event);
    finished();
  } else if (event.type === "clarify") {
    notice(`${event.message} (Heard “${event.heard}” with ${Math.round(event.confidence * 100)}% confidence.)`);
    finished();
  } else if (event.type === "no_speech") {
    notice("No words were heard. Check your microphone and try again.");
    finished();
  } else if (event.type === "idle") {
    if (!pending) {
      progress("");
      notice("That was too short or too quiet. Speak a full sentence close to the microphone.");
    }
  } else if (event.type === "notice" || event.type === "error") {
    notice(event.message);
    if (event.fatal) stopPractice();
    else finished();
  }
}

function render(event) {
  let item = document.querySelector(`#results li[data-id="${CSS.escape(event.id)}"]`);
  if (!item) {
    item = el("li");
    item.dataset.id = event.id;
    item.append(el("p", "heard"), el("p", "translated"));
    $("results").prepend(item);
    $("results-empty").hidden = true;
  }
  const [heard, translated] = item.children;
  if (event.text) { heard.textContent = event.text; heard.lang = event.source; }
  if (event.translation) { translated.textContent = event.translation; translated.lang = event.target; }
  if (event.type !== "result") return;

  const bits = [`${languageName(event.source)} to ${languageName(event.target)}`];
  if (event.confidence != null) bits.push(`heard with ${Math.round(event.confidence * 100)}% confidence`);
  const t = event.timings;
  const stages = [["Recognise", t.asr_ms], ["Translate", t.mt_ms], ["Voice", t.tts_ms]];
  const sum = stages.reduce((total, [, ms]) => total + (ms || 0), 0) || 1;
  const bar = el("div", "stages");
  bar.setAttribute("aria-hidden", "true");
  for (const [, ms] of stages) {
    const part = el("i"); // empty when a stage did not run, so the colours stay aligned
    part.style.width = `${((ms || 0) / sum) * 100}%`;
    bar.append(part);
  }
  const times = stages.filter(([, ms]) => ms !== undefined).map(([name, ms]) => `${name} ${(ms / 1000).toFixed(2)} s`);
  item.append(el("p", "meta", bits.join(" · ")), bar,
    el("p", "meta", `${times.join(" · ")} · Total ${(t.total_ms / 1000).toFixed(2)} s`));
  if (event.audio) {
    const player = el("audio");
    player.controls = true;
    player.src = `data:audio/mpeg;base64,${event.audio}`;
    player.setAttribute("aria-label", "Replay translated audio");
    item.append(player);
    if (byText) player.play().catch(() => {}); // live speech already plays by itself
  }
  if (event.warning) item.append(el("p", "warn", event.warning));
}

async function submitText(submit) {
  submit.preventDefault();
  const button = $("translate-button");
  if (button.disabled) return;
  button.disabled = true;
  notice("");
  progress("Translating…");
  try {
    render(await api("/api/translate", {
      method: "POST",
      json: { text: $("text").value, source: $("source").value, target: $("target").value },
    }));
  } catch (error) {
    notice(error.message);
  }
  progress("");
  button.disabled = !$("text").value.trim();
}

function setInput(text) {
  stopPractice();
  byText = text;
  $("by-voice").setAttribute("aria-pressed", String(!text));
  $("by-text").setAttribute("aria-pressed", String(text));
  $("speech-input").hidden = text;
  $("text-input").hidden = !text;
  notice("");
}

function languagesChanged(changed, follow) {
  if ($(changed).value === $(follow).value) $(follow).value = other($(changed).value);
  stopPractice();
  passage = 0;
  showPassage();
}

$("mic").onclick = toggleMic;
$("by-voice").onclick = () => setInput(false);
$("by-text").onclick = () => setInput(true);
$("source").onchange = () => languagesChanged("source", "target");
$("target").onchange = () => languagesChanged("target", "source");
$("swap").onclick = () => {
  [$("source").value, $("target").value] = [$("target").value, $("source").value];
  stopPractice();
  showPassage();
};
$("play-original").onchange = (e) => {
  if (!media) return;
  media.original.muted = !e.target.checked;
  media.headphones = e.target.checked;
  media.applyMic();
  if (e.target.checked) media.release();
  else media.hold = talking;
};
$("next-passage").onclick = () => { passage += 1; showPassage(); };
$("use-passage").onclick = () => {
  const list = window.PASSAGES[$("source").value];
  $("text").value = list[passage++ % list.length];
  $("text").dispatchEvent(new Event("input"));
};
$("text").oninput = () => {
  $("count").textContent = `${$("text").value.length} / 2000`;
  $("translate-button").disabled = !$("text").value.trim();
};
$("text-input").onsubmit = submitText;

// ---------- history ----------

export async function loadHistory() {
  let rows;
  try {
    rows = await api("/api/history");
  } catch (error) {
    $("history-note").textContent = error.message;
    return;
  }
  $("history-note").textContent = rows.length
    ? "Rate each translation from 1 (poor) to 5 (excellent). Text is saved; recordings are not."
    : "Nothing saved yet. Translations from your calls and tries appear here.";
  $("clear").hidden = !rows.length || !$("confirm-clear").hidden;
  $("history").replaceChildren(...rows.map(historyRow));
}

function historyRow(row) {
  const item = el("li");
  const badge = el("span", "avatar", row.target_lang.toUpperCase());
  badge.dataset.lang = row.target_lang;
  badge.setAttribute("aria-hidden", "true");
  const text = el("div");
  const source = el("p", "heard", row.source_text);
  source.lang = row.source_lang;
  const target = el("p", "", row.translated_text);
  target.lang = row.target_lang;
  const when = new Date(row.created_at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
  const kind = { call: "Call", text: "Typed", speech: "Spoken" }[row.mode] || "Spoken";
  text.append(target, source,
    el("p", "meta", `${kind} · ${languageName(row.source_lang)} to ${languageName(row.target_lang)} · ${when}`));
  const rating = el("div", "rating");
  rating.setAttribute("role", "group");
  rating.setAttribute("aria-label", "Rate this translation");
  for (let score = 1; score <= 5; score++) {
    const button = el("button", "", String(score));
    button.type = "button";
    button.setAttribute("aria-pressed", String(row.rating === score));
    button.setAttribute("aria-label", `${score} out of 5`);
    button.onclick = async () => {
      try {
        await api(`/api/history/${row.id}/rating`, { method: "POST", json: { rating: score } });
        [...rating.children].forEach((b, i) => b.setAttribute("aria-pressed", String(i + 1 === score)));
      } catch (error) {
        $("history-note").textContent = error.message;
      }
    };
    rating.append(button);
  }
  item.append(badge, text, rating);
  return item;
}

function askClear(asking) {
  $("confirm-clear").hidden = !asking;
  $("clear").hidden = asking;
}

$("clear").onclick = () => askClear(true);
$("clear-no").onclick = () => askClear(false);
$("clear-yes").onclick = async () => {
  try {
    await api("/api/history", { method: "DELETE" });
  } catch (error) {
    $("history-note").textContent = error.message;
  }
  $("confirm-clear").hidden = true;
  loadHistory();
};
