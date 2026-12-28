"use strict";

const $ = (id) => document.getElementById(id);
const translatedAudio = $("translated-audio");
const originalAudio = $("original-audio");

let languages = {};
let iceServers = [];
let mode = "solo"; // solo | text | room
let passageIndex = 0;
let link = null; // the live WebRTC connection
let talking = false;
let joined = false;
let ready = false;
let pendingJobs = 0;
let socketOnly = false; // set once WebRTC has failed to connect on this page
const voiceQueue = [];  // fallback: translated clips waiting to be played
let voiceSamples = {};
let voiceSaved = false;
let recorder = null;    // recording the voice sample

let storedId = null;
try { storedId = localStorage.getItem("vaani-client"); } catch { /* storage blocked */ }
const clientId = storedId || (crypto.randomUUID ? crypto.randomUUID() : `c-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`);
try { localStorage.setItem("vaani-client", clientId); } catch { /* history lasts for this visit only */ }

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function showNotice(message, isError = false) {
  $("notice").hidden = !message;
  $("notice").textContent = message || "";
  $("notice").classList.toggle("error", isError);
}

function showProgress(message) {
  $("progress").hidden = !message;
  $("progress").textContent = message || "";
}

async function api(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Cannot reach the server. Check that it is still running.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : "The request was not accepted.");
  }
  return body;
}

// ---------- setup ----------

async function checkStatus() {
  const badge = $("server-status");
  try {
    const status = await api("/api/status");
    if (!Object.keys(languages).length) fillLanguages(status.languages);
    ready = status.ready;
    if (!Object.keys(voiceSamples).length) fillVoice(status.voice_samples || {});
    iceServers = status.ice_servers || [];
    if (status.error) {
      badge.dataset.state = "error";
      badge.textContent = status.error;
    } else if (status.ready) {
      badge.dataset.state = "ready";
      badge.textContent = status.database === "neon" ? "Ready · saving to Neon" : "Ready · saving on this computer";
    } else {
      badge.dataset.state = "loading";
      badge.textContent = "Starting…";
    }
  } catch (error) {
    ready = false;
    badge.dataset.state = "error";
    badge.textContent = error.message;
  }
  updateControls();
  setTimeout(checkStatus, ready ? 15000 : 2000);
}

function fillLanguages(list) {
  languages = list;
  for (const select of [$("source"), $("target")]) {
    for (const [code, lang] of Object.entries(list)) {
      const label = code === "en" ? lang.name : `${lang.name} · ${lang.native}`;
      select.add(new Option(label, code));
    }
  }
  $("source").value = "en";
  $("target").value = "te";
  showPassage();
  loadHistory();
}

function updateControls() {
  $("mic").disabled = !ready || (mode === "room" && !joined);
  $("translate").disabled = !ready || !$("text").value.trim() || $("translate").dataset.busy === "1";
  $("room-join").disabled = !ready;
  $("voice-record").disabled = !recorder && (!ready || !$("voice-consent").checked || $("voice-record").dataset.busy === "1");
}

function showPassage() {
  const list = window.PASSAGES[$("source").value] || [];
  $("passage").textContent = list[passageIndex % list.length] || "";
  $("passage").lang = $("source").value;
}

function setMode(next) {
  if (next === mode) return;
  disconnect();
  mode = next;
  for (const name of ["solo", "text", "room"]) {
    const tab = $(`tab-${name}`);
    tab.setAttribute("aria-selected", String(name === mode));
    tab.tabIndex = name === mode ? 0 : -1;
  }
  $("speech-input").hidden = mode === "text";
  $("text-input").hidden = mode !== "text";
  $("room-bar").hidden = mode !== "room";
  $("source-label").textContent = mode === "room" ? "I speak" : mode === "text" ? "Written in" : "I will speak";
  $("target-label").textContent = mode === "room" ? "I want to hear" : "Translate into";
  $("original-label").textContent = mode === "room"
    ? "Play the other person's original voice"
    : "Also play my original voice (use headphones)";
  $("play-original").checked = mode === "room";
  originalAudio.muted = !$("play-original").checked;
  if (mode === "room") $("target").value = $("source").value;
  else if ($("target").value === $("source").value) $("target").value = otherThan($("source").value);
  $("results").replaceChildren();
  $("empty").hidden = false;
  showNotice("");
  showProgress("");
  updateControls();
}

const otherThan = (code) => Object.keys(languages).find((c) => c !== code);

// ---------- results ----------

function resultItem(id) {
  let item = document.querySelector(`li[data-id="${CSS.escape(id)}"]`);
  if (!item) {
    item = el("li");
    item.dataset.id = id;
    item.append(el("p", "who"), el("p", "heard"), el("p", "translated"));
    $("results").prepend(item);
    $("empty").hidden = true;
  }
  return item;
}

function renderResult(event) {
  const item = resultItem(event.id);
  const [who, heard, translated] = item.children;
  if (mode === "room") who.textContent = event.mine ? "You said" : "They said";
  if (event.source) heard.lang = event.source;
  if (event.text) heard.textContent = event.text;
  if (event.translation) {
    translated.textContent = event.translation;
    translated.lang = event.target;
  }
  if (event.type !== "result") return item;

  const bits = [`${languages[event.source].name} to ${languages[event.target].name}`];
  if (event.confidence !== null) bits.push(`recognition confidence ${Math.round(event.confidence * 100)}%`);
  const t = event.timings;
  const stages = [["Recognise", t.asr_ms], ["Translate", t.mt_ms], ["Voice", t.tts_ms]].filter(([, ms]) => ms !== undefined);
  const bar = el("div", "stages");
  bar.setAttribute("aria-hidden", "true");
  const sum = stages.reduce((total, [, ms]) => total + ms, 0) || 1;
  if (t.asr_ms === undefined) bar.append(el("i")); // keep stage colours aligned for typed text
  for (const [, ms] of stages) {
    const part = el("i");
    part.style.width = `${(ms / sum) * 100}%`;
    bar.append(part);
  }
  item.append(
    el("p", "meta", bits.join(" · ")),
    bar,
    el("p", "meta", `${stages.map(([name, ms]) => `${name} ${(ms / 1000).toFixed(2)} s`).join(" · ")} · Total ${(t.total_ms / 1000).toFixed(2)} s`),
  );
  if (event.audio) {
    const player = el("audio");
    player.controls = true;
    player.src = `data:audio/mpeg;base64,${event.audio}`;
    player.setAttribute("aria-label", "Replay translated audio");
    item.append(player);
    // Live speech already plays through the translated WebRTC track.
    if (mode === "text") player.play().catch(() => {});
  }
  if (event.warning) item.append(el("p", "notice", event.warning));
  return item;
}

function jobFinished() {
  pendingJobs = Math.max(0, pendingJobs - 1);
  if (!pendingJobs) showProgress(talking ? "Listening…" : "");
}

function handleEvent(event) {
  switch (event.type) {
    case "processing":
      pendingJobs += 1;
      showNotice("");
      showProgress("Recognising speech…");
      break;
    case "transcript":
      renderResult(event);
      showProgress("Translating…");
      break;
    case "translation":
      renderResult(event);
      showProgress("Creating the voice…");
      break;
    case "result":
      renderResult(event);
      if (voiceSaved && event.voice === "standard") checkVoice(); // the server may have restarted
      if (link && !link.pc && event.audio && !event.mine) queueVoice(event.audio);
      jobFinished();
      loadHistory();
      break;
    case "clarify":
      if (event.audio) queueVoice(event.audio);
      showNotice(`${event.message} (Heard with ${Math.round(event.confidence * 100)}% confidence: “${event.heard}”)`);
      jobFinished();
      break;
    case "no_speech":
      showNotice("No words were heard. Check your microphone and try again.");
      jobFinished();
      break;
    case "idle":
      if (!pendingJobs) {
        showProgress("");
        showNotice("That was too short or too quiet to translate. Speak a full sentence close to the microphone.");
      }
      break;
    case "peer":
      $("room-status").textContent = event.connected
        ? `Connected. The other person speaks ${languages[event.speaks].name}.`
        : "Waiting for the other person to join with this code.";
      break;
    case "notice":
      showProgress("");
      showNotice(event.message);
      break;
    case "error":
      showNotice(event.message, true);
      if (event.fatal) disconnect();
      else jobFinished();
      break;
  }
}

// ---------- WebRTC ----------

// WebRTC first; if it cannot connect, the same two paths go over the WebSocket.
async function connect() {
  if (!socketOnly) {
    try {
      return await openLink(false);
    } catch (error) {
      if (!error.webrtcFailed) throw error;
      socketOnly = true;
      await new Promise((resolve) => setTimeout(resolve, 500)); // let the server free the seat
    }
  }
  return openLink(true);
}

async function openLink(useSocket) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("This browser cannot use the microphone here. Open the app at http://localhost:8000.");
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
  } catch (error) {
    throw new Error(error.name === "NotFoundError"
      ? "No microphone was found. Plug one in and try again."
      : "Microphone access was blocked. Allow it in the address bar, then try again.");
  }

  const [mic] = stream.getAudioTracks();
  const pc = useSocket ? null : new RTCPeerConnection({ iceServers });
  const current = { pc, stream, mic, ws: null, meter: null };
  link = current;
  try {
    mic.enabled = false;
    let first, second;
    if (pc) {
      first = pc.addTransceiver(mic, { direction: "sendrecv", streams: [stream] });
      second = pc.addTransceiver("audio", { direction: "recvonly" });
      await pc.setLocalDescription(await pc.createOffer());
      await new Promise((resolve) => {
        if (pc.iceGatheringState === "complete") return resolve();
        const done = () => pc.iceGatheringState === "complete" && resolve();
        pc.addEventListener("icegatheringstatechange", done);
        setTimeout(resolve, 3000);
      });
    }

    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    current.ws = ws;
    ws.binaryType = "arraybuffer";
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("The server did not answer. Try again.")), 20000);
      const fail = (message) => { clearTimeout(timer); reject(new Error(message)); };
      ws.onopen = () => ws.send(JSON.stringify({
        type: pc ? "offer" : "join",
        sdp: pc?.localDescription.sdp,
        mode: mode === "room" ? "room" : "solo",
        room: $("room-code").value.trim(),
        speak: $("source").value,
        hear: $("target").value,
        client_id: clientId,
      }));
      ws.onerror = () => fail("Cannot reach the server.");
      ws.onclose = () => {
        fail("The connection was closed.");
        if (link === current) {
          disconnect();
          showNotice("The connection to the server was lost. Start again.", true);
        }
      };
      ws.onmessage = async (message) => {
        if (message.data instanceof ArrayBuffer) return playOriginal(current, message.data);
        const data = JSON.parse(message.data);
        if (data.type === "answer") {
          try {
            await pc.setRemoteDescription({ type: "answer", sdp: data.sdp });
            clearTimeout(timer);
            resolve();
          } catch {
            fail("Could not set up audio.");
          }
        } else if (data.type === "joined") {
          clearTimeout(timer);
          resolve();
        } else if (data.type === "error" && data.fatal) {
          fail(data.message);
        } else {
          handleEvent(data);
        }
      };
    });

    if (pc) {
      // Track 0 is the untouched original voice, track 1 the translated voice.
      originalAudio.srcObject = new MediaStream([first.receiver.track]);
      translatedAudio.srcObject = new MediaStream([second.receiver.track]);
      originalAudio.play().catch(() => {});
      translatedAudio.play().catch(() => {});
      await waitForWebRTC(pc);
    }
    startMeter(current);
    if (useSocket) await startSocketAudio(current);
    $("transport-note").hidden = !useSocket;
    return current;
  } catch (error) {
    disconnect();
    throw error;
  }
}

function waitForWebRTC(pc) {
  return new Promise((resolve, reject) => {
    const fail = () => reject(Object.assign(new Error("WebRTC could not connect."), { webrtcFailed: true }));
    const timer = setTimeout(fail, 8000);
    const check = () => {
      if (pc.connectionState === "connected") { clearTimeout(timer); resolve(); }
      if (pc.connectionState === "failed") { clearTimeout(timer); fail(); }
    };
    pc.addEventListener("connectionstatechange", check);
    check();
  });
}

// ---------- fallback audio over the WebSocket ----------

async function startSocketAudio(current) {
  const context = current.audioContext;
  await context.audioWorklet.addModule("/static/capture-worklet.js");
  await context.resume();
  const capture = new AudioWorkletNode(context, "pcm-capture", { numberOfOutputs: 0 });
  capture.port.onmessage = ({ data }) => {
    // Send only while the mic is on, and drop audio rather than queue it on a slow link.
    if (current.mic.enabled && current.ws.readyState === WebSocket.OPEN && current.ws.bufferedAmount < 64000) {
      current.ws.send(data);
    }
  };
  context.createMediaStreamSource(current.stream).connect(capture);
  current.playAt = 0;
}

function playOriginal(current, data) {
  const context = current.audioContext;
  if (!context || originalAudio.muted) return;
  const pcm = new Int16Array(data);
  const buffer = context.createBuffer(1, pcm.length, 16000);
  buffer.getChannelData(0).set(Float32Array.from(pcm, (s) => s / 32768));
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  if (current.playAt < context.currentTime || current.playAt > context.currentTime + 0.5) {
    current.playAt = context.currentTime + 0.1; // small playback buffer; stay live
  }
  source.start(current.playAt);
  current.playAt += buffer.duration;
}

function queueVoice(base64) {
  voiceQueue.push(`data:audio/mpeg;base64,${base64}`);
  if (voiceQueue.length === 1) playNextVoice();
}

function playNextVoice() {
  if (!voiceQueue.length) return;
  translatedAudio.src = voiceQueue[0];
  translatedAudio.play().catch(() => {
    voiceQueue.length = 0;
    showNotice("Press play under the translation to hear it.");
  });
}

function disconnect() {
  const current = link;
  link = null;
  setTalking(false);
  joined = false;
  pendingJobs = 0;
  $("room-join").hidden = false;
  $("room-leave").hidden = true;
  $("room-code").disabled = false;
  if (mode === "room") $("room-status").textContent = "Share the same code with the other person, then both join.";
  showProgress("");
  if (current) {
    cancelAnimationFrame(current.meter);
    current.audioContext?.close();
    current.ws?.close();
    current.pc?.close();
    current.stream.getTracks().forEach((track) => track.stop());
    translatedAudio.srcObject = originalAudio.srcObject = null;
    translatedAudio.removeAttribute("src");
    voiceQueue.length = 0;
    $("transport-note").hidden = true;
  }
  updateControls();
}

function startMeter(current) {
  const context = new AudioContext();
  const analyser = context.createAnalyser();
  analyser.fftSize = 512;
  context.createMediaStreamSource(current.stream).connect(analyser);
  current.audioContext = context;
  const canvas = $("meter");
  const paint = canvas.getContext("2d");
  const samples = new Float32Array(analyser.fftSize);
  const levels = new Array(44).fill(0);
  const draw = () => {
    analyser.getFloatTimeDomainData(samples);
    const rms = Math.sqrt(samples.reduce((sum, s) => sum + s * s, 0) / samples.length);
    levels.push(Math.min(1, rms * 8));
    levels.shift();
    paint.clearRect(0, 0, canvas.width, canvas.height);
    paint.fillStyle = talking ? "#b3401f" : "#aab8b0";
    levels.forEach((level, i) => {
      const height = 3 + level * (canvas.height - 3);
      paint.fillRect(i * 5, (canvas.height - height) / 2, 3, height);
    });
    current.meter = requestAnimationFrame(draw);
  };
  draw();
}

function setTalking(on) {
  talking = on;
  $("mic").setAttribute("aria-pressed", String(on));
  $("mic-label").textContent = on ? "Stop speaking" : "Start speaking";
}

async function toggleMic() {
  const button = $("mic");
  showNotice("");
  if (talking) {
    const current = link;
    setTalking(false);
    button.disabled = true;
    showProgress("Finishing…");
    await new Promise((resolve) => setTimeout(resolve, 400)); // let the last words arrive
    if (link === current && current) {
      current.mic.enabled = false;
      current.ws.send(JSON.stringify({ type: "capture", on: false }));
    }
    updateControls();
    return;
  }
  button.disabled = true;
  try {
    if (!link) {
      showProgress("Connecting…");
      await connect();
    }
    link.mic.enabled = true;
    link.ws.send(JSON.stringify({ type: "capture", on: true }));
    setTalking(true);
    showProgress("Listening…");
  } catch (error) {
    showProgress("");
    showNotice(error.message, true);
  }
  updateControls();
}

// ---------- my voice ----------

function fillVoice(samples) {
  voiceSamples = samples;
  const select = $("voice-language");
  for (const code of Object.keys(samples)) select.add(new Option(languages[code].name, code));
  showVoiceSample();
  checkVoice();
}

function showVoiceSample() {
  const code = $("voice-language").value;
  $("voice-sample").textContent = voiceSamples[code] || "";
  $("voice-sample").lang = code;
}

function setVoiceSaved(saved) {
  voiceSaved = saved;
  $("voice-state").textContent = saved ? "On" : "Off";
  $("voice-remove").hidden = !saved;
}

async function checkVoice() {
  try {
    setVoiceSaved((await api(`/api/voice?client_id=${encodeURIComponent(clientId)}`)).saved);
  } catch { /* the status badge already reports server problems */ }
}

async function recordVoice() {
  if (recorder) return recorder.stop();
  const message = $("voice-message");
  disconnect(); // one use of the microphone at a time
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
  } catch {
    message.textContent = "Microphone access was blocked or no microphone was found.";
    return;
  }
  const chunks = [];
  const active = new MediaRecorder(stream);
  recorder = active;
  active.ondataavailable = (e) => chunks.push(e.data);
  active.onstop = async () => {
    clearTimeout(limit);
    recorder = null;
    stream.getTracks().forEach((track) => track.stop());
    const button = $("voice-record");
    button.textContent = "Record the sentence";
    button.dataset.busy = "1";
    updateControls();
    message.textContent = "Checking the recording…";
    try {
      const query = new URLSearchParams({ client_id: clientId, language: $("voice-language").value, consent: "true" });
      await api(`/api/voice?${query}`, {
        method: "POST",
        headers: { "Content-Type": active.mimeType || "audio/webm" },
        body: new Blob(chunks, { type: active.mimeType }),
      });
      setVoiceSaved(true);
      message.textContent = "Saved for two hours. Now translate into Hindi, Telugu or Tamil.";
    } catch (error) {
      message.textContent = error.message;
    }
    delete button.dataset.busy;
    updateControls();
  };
  active.start();
  const limit = setTimeout(() => active.stop(), 14000);
  $("voice-record").textContent = "Stop recording";
  message.textContent = "Recording. Read the sentence, then press Stop.";
}

// ---------- history ----------

async function loadHistory() {
  let rows;
  try {
    rows = await api(`/api/history?client_id=${encodeURIComponent(clientId)}`);
  } catch (error) {
    $("history-note").textContent = error.message;
    return;
  }
  $("history-note").textContent = rows.length
    ? "Rate each translation from 1 (poor) to 5 (excellent). Text is saved; your recordings are not."
    : "Nothing saved yet. Text is saved; your recordings are not.";
  $("clear").hidden = !rows.length || !$("confirm-clear").hidden;
  $("history").replaceChildren(...rows.map(historyRow));
}

function historyRow(row) {
  const item = el("li");
  const when = new Date(row.created_at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
  const info = el("p", "meta", `${languages[row.source_lang].name} to ${languages[row.target_lang].name}`);
  info.append(el("br"), when);
  const text = el("div");
  const source = el("p", "heard", row.source_text);
  source.lang = row.source_lang;
  const target = el("p", "", row.translated_text);
  target.lang = row.target_lang;
  text.append(source, target);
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
        await api(`/api/history/${row.id}/rating`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ client_id: clientId, rating: score }),
        });
        [...rating.children].forEach((b, i) => b.setAttribute("aria-pressed", String(i + 1 === score)));
      } catch (error) {
        $("history-note").textContent = error.message;
      }
    };
    rating.append(button);
  }
  item.append(info, text, rating);
  return item;
}

function askClear(asking) {
  $("confirm-clear").hidden = !asking;
  $("clear").hidden = asking;
}

// ---------- events ----------

$("mic").onclick = toggleMic;
$("voice-language").onchange = showVoiceSample;
$("voice-consent").onchange = updateControls;
$("voice-record").onclick = recordVoice;
$("voice-remove").onclick = async () => {
  try {
    await api(`/api/voice?client_id=${encodeURIComponent(clientId)}`, { method: "DELETE" });
    setVoiceSaved(false);
    $("voice-message").textContent = "Your voice sample was removed.";
  } catch (error) {
    $("voice-message").textContent = error.message;
  }
};
translatedAudio.onended = () => { voiceQueue.shift(); playNextVoice(); };
$("play-original").onchange = (e) => { originalAudio.muted = !e.target.checked; };
$("next-passage").onclick = () => { passageIndex += 1; showPassage(); };
$("use-passage").onclick = () => {
  const list = window.PASSAGES[$("source").value];
  $("text").value = list[passageIndex++ % list.length];
  $("text").dispatchEvent(new Event("input"));
};
$("text").oninput = () => {
  $("count").textContent = `${$("text").value.length} / 2000`;
  updateControls();
};

$("text-input").onsubmit = async (e) => {
  e.preventDefault();
  const button = $("translate");
  if (button.disabled) return;
  button.dataset.busy = "1";
  updateControls();
  showNotice("");
  showProgress("Translating…");
  try {
    const result = await api("/api/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: $("text").value,
        source: $("source").value,
        target: $("target").value,
        client_id: clientId,
      }),
    });
    if (mode === "text") renderResult(result);
    loadHistory();
  } catch (error) {
    showNotice(error.message, true);
  }
  delete button.dataset.busy;
  showProgress("");
  updateControls();
};

$("source").onchange = () => {
  if (mode !== "room" && $("source").value === $("target").value) $("target").value = otherThan($("source").value);
  disconnect();
  passageIndex = 0;
  showPassage();
};
$("target").onchange = () => {
  if (mode !== "room" && $("source").value === $("target").value) $("source").value = otherThan($("target").value);
  disconnect();
  showPassage();
};
$("swap").onclick = () => {
  const from = $("source").value;
  $("source").value = $("target").value;
  $("target").value = from;
  disconnect();
  showPassage();
};

const tabs = ["solo", "text", "room"];
tabs.forEach((name, index) => {
  $(`tab-${name}`).onclick = () => setMode(name);
  $(`tab-${name}`).onkeydown = (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const next = tabs[(index + step + tabs.length) % tabs.length];
    setMode(next);
    $(`tab-${next}`).focus();
  };
});

$("room-code").value = Math.random().toString(36).slice(2, 8).toUpperCase();
$("room-join").onclick = async () => {
  showNotice("");
  $("room-join").disabled = true;
  try {
    await connect();
    joined = true;
    $("room-join").hidden = true;
    $("room-leave").hidden = false;
    $("room-code").disabled = true;
  } catch (error) {
    showNotice(error.message, true);
  }
  updateControls();
};
$("room-leave").onclick = disconnect;

$("clear").onclick = () => askClear(true);
$("clear-no").onclick = () => askClear(false);
$("clear-yes").onclick = async () => {
  try {
    await api(`/api/history?client_id=${encodeURIComponent(clientId)}`, { method: "DELETE" });
  } catch (error) {
    $("history-note").textContent = error.message;
  }
  $("confirm-clear").hidden = true;
  loadHistory();
};

checkStatus();
