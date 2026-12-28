// Shared helpers and the signed-in state.
export const $ = (id) => document.getElementById(id);
export const LETTERS = { en: "A", hi: "अ", te: "అ", ta: "அ" };
export const state = { me: null, languages: {}, status: {} };

export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

export const groupId = (id) => `${id.slice(0, 4)} ${id.slice(4)}`.trim();
export const languageName = (code) => state.languages[code]?.name || code;
export const clock = (seconds) => `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;

export async function api(path, options = {}) {
  if (options.json !== undefined) {
    options = { ...options, headers: { "Content-Type": "application/json" }, body: JSON.stringify(options.json) };
  }
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Cannot reach Vaani. Check your internet connection.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 401 && state.me) location.reload(); // the session ended
    const error = new Error(typeof body.detail === "string" ? body.detail : "That was not accepted. Check what you entered.");
    error.status = response.status;
    throw error;
  }
  return body;
}

export const socketUrl = (path) => `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${path}`;

export async function openMic() {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("This browser cannot use the microphone here. Use the https:// address.");
  }
  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
  } catch (error) {
    throw new Error(error.name === "NotFoundError"
      ? "No microphone was found. Plug one in and try again."
      : "The microphone is blocked. Allow it from the address bar, then try again.");
  }
}
