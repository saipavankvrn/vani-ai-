// The audio connection: WebRTC with two tracks (original voice, translated voice), or the same
// two paths over the WebSocket when WebRTC cannot connect.
import { openMic, socketUrl, state } from "./ui.js";

let webrtcFailed = false; // remembered for this visit

export class Media {
  // join: {mode, speak, hear, call_id}
  constructor({ join, stream, onEvent, onLost }) {
    this.join = join;
    this.stream = stream;
    this.onEvent = onEvent;
    this.onLost = onLost;
    this.mic = stream?.getAudioTracks()[0];
    this.original = new Audio();
    this.translated = new Audio();
    this.original.muted = true;
    this.queue = []; // fallback: translated clips waiting to be played
    this.capturing = false;
    this.muted = false;
    this.hold = false;     // keep translated clips back until Stop (practice without headphones)
    this.headphones = false;
    this.speaking = false; // a translation is on the loudspeaker
    this.hearing = false;  // the server says you are in the middle of a sentence
    this.waitingSince = 0;
    this.closed = false;
    this.translated.onended = () => this.clipDone();
    this.translated.onerror = () => this.clipDone();
    this.translated.onpause = () => { if (!this.translated.ended) this.clipDone(); }; // interrupted
    this.translated.onplaying = () => {
      if (this.pc) return;
      clearTimeout(this.watchdog); // never leave the microphone off if the clip stalls
      const seconds = Number.isFinite(this.translated.duration) ? this.translated.duration : 30;
      this.watchdog = setTimeout(() => this.clipDone(), seconds * 1000 + 3000);
    };
  }

  static async open(options) {
    const stream = options.stream || await openMic();
    if (state.status.webrtc && !webrtcFailed) {
      const attempt = new Media({ ...options, stream });
      try {
        await attempt.connect(false);
        return attempt;
      } catch (error) {
        attempt.close({ keepStream: error.webrtcFailed });
        if (!error.webrtcFailed) throw error;
        webrtcFailed = true;
        await new Promise((resolve) => setTimeout(resolve, 500)); // let the server free the seat
      }
    }
    const media = new Media({ ...options, stream });
    try {
      await media.connect(true);
    } catch (error) {
      media.close();
      throw error;
    }
    return media;
  }

  async connect(useSocket) {
    const pc = useSocket ? null : new RTCPeerConnection({ iceServers: state.status.ice_servers || [] });
    this.pc = pc;
    let first, second;
    if (pc) {
      first = pc.addTransceiver(this.mic, { direction: "sendrecv", streams: [this.stream] });
      second = pc.addTransceiver("audio", { direction: "recvonly" });
      await pc.setLocalDescription(await pc.createOffer());
      await new Promise((resolve) => {
        if (pc.iceGatheringState === "complete") return resolve();
        pc.addEventListener("icegatheringstatechange", () => pc.iceGatheringState === "complete" && resolve());
        setTimeout(resolve, 3000);
      });
    }

    const ws = new WebSocket(socketUrl("/ws"));
    this.ws = ws;
    ws.binaryType = "arraybuffer";
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("The server did not answer. Try again.")), 20000);
      const done = () => { clearTimeout(timer); resolve(); };
      const fail = (message) => { clearTimeout(timer); reject(new Error(message)); };
      ws.onopen = () => ws.send(JSON.stringify({
        ...this.join, type: pc ? "offer" : "join", sdp: pc?.localDescription.sdp,
      }));
      ws.onerror = () => fail("Cannot reach Vaani.");
      ws.onclose = () => {
        fail("The connection was closed.");
        if (!this.closed && this.ready) this.onLost();
      };
      ws.onmessage = async ({ data }) => {
        if (data instanceof ArrayBuffer) return this.playOriginal(data);
        const message = JSON.parse(data);
        if (message.type === "answer") {
          try {
            await pc.setRemoteDescription({ type: "answer", sdp: message.sdp });
            done();
          } catch {
            fail("Could not set up audio.");
          }
        } else if (message.type === "joined") {
          done();
        } else if (message.type === "error" && message.fatal) {
          fail(message.message);
          if (this.ready) this.onEvent(message);
        } else {
          this.receive(message);
        }
      };
    });

    this.context = new AudioContext();
    this.context.resume().catch(() => {});
    if (pc) {
      // Track 0 is the untouched original voice, track 1 the translated voice.
      this.original.srcObject = new MediaStream([first.receiver.track]);
      this.translated.srcObject = new MediaStream([second.receiver.track]);
      this.original.play().catch(() => {});
      this.translated.play().catch(() => {});
      await waitForWebRTC(pc);
      this.watchTranslated(second.receiver.track);
    } else {
      await this.startSocketAudio();
    }
    this.analyser = this.context.createAnalyser();
    this.analyser.fftSize = 512;
    this.context.createMediaStreamSource(this.stream).connect(this.analyser);
    this.applyMic();
    this.ready = true;
  }

  receive(message) {
    if (message.type === "hearing") {
      this.hearing = message.on;
      if (!message.on) this.playNext();
      return;
    }
    if (!this.pc && message.audio && !message.mine && (message.type === "result" || message.type === "clarify")) {
      this.queue.push(`data:audio/mpeg;base64,${message.audio}`);
      this.playNext();
    }
    this.onEvent(message);
  }

  // Turn-taking, unless you wear headphones: a translation waits while you are mid-sentence, and
  // the microphone is off while it plays. So the app can never hear itself and answer itself.
  playNext() {
    clearTimeout(this.waiting);
    if (this.pc || this.playing || this.hold || this.closed || !this.queue.length) return;
    if (this.hearing && !this.headphones) {
      this.waitingSince ||= performance.now();
      if (performance.now() - this.waitingSince < 25000) { // the longest sentence is 20 s
        this.waiting = setTimeout(() => this.playNext(), 500);
        return;
      }
    }
    this.waitingSince = 0;
    this.playing = true;
    this.setSpeaking(true);
    this.translated.src = this.queue[0];
    this.translated.play().catch(() => {
      this.queue.length = 0;
      this.clipDone();
      this.onEvent({ type: "notice", message: "Your browser blocked the sound. Tap the screen, then carry on." });
    });
  }

  clipDone() {
    if (!this.playing) return;
    this.playing = false;
    clearTimeout(this.watchdog);
    this.queue.shift();
    if (this.queue.length && !this.hold) return this.playNext();
    this.quietTimer = setTimeout(() => { if (!this.playing) this.setSpeaking(false); }, 400); // room echo
  }

  // On the WebRTC path the translated voice is a live track, so listen for when it is speaking.
  watchTranslated(track) {
    const analyser = this.context.createAnalyser();
    analyser.fftSize = 512;
    this.context.createMediaStreamSource(new MediaStream([track])).connect(analyser);
    const samples = new Float32Array(analyser.fftSize);
    let quietSince = 0;
    this.watcher = setInterval(() => {
      analyser.getFloatTimeDomainData(samples);
      const loud = samples.some((s) => Math.abs(s) > 0.02);
      if (loud) quietSince = 0;
      else quietSince ||= performance.now();
      const speaking = loud || (this.speaking && performance.now() - quietSince < 600);
      if (speaking !== this.speaking) this.setSpeaking(speaking);
    }, 100);
  }

  setSpeaking(on) {
    clearTimeout(this.quietTimer);
    const changed = this.speaking !== on;
    this.speaking = on;
    this.applyMic();
    if (changed) this.onEvent({ type: "playback", on });
  }

  applyMic() {
    if (this.mic) this.mic.enabled = this.capturing && !this.muted && (this.headphones || !this.speaking);
  }

  release() {
    this.hold = false;
    this.playNext();
  }

  setCapturing(on) {
    this.capturing = on;
    this.applyMic();
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify({ type: "capture", on }));
  }

  async startSocketAudio() {
    await this.context.audioWorklet.addModule("/static/capture-worklet.js");
    const capture = new AudioWorkletNode(this.context, "pcm-capture", { numberOfOutputs: 0 });
    capture.port.onmessage = ({ data }) => {
      // A disabled microphone sends silence, which is what ends a sentence on the server.
      // Drop audio rather than queue it on a slow link.
      if (this.capturing && this.ws.readyState === WebSocket.OPEN && this.ws.bufferedAmount < 64000) this.ws.send(data);
    };
    this.context.createMediaStreamSource(this.stream).connect(capture);
    this.playAt = 0;
  }

  playOriginal(data) {
    const context = this.context;
    if (!context || this.original.muted) return;
    const pcm = new Int16Array(data);
    const buffer = context.createBuffer(1, pcm.length, 16000);
    buffer.getChannelData(0).set(Float32Array.from(pcm, (s) => s / 32768));
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    if (this.playAt < context.currentTime || this.playAt > context.currentTime + 0.5) {
      this.playAt = context.currentTime + 0.1; // small playback buffer; stay live
    }
    source.start(this.playAt);
    this.playAt += buffer.duration;
  }

  level() {
    if (!this.analyser || !this.mic.enabled) return 0;
    const samples = new Float32Array(this.analyser.fftSize);
    this.analyser.getFloatTimeDomainData(samples);
    return Math.sqrt(samples.reduce((sum, s) => sum + s * s, 0) / samples.length);
  }

  close({ keepStream = false } = {}) {
    this.closed = true;
    this.queue.length = 0;
    this.translated.onended = this.translated.onerror = this.translated.onpause = this.translated.onplaying = null;
    for (const timer of [this.waiting, this.watchdog, this.quietTimer]) clearTimeout(timer);
    clearInterval(this.watcher);
    this.translated.pause();
    this.original.pause();
    this.translated.srcObject = this.original.srcObject = null;
    this.context?.close().catch(() => {});
    this.ws?.close();
    this.pc?.close();
    if (!keepStream) this.stream?.getTracks().forEach((track) => track.stop());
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
