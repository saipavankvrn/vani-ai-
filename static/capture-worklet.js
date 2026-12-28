// Fallback capture: microphone to 16 kHz mono 16-bit PCM in 100 ms packets.
class PcmCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / 16000; // input samples per output sample
    this.sum = 0;
    this.count = 0;
    this.phase = 0;
    this.packet = new Int16Array(1600);
    this.length = 0;
  }

  process(inputs) {
    const input = inputs[0][0];
    if (!input) return true;
    for (const sample of input) {
      this.sum += sample;
      this.count += 1;
      this.phase += 1;
      if (this.phase < this.step) continue;
      this.phase -= this.step;
      // Averaging the group is a simple low-pass before downsampling.
      const value = Math.max(-1, Math.min(1, this.sum / this.count));
      this.sum = 0;
      this.count = 0;
      this.packet[this.length++] = value * 32767;
      if (this.length === this.packet.length) {
        this.port.postMessage(this.packet.buffer, [this.packet.buffer]);
        this.packet = new Int16Array(1600);
        this.length = 0;
      }
    }
    return true;
  }
}
registerProcessor("pcm-capture", PcmCapture);
