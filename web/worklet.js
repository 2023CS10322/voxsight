// Packs microphone audio into 512-sample PCM16 frames at 16 kHz.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.out = new Int16Array(512);
    this.n = 0;
    this.step = sampleRate / 16000;   // 1 when the context already runs at 16 kHz
    this.pos = 0;
    this.last = 0;
  }
  process(inputs) {
    const x = inputs[0][0];
    if (!x) return true;
    while (this.pos < x.length) {
      const i = Math.floor(this.pos), f = this.pos - i;
      const a = i === 0 ? this.last : x[i - 1];
      const v = Math.max(-1, Math.min(1, a + (x[i] - a) * f));
      this.out[this.n++] = v * 32767;
      if (this.n === 512) {
        this.port.postMessage(this.out.buffer.slice(0));
        this.n = 0;
      }
      this.pos += this.step;
    }
    this.pos -= x.length;
    this.last = x[x.length - 1];
    return true;
  }
}
registerProcessor("capture", Capture);
