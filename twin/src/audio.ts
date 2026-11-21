/** Procedural storm ambience — no audio assets. Starts after a user gesture. */
export class StormAudio {
  private ctx?: AudioContext;
  private gain?: GainNode;
  private master?: GainNode;
  muted = false;

  start() {
    if (this.ctx) return;
    const ctx = (this.ctx = new AudioContext());
    const len = ctx.sampleRate * 3, buf = ctx.createBuffer(1, len, ctx.sampleRate), d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
    const src = ctx.createBufferSource(); src.buffer = buf; src.loop = true;
    const hp = ctx.createBiquadFilter(); hp.type = "highpass"; hp.frequency.value = 1200;
    const lp = ctx.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 7500;
    this.gain = ctx.createGain(); this.gain.gain.value = 0;
    this.master = ctx.createGain(); this.master.gain.value = 0.8;
    src.connect(hp).connect(lp).connect(this.gain).connect(this.master).connect(ctx.destination);
    src.start();
  }

  setRain(i: number) {
    if (!this.ctx || !this.gain) return;
    this.gain.gain.setTargetAtTime(Math.min(1, i) * 0.22, this.ctx.currentTime, 0.4);
  }

  toggleMute() {
    this.muted = !this.muted;
    if (this.master && this.ctx) this.master.gain.setTargetAtTime(this.muted ? 0 : 0.8, this.ctx.currentTime, 0.1);
    return this.muted;
  }

  thunder(delayS: number) {
    const ctx = this.ctx, master = this.master;
    if (!ctx || !master) return;
    const len = ctx.sampleRate * 3.5, buf = ctx.createBuffer(1, len, ctx.sampleRate), d = buf.getChannelData(0);
    let last = 0;
    for (let i = 0; i < len; i++) {
      last = (last + 0.02 * (Math.random() * 2 - 1)) / 1.02;          // brown noise
      d[i] = last * 3.5 * Math.exp(-i / (ctx.sampleRate * 1.1)) * (0.6 + 0.4 * Math.sin(i / 3000));
    }
    const s = ctx.createBufferSource(); s.buffer = buf;
    const lp = ctx.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 220;
    const g = ctx.createGain(); g.gain.value = 1.6;
    s.connect(lp).connect(g).connect(master);
    s.start(ctx.currentTime + delayS);
  }
}
