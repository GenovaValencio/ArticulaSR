class Resampler {
  constructor(inRate, outRate) {
    this.ratio = inRate / outRate;
    this.carry = new Float32Array(0);
    this.t = 0;
  }
  push(input) {
    var x = input;
    if (this.carry.length) {
      x = new Float32Array(this.carry.length + input.length);
      x.set(this.carry, 0); x.set(input, this.carry.length);
    }
    var out = [], t = this.t, r = this.ratio;
    while (t + r <= x.length + 1e-9) {
      var a = t, b = Math.min(t + r, x.length), sum = 0, i = Math.floor(a);
      while (i < b) { var lo = Math.max(a, i), hi = Math.min(b, i + 1); sum += x[i] * (hi - lo); i++; }
      out.push(sum / r);
      t += r;
    }
    var k = Math.floor(t);
    this.carry = x.slice(k);
    this.t = t - k;
    return out;
  }
}

function floatToInt16(arr) {
  var out = new Int16Array(arr.length);
  for (var i = 0; i < arr.length; i++) {
    var s = Math.max(-1, Math.min(1, arr[i]));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

if (typeof AudioWorkletProcessor !== "undefined") {
  class PCMCapture extends AudioWorkletProcessor {
    constructor() {
      super();
      this.rs = new Resampler(sampleRate, 16000);   // sampleRate = global milik AudioWorkletGlobalScope
      this.pending = [];
    }
    process(inputs) {
      var ch = inputs[0] && inputs[0][0];
      if (ch && ch.length) {
        var out = this.rs.push(ch);
        for (var k = 0; k < out.length; k++) this.pending.push(out[k]);
        if (this.pending.length >= 1600) {            // 100 ms
          var i16 = floatToInt16(this.pending);
          this.pending = [];
          this.port.postMessage(i16.buffer, [i16.buffer]);
        }
      }
      return true;
    }
  }
  registerProcessor("pcm-capture", PCMCapture);
}

if (typeof module !== "undefined" && module.exports) module.exports = { Resampler: Resampler, floatToInt16: floatToInt16 };
