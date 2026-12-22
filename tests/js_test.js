const assert = require("assert");
const Align = require("../app/static/align.js");
const { Resampler, floatToInt16 } = require("../app/static/pcm-worklet.js");

const ops = (ref, hyp) => { const r = Align.align(Align.words(ref), Align.words(hyp)); return [r.ops.map((o) => o.t), r.covered]; };
assert.deepStrictEqual(ops("saya makan nasi", "saya makan nasi"), [["ok", "ok", "ok"], 3]);
assert.deepStrictEqual(ops("saya makan nasi", "saya makan nasib"), [["ok", "ok", "sub"], 3]);
assert.deepStrictEqual(ops("saya makan nasi goreng", "saya nasi goreng"), [["ok", "del", "ok", "ok"], 4]);
assert.deepStrictEqual(ops("saya makan", "saya sudah makan"), [["ok", "ins", "ok"], 2]);
assert.deepStrictEqual(ops("saya makan nasi goreng enak sekali", "saya makan nasi"), [["ok", "ok", "ok"], 3]);
assert.deepStrictEqual(ops("saya makan", ""), [[], 0]);
const r = Align.align(Align.words("Saya makan nasi goreng, enak sekali!"), Align.words("saya makan nasi enak sekali"));
assert.strictEqual(r.D, 1); assert.strictEqual(r.S, 0); assert.strictEqual(r.I, 0);
assert.strictEqual(Align.normalize("Anak-anak, Don't!"), "anak anak dont");

function sine(n, rate, f = 440) { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = 0.5 * Math.sin(2 * Math.PI * f * i / rate); return a; }
const x48 = sine(4800, 48000);
const whole = new Resampler(48000, 16000).push(x48);
assert(Math.abs(whole.length - 1600) <= 1, "panjang keluaran " + whole.length);
const rs = new Resampler(48000, 16000); let streamed = [];
for (let i = 0; i < x48.length; i += 128) streamed = streamed.concat(rs.push(x48.subarray(i, i + 128)));
assert(Math.abs(streamed.length - whole.length) <= 1);
for (let i = 0; i < Math.min(streamed.length, whole.length); i++) assert(Math.abs(streamed[i] - whole[i]) < 1e-6, "beda di " + i);
const ref16 = sine(1600, 16000);
let zc = (arr) => { let c = 0; for (let i = 1; i < arr.length; i++) if (arr[i - 1] < 0 && arr[i] >= 0) c++; return c; };
assert(Math.abs(zc(whole) - zc(ref16)) <= 1, `zero-crossing ${zc(whole)} vs ${zc(ref16)}`);
const same = new Resampler(16000, 16000).push(sine(320, 16000));
assert.strictEqual(same.length, 320);
const w441 = new Resampler(44100, 16000).push(sine(4410, 44100));
assert(Math.abs(w441.length - 1600) <= 1);

const i16 = floatToInt16([0, 1, -1, 2, -2, 0.5]);
assert.deepStrictEqual(Array.from(i16), [0, 32767, -32768, 32767, -32768, 16383]);

console.log("js_test: semua tes lolos (align.js, resampler, int16)");
