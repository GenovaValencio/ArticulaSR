const fs = require("fs"), vm = require("vm"), assert = require("assert");
const Align = require("../app/static/align.js");
const Pose = require("../app/static/pose.js");

class El {
  constructor(tag) {
    this.tag = tag; this.children = []; this._text = ""; this.className = ""; this.value = "";
    this.disabled = false; this.checked = false; this.style = {}; this.dataset = {}; this.scrollTop = 0; this.scrollHeight = 0;
    this.listeners = {};
    this.classList = { _s: new Set(), add(c) { this._s.add(c); }, remove(c) { this._s.delete(c); },
      toggle(c, f) { f ? this._s.add(c) : this._s.delete(c); }, contains(c) { return this._s.has(c); } };
  }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(""); }
  set textContent(v) { this._text = String(v); this.children = []; }
  set innerHTML(v) { this._text = ""; this.children = []; }
  appendChild(c) { this.children.push(c); return c; }
  insertBefore(c) { this.children.push(c); return c; }
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
  querySelector() { return new El("x"); }
}
const els = {};
const document = {
  body: { dataset: { live: "true" } },
  getElementById: (id) => (els[id] = els[id] || new El("div")),
  createElement: (t) => new El(t),
  createTextNode: (t) => { const e = new El("#text"); e._text = t; return e; },
};
const handlers = {};
const fakeSocket = { connected: true, on: (ev, fn) => { handlers[ev] = fn; }, emit() {} };
const ctx = { document, Align, Pose, assert, handlers, console, setInterval: () => 0, clearInterval() {},
  performance: { now: () => 0 }, navigator: {}, io: () => fakeSocket, window: {}, fetch: async () => ({}),
  MediaRecorder: function () {}, MediaStream: function () {}, Blob: function () {}, URL: { createObjectURL: () => "" },
  FormData: function () {}, AudioContext: function () {} };
vm.createContext(ctx);

const page = fs.readFileSync(process.argv[2], "utf8");
const tests = `
;(() => {
  const classes = (id) => $(id).children.map((c) => c.className.trim());

  // 1) tanpa naskah: transkrip tampil (final vs sementara beda gaya), penghitung kosong
  handlers.live({ type: "ready" });
  assert($("liveNote").textContent.includes("Mendengarkan"));
  handlers.live({ type: "partial", text: "halo semua", audio_start: 0, audio_end: 1.5 });
  assert.strictEqual($("liveBox").textContent, "halo semua");
  assert($("liveBox").children.some((c) => c.className === "partial"), "teks sementara harus bergaya berbeda");
  assert.strictEqual($("cS").textContent, "-");
  assert($("scriptView").classList.contains("hidden"));
  handlers.live({ type: "final", text: "halo semua", audio_start: 0, audio_end: 1.5 });
  assert.strictEqual($("liveBox").textContent, "halo semua");
  assert($("liveHint").textContent.includes("Isi naskah"));

  // 2) dengan naskah: bagian yang belum dibaca = 'pending' (BUKAN deletion); lalu substitusi
  liveFinals = []; livePartial = "";
  $("script").value = "Selamat pagi semuanya, hari ini saya akan menjelaskan proyek kami dengan sangat jelas.";
  renderLive();
  assert(!$("scriptView").classList.contains("hidden"));
  handlers.live({ type: "final", text: "selamat pagi semuanya hari ini saya akan menjelaskan proyek", audio_start: 0, audio_end: 5 });
  assert.deepStrictEqual([$("cS").textContent, $("cD").textContent, $("cI").textContent], ["0", "0", "0"]);
  assert(classes("scriptView").slice(-4).every((c) => c === "w-pending"), JSON.stringify(classes("scriptView")));
  handlers.live({ type: "final", text: "kami dengan sangat jelasss", audio_start: 5.5, audio_end: 9 });
  assert.strictEqual($("cS").textContent, "1");
  assert(Array.from($("scriptView").children).some((c) => c.className.includes("w-sub") && c.textContent.includes("jelasss")),
         "kata yang terdengar harus tampil di samping kata naskah yang salah");

  // 3) banyak kata terlewat -> deletion + saran 'terlalu cepat'
  liveFinals = []; livePartial = "";
  $("script").value = "satu dua tiga empat lima enam tujuh delapan sembilan sepuluh sebelas dua belas";
  renderLive();
  handlers.live({ type: "final", text: "satu tiga lima enam delapan sepuluh sebelas dua belas", audio_start: 0, audio_end: 4 });
  assert.strictEqual($("cD").textContent, "4");
  assert(classes("scriptView").filter((c) => c === "w-del").length === 4);
  assert($("liveHint").textContent.includes("terlewat"), $("liveHint").textContent);

  // 4) salah ucap: 2/9 kata (22%) -> peringatan ringan; 3/9 (33%) -> saran artikulasi
  liveFinals = []; livePartial = "";
  $("script").value = "kucing hitam makan ikan segar di dapur pagi ini";
  renderLive();
  handlers.live({ type: "final", text: "kucing hitam makam iman segar di dapur pagi ini", audio_start: 0, audio_end: 6 });
  assert.strictEqual($("cS").textContent, "2");
  assert($("liveHint").textContent.includes("meleset"), $("liveHint").textContent);
  liveFinals = []; livePartial = "";
  handlers.live({ type: "final", text: "kucing hitam makam iman segar di dapur pagi ino", audio_start: 0, audio_end: 6 });
  assert.strictEqual($("cS").textContent, "3");
  assert($("liveHint").textContent.includes("artikulasi"), $("liveHint").textContent);

  // 5) kecepatan dihitung dari waktu berbicara saja (>= 5 dtk), bukan dari jeda
  liveFinals = []; livePartial = "";
  handlers.live({ type: "final", text: Array(20).fill("kata").join(" "), audio_start: 0, audio_end: 6 });
  handlers.live({ type: "final", text: Array(20).fill("kata").join(" "), audio_start: 30, audio_end: 36 });
  assert.strictEqual($("cWpm").textContent, "200");   // 40 kata / 12 dtk bicara = 200/menit (jeda 24 dtk diabaikan)

  // 6) event lag/error/stopped
  handlers.live({ type: "lag", buffered_sec: 18.2 });
  assert($("liveNote").textContent.includes("tertinggal"));
  handlers.live({ type: "error", message: "boom" });
  assert($("liveNote").textContent.includes("boom"));
  handlers.live({ type: "stopped" });
  assert($("liveNote").textContent.includes("selesai"));
})();
`;
try {
  vm.runInContext(page + tests, ctx);
} catch (e) { console.error("TES UI GAGAL:", e.message, "\n", (e.stack || "").split("\n").filter((l) => l.includes("evalmachine")).slice(0, 2).join("\n")); process.exit(1); }
console.log("live_ui_test: semua tes lolos");
