import threading
import time

import numpy as np

SR = 16000
FRAME = 320  # 20 ms @ 16 kHz


class LiveTranscriber:
    def __init__(self, transcribe_fn, sample_rate=SR, partial_every=1.5, max_segment=10.0,
                 silence_end=0.6, min_speech=0.3, max_buffer=30.0):
        self._fn = transcribe_fn
        self.sr = sample_rate
        self.partial_every, self.max_segment = partial_every, max_segment
        self.silence_end, self.min_speech, self.max_buffer = silence_end, min_speech, max_buffer
        self._lock = threading.Lock()
        self._buf = np.zeros(0, dtype=np.float32)
        self._abs_start = 0          # indeks sampel absolut dari buf[0]
        self._since_partial = 0
        self._noise = 0.003
        self._lag_warned_at = 0.0
        self.dropped_seconds = 0.0

    # ----- masukan audio (dipanggil dari thread socket) -----
    def feed(self, pcm_bytes: bytes):
        usable = len(pcm_bytes) // 2 * 2
        x = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
        with self._lock:
            self._buf = np.concatenate([self._buf, x])
            self._since_partial += len(x)
            limit = int(self.max_buffer * self.sr)
            if len(self._buf) > limit:  # transkripsi tertinggal terlalu jauh -> buang yang terlama
                drop = len(self._buf) - limit
                self._buf = self._buf[drop:]
                self._abs_start += drop
                self.dropped_seconds += drop / self.sr

    # ----- VAD energi sederhana -----
    def _speech_flags(self, audio):
        nf = len(audio) // FRAME
        if nf == 0:
            return np.zeros(0, dtype=bool)
        rms = np.sqrt((audio[: nf * FRAME].reshape(nf, FRAME) ** 2).mean(axis=1))
        self._noise = 0.9 * self._noise + 0.1 * min(float(np.percentile(rms, 10)), 0.02)
        thr = float(np.clip(3 * self._noise, 0.008, 0.04))
        return rms > thr

    def _run(self, audio):
        return (self._fn(audio) or "").strip()

    def _consume(self, n):
        with self._lock:
            self._buf = self._buf[n:]
            self._abs_start += n
            self._since_partial = len(self._buf)  # audio yang datang saat transkripsi = segmen berikutnya

    def _event(self, kind, text, abs0, flags):
        idx = np.nonzero(flags)[0]
        t0 = (abs0 + int(idx[0]) * FRAME) / self.sr if len(idx) else abs0 / self.sr
        t1 = (abs0 + (int(idx[-1]) + 1) * FRAME) / self.sr if len(idx) else t0
        return {"type": kind, "text": text, "audio_start": round(t0, 2), "audio_end": round(t1, 2)}

    # ----- satu langkah pemrosesan (dipanggil berkala oleh worker) -----
    def step(self, force_final=False):
        with self._lock:
            snap, abs0, since = self._buf.copy(), self._abs_start, self._since_partial
        n = len(snap)
        events = []
        if n < FRAME * 5:
            return events

        if n >= 1.5 * self.max_segment * self.sr and time.time() - self._lag_warned_at > 5:
            self._lag_warned_at = time.time()
            events.append({"type": "lag", "buffered_sec": round(n / self.sr, 1)})

        flags = self._speech_flags(snap)
        speech_sec = float(flags.sum()) * FRAME / self.sr
        if speech_sec < self.min_speech:
            if n > self.sr and not force_final:  # hanya hening/noise: sisakan 0,4 dtk untuk awal ucapan
                self._consume(n - int(0.4 * self.sr))
            elif force_final:
                self._consume(n)
            return events

        trailing = 0
        for f in flags[::-1]:
            if f:
                break
            trailing += 1
        trail_sec = trailing * FRAME / self.sr

        if force_final or trail_sec >= self.silence_end or n >= self.max_segment * self.sr:
            text = self._run(snap)
            self._consume(n)
            if text:
                events.append(self._event("final", text, abs0, flags))
        elif since >= self.partial_every * self.sr:
            text = self._run(snap)
            with self._lock:
                self._since_partial = max(0, self._since_partial - since)
            if text:
                events.append(self._event("partial", text, abs0, flags))
        return events

    def flush(self):
        """Dipanggil saat berhenti: finalisasi sisa ucapan."""
        return self.step(force_final=True)


class LiveSession:
    def __init__(self, transcribe_fn, emit, prepare=None, **kw):
        self.tr = LiveTranscriber(transcribe_fn, **kw)
        self.emit, self.prepare = emit, prepare
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()

    def feed(self, data):
        self.tr.feed(data)

    def _loop(self):
        try:
            if self.prepare:
                self.emit({"type": "loading"})
                self.prepare()
            self.emit({"type": "ready"})
            while not self._stop.is_set():
                try:
                    for ev in self.tr.step():
                        self.emit(ev)
                except Exception as e:  # kegagalan ASR tidak boleh mematikan sesi
                    self.emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
                    time.sleep(1.0)
                self._stop.wait(0.2)
        except Exception as e:
            self.emit({"type": "error", "message": f"{type(e).__name__}: {e}"})

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=60)
        try:
            for ev in self.tr.flush():
                self.emit(ev)
        except Exception as e:
            self.emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
        self.emit({"type": "stopped"})


class LiveManager:
    """Satu sesi per koneksi (sid)."""

    def __init__(self):
        self._sessions = {}
        self._lock = threading.Lock()

    def start(self, sid, transcribe_fn, emit, prepare=None):
        self.stop(sid)
        s = LiveSession(transcribe_fn, emit, prepare)
        with self._lock:
            self._sessions[sid] = s
        s.start()

    def feed(self, sid, data):
        s = self._sessions.get(sid)
        if s and isinstance(data, (bytes, bytearray, memoryview)):
            s.feed(bytes(data))

    def stop(self, sid):
        with self._lock:
            s = self._sessions.pop(sid, None)
        if s:
            s.stop()
