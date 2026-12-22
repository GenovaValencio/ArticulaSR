import os
import tempfile
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

try:
    from flask_socketio import SocketIO
except ImportError:
    SocketIO = None

from faster_whisper import WhisperModel

from src.align import script_metrics
from src.asr_scratch import load_audio_mono_16k
from src.live import LiveManager
from src.presentation_metrics import compute_metrics
from src.scoring import score_presentation
from src.visual import sanitize_visual

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB
socketio = SocketIO(app, async_mode="threading") if SocketIO else None

# Gunakan 'small' (paling akurat untuk Bahasa Indonesia) atau 'base' (lebih ringan di CPU)
WHISPER_SIZE = os.getenv("WHISPER_MODEL", "small")
ASR_DEVICE = os.getenv("ASR_DEVICE", "cpu")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE", "int8")

_whisper_model = None


def get_whisper():
    global _whisper_model
    if _whisper_model is None:
        print(f"Memuat model pretrained faster-whisper '{WHISPER_SIZE}' ({ASR_DEVICE}, {COMPUTE_TYPE}) ...")
        _whisper_model = WhisperModel(WHISPER_SIZE, device=ASR_DEVICE, compute_type=COMPUTE_TYPE)
        print(f"Model faster-whisper '{WHISPER_SIZE}' siap.")
    return _whisper_model


def transcribe_audio(path, language="id"):
    """Penilaian akhir menggunakan faster-whisper dengan word timestamps."""
    audio = load_audio_mono_16k(path, sr=16000)
    audio_sec = len(audio) / 16000.0
    model = get_whisper()

    segments, _ = model.transcribe(
        audio,
        language=language,
        word_timestamps=True,
        vad_filter=True,
    )

    words = []
    full_texts = []
    for seg in segments:
        full_texts.append(seg.text.strip())
        if seg.words:
            for w in seg.words:
                clean_w = w.word.strip()
                if clean_w:
                    words.append({
                        "word": clean_w,
                        "start": round(float(w.start), 3),
                        "end": round(float(w.end), 3),
                        "probability": round(float(w.probability), 3),
                    })

    text = " ".join(full_texts).strip()
    return text, words, float(audio_sec)


def live_transcribe(audio, language="id"):
    """Transkripsi langsung menggunakan faster-whisper."""
    model = get_whisper()
    segments, _ = model.transcribe(
        audio,
        language=language,
        beam_size=1,
        vad_filter=True,
    )
    return " ".join(seg.text.strip() for seg in segments).strip()


# ---------------- Socket.IO: transkripsi langsung ----------------
live = LiveManager()

if socketio:
    @socketio.on("live_start")
    def on_live_start(data):
        sid = request.sid
        language = "en" if (data or {}).get("language") == "en" else "id"
        live.start(
            sid,
            lambda audio: live_transcribe(audio, language),
            lambda ev: socketio.emit("live", ev, to=sid),
            prepare=get_whisper,
        )

    @socketio.on("audio")
    def on_audio(data):
        live.feed(request.sid, data)

    @socketio.on("live_stop")
    def on_live_stop():
        live.stop(request.sid)

    @socketio.on("disconnect")
    def on_disconnect():
        live.stop(request.sid)


# ---------------- HTTP ----------------
@app.route("/")
def index():
    label = f"faster-whisper ({WHISPER_SIZE})"
    return render_template("index.html", asr_model=label, live_model=label,
                           live_available=socketio is not None)


@app.route("/health")
def health():
    return jsonify({
        "ok": True,
        "asr_model": f"faster-whisper-{WHISPER_SIZE}",
        "live_model": f"faster-whisper-{WHISPER_SIZE}",
        "live_available": socketio is not None,
    })


@app.route("/analyze", methods=["POST"])
def analyze():
    f = request.files.get("audio")
    if not f or not f.filename:
        return jsonify({"error": "Tidak ada file audio."}), 400
    language = "en" if request.form.get("language") == "en" else "id"
    suffix = Path(f.filename).suffix or ".wav"

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        f.save(tmp.name)
        tmp.close()
        t0 = time.time()
        text, words, audio_sec = transcribe_audio(tmp.name, language)
        t_asr = time.time() - t0

        metrics = compute_metrics(words)
        visual = sanitize_visual(request.form.get("visual"))
        if visual:
            metrics["visual"] = visual
        script = script_metrics(request.form.get("script", ""), text)
        if script:
            metrics["script"] = script
        score = score_presentation(metrics, visual=visual, script=script)
        return jsonify({
            "transcript": text, "metrics": metrics, "score": score,
            "visual_used": bool(visual), "script_used": "script_accuracy" in score.get("components", {}),
            "audio_seconds": round(audio_sec, 1), "asr_seconds": round(t_asr, 1),
            "asr_model": f"faster-whisper ({WHISPER_SIZE})",
        })
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


if __name__ == "__main__":
    print("Buka http://127.0.0.1:5000")
    if socketio:
        socketio.run(app, port=5000, debug=False, use_reloader=False)
    else:
        print("[!] flask-socketio belum terpasang: transkripsi langsung nonaktif. pip install flask-socketio simple-websocket")
        app.run(port=5000, debug=False)
