import base64
import queue
import sys
import tempfile
import uuid
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from faster_whisper import WhisperModel

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.align import script_metrics
from src.live import LiveManager
from src.presentation_metrics import compute_metrics
from src.scoring import score_presentation
from src.visual import sanitize_visual


MODEL_SIZE = "tiny"
SUPPORTED_AUDIO = {".flac", ".m4a", ".mp3", ".mp4", ".ogg", ".wav", ".webm"}

live_camera = components.declare_component(
    "articula_live_camera",
    path=str(Path(__file__).parent / "live_camera"),
)
live_microphone = components.declare_component(
    "articula_live_microphone",
    path=str(Path(__file__).parent / "live_microphone"),
)


@st.cache_resource(show_spinner=False)
def get_whisper_model(model_size):
    return WhisperModel(model_size, device="cpu", compute_type="int8")


@st.cache_resource(show_spinner=False)
def get_live_manager():
    return LiveManager()


def live_transcribe(audio, language):
    segments, _ = get_whisper_model(MODEL_SIZE).transcribe(
        audio,
        language=language,
        beam_size=1,
        vad_filter=True,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def transcribe_audio(audio_bytes, filename, language):
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_AUDIO:
        raise ValueError("Format audio tidak didukung.")

    with tempfile.TemporaryDirectory() as temp_dir:
        audio_path = Path(temp_dir) / f"presentation{suffix}"
        audio_path.write_bytes(audio_bytes)
        segments, info = get_whisper_model(MODEL_SIZE).transcribe(
            str(audio_path),
            language=language,
            word_timestamps=True,
            vad_filter=True,
        )

        words = []
        transcript_parts = []
        for segment in segments:
            transcript_parts.append(segment.text.strip())
            if segment.words:
                for word in segment.words:
                    clean_word = word.word.strip()
                    if clean_word:
                        words.append(
                            {
                                "word": clean_word,
                                "start": round(float(word.start), 3),
                                "end": round(float(word.end), 3),
                                "probability": round(float(word.probability), 3),
                            }
                        )

        return " ".join(transcript_parts).strip(), words, float(info.duration)


def analyze_presentation(transcript, words, audio_seconds, visual, script_text):
    metrics = compute_metrics(words)
    if visual:
        metrics["visual"] = visual

    script = script_metrics(script_text, transcript)
    if script:
        metrics["script"] = script

    score = score_presentation(metrics, visual=visual, script=script)
    return {
        "transcript": transcript,
        "metrics": metrics,
        "score": score,
        "audio_seconds": round(audio_seconds, 1),
        "visual_used": bool(visual),
        "script_used": "script_accuracy" in score.get("components", {}),
    }


st.set_page_config(page_title="Articula — Penilai Presentasi", layout="wide")
st.title("Articula — Penilai Presentasi")
st.caption(
    "Video kamera diproses di browser; hanya ringkasan metrik visual yang dikirim. "
    "Audio mikrofon atau unggahan diproses server untuk transkripsi Whisper."
)

if "session_id" not in st.session_state:
    st.session_state["session_id"] = 0
if "camera_snapshot" not in st.session_state:
    st.session_state["camera_snapshot"] = None
if "analysis_result" not in st.session_state:
    st.session_state["analysis_result"] = None
if "live_sid" not in st.session_state:
    st.session_state["live_sid"] = uuid.uuid4().hex
if "live_active" not in st.session_state:
    st.session_state["live_active"] = False
if "mic_last_seq" not in st.session_state:
    st.session_state["mic_last_seq"] = -1
if "live_queue" not in st.session_state:
    st.session_state["live_queue"] = None
if "live_finals" not in st.session_state:
    st.session_state["live_finals"] = []
if "live_partial" not in st.session_state:
    st.session_state["live_partial"] = ""
if "live_status" not in st.session_state:
    st.session_state["live_status"] = "Mikrofon belum aktif."
if "live_error" not in st.session_state:
    st.session_state["live_error"] = None

if st.button("Mulai sesi baru"):
    if st.session_state["live_active"]:
        get_live_manager().stop(st.session_state["live_sid"])
    st.session_state["session_id"] += 1
    st.session_state["camera_snapshot"] = None
    st.session_state["analysis_result"] = None
    st.session_state["live_sid"] = uuid.uuid4().hex
    st.session_state["live_active"] = False
    st.session_state["mic_last_seq"] = -1
    st.session_state["live_queue"] = None
    st.session_state["live_finals"] = []
    st.session_state["live_partial"] = ""
    st.session_state["live_status"] = "Mikrofon belum aktif."
    st.session_state["live_error"] = None
    st.rerun()

language_label = st.selectbox(
    "Bahasa presentasi",
    ["Bahasa Indonesia", "English"],
    disabled=st.session_state["live_active"],
)
language = "id" if language_label == "Bahasa Indonesia" else "en"
script_text = st.text_area(
    "Naskah latihan (opsional)",
    height=100,
    disabled=st.session_state["live_active"],
)

st.subheader("1. Kamera live (opsional)")
st.caption(
    "Mulai kamera sebelum berbicara, lalu pilih Selesai setelah presentasi. "
    "Minimal sekitar 4 detik diperlukan. Analisis arah kepala ini bukan pelacakan mata."
)
camera_value = live_camera(
    default=None,
    key=f"live-camera-{st.session_state['session_id']}",
)
if camera_value != st.session_state["camera_snapshot"]:
    st.session_state["camera_snapshot"] = camera_value
    st.session_state["analysis_result"] = None

visual = sanitize_visual(camera_value)
if visual:
    st.success(
        f"Sampel kamera siap: wajah terlihat {visual['face_visible_pct']}% dan "
        f"kepala menghadap kamera {visual['facing_camera_pct']}%."
    )
elif isinstance(camera_value, dict) and camera_value.get("error"):
    st.warning(camera_value["error"])
else:
    st.info("Belum ada sampel kamera. Skor dapat dihitung hanya dari audio.")

st.subheader("2. Mikrofon live / audio")
audio_source = st.radio(
    "Sumber audio",
    ["Mikrofon live (transkripsi saat berbicara)", "Unggah file audio"],
    horizontal=True,
    disabled=st.session_state["live_active"],
)
if audio_source == "Mikrofon live (transkripsi saat berbicara)":
    mic_value = live_microphone(
        default=None,
        language=language,
        key=f"live-microphone-{st.session_state['session_id']}",
    )
    if isinstance(mic_value, dict):
        sequence = mic_value.get("seq")
        if isinstance(sequence, int) and sequence > st.session_state["mic_last_seq"]:
            state = mic_value.get("state")
            manager = get_live_manager()
            live_sid = st.session_state["live_sid"]
            if state in {"started", "chunk"} and not st.session_state["live_active"]:
                events = queue.Queue()
                st.session_state["live_queue"] = events
                st.session_state["live_finals"] = []
                st.session_state["live_partial"] = ""
                st.session_state["live_error"] = None
                st.session_state["analysis_result"] = None
                st.session_state["live_status"] = "Menyiapkan Whisper tiny..."
                manager.start(
                    live_sid,
                    lambda audio: live_transcribe(audio, language),
                    events.put,
                    prepare=lambda: get_whisper_model(MODEL_SIZE),
                )
                st.session_state["live_active"] = True
            if state == "chunk" and st.session_state["live_active"]:
                pcm = base64.b64decode(mic_value["pcm"], validate=True)
                manager.feed(live_sid, pcm)
            elif state == "stopped":
                if st.session_state["live_active"]:
                    if mic_value.get("pcm"):
                        manager.feed(
                            live_sid,
                            base64.b64decode(mic_value["pcm"], validate=True),
                        )
                    manager.stop(live_sid)
                st.session_state["live_active"] = False
                st.session_state["live_status"] = "Rekaman selesai. Menyusun penilaian akhir..."
                encoded_audio = mic_value.get("audio_base64")
                filename = mic_value.get("filename")
                if not isinstance(encoded_audio, str) or not encoded_audio or not isinstance(filename, str):
                    st.session_state["live_error"] = "Rekaman kosong atau format audio tidak tersedia."
                else:
                    audio_bytes = base64.b64decode(encoded_audio, validate=True)
                    with st.spinner("Menyusun transkrip akhir dan penilaian..."):
                        transcript, words, audio_seconds = transcribe_audio(
                            audio_bytes,
                            filename,
                            language,
                        )
                        st.session_state["analysis_result"] = analyze_presentation(
                            transcript,
                            words,
                            audio_seconds,
                            visual,
                            script_text,
                        )
                    st.session_state["live_status"] = "Analisis akhir siap."
            elif state == "error":
                st.session_state["live_error"] = mic_value.get(
                    "message",
                    "Mikrofon tidak dapat dimulai.",
                )
            elif state == "aborted":
                if st.session_state["live_active"]:
                    manager.stop(live_sid)
                st.session_state["live_active"] = False
                st.session_state["live_status"] = "Rekaman live terputus sebelum selesai."
            elif state not in {"chunk", "started", "stopped", "aborted"}:
                st.session_state["live_error"] = "Pesan mikrofon tidak dikenali."
            st.session_state["mic_last_seq"] = sequence

    events = st.session_state["live_queue"]
    if events is not None:
        while True:
            try:
                event = events.get_nowait()
            except queue.Empty:
                break
            if event["type"] == "loading":
                st.session_state["live_status"] = "Memuat Whisper tiny..."
            elif event["type"] == "ready":
                st.session_state["live_status"] = "Mendengarkan; ucapan tampil beberapa detik kemudian."
            elif event["type"] == "partial":
                st.session_state["live_partial"] = event["text"]
            elif event["type"] == "final":
                st.session_state["live_finals"].append(event["text"])
                st.session_state["live_partial"] = ""
            elif event["type"] == "lag":
                st.session_state["live_status"] = (
                    f"Transkripsi tertinggal {event['buffered_sec']} detik."
                )
            elif event["type"] == "error":
                st.session_state["live_error"] = event["message"]
            elif event["type"] == "stopped" and st.session_state["live_active"]:
                st.session_state["live_status"] = "Transkripsi live selesai."

    st.caption(
        "Audio mikrofon dikirim ke server untuk transkripsi live dan penilaian akhir. "
        "Video kamera tetap diproses di browser."
    )
    st.subheader("Transkrip live")
    live_text = " ".join(st.session_state["live_finals"])
    if st.session_state["live_partial"]:
        live_text = " ".join(filter(None, [live_text, st.session_state["live_partial"]]))
    st.code(live_text or "Transkrip akan muncul setelah Anda mulai berbicara.")
    st.caption(st.session_state["live_status"])
    if st.session_state["live_error"]:
        st.error(st.session_state["live_error"])
else:
    audio_file = st.file_uploader(
        "Pilih file audio",
        type=["flac", "m4a", "mp3", "mp4", "ogg", "wav", "webm"],
    )
    if audio_file is not None:
        audio_bytes = audio_file.getvalue()
        audio_name = audio_file.name or "presentation.wav"
        st.audio(audio_bytes)
        if st.button("Analisis audio", type="primary"):
            with st.spinner("Memuat Whisper tiny dan menganalisis audio..."):
                transcript, words, audio_seconds = transcribe_audio(
                    audio_bytes,
                    audio_name,
                    language,
                )
                st.session_state["analysis_result"] = analyze_presentation(
                    transcript,
                    words,
                    audio_seconds,
                    visual,
                    script_text,
                )

result = st.session_state["analysis_result"]
if result:
    st.subheader("Hasil penilaian")
    score = result["score"]
    total_col, grade_col, word_col, duration_col = st.columns(4)
    total_col.metric("Skor total", score["total"] if score["total"] is not None else "-")
    grade_col.metric("Kategori", score["grade"])
    word_col.metric("Jumlah kata", result["metrics"].get("n_words", 0))
    duration_col.metric("Durasi audio", f"{result['audio_seconds']} detik")

    if score["warnings"]:
        for warning in score["warnings"]:
            st.warning(warning)

    component_names = {
        "pace": "Kecepatan bicara",
        "fillers": "Kata pengisi",
        "pauses": "Jeda panjang",
        "clarity": "Kejelasan (proksi)",
        "eye_contact": "Kontak kamera (proksi)",
        "script_accuracy": "Ketepatan naskah",
    }
    rows = [
        {
            "Aspek": component_names.get(name, name),
            "Nilai": f"{component['value']} {component['unit']}",
            "Target": component["target"],
            "Skor": f"{component['score']}/100",
        }
        for name, component in score["components"].items()
    ]
    st.table(rows)

    if result["visual_used"]:
        st.caption(
            f"Visual: wajah terdeteksi {result['metrics']['visual']['face_visible_pct']}% waktu, "
            f"kepala menghadap kamera {result['metrics']['visual']['facing_camera_pct']}%, "
            f"gerak kepala rata-rata {result['metrics']['visual']['head_motion_deg']}° per sampel. "
            "Ini proksi arah kepala, bukan pelacakan pandangan mata."
        )
    if result["script_used"]:
        script = result["metrics"]["script"]
        st.caption(
            f"Naskah: {script['substitutions']} salah ucap, {script['deletions']} terlewat, "
            f"{script['insertions']} tambahan (cakupan {script['coverage_pct']}%)."
        )

    with st.expander("Lihat transkrip"):
        st.write(result["transcript"] or "Tidak ada kata yang terdeteksi.")

st.caption(
    "Whisper tiny berjalan di CPU agar lebih ringan. Muat pertama kali dapat memerlukan "
    "waktu karena model diunduh."
)
