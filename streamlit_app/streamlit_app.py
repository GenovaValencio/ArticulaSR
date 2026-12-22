import tempfile
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from faster_whisper import WhisperModel

from src.align import script_metrics
from src.presentation_metrics import compute_metrics
from src.scoring import score_presentation
from src.visual import sanitize_visual


MODEL_SIZE = "tiny"
SUPPORTED_AUDIO = {".flac", ".m4a", ".mp3", ".mp4", ".ogg", ".wav", ".webm"}

live_camera = components.declare_component(
    "articula_live_camera",
    path=str(Path(__file__).parent / "live_camera"),
)


@st.cache_resource(show_spinner=False)
def get_whisper_model(model_size):
    return WhisperModel(model_size, device="cpu", compute_type="int8")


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
    "Versi Streamlit: rekam atau unggah audio untuk penilaian. "
    "Kamera memproses wajah di browser; yang dikirim ke aplikasi hanya ringkasan metrik."
)

if "session_id" not in st.session_state:
    st.session_state["session_id"] = 0
if "camera_snapshot" not in st.session_state:
    st.session_state["camera_snapshot"] = None
if "analysis_result" not in st.session_state:
    st.session_state["analysis_result"] = None

if st.button("Mulai sesi baru"):
    st.session_state["session_id"] += 1
    st.session_state["camera_snapshot"] = None
    st.session_state["analysis_result"] = None
    st.rerun()

language_label = st.selectbox("Bahasa presentasi", ["Bahasa Indonesia", "English"])
language = "id" if language_label == "Bahasa Indonesia" else "en"
script_text = st.text_area("Naskah latihan (opsional)", height=100)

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

st.subheader("2. Audio presentasi")
audio_source = st.radio(
    "Sumber audio",
    ["Rekam dengan mikrofon", "Unggah file audio"],
    horizontal=True,
)
if audio_source == "Rekam dengan mikrofon":
    audio_file = st.audio_input("Rekam presentasi")
else:
    audio_file = st.file_uploader(
        "Pilih file audio",
        type=["flac", "m4a", "mp3", "mp4", "ogg", "wav", "webm"],
    )

if audio_file is not None:
    audio_bytes = audio_file.getvalue()
    audio_name = audio_file.name or "presentation.wav"
    st.audio(audio_bytes)
else:
    audio_bytes = None
    audio_name = ""

if st.button("Analisis presentasi", type="primary", disabled=audio_file is None):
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
    "Versi ini tidak melakukan transkripsi mikrofon secara langsung. "
    "Audio diproses setelah rekaman selesai; model Whisper tiny digunakan agar lebih ringan."
)
