# Catatan Penggunaan AI

## 1. AI sebagai alat bantu pengembangan
| Bagian proyek | Dibantu AI? | Keterangan |
|---|---|---|
| Arsitektur ASR From Scratch (`src/asr_scratch.py`, `src/train_scratch.py`) | Ya | Ekstraksi fitur Log-Mel Spectrogram + Conv2D + BiGRU + CTC Loss tanpa pre-trained weights |
| Pipeline evaluasi WER/CER (`src/eval_asr.py`, `src/wer.py`) | Ya | Perhitungan WER, CER, dan bootstrap CI 95% |
| Rubrik skor presentasi (`src/scoring.py`) | Ya | Aturan deterministik berbasis WPM, filler, jeda, dan confidence |
| Aplikasi web (`app/app.py`, `app/templates/index.html`) | Ya | Flask + Socket.IO + MediaPipe Face Landmarker di browser |

## 2. Model yang Digunakan
- **Model ASR:** Custom `Conv2D + BiGRU + CTC` yang dilatih dari nol (inisialisasi acak, tanpa bobot pre-trained) pada dataset Mozilla Common Voice Bahasa Indonesia.
- **Deteksi Wajah:** MediaPipe Face Landmarker berjalan lokal di browser.
