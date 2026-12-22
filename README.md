# Articula — Penilai Presentasi berbasis ASR From Scratch (Google FLEURS ID + EN)

Proyek ini melatih model **Automatic Speech Recognition (ASR) dari nol (from scratch)** tanpa bobot *pre-trained* menggunakan dataset **Google FLEURS (Bahasa Indonesia & Bahasa Inggris)** dan arsitektur **Conv2D Subsampling + Bidirectional GRU + CTC Loss**.

## Struktur Folder
```
src/        asr_scratch, train_scratch, inspect_cv, eval_asr, report, presentation_metrics, scoring, align, live, visual
app/        aplikasi Flask (app.py + templates/index.html)
tests/      unit test pipeline & antarmuka
data/       dataset Google FLEURS (tidak di-commit)
models/     checkpoint model hasil training sendiri (.pt)
results/    hasil evaluasi WER/CER & grafik
```

## 0. Instalasi
```bash
pip install -r requirements.txt
copy .env.example .env
python -m unittest discover -s tests -t . -v
```

## 1. Susun & Ekstrak Dataset Google FLEURS (Indonesia + Inggris)
Susun file yang sudah diunduh dari Hugging Face (`google/fleurs`) ke dalam folder `data/fleurs/` seperti berikut:
```text
data/fleurs/
├── id_id/
│   ├── train.tsv
│   ├── dev.tsv
│   ├── test.tsv
│   ├── train/      <-- hasil ekstrak train.tar.gz (berisi file .wav)
│   ├── dev/        <-- hasil ekstrak dev.tar.gz (berisi file .wav)
│   └── test/       <-- hasil ekstrak test.tar.gz (berisi file .wav)
└── en_us/
    ├── train.tsv
    ├── dev.tsv
    ├── test.tsv
    ├── train/      <-- hasil ekstrak train.tar.gz (berisi file .wav)
    ├── dev/        <-- hasil ekstrak dev.tar.gz (berisi file .wav)
    └── test/       <-- hasil ekstrak test.tar.gz (berisi file .wav)
```

Periksa statistik dataset:
```bash
python -m src.inspect_cv --fleurs-dir data/fleurs/id_id --out results/fleurs_id_stats.json
python -m src.inspect_cv --fleurs-dir data/fleurs/en_us --out results/fleurs_en_stats.json
```

## 2. Training Model Gabungan (Indonesia + Inggris) dari Nol
Jalankan pelatihan model **Conv2D + BiGRU + CTC** untuk kedua bahasa sekaligus:
```bash
python -m src.train_scratch --fleurs-dirs data/fleurs/id_id data/fleurs/en_us --out models/asr_scratch_id.pt --epochs 30
```
*(Gunakan `--train-limit 1500` jika ingin membatasi jumlah sampel per bahasa agar training lebih cepat).*

Checkpoint terbaik berdasarkan CER validasi akan otomatis disimpan ke `models/asr_scratch_id.pt`.

## 3. Evaluasi WER & CER
```bash
python -m src.eval_asr --model models/asr_scratch_id.pt --name scratch_bigru_fleurs --fleurs-dirs data/fleurs/id_id data/fleurs/en_us --split test --limit 500
python -m src.report
```

## 4. Jalankan Aplikasi Web
```bash
python -m app.app
```
Buka `http://127.0.0.1:5000` di browser.

## 5. Versi Streamlit gratis (audio unggahan + kamera live)

Aplikasi alternatif Streamlit berada di `streamlit_app/streamlit_app.py`. Versi ini mendukung rekaman/unggahan audio, naskah latihan, dan analisis kamera live di browser. Video tidak dikirim ke server; hanya ringkasan metrik visual yang dipakai untuk skor. Transkripsi mikrofon langsung dari versi Flask tidak tersedia di Streamlit.

Untuk deploy gratis ke Streamlit Community Cloud:

1. Push branch `main` ke GitHub.
2. Di Streamlit Community Cloud, pilih **Create app** dan repo `GenovaValencio/ArticulaSR`.
3. Pilih branch `main` dan file utama `streamlit_app/streamlit_app.py`.
4. Community Cloud akan memakai dependensi di `streamlit_app/requirements.txt`.

Versi ini memakai Whisper `tiny` agar lebih ringan. Muat pertama kali dapat memerlukan waktu karena model diunduh. Fitur kamera memerlukan izin kamera browser dan koneksi ke CDN MediaPipe.

## 6. Deploy versi Flask ke Render

Repo ini menyertakan `render.yaml` untuk deploy sebagai Flask + Socket.IO Web Service:

1. Push branch `main` ke GitHub.
2. Di Render, pilih **New > Blueprint**, hubungkan repo ini, lalu terapkan `render.yaml`.
3. Setelah service aktif, buka URL `.onrender.com` yang diberikan Render.

Konfigurasi awal memakai model Whisper `tiny` dan CPU agar lebih ringan pada instance gratis. Instance gratis dapat tidur saat tidak digunakan, sehingga permintaan pertama bisa lambat; model Whisper juga diunduh saat transkripsi pertama. Untuk akurasi lebih tinggi, gunakan instance dengan memori lebih besar dan ubah `WHISPER_MODEL` menjadi `small` pada environment Render.
